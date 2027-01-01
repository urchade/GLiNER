// Optional C++17 acceleration core for GLiNER CPU hot paths.
// Zero external dependencies (pure CPython C-API + C++17 STL).
// Automatically falls back to pure Python when not compiled.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

// Exact ASCII classification tables matching Python `re` `\w` and `\s`.
constexpr bool is_ascii_word(uint8_t c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

constexpr bool is_ascii_space(uint8_t c) noexcept {
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f);
}

struct AsciiTables {
    uint8_t word[256];
    uint8_t space[256];
    constexpr AsciiTables() : word{}, space{} {
        for (int i = 0; i < 256; ++i) {
            word[i] = (i < 128 && is_ascii_word(static_cast<uint8_t>(i))) ? 1 : 0;
            space[i] = (i < 128 && is_ascii_space(static_cast<uint8_t>(i))) ? 1 : 0;
        }
    }
};

constexpr AsciiTables kAscii{};

// Split a single ASCII PyUnicodeObject according to `r"\w+(?:[-_]\w+)*|\S"`.
// Returns true and fills (tokens_list, starts_list, ends_list) on success.
// Returns false with NO exception set if the string is non-ASCII.
// Returns false WITH exception set on allocation error.
bool split_ascii_single(PyObject* text, PyObject** out_tokens, PyObject** out_starts, PyObject** out_ends) {
    if (!PyUnicode_Check(text)) {
        PyErr_SetString(PyExc_TypeError, "Expected str");
        return false;
    }
    if (!PyUnicode_IS_ASCII(text)) {
        return false;
    }

    const Py_ssize_t n = PyUnicode_GET_LENGTH(text);
    const uint8_t* data = reinterpret_cast<const uint8_t*>(PyUnicode_1BYTE_DATA(text));

    // Pre-scan spans into a stack/vector buffer so we know exact list sizes up front.
    std::vector<std::pair<Py_ssize_t, Py_ssize_t>> spans;
    spans.reserve(static_cast<size_t>(n / 4 + 4));

    Py_ssize_t i = 0;
    while (i < n) {
        uint8_t c = data[i];
        if (kAscii.word[c]) {
            Py_ssize_t j = i + 1;
            while (j < n && kAscii.word[data[j]]) {
                ++j;
            }
            while (j + 1 < n && (data[j] == '-' || data[j] == '_') && kAscii.word[data[j + 1]]) {
                j += 2;
                while (j < n && kAscii.word[data[j]]) {
                    ++j;
                }
            }
            spans.emplace_back(i, j);
            i = j;
        } else if (!kAscii.space[c]) {
            spans.emplace_back(i, i + 1);
            ++i;
        } else {
            ++i;
        }
    }

    const Py_ssize_t count = static_cast<Py_ssize_t>(spans.size());
    PyObject* tokens = PyList_New(count);
    PyObject* starts = PyList_New(count);
    PyObject* ends = PyList_New(count);
    if (!tokens || !starts || !ends) {
        Py_XDECREF(tokens);
        Py_XDECREF(starts);
        Py_XDECREF(ends);
        return false;
    }

    const char* cdata = reinterpret_cast<const char*>(data);
    for (Py_ssize_t idx = 0; idx < count; ++idx) {
        const auto& span = spans[static_cast<size_t>(idx)];
        const Py_ssize_t s = span.first;
        const Py_ssize_t e = span.second;
        PyObject* tok = PyUnicode_FromStringAndSize(cdata + s, e - s);
        PyObject* ps = PyLong_FromSsize_t(s);
        PyObject* pe = PyLong_FromSsize_t(e);
        if (!tok || !ps || !pe) {
            Py_XDECREF(tok);
            Py_XDECREF(ps);
            Py_XDECREF(pe);
            Py_DECREF(tokens);
            Py_DECREF(starts);
            Py_DECREF(ends);
            return false;
        }
        PyList_SET_ITEM(tokens, idx, tok);
        PyList_SET_ITEM(starts, idx, ps);
        PyList_SET_ITEM(ends, idx, pe);
    }

    *out_tokens = tokens;
    *out_starts = starts;
    *out_ends = ends;
    return true;
}

// whitespace_split_ascii(text: str) -> tuple[list[str], list[int], list[int]] | None
PyObject* py_whitespace_split_ascii(PyObject* /*self*/, PyObject* arg) {
    PyObject* tokens = nullptr;
    PyObject* starts = nullptr;
    PyObject* ends = nullptr;
    if (!split_ascii_single(arg, &tokens, &starts, &ends)) {
        if (PyErr_Occurred()) {
            return nullptr;
        }
        Py_RETURN_NONE;
    }
    PyObject* res = PyTuple_New(3);
    if (!res) {
        Py_DECREF(tokens);
        Py_DECREF(starts);
        Py_DECREF(ends);
        return nullptr;
    }
    PyTuple_SET_ITEM(res, 0, tokens);
    PyTuple_SET_ITEM(res, 1, starts);
    PyTuple_SET_ITEM(res, 2, ends);
    return res;
}

// whitespace_split_batch(texts: sequence[str]) -> tuple[list, list, list]
// For any non-ASCII text at index i, places None at all_tokens[i], all_starts[i], all_ends[i]
// so Python can fill only those entries via regex fallback.
PyObject* py_whitespace_split_batch(PyObject* /*self*/, PyObject* arg) {
    PyObject* seq = PySequence_Fast(arg, "Expected sequence of strings");
    if (!seq) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    PyObject* all_tokens = PyList_New(n);
    PyObject* all_starts = PyList_New(n);
    PyObject* all_ends = PyList_New(n);
    if (!all_tokens || !all_starts || !all_ends) {
        Py_XDECREF(all_tokens);
        Py_XDECREF(all_starts);
        Py_XDECREF(all_ends);
        Py_DECREF(seq);
        return nullptr;
    }

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* tokens = nullptr;
        PyObject* starts = nullptr;
        PyObject* ends = nullptr;
        if (split_ascii_single(items[i], &tokens, &starts, &ends)) {
            PyList_SET_ITEM(all_tokens, i, tokens);
            PyList_SET_ITEM(all_starts, i, starts);
            PyList_SET_ITEM(all_ends, i, ends);
        } else if (PyErr_Occurred()) {
            Py_DECREF(all_tokens);
            Py_DECREF(all_starts);
            Py_DECREF(all_ends);
            Py_DECREF(seq);
            return nullptr;
        } else {
            Py_INCREF(Py_None);
            Py_INCREF(Py_None);
            Py_INCREF(Py_None);
            PyList_SET_ITEM(all_tokens, i, Py_None);
            PyList_SET_ITEM(all_starts, i, Py_None);
            PyList_SET_ITEM(all_ends, i, Py_None);
        }
    }

    Py_DECREF(seq);
    PyObject* res = PyTuple_New(3);
    if (!res) {
        Py_DECREF(all_tokens);
        Py_DECREF(all_starts);
        Py_DECREF(all_ends);
        return nullptr;
    }
    PyTuple_SET_ITEM(res, 0, all_tokens);
    PyTuple_SET_ITEM(res, 1, all_starts);
    PyTuple_SET_ITEM(res, 2, all_ends);
    return res;
}

// Helper to compute word mask for one sequence into an int64_t destination buffer.
// mode: 0 = first, 1 = last, 2 = all (token_level / mean / max).
bool fill_word_mask_row(PyObject* word_ids_seq, int64_t skip, int mode, int64_t* dst, Py_ssize_t expected_len) {
    PyObject* fast = PySequence_Fast(word_ids_seq, "word_ids entry must be a sequence");
    if (!fast) {
        return false;
    }
    const Py_ssize_t m = PySequence_Fast_GET_SIZE(fast);
    if (expected_len >= 0 && m != expected_len) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "Inconsistent word_ids lengths in batch");
        return false;
    }
    PyObject** items = PySequence_Fast_ITEMS(fast);

    if (mode == 0) {
        // first subtoken per word
        bool has_prev = false;
        int64_t prev = -1;
        for (Py_ssize_t t = 0; t < m; ++t) {
            PyObject* obj = items[t];
            if (obj == Py_None) {
                dst[t] = 0;
                has_prev = false;
            } else {
                int64_t wid = PyLong_AsLongLong(obj);
                if (wid == -1 && PyErr_Occurred()) {
                    Py_DECREF(fast);
                    return false;
                }
                if (wid >= skip && (!has_prev || wid != prev)) {
                    dst[t] = wid - skip + 1;
                } else {
                    dst[t] = 0;
                }
                prev = wid;
                has_prev = true;
            }
        }
    } else if (mode == 1) {
        // last subtoken per word
        std::vector<int64_t> wids(static_cast<size_t>(m));
        std::vector<uint8_t> valid(static_cast<size_t>(m));
        for (Py_ssize_t t = 0; t < m; ++t) {
            const size_t idx = static_cast<size_t>(t);
            PyObject* obj = items[t];
            if (obj == Py_None) {
                valid[idx] = 0;
            } else {
                int64_t wid = PyLong_AsLongLong(obj);
                if (wid == -1 && PyErr_Occurred()) {
                    Py_DECREF(fast);
                    return false;
                }
                wids[idx] = wid;
                valid[idx] = 1;
            }
        }
        for (Py_ssize_t t = 0; t < m; ++t) {
            const size_t idx = static_cast<size_t>(t);
            if (!valid[idx] || wids[idx] < skip) {
                dst[t] = 0;
            } else if (t + 1 == m || !valid[idx + 1] || wids[idx + 1] != wids[idx]) {
                dst[t] = wids[idx] - skip + 1;
            } else {
                dst[t] = 0;
            }
        }
    } else {
        // all subtokens (token_level / mean / max)
        for (Py_ssize_t t = 0; t < m; ++t) {
            PyObject* obj = items[t];
            if (obj == Py_None) {
                dst[t] = 0;
            } else {
                int64_t wid = PyLong_AsLongLong(obj);
                if (wid == -1 && PyErr_Occurred()) {
                    Py_DECREF(fast);
                    return false;
                }
                dst[t] = (wid >= skip) ? (wid - skip + 1) : 0;
            }
        }
    }

    Py_DECREF(fast);
    return true;
}

// prepare_word_mask_buffer(word_ids_list, skip_first_words, mode) -> tuple[bytearray, int, int]
// Writes contiguous int64_t array of shape (B, S) directly into a writable bytearray
// for zero-copy torch.frombuffer(..., dtype=torch.int64).view(B, S).
PyObject* py_prepare_word_mask_buffer(PyObject* /*self*/, PyObject* args) {
    PyObject* word_ids_arg = nullptr;
    PyObject* skips_arg = nullptr;
    int mode = 0;
    if (!PyArg_ParseTuple(args, "OOi", &word_ids_arg, &skips_arg, &mode)) {
        return nullptr;
    }

    PyObject* batch = PySequence_Fast(word_ids_arg, "word_ids_list must be a sequence");
    PyObject* skips = PySequence_Fast(skips_arg, "skip_first_words must be a sequence");
    if (!batch || !skips) {
        Py_XDECREF(batch);
        Py_XDECREF(skips);
        return nullptr;
    }

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(batch);
    if (PySequence_Fast_GET_SIZE(skips) != n) {
        Py_DECREF(batch);
        Py_DECREF(skips);
        PyErr_SetString(PyExc_ValueError, "skip_first_words must have same length as word_ids_list");
        return nullptr;
    }

    PyObject** batch_items = PySequence_Fast_ITEMS(batch);
    PyObject** skip_items = PySequence_Fast_ITEMS(skips);

    Py_ssize_t seq_len = 0;
    if (n > 0) {
        seq_len = PySequence_Size(batch_items[0]);
        if (seq_len < 0) {
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
    }

    if (n > 0 && seq_len > std::numeric_limits<Py_ssize_t>::max() / static_cast<Py_ssize_t>(sizeof(int64_t)) / n) {
        Py_DECREF(batch);
        Py_DECREF(skips);
        return PyErr_NoMemory();
    }
    const Py_ssize_t nbytes = n * seq_len * static_cast<Py_ssize_t>(sizeof(int64_t));
    PyObject* buf = PyByteArray_FromStringAndSize(nullptr, nbytes);
    if (!buf) {
        Py_DECREF(batch);
        Py_DECREF(skips);
        return nullptr;
    }

    int64_t* dst = reinterpret_cast<int64_t*>(PyByteArray_AS_STRING(buf));
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t skip = PyLong_AsLongLong(skip_items[i]);
        if (skip == -1 && PyErr_Occurred()) {
            Py_DECREF(buf);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
        if (!fill_word_mask_row(batch_items[i], skip, mode, dst + i * seq_len, seq_len)) {
            Py_DECREF(buf);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
    }

    Py_DECREF(batch);
    Py_DECREF(skips);

    PyObject* res = Py_BuildValue("(Nnn)", buf, n, seq_len);
    return res;
}

// prepare_word_mask_lists(word_ids_list, skip_first_words, mode) -> list[list[int]]
PyObject* py_prepare_word_mask_lists(PyObject* /*self*/, PyObject* args) {
    PyObject* word_ids_arg = nullptr;
    PyObject* skips_arg = nullptr;
    int mode = 0;
    if (!PyArg_ParseTuple(args, "OOi", &word_ids_arg, &skips_arg, &mode)) {
        return nullptr;
    }

    PyObject* batch = PySequence_Fast(word_ids_arg, "word_ids_list must be a sequence");
    PyObject* skips = PySequence_Fast(skips_arg, "skip_first_words must be a sequence");
    if (!batch || !skips) {
        Py_XDECREF(batch);
        Py_XDECREF(skips);
        return nullptr;
    }

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(batch);
    if (PySequence_Fast_GET_SIZE(skips) != n) {
        Py_DECREF(batch);
        Py_DECREF(skips);
        PyErr_SetString(PyExc_ValueError, "skip_first_words must have same length as word_ids_list");
        return nullptr;
    }

    PyObject** batch_items = PySequence_Fast_ITEMS(batch);
    PyObject** skip_items = PySequence_Fast_ITEMS(skips);

    PyObject* result = PyList_New(n);
    if (!result) {
        Py_DECREF(batch);
        Py_DECREF(skips);
        return nullptr;
    }

    std::vector<int64_t> row_buf;
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t skip = PyLong_AsLongLong(skip_items[i]);
        if (skip == -1 && PyErr_Occurred()) {
            Py_DECREF(result);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
        Py_ssize_t m = PySequence_Size(batch_items[i]);
        if (m < 0) {
            Py_DECREF(result);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
        row_buf.resize(static_cast<size_t>(m));
        if (!fill_word_mask_row(batch_items[i], skip, mode, row_buf.data(), m)) {
            Py_DECREF(result);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
        PyObject* py_row = PyList_New(m);
        if (!py_row) {
            Py_DECREF(result);
            Py_DECREF(batch);
            Py_DECREF(skips);
            return nullptr;
        }
        for (Py_ssize_t t = 0; t < m; ++t) {
            PyObject* val = PyLong_FromLongLong(row_buf[static_cast<size_t>(t)]);
            if (!val) {
                Py_DECREF(py_row);
                Py_DECREF(result);
                Py_DECREF(batch);
                Py_DECREF(skips);
                return nullptr;
            }
            PyList_SET_ITEM(py_row, t, val);
        }
        PyList_SET_ITEM(result, i, py_row);
    }

    Py_DECREF(batch);
    Py_DECREF(skips);
    return result;
}

// Interned attribute names for Span objects in greedy_search_spans.
PyObject* kAttrStart = nullptr;
PyObject* kAttrEnd = nullptr;
PyObject* kAttrScore = nullptr;

struct SpanEntry {
    int64_t start;
    int64_t end;
    double score;
    Py_ssize_t orig_idx;
};

// greedy_search_spans(spans: list[Span], flat_ner: bool, multi_label: bool) -> list[Span] | None
// Returns None if any span has a NaN score or non-int64 start/end (e.g. float) so Python fallback handles it.
PyObject* py_greedy_search_spans(PyObject* /*self*/, PyObject* args) {
    PyObject* spans_arg = nullptr;
    int flat_ner = 1;
    int multi_label = 0;
    if (!PyArg_ParseTuple(args, "Opp", &spans_arg, &flat_ner, &multi_label)) {
        return nullptr;
    }

    PyObject* seq = PySequence_Fast(spans_arg, "spans must be a sequence");
    if (!seq) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    if (n == 0) {
        Py_DECREF(seq);
        return PyList_New(0);
    }
    if (n == 1) {
        PyObject* out = PyList_New(1);
        if (!out) {
            Py_DECREF(seq);
            return nullptr;
        }
        Py_INCREF(items[0]);
        PyList_SET_ITEM(out, 0, items[0]);
        Py_DECREF(seq);
        return out;
    }

    std::vector<SpanEntry> entries;
    entries.reserve(static_cast<size_t>(n));
    bool has_inverted = false;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* sp = items[i];
        PyObject* o_start = PyObject_GetAttr(sp, kAttrStart);
        PyObject* o_end = PyObject_GetAttr(sp, kAttrEnd);
        PyObject* o_score = PyObject_GetAttr(sp, kAttrScore);
        if (!o_start || !o_end || !o_score) {
            Py_XDECREF(o_start);
            Py_XDECREF(o_end);
            Py_XDECREF(o_score);
            Py_DECREF(seq);
            return nullptr;
        }
        bool fallback = false;
        long long s_ll = PyLong_AsLongLong(o_start);
        if (s_ll == -1 && PyErr_Occurred()) {
            if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_OverflowError)) {
                PyErr_Clear();
                fallback = true;
            } else {
                Py_DECREF(o_start);
                Py_DECREF(o_end);
                Py_DECREF(o_score);
                Py_DECREF(seq);
                return nullptr;
            }
        }
        long long e_ll = 0;
        if (!fallback) {
            e_ll = PyLong_AsLongLong(o_end);
            if (e_ll == -1 && PyErr_Occurred()) {
                if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_OverflowError)) {
                    PyErr_Clear();
                    fallback = true;
                } else {
                    Py_DECREF(o_start);
                    Py_DECREF(o_end);
                    Py_DECREF(o_score);
                    Py_DECREF(seq);
                    return nullptr;
                }
            }
        }
        double sc = 0.0;
        if (!fallback) {
            sc = PyFloat_AsDouble(o_score);
            if (sc == -1.0 && PyErr_Occurred()) {
                if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_OverflowError)) {
                    PyErr_Clear();
                    fallback = true;
                } else {
                    Py_DECREF(o_start);
                    Py_DECREF(o_end);
                    Py_DECREF(o_score);
                    Py_DECREF(seq);
                    return nullptr;
                }
            }
        }
        Py_DECREF(o_start);
        Py_DECREF(o_end);
        Py_DECREF(o_score);
        if (fallback || std::isnan(sc)) {
            Py_DECREF(seq);
            Py_RETURN_NONE;
        }
        const int64_t s = static_cast<int64_t>(s_ll);
        const int64_t e = static_cast<int64_t>(e_ll);
        if (s > e) {
            has_inverted = true;
        }
        entries.push_back({s, e, sc, i});
    }

    // Stable descending sort by score (matches Python Timsort `sorted(spans, key=lambda x: -x.score)`).
    std::stable_sort(entries.begin(), entries.end(), [](const SpanEntry& a, const SpanEntry& b) {
        return a.score > b.score;
    });

    std::vector<SpanEntry> kept;
    kept.reserve(static_cast<size_t>(n));

    if (flat_ner && !has_inverted) {
        // O(N log N) disjoint-interval sweep via std::map<start, end>.
        std::map<int64_t, int64_t> intervals;
        for (const auto& entry : entries) {
            const int64_t s = entry.start;
            const int64_t e = entry.end;
            auto it = intervals.lower_bound(s);
            if (it != intervals.end() && it->first == s) {
                if (it->second == e && multi_label) {
                    kept.push_back(entry);
                }
                continue;
            }
            if (it != intervals.end() && e >= it->first) {
                continue;
            }
            if (it != intervals.begin()) {
                auto prev = std::prev(it);
                if (s <= prev->second) {
                    continue;
                }
            }
            intervals.emplace_hint(it, s, e);
            kept.push_back(entry);
        }
    } else if (flat_ner) {
        // Rare fallback for degenerate s > e spans: exact linear check.
        std::vector<std::pair<int64_t, int64_t>> accepted;
        accepted.reserve(static_cast<size_t>(n));
        for (const auto& entry : entries) {
            const int64_t s = entry.start;
            const int64_t e = entry.end;
            bool overlap = false;
            bool exact = false;
            for (const auto& [as, ae] : accepted) {
                if (s == as && e == ae) {
                    if (!multi_label) {
                        overlap = true;
                        break;
                    }
                    exact = true;
                } else if (!(s > ae || as > e)) {
                    overlap = true;
                    break;
                }
            }
            if (!overlap) {
                kept.push_back(entry);
                if (!exact) {
                    accepted.emplace_back(s, e);
                }
            }
        }
    } else {
        // Nested NER: allow full nesting, reject partial crossing overlap.
        std::vector<std::pair<int64_t, int64_t>> accepted;
        accepted.reserve(static_cast<size_t>(n));
        for (const auto& entry : entries) {
            const int64_t s = entry.start;
            const int64_t e = entry.end;
            bool overlap = false;
            bool exact = false;
            for (const auto& [as, ae] : accepted) {
                if (s == as && e == ae) {
                    if (!multi_label) {
                        overlap = true;
                        break;
                    }
                    exact = true;
                } else {
                    const bool disjoint = (s > ae || as > e);
                    const bool nested = (s <= as && e >= ae) || (as <= s && ae >= e);
                    if (!disjoint && !nested) {
                        overlap = true;
                        break;
                    }
                }
            }
            if (!overlap) {
                kept.push_back(entry);
                if (!exact) {
                    accepted.emplace_back(s, e);
                }
            }
        }
    }

    // Stable ascending sort by start (matches `new_list.sort(key=lambda x: x.start)`).
    std::stable_sort(kept.begin(), kept.end(), [](const SpanEntry& a, const SpanEntry& b) {
        return a.start < b.start;
    });

    const Py_ssize_t k = static_cast<Py_ssize_t>(kept.size());
    PyObject* out = PyList_New(k);
    if (!out) {
        Py_DECREF(seq);
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < k; ++i) {
        PyObject* sp = items[kept[static_cast<size_t>(i)].orig_idx];
        Py_INCREF(sp);
        PyList_SET_ITEM(out, i, sp);
    }

    Py_DECREF(seq);
    return out;
}

// pack_first_fit(lengths: sequence[int], max_length: int)
//   -> tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]
// Returns (map_out, offsets, seg_lengths, stream_totals) using exact first-fit bin packing.
PyObject* py_pack_first_fit(PyObject* /*self*/, PyObject* args) {
    PyObject* lens_arg = nullptr;
    long long max_length_ll = 0;
    if (!PyArg_ParseTuple(args, "OL", &lens_arg, &max_length_ll)) {
        return nullptr;
    }
    if (max_length_ll <= 0) {
        PyErr_SetString(PyExc_ValueError, "max_length must be positive");
        return nullptr;
    }
    const int64_t max_length = static_cast<int64_t>(max_length_ll);

    PyObject* seq = PySequence_Fast(lens_arg, "lengths must be a sequence");
    if (!seq) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    struct Stream {
        int64_t total = 0;
        std::vector<Py_ssize_t> map_out;
        std::vector<int64_t> offsets;
        std::vector<int64_t> lengths;
    };
    std::vector<Stream> streams;

    for (Py_ssize_t req_idx = 0; req_idx < n; ++req_idx) {
        long long len_ll = PyLong_AsLongLong(items[req_idx]);
        if (len_ll == -1 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        if (len_ll < 0) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "lengths must be non-negative");
            return nullptr;
        }
        int64_t len = static_cast<int64_t>(len_ll);
        if (len > max_length) {
            len = max_length;
        }
        bool placed = false;
        for (auto& st : streams) {
            if (st.total <= max_length - len) {
                st.map_out.push_back(req_idx);
                st.offsets.push_back(st.total);
                st.lengths.push_back(len);
                st.total += len;
                placed = true;
                break;
            }
        }
        if (!placed) {
            Stream st;
            st.total = len;
            st.map_out.push_back(req_idx);
            st.offsets.push_back(0);
            st.lengths.push_back(len);
            streams.push_back(std::move(st));
        }
    }
    Py_DECREF(seq);

    const Py_ssize_t num_streams = static_cast<Py_ssize_t>(streams.size());
    PyObject* py_map = PyList_New(num_streams);
    PyObject* py_off = PyList_New(num_streams);
    PyObject* py_len = PyList_New(num_streams);
    PyObject* py_tot = PyList_New(num_streams);
    if (!py_map || !py_off || !py_len || !py_tot) {
        Py_XDECREF(py_map);
        Py_XDECREF(py_off);
        Py_XDECREF(py_len);
        Py_XDECREF(py_tot);
        return nullptr;
    }

    for (Py_ssize_t s = 0; s < num_streams; ++s) {
        const auto& st = streams[static_cast<size_t>(s)];
        const Py_ssize_t m = static_cast<Py_ssize_t>(st.map_out.size());
        PyObject* l_map = PyList_New(m);
        PyObject* l_off = PyList_New(m);
        PyObject* l_len = PyList_New(m);
        PyObject* v_tot = PyLong_FromLongLong(st.total);
        if (!l_map || !l_off || !l_len || !v_tot) {
            Py_XDECREF(l_map);
            Py_XDECREF(l_off);
            Py_XDECREF(l_len);
            Py_XDECREF(v_tot);
            Py_DECREF(py_map);
            Py_DECREF(py_off);
            Py_DECREF(py_len);
            Py_DECREF(py_tot);
            return nullptr;
        }
        for (Py_ssize_t j = 0; j < m; ++j) {
            const size_t uj = static_cast<size_t>(j);
            PyObject* o_map = PyLong_FromSsize_t(st.map_out[uj]);
            PyObject* o_off = PyLong_FromLongLong(st.offsets[uj]);
            PyObject* o_len = PyLong_FromLongLong(st.lengths[uj]);
            if (!o_map || !o_off || !o_len) {
                Py_XDECREF(o_map);
                Py_XDECREF(o_off);
                Py_XDECREF(o_len);
                Py_DECREF(l_map);
                Py_DECREF(l_off);
                Py_DECREF(l_len);
                Py_DECREF(v_tot);
                Py_DECREF(py_map);
                Py_DECREF(py_off);
                Py_DECREF(py_len);
                Py_DECREF(py_tot);
                return nullptr;
            }
            PyList_SET_ITEM(l_map, j, o_map);
            PyList_SET_ITEM(l_off, j, o_off);
            PyList_SET_ITEM(l_len, j, o_len);
        }
        PyList_SET_ITEM(py_map, s, l_map);
        PyList_SET_ITEM(py_off, s, l_off);
        PyList_SET_ITEM(py_len, s, l_len);
        PyList_SET_ITEM(py_tot, s, v_tot);
    }

    PyObject* res = PyTuple_New(4);
    if (!res) {
        Py_DECREF(py_map);
        Py_DECREF(py_off);
        Py_DECREF(py_len);
        Py_DECREF(py_tot);
        return nullptr;
    }
    PyTuple_SET_ITEM(res, 0, py_map);
    PyTuple_SET_ITEM(res, 1, py_off);
    PyTuple_SET_ITEM(res, 2, py_len);
    PyTuple_SET_ITEM(res, 3, py_tot);
    return res;
}

// C++ exceptions must not unwind through the CPython C API (that aborts the interpreter).
// Translate STL allocation failures into MemoryError at the module boundary.
template <PyObject* (*Fn)(PyObject*, PyObject*)>
PyObject* guarded(PyObject* self, PyObject* arg) noexcept {
    try {
        return Fn(self, arg);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error&) {
        return PyErr_NoMemory();
    }
}

PyMethodDef CoreMethods[] = {
    {"whitespace_split_ascii", guarded<py_whitespace_split_ascii>, METH_O,
     "Split an ASCII string matching r'\\w+(?:[-_]\\w+)*|\\S' into (tokens, starts, ends), or None if non-ASCII."},
    {"whitespace_split_batch", guarded<py_whitespace_split_batch>, METH_O,
     "Batch-split a sequence of strings; non-ASCII entries are returned as None for regex fallback."},
    {"prepare_word_mask_buffer", guarded<py_prepare_word_mask_buffer>, METH_VARARGS,
     "Build contiguous int64 bytearray word mask (mode: 0=first, 1=last, 2=all)."},
    {"prepare_word_mask_lists", guarded<py_prepare_word_mask_lists>, METH_VARARGS,
     "Build nested list[list[int]] word masks (mode: 0=first, 1=last, 2=all)."},
    {"greedy_search_spans", guarded<py_greedy_search_spans>, METH_VARARGS,
     "Fast O(N log N) flat / tight-loop nested greedy span overlap filter."},
    {"pack_first_fit", guarded<py_pack_first_fit>, METH_VARARGS,
     "First-fit bin packing returning (map_out, offsets, lengths, stream_totals)."},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef CoreModule = {
    PyModuleDef_HEAD_INIT,
    "_core",
    "Optional C++17 acceleration kernels for GLiNER.",
    -1,
    CoreMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__core(void) {
    kAttrStart = PyUnicode_InternFromString("start");
    kAttrEnd = PyUnicode_InternFromString("end");
    kAttrScore = PyUnicode_InternFromString("score");
    if (!kAttrStart || !kAttrEnd || !kAttrScore) {
        return nullptr;
    }
    return PyModule_Create(&CoreModule);
}
