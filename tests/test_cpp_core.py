"""Parity and edge-case tests for the optional C++17 core extension (``gliner._core``)."""

import os
import re
import sys
import random
import subprocess
import importlib.util
from types import SimpleNamespace
from pathlib import Path

import torch
import pytest

from gliner import _core_loader, infer_packing as pack_mod
from gliner.model import BaseEncoderGLiNER
from gliner.decoding import decoder as dec_mod
from gliner.infer_packing import InferencePackingConfig, pack_requests
from gliner.data_processing import utils as utils_mod, tokenizer as tok_mod
from gliner.decoding.decoder import Span, SpanDecoder
from gliner.data_processing.utils import prepare_word_mask, prepare_word_mask_tensor
from gliner.data_processing.tokenizer import WordsSplitter, WhitespaceTokenSplitter

pytestmark = pytest.mark.skipif(not _core_loader.HAS_CPP_CORE, reason="gliner._core C++ extension not built")


def _regex_split(text: str):
    pat = re.compile(r"\w+(?:[-_]\w+)*|\S")
    tokens, starts, ends = [], [], []
    for m in pat.finditer(text):
        tokens.append(m.group())
        starts.append(m.start())
        ends.append(m.end())
    return tokens, starts, ends


def test_whitespace_split_ascii_matches_regex_exhaustively():
    # Cover every single ASCII byte (0..127) and tricky hyphen/underscore combos
    all_ascii = "".join(chr(i) for i in range(128))
    samples = [
        "",
        "   \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f  ",
        all_ascii,
        "Hello-world! foo_bar--baz foo_-bar foo-_bar -leading trailing- _under_ __double__",
        "a-b-c-d 123-456_789 $13.7 billion (U.S.A.) [ENT] 'quoted' \"double\"",
        "OpenAI launched GPT-4o in San Francisco, while Sam Altman discussed plans on CNBC.",
    ]
    rng = random.Random(0)
    alphabet = "abc012-_ \t\n!.,:;?()'\""
    for _ in range(50):
        samples.append("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80))))

    splitter = WhitespaceTokenSplitter()
    for text in samples:
        expected = _regex_split(text)
        got_cpp = _core_loader.whitespace_split_ascii(text)
        assert got_cpp == expected, f"Mismatch on {text!r}"
        assert list(splitter(text)) == list(zip(*expected, strict=False))


def test_whitespace_split_batch_mixed_ascii_and_unicode():
    texts = [
        "Apple Inc. is in Cupertino, CA.",
        "Café résumé naïve — 東京 2025 🚀",
        "",
        "foo-bar_baz -- 42",
        "Москва и Санкт-Петербург",
    ]
    splitter = WhitespaceTokenSplitter()
    toks, starts, ends = splitter.split_batch(texts)
    for i, text in enumerate(texts):
        exp_t, exp_s, exp_e = _regex_split(text)
        assert toks[i] == exp_t
        assert starts[i] == exp_s
        assert ends[i] == exp_e


def test_whitespace_splitter_respects_custom_pattern():
    text = "Hello, world! foo-bar."
    custom_pat = re.compile(r"\S+")
    expected_tokens = ["Hello,", "world!", "foo-bar."]

    splitter = WhitespaceTokenSplitter()
    splitter.whitespace_pattern = custom_pat
    assert [t for t, _, _ in splitter(text)] == expected_tokens
    toks, _, _ = splitter.split_batch([text])
    assert toks == [expected_tokens]

    # Also verify via WordsSplitter wrapper
    wrapped = WordsSplitter("whitespace")
    wrapped.splitter.whitespace_pattern = custom_pat
    assert [t for t, _, _ in wrapped(text)] == expected_tokens
    w_toks, _, _ = wrapped.split_batch([text])
    assert w_toks == [expected_tokens]


def test_words_splitter_and_prepare_inputs_reach_split_batch(monkeypatch):
    calls = []
    orig = tok_mod._cpp_whitespace_split_batch

    def spy_batch(texts):
        calls.append(list(texts))
        return orig(texts)

    monkeypatch.setattr(tok_mod, "_cpp_whitespace_split_batch", spy_batch)

    stub = SimpleNamespace(data_processor=SimpleNamespace(words_splitter=WordsSplitter("whitespace")))
    texts = ["Apple Inc. in Cupertino.", "Google LLC in Zurich."]
    toks, starts, ends = BaseEncoderGLiNER.prepare_inputs(stub, texts)

    assert calls == [texts]
    for i, text in enumerate(texts):
        exp_t, exp_s, exp_e = _regex_split(text)
        assert toks[i] == exp_t
        assert starts[i] == exp_s
        assert ends[i] == exp_e


class _FakeEncoded:
    def __init__(self, word_ids_list):
        self._w = word_ids_list

    def word_ids(self, i):
        return self._w[i]


@pytest.mark.parametrize("subtoken_pooling", ["first", "last", "mean", "max"])
@pytest.mark.parametrize("token_level", [False, True])
def test_prepare_word_mask_cpp_matches_python(monkeypatch, subtoken_pooling, token_level):
    word_ids_batch = [
        [None, 0, 1, 2, 2, 3, 4, 4, 4, 6, None, None],
        [None, 0, 0, 1, 2, 3, 3, 5, None, None, None, None],
        [None, None, None, None, None, None, None, None, None, None, None, None],
    ]
    texts = [["a"] * 5, ["b"] * 4, []]
    skips = [2, 1, 0]
    enc = _FakeEncoded(word_ids_batch)

    cpp_lists = prepare_word_mask(
        texts, enc, skip_first_words=skips, token_level=token_level, subtoken_pooling=subtoken_pooling
    )
    cpp_tensor = prepare_word_mask_tensor(
        texts, enc, skip_first_words=skips, token_level=token_level, subtoken_pooling=subtoken_pooling
    )

    # Compare against pure-Python fallback
    monkeypatch.setattr(utils_mod, "_cpp_prepare_word_mask_lists", None)
    monkeypatch.setattr(utils_mod, "_cpp_prepare_word_mask_buffer", None)
    py_lists = prepare_word_mask(
        texts, enc, skip_first_words=skips, token_level=token_level, subtoken_pooling=subtoken_pooling
    )
    py_tensor = prepare_word_mask_tensor(
        texts, enc, skip_first_words=skips, token_level=token_level, subtoken_pooling=subtoken_pooling
    )

    assert cpp_lists == py_lists
    assert torch.equal(cpp_tensor, py_tensor)
    assert cpp_tensor.dtype == torch.int64


@pytest.mark.parametrize("flat_ner", [True, False])
@pytest.mark.parametrize("multi_label", [False, True])
def test_greedy_search_cpp_matches_python_fuzz(monkeypatch, flat_ner, multi_label):
    dec = SpanDecoder(SimpleNamespace())
    rng = random.Random(123)
    labels = ["PER", "ORG", "LOC", "MISC"]
    # Discrete score pool to heavily exercise tie-breaking stability
    score_pool = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    for _ in range(60):
        n = rng.randint(0, 60)
        spans = []
        for _ in range(n):
            s = rng.randint(0, 25)
            e = s + rng.randint(0, 6)
            spans.append(Span(start=s, end=e, entity_type=rng.choice(labels), score=rng.choice(score_pool)))

        out_cpp = dec.greedy_search(spans, flat_ner=flat_ner, multi_label=multi_label)
        with monkeypatch.context() as m:
            m.setattr(dec_mod, "_cpp_greedy_search_spans", None)
            out_py = dec.greedy_search(spans, flat_ner=flat_ner, multi_label=multi_label)

        assert out_cpp == out_py


def test_greedy_search_cpp_edge_cases(monkeypatch):
    dec = SpanDecoder(SimpleNamespace())
    # NaN score falls back safely
    nan_spans = [Span(0, 1, "PER", float("nan")), Span(2, 3, "ORG", 0.9)]
    out_cpp = dec.greedy_search(nan_spans, flat_ner=True, multi_label=False)
    with monkeypatch.context() as m:
        m.setattr(dec_mod, "_cpp_greedy_search_spans", None)
        out_py = dec.greedy_search(nan_spans, flat_ner=True, multi_label=False)
    assert len(out_cpp) == len(out_py)

    # Inverted span s > e
    inv_spans = [Span(3, 1, "PER", 0.9), Span(2, 4, "ORG", 0.8), Span(0, 1, "LOC", 0.7)]
    out_cpp_inv = dec.greedy_search(inv_spans, flat_ner=True, multi_label=False)
    with monkeypatch.context() as m:
        m.setattr(dec_mod, "_cpp_greedy_search_spans", None)
        out_py_inv = dec.greedy_search(inv_spans, flat_ner=True, multi_label=False)
    assert out_cpp_inv == out_py_inv

    # Float start/end falls back cleanly to Python without raising TypeError
    float_spans = [
        Span(1.5, 3.5, "PER", 0.9),
        Span(0.0, 1.0, "ORG", 0.8),
        Span(2.0, 4.0, "LOC", 0.7),
    ]
    assert _core_loader.greedy_search_spans(float_spans, True, False) is None
    out_cpp_flt = dec.greedy_search(float_spans, flat_ner=True, multi_label=False)
    with monkeypatch.context() as m:
        m.setattr(dec_mod, "_cpp_greedy_search_spans", None)
        out_py_flt = dec.greedy_search(float_spans, flat_ner=True, multi_label=False)
    assert out_cpp_flt == out_py_flt


def test_pack_first_fit_rejects_negative_lengths():
    with pytest.raises(ValueError, match="non-negative"):
        _core_loader.pack_first_fit([-1, 3], 8)
    with pytest.raises(ValueError, match="non-negative"):
        _core_loader.pack_first_fit([2, -5], 8)


def test_pack_requests_cpp_matches_python(monkeypatch):
    rng = random.Random(7)
    requests = [{"input_ids": list(range(1, rng.randint(1, 90) + 1))} for _ in range(40)]
    cfg = InferencePackingConfig(max_length=64)

    out_cpp = pack_requests(requests, cfg, pad_token_id=0)
    with monkeypatch.context() as m:
        m.setattr(pack_mod, "_cpp_pack_first_fit", None)
        out_py = pack_requests(requests, cfg, pad_token_id=0)

    assert torch.equal(out_cpp.input_ids, out_py.input_ids)
    assert torch.equal(out_cpp.attention_mask, out_py.attention_mask)
    assert torch.equal(out_cpp.pair_attention_mask, out_py.pair_attention_mask)
    assert torch.equal(out_cpp.segment_ids, out_py.segment_ids)
    assert out_cpp.map_out == out_py.map_out
    assert out_cpp.offsets == out_py.offsets
    assert out_cpp.lengths == out_py.lengths


def test_disable_cpp_env_var_forces_python_fallback():
    env = {**os.environ, "GLINER_DISABLE_CPP": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", "from gliner._core_loader import HAS_CPP_CORE; print(HAS_CPP_CORE)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "False"


def _load_setup_module():
    setup_path = Path(__file__).resolve().parents[1] / "setup.py"
    spec = importlib.util.spec_from_file_location("gliner_setup_module", setup_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("platform", "expected_warnings", "expected_werror"),
    [
        ("linux", ["-Wall", "-Wextra", "-Wpedantic"], "-Werror"),
        ("darwin", ["-Wall", "-Wextra", "-Wpedantic"], "-Werror"),
        ("win32", ["/W4", "/external:anglebrackets", "/external:W0"], "/WX"),
    ],
)
def test_setup_extensions_warning_flags_and_werror(monkeypatch, platform, expected_warnings, expected_werror):
    setup_mod = _load_setup_module()
    monkeypatch.delenv("GLINER_NO_CPP", raising=False)
    monkeypatch.delenv("GLINER_WERROR", raising=False)
    monkeypatch.setattr(setup_mod.sys, "platform", platform)

    exts = setup_mod._get_extensions()
    assert len(exts) == 1
    args = exts[0].extra_compile_args
    for flag in expected_warnings:
        assert flag in args
    assert expected_werror in args

    for disable_val in ("0", "false", "no", "FALSE", " 0 "):
        monkeypatch.setenv("GLINER_WERROR", disable_val)
        exts_no_werror = setup_mod._get_extensions()
        assert len(exts_no_werror) == 1
        args_no_werror = exts_no_werror[0].extra_compile_args
        for flag in expected_warnings:
            assert flag in args_no_werror
        assert expected_werror not in args_no_werror
