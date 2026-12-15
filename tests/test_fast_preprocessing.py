"""Equivalence and edge-case tests for fast preprocessing & collation paths."""

from collections import defaultdict
from unittest.mock import Mock

import torch
import pytest

from gliner.config import UniEncoderSpanConfig, UniEncoderSpanRelexConfig
from gliner.data_processing.utils import prepare_span_idx, prepare_word_mask
from gliner.data_processing.processor import UniEncoderSpanProcessor, RelationExtractionSpanProcessor


def _reference_prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx):
    dict_lab = defaultdict(int)
    if ner:
        for span in ner:
            if span[2] in classes_to_id:
                dict_lab[(span[0], span[1])] = classes_to_id[span[2]]
    span_label = torch.LongTensor([dict_lab[(s, e)] for s, e in spans_idx.tolist()])
    valid_span_mask = spans_idx[:, 1] > num_tokens - 1
    return span_label.masked_fill(valid_span_mask, -1)


def _make_mock_tokenizer():
    tok = Mock()
    tok.unk_token = "[UNK]"
    tok.pad_token = "[PAD]"
    tok.is_fast = False
    return tok


def test_prepare_span_idx_cache_mutation_safety_and_values():
    """Cached span index slices must be independent clones and match across sizes."""
    s1 = prepare_span_idx(5, 4)
    s2 = prepare_span_idx(5, 4)
    assert torch.equal(s1, s2)
    s1[0, 0] = 999
    assert prepare_span_idx(5, 4)[0, 0].item() == 0

    assert prepare_span_idx(0, 12).shape == (0, 2)
    # Beyond cache cap (>1024 tokens)
    s_large = prepare_span_idx(1100, 3)
    assert s_large.shape == (3300, 2)
    assert s_large[-1].tolist() == [1099, 1101]


@pytest.mark.parametrize(
    "ner",
    [
        None,
        [],
        [(0, 0, "PER"), (1, 3, "ORG"), (2, 2, "UNKNOWN")],
        # Duplicate span should keep last label, out-of-bounds span should stay -1
        [(1, 2, "PER"), (1, 2, "LOC"), (4, 6, "ORG"), (0, 15, "PER")],
    ],
)
def test_prepare_span_labels_matches_reference(ner):
    """Fast grid and empty-NER paths match the reference dict implementation exactly."""
    cfg = UniEncoderSpanConfig(max_width=4, max_len=32)
    proc = UniEncoderSpanProcessor(cfg, _make_mock_tokenizer(), Mock())
    classes_to_id = {"PER": 1, "ORG": 2, "LOC": 3}
    num_tokens = 6
    spans_idx = prepare_span_idx(num_tokens, cfg.max_width)

    expected = _reference_prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)
    got_grid, _ = proc.prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)
    assert torch.equal(got_grid, expected)

    # Non-grid / permuted spans_idx with identical shape must fall back and match reference.
    permuted = spans_idx.flip(0)
    expected_perm = _reference_prepare_span_labels(ner, classes_to_id, num_tokens, permuted)
    got_perm, _ = proc.prepare_span_labels(ner, classes_to_id, num_tokens, permuted)
    assert torch.equal(got_perm, expected_perm)


def test_prepare_span_labels_subclass_old_signature():
    """Subclasses overriding prepare_span_labels with the legacy 4-arg signature still work."""
    calls = []

    class CustomSpanProcessor(UniEncoderSpanProcessor):
        def prepare_span_labels(self, ner, classes_to_id, num_tokens, spans_idx):
            calls.append((num_tokens, len(spans_idx)))
            return super().prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)

    class CustomRelexProcessor(RelationExtractionSpanProcessor):
        def prepare_span_labels(self, ner, classes_to_id, num_tokens, spans_idx):
            calls.append(("relex", num_tokens))
            return super().prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)

    cfg = UniEncoderSpanConfig(max_width=4, max_len=32)
    proc = CustomSpanProcessor(cfg, _make_mock_tokenizer(), Mock())
    out = proc.preprocess_example(["Alice", "met", "Bob"], [(0, 0, "PER")], {"PER": 1})
    assert calls == [(3, 12)]
    assert out["span_label"][0].item() == 1

    rcfg = UniEncoderSpanRelexConfig(max_width=4, max_len=32)
    rproc = CustomRelexProcessor(rcfg, _make_mock_tokenizer(), Mock())
    rout = rproc.preprocess_example(
        ["Alice", "met", "Bob"], [(0, 0, "PER"), (2, 2, "PER")], {"PER": 1}, [(0, 1, "knows")], {"knows": 1}
    )
    assert calls[-1] == ("relex", 3)
    assert rout["rel_idx"].tolist() == [[0, 1]]


def test_entities_with_extra_fields_accepted():
    """Entities carrying extra fields like [start, end, label, score] are accepted everywhere."""
    cfg = UniEncoderSpanConfig(max_width=4, max_len=32)
    proc = UniEncoderSpanProcessor(cfg, _make_mock_tokenizer(), Mock())
    classes_to_id = {"PER": 1, "ORG": 2}
    tokens = ["John", "works", "at", "Google", "Inc"]
    ner_extra = [[0, 0, "PER", 0.95], [3, 4, "ORG", 0.88, "extra"]]

    spans_idx = prepare_span_idx(len(tokens), cfg.max_width)
    expected = _reference_prepare_span_labels(ner_extra, classes_to_id, len(tokens), spans_idx)
    got, _ = proc.prepare_span_labels(ner_extra, classes_to_id, len(tokens), spans_idx)
    assert torch.equal(got, expected)

    ex = proc.preprocess_example(tokens, ner_extra, classes_to_id)
    assert torch.equal(ex["span_label"], expected)

    labels = proc.create_labels({"tokens": [tokens], "classes_to_id": [classes_to_id], "entities": [ner_extra]})
    assert labels[0, 0, 0].item() == 1.0
    assert labels[0, 3 * 4 + 1, 1].item() == 1.0

    rcfg = UniEncoderSpanRelexConfig(max_width=4, max_len=32)
    rproc = RelationExtractionSpanProcessor(rcfg, _make_mock_tokenizer(), Mock())
    rex = rproc.preprocess_example(tokens, ner_extra, classes_to_id, [(0, 1, "works_at")], {"works_at": 1})
    assert torch.equal(rex["span_label"], expected)
    assert rex["rel_idx"].tolist() == [[0, 1]]
    assert rex["rel_label"].tolist() == [1]


@pytest.mark.parametrize("pooling", ["first", "last", "mean", "max"])
@pytest.mark.parametrize("token_level", [False, True])
def test_prepare_word_mask_all_modes(pooling, token_level):
    """Specialized pooling loops match exact word-index semantics."""
    word_ids_rows = [
        [None, 0, 0, 1, 2, 2, 2, 4, None],  # word 3 dropped, word 2 has 3 subtokens
        [None, 0, 1, 1, None, None],
    ]
    tok_out = Mock()
    tok_out.word_ids = lambda idx: word_ids_rows[idx]

    got = prepare_word_mask(
        [["a", "b", "c", "d", "e"], ["x", "y"]],
        tok_out,
        skip_first_words=[2, 1],
        token_level=token_level,
        subtoken_pooling=pooling,
    )

    if token_level or pooling in {"mean", "max"}:
        assert got == [[0, 0, 0, 0, 1, 1, 1, 3, 0], [0, 0, 1, 1, 0, 0]]
    elif pooling == "first":
        assert got == [[0, 0, 0, 0, 1, 0, 0, 3, 0], [0, 0, 1, 0, 0, 0]]
    else:
        assert got == [[0, 0, 0, 0, 0, 0, 1, 3, 0], [0, 0, 0, 1, 0, 0]]


def test_relex_preprocess_example_without_and_with_ner():
    """RelationExtractionSpanProcessor matches direct span arithmetic for both inference and training."""
    cfg = UniEncoderSpanRelexConfig(max_width=4, max_len=32)
    proc = RelationExtractionSpanProcessor(cfg, _make_mock_tokenizer(), Mock())
    tokens = ["John", "works", "at", "Google", "Inc"]
    c2i = {"PER": 1, "ORG": 2}
    r2i = {"works_at": 1}

    # Inference (ner=None, relations=None)
    inf = proc.preprocess_example(tokens, None, c2i, None, r2i)
    assert inf["rel_idx"].shape == (0, 2)
    assert (inf["span_label"] == -1).sum().item() == 6  # (2,5),(3,5),(3,6),(4,5),(4,6),(4,7)

    # Training
    ner = [(0, 0, "PER"), (3, 4, "ORG")]
    rels = [(0, 1, "works_at")]
    trn = proc.preprocess_example(tokens, ner, c2i, rels, r2i)
    assert trn["rel_idx"].tolist() == [[0, 1]]
    assert trn["rel_label"].tolist() == [1]
    assert trn["span_label"][0].item() == 1  # (0, 0) -> PER
    assert trn["span_label"][3 * 4 + 1].item() == 2  # (3, 4) -> ORG
