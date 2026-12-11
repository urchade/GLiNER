"""Numerical equivalence and edge-case tests for factored span & token scoring."""

import torch
import pytest

from gliner.modeling.scorers import Scorer
from gliner.modeling.span_rep import SpanMarker, SpanMarkerV0, SpanRepLayer, extract_elements
from gliner.data_processing.utils import prepare_span_idx


def _reference_span_marker_v0_forward(layer: SpanMarkerV0, h: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, _, D = h.size()
    start_rep = layer.project_start(h)
    end_rep = layer.project_end(h)
    start_span_rep = extract_elements(start_rep, span_idx[:, :, 0])
    end_span_rep = extract_elements(end_rep, span_idx[:, :, 1])
    cat = torch.cat([start_span_rep, end_span_rep], dim=-1).relu()
    num_starts = span_idx.size(1) // layer.max_width
    return layer.out_project(cat).view(B, num_starts, layer.max_width, D)


def _reference_span_marker_forward(layer: SpanMarker, h: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, _, D = h.size()
    start_rep = layer.project_start(h)
    end_rep = layer.project_end(h)
    start_span_rep = extract_elements(start_rep, span_idx[:, :, 0])
    end_span_rep = extract_elements(end_rep, span_idx[:, :, 1])
    cat = torch.cat([start_span_rep, end_span_rep], dim=-1).relu()
    num_starts = span_idx.size(1) // layer.max_width
    return layer.out_project(cat).view(B, num_starts, layer.max_width, D)


def _reference_scorer_forward(scorer: Scorer, token_rep: torch.Tensor, label_rep: torch.Tensor) -> torch.Tensor:
    B, L, D = token_rep.shape
    C = label_rep.shape[1]
    t = scorer.proj_token(token_rep).view(B, L, 1, 2, D).expand(-1, -1, C, -1, -1).permute(3, 0, 1, 2, 4)
    lbl_p = scorer.proj_label(label_rep).view(B, 1, C, 2, D).expand(-1, L, -1, -1, -1).permute(3, 0, 1, 2, 4)
    cat = torch.cat([t[0], lbl_p[0], t[1] * lbl_p[1]], dim=-1)
    return scorer.out_mlp(cat)


@pytest.mark.parametrize("B,L,K,D,C", [(1, 1, 12, 64, 4), (2, 7, 12, 64, 8), (3, 25, 6, 128, 16)])
def test_span_marker_v0_score_spans_matches_reference(B, L, K, D, C):
    """Factored associative score_spans matches explicit SpanMarkerV0 + einsum across grid & non-grid modes."""
    torch.manual_seed(0)
    layer = SpanMarkerV0(D, K, dropout=0.3).eval()
    h = torch.randn(B, L, D)
    prompts = torch.randn(B, C, D)

    base_si = prepare_span_idx(L, K).unsqueeze(0).expand(B, -1, -1).clone()
    span_mask = torch.zeros(B, L * K, dtype=torch.bool)
    for b in range(B):
        valid_len = max(1, L - b)
        span_mask[b] = base_si[b, :, 1] < valid_len
    span_idx = base_si * span_mask.unsqueeze(-1)

    with torch.inference_mode():
        ref_span_rep = _reference_span_marker_v0_forward(layer, h, span_idx)
        ref_scores = torch.einsum("BLKD,BCD->BLKC", ref_span_rep, prompts)

        # Standard grid path
        got_grid = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=True)
        # Arbitrary span_idx path
        got_general = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=False)
        # Factored forward() path (used when return_embeddings=True)
        got_rep = layer(h, span_idx)

    assert torch.allclose(got_grid, ref_scores, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_general, ref_scores, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_rep, ref_span_rep, atol=1e-4, rtol=1e-4)


def test_span_marker_v0_chunked_path_matches_reference():
    """Chunked evaluation when sequence*width exceeds chunk budget matches reference."""
    torch.manual_seed(1)
    B, L, K, D, C = 4, 140, 12, 256, 6  # 4 * 140 * 12 * 1024 = 6.9M > 4M CPU chunk cap
    layer = SpanMarkerV0(D, K, dropout=0.0).eval()
    h = torch.randn(B, L, D)
    prompts = torch.randn(B, C, D)
    base_si = prepare_span_idx(L, K).unsqueeze(0).expand(B, -1, -1).clone()
    span_mask = base_si[:, :, 1] < L
    span_idx = base_si * span_mask.unsqueeze(-1)

    with torch.inference_mode():
        ref = torch.einsum("BLKD,BCD->BLKC", _reference_span_marker_v0_forward(layer, h, span_idx), prompts)
        got = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=True)
        got_gen = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=False)

    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_gen, ref, atol=1e-4, rtol=1e-4)


def test_span_marker_v1_marker_factored_matches_reference():
    """Factored SpanMarker.forward matches original concat+Linear exactly."""
    torch.manual_seed(2)
    B, L, K, D = 2, 12, 8, 64
    layer = SpanMarker(D, K, dropout=0.2).eval()
    h = torch.randn(B, L, D)
    base_si = prepare_span_idx(L, K).unsqueeze(0).expand(B, -1, -1).clone()
    span_idx = base_si * (base_si[:, :, 1] < L).unsqueeze(-1)

    with torch.inference_mode():
        ref = _reference_span_marker_forward(layer, h, span_idx)
        got = layer(h, span_idx)

    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_scorer_factored_matches_reference():
    """Factored Scorer.forward matches explicit 3D concat MLP exactly."""
    torch.manual_seed(3)
    B, L, C, D = 3, 20, 10, 64
    scorer = Scorer(D, dropout=0.1).eval()
    tok = torch.randn(B, L, D)
    lbl = torch.randn(B, C, D)

    with torch.inference_mode():
        ref = _reference_scorer_forward(scorer, tok, lbl)
        got = scorer(tok, lbl)

    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_span_rep_layer_can_score_directly_guards():
    """Direct scoring disables itself during training, large C, or non-identity context encoders."""
    layer = SpanRepLayer(hidden_size=64, max_width=6, span_mode="markerV0")
    h = torch.randn(1, 5, 64)
    si = prepare_span_idx(5, 6).unsqueeze(0)
    prompts_small = torch.randn(1, 8, 64)
    prompts_large = torch.randn(1, 40, 64)  # > D // 2

    layer.train()
    assert not layer.can_score_directly(prompts_small, h, si)

    layer.eval()
    assert layer.can_score_directly(prompts_small, h, si)
    assert not layer.can_score_directly(prompts_large, h, si)

    # A single word has too few spans for folding lin2 into the prompts to pay off.
    h_short = torch.randn(1, 1, 64)
    si_short = prepare_span_idx(1, 6).unsqueeze(0)
    assert not layer.can_score_directly(prompts_small, h_short, si_short)

    layer_with_ctx = SpanRepLayer(
        hidden_size=64,
        max_width=6,
        span_mode="markerV0",
        context_encoder_config={"model_type": "rnn", "num_hidden_layers": 1},
    ).eval()
    assert not layer_with_ctx.can_score_directly(prompts_small, h, si)
