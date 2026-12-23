"""Numerical equivalence and edge-case tests for factored span scoring."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import pytest
from torch import nn

from gliner.model import BaseGLiNER, BaseEncoderGLiNER, UniEncoderSpanDecoderGLiNER
from gliner.modeling.base import BiEncoderSpanModel, UniEncoderSpanModel, UniEncoderSpanDecoderModel
from gliner.modeling.outputs import GLiNERRepresentationOutput
from gliner.runtime.openvino import OpenVINOModel
from gliner.modeling.span_rep import (
    SpanMarker,
    SpanMarkerV0,
    SpanRepLayer,
    extract_elements,
    is_standard_span_grid,
)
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


def test_is_standard_span_grid_validation():
    """Verify standard grid layout detection accepts valid grids and rejects custom/nonstandard ones."""
    # Single sequence and variable-length padded batch
    si = prepare_span_idx(5, 4).unsqueeze(0).expand(2, -1, -1).clone()
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[0] = si[0, :, 1] < 5
    mask[1] = si[1, :, 1] < 3
    si[1, 12:] = 0  # padded tail like pad_sequence
    assert is_standard_span_grid(si, mask, max_width=4)
    assert is_standard_span_grid(si * mask.unsqueeze(-1), mask, max_width=4)

    # Integer 0/1 mask is accepted; non-binary mask is rejected
    assert is_standard_span_grid(si, mask.long(), max_width=4)
    bad_mask = mask.long()
    bad_mask[0, 0] = 2
    assert not is_standard_span_grid(si, bad_mask, max_width=4)

    # L < K with valid mask
    si_short = prepare_span_idx(2, 6).unsqueeze(0)
    mask_short = si_short[:, :, 1] < 2
    assert is_standard_span_grid(si_short, mask_short, max_width=6)

    # Reordered K=1 indices: [[1, 1], [0, 0]]
    reordered = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.long)
    assert not is_standard_span_grid(reordered, torch.ones(1, 2, dtype=torch.bool), max_width=1)

    # Swapped endpoints on one valid span
    swapped = si.clone()
    swapped[0, 1] = torch.tensor([1, 0])
    assert not is_standard_span_grid(swapped, mask, max_width=4)

    # Valid span with end >= L (would read zero-padded tail in sliding window)
    oob_mask = torch.ones(1, 12, dtype=torch.bool)
    assert not is_standard_span_grid(si_short, oob_mask, max_width=6)

    # Non-multiple of max_width
    assert not is_standard_span_grid(si[:, :5, :], mask[:, :5], max_width=4)

    # CUDA tensors return False without triggering a device-to-host sync
    if torch.cuda.is_available():
        assert not is_standard_span_grid(si.cuda(), mask.cuda(), max_width=4)


def _make_stub_span_model(
    model_cls, hidden_size: int, max_width: int, words_emb: torch.Tensor, prompts_emb: torch.Tensor
):
    """Build a minimal span model instance with stubbed encoder representations."""
    model = nn.Module.__new__(model_cls)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size, max_width=max_width, dropout=0.0)
    model.span_rep_layer = SpanRepLayer(hidden_size=hidden_size, max_width=max_width, span_mode="markerV0", dropout=0.0)
    model.prompt_rep_layer = nn.Identity()

    word_mask = torch.ones(words_emb.shape[:2], dtype=torch.bool, device=words_emb.device)
    prompt_mask = torch.ones(prompts_emb.shape[:2], dtype=torch.bool, device=prompts_emb.device)
    rep = GLiNERRepresentationOutput(
        prompts_embedding=prompts_emb,
        prompts_embedding_mask=prompt_mask,
        words_embedding=words_emb,
        mask=word_mask,
    )
    model.get_representations = lambda *args, **kwargs: rep
    return model.eval()


@pytest.mark.parametrize("model_cls", [UniEncoderSpanModel, BiEncoderSpanModel, UniEncoderSpanDecoderModel])
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_model_forward_respects_reordered_span_idx(model_cls, device):
    """Eval-mode model forwards must respect custom/reordered span_idx instead of assuming the standard grid."""
    torch.manual_seed(42)
    B, L, K, D, C = 1, 2, 1, 64, 1
    words_emb = torch.randn(B, L, D, device=device)
    prompts_emb = torch.randn(B, C, D, device=device)
    model = _make_stub_span_model(model_cls, D, K, words_emb, prompts_emb).to(device)

    # Reversed span order: [[1, 1], [0, 0]] with K=1 (exact repro from PR review)
    reordered_idx = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.long, device=device)
    standard_idx = torch.tensor([[[0, 0], [1, 1]]], dtype=torch.long, device=device)
    span_mask = torch.ones(B, L * K, dtype=torch.bool, device=device)

    assert model.span_rep_layer.can_score_directly(prompts_emb, words_emb, reordered_idx)

    with torch.inference_mode():
        ref_out = model(span_idx=reordered_idx, span_mask=span_mask, return_embeddings=True)
        got_out = model(span_idx=reordered_idx, span_mask=span_mask, return_embeddings=False)
        std_out = model(span_idx=standard_idx, span_mask=span_mask, return_embeddings=True)

    assert torch.allclose(got_out.logits, ref_out.logits, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(ref_out.logits, std_out.logits, atol=1e-2)


@pytest.mark.parametrize("model_cls", [UniEncoderSpanModel, BiEncoderSpanModel, UniEncoderSpanDecoderModel])
def test_model_forward_selects_grid_only_for_standard_layout(model_cls):
    """Direct CPU model forward uses sliding-window path for standard grids and general path otherwise."""
    torch.manual_seed(7)
    B, L, K, D, C = 2, 6, 4, 64, 4
    words_emb = torch.randn(B, L, D)
    prompts_emb = torch.randn(B, C, D)
    model = _make_stub_span_model(model_cls, D, K, words_emb, prompts_emb)

    std_idx = prepare_span_idx(L, K).unsqueeze(0).expand(B, -1, -1).clone()
    span_mask = std_idx[:, :, 1] < L

    custom_idx = std_idx.clone()
    custom_idx[0, 0], custom_idx[0, 1] = custom_idx[0, 1].clone(), custom_idx[0, 0].clone()

    recorded = []
    orig_score_spans = model.span_rep_layer.score_spans

    def spy_score_spans(*args, **kwargs):
        recorded.append(kwargs.get("is_standard_grid"))
        return orig_score_spans(*args, **kwargs)

    with patch.object(model.span_rep_layer, "score_spans", side_effect=spy_score_spans), torch.inference_mode():
        out_std = model(span_idx=std_idx, span_mask=span_mask, return_embeddings=False)
        out_std_ref = model(span_idx=std_idx, span_mask=span_mask, return_embeddings=True)
        out_custom = model(span_idx=custom_idx, span_mask=span_mask, return_embeddings=False)
        out_custom_ref = model(span_idx=custom_idx, span_mask=span_mask, return_embeddings=True)

    assert recorded == [True, False]
    assert torch.allclose(out_std.logits, out_std_ref.logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_custom.logits, out_custom_ref.logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "wrapper_cls,model_cls",
    [
        (BaseEncoderGLiNER, UniEncoderSpanModel),
        (UniEncoderSpanDecoderGLiNER, UniEncoderSpanDecoderModel),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_run_batch_verifies_span_grid_before_device_transfer(wrapper_cls, model_cls, device):
    """run_batch verifies CPU span_idx before .to(device) so GPU inference keeps the fast path safely."""
    torch.manual_seed(11)
    B, L, K, D, C = 1, 6, 4, 64, 4
    words_emb = torch.randn(B, L, D, device=device)
    prompts_emb = torch.randn(B, C, D, device=device)
    core_model = _make_stub_span_model(model_cls, D, K, words_emb, prompts_emb).to(device)

    wrapper = nn.Module.__new__(wrapper_cls)
    nn.Module.__init__(wrapper)
    wrapper.model = core_model
    wrapper.config = SimpleNamespace(max_width=K, labels_decoder=None)
    wrapper.runtime_model = None
    wrapper.onnx_model = None

    std_idx = prepare_span_idx(L, K).unsqueeze(0)
    span_mask = std_idx[:, :, 1] < L
    custom_idx = std_idx.clone()
    custom_idx[0, 0], custom_idx[0, 1] = custom_idx[0, 1].clone(), custom_idx[0, 0].clone()

    recorded = []
    orig_score_spans = core_model.span_rep_layer.score_spans

    def spy_score_spans(*args, **kwargs):
        recorded.append(kwargs.get("is_standard_grid"))
        return orig_score_spans(*args, **kwargs)

    with patch.object(core_model.span_rep_layer, "score_spans", side_effect=spy_score_spans):
        out_std = wrapper.run_batch({"span_idx": std_idx, "span_mask": span_mask})
        out_std_ref = wrapper.run_batch({"span_idx": std_idx, "span_mask": span_mask}, return_vectors=True)
        out_custom = wrapper.run_batch({"span_idx": custom_idx, "span_mask": span_mask})
        out_custom_ref = wrapper.run_batch({"span_idx": custom_idx, "span_mask": span_mask}, return_vectors=True)

    assert recorded == [True, False]
    assert torch.allclose(out_std.logits, out_std_ref.logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_custom.logits, out_custom_ref.logits, atol=1e-4, rtol=1e-4)


def test_span_marker_v0_chunked_autocast_preserves_dtype():
    """Chunked SpanMarkerV0.forward and score_spans preserve autocast output dtype."""
    torch.manual_seed(13)
    B, L, K, D, C = 4, 140, 12, 256, 4  # exceeds 4M CPU chunk cap
    layer = SpanMarkerV0(D, K, dropout=0.0).eval()
    h = torch.randn(B, L, D, dtype=torch.float32)
    prompts = torch.randn(B, C, D, dtype=torch.float32)
    base_si = prepare_span_idx(L, K).unsqueeze(0).expand(B, -1, -1).clone()
    span_mask = base_si[:, :, 1] < L
    span_idx = base_si * span_mask.unsqueeze(-1)

    with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        got_rep = layer(h, span_idx)
        got_grid = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=True)
        got_gen = layer.score_spans(h, span_idx, prompts, span_mask=span_mask, is_standard_grid=False)

    assert got_rep.dtype == torch.bfloat16
    assert got_grid.dtype == torch.bfloat16
    assert got_gen.dtype == torch.bfloat16


def _make_traceable_span_wrapper(model_cls, hidden_size: int, max_width: int, span_mode: str = "markerV0"):
    """Build a traceable nn.Module driving a real span model forward without a HF backbone."""
    model = nn.Module.__new__(model_cls)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size, max_width=max_width, dropout=0.0)
    model.span_rep_layer = SpanRepLayer(hidden_size=hidden_size, max_width=max_width, span_mode=span_mode, dropout=0.0)
    model.prompt_rep_layer = nn.Identity()

    def _get_representations(*args, **kwargs):
        words_emb = args[0] if len(args) > 0 else kwargs["input_ids"]
        prompts_emb = args[1] if len(args) > 1 else kwargs["attention_mask"]
        return GLiNERRepresentationOutput(
            prompts_embedding=prompts_emb,
            prompts_embedding_mask=torch.ones(prompts_emb.shape[:2], dtype=torch.bool, device=prompts_emb.device),
            words_embedding=words_emb,
            mask=torch.ones(words_emb.shape[:2], dtype=torch.bool, device=words_emb.device),
        )

    model.get_representations = _get_representations
    model.eval()

    class _TraceWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, words_emb, prompts_emb, span_idx, span_mask):
            return self.inner(
                input_ids=words_emb,
                attention_mask=prompts_emb,
                span_idx=span_idx,
                span_mask=span_mask,
            ).logits

    return _TraceWrapper(model).eval()


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="torch.jit.trace was removed in torch 2.16")
@pytest.mark.parametrize("model_cls", [UniEncoderSpanModel, BiEncoderSpanModel, UniEncoderSpanDecoderModel])
@pytest.mark.parametrize("span_mode", ["markerV0", "marker"])
def test_span_models_support_jit_trace(model_cls, span_mode):
    """torch.jit.trace (used by OpenVINO export) succeeds on span models and matches eager output."""
    torch.manual_seed(17)
    B, L, K, D, C = 1, 6, 4, 64, 4
    wrapper = _make_traceable_span_wrapper(model_cls, D, K, span_mode=span_mode)
    words_emb = torch.randn(B, L, D)
    prompts_emb = torch.randn(B, C, D)
    base_si = prepare_span_idx(L, K).unsqueeze(0)
    span_mask = base_si[:, :, 1] < L
    span_idx = base_si * span_mask.unsqueeze(-1)

    with torch.no_grad():
        eager_out = wrapper(words_emb, prompts_emb, span_idx, span_mask)
        traced = torch.jit.trace(wrapper, (words_emb, prompts_emb, span_idx, span_mask))
        traced_out = traced(words_emb, prompts_emb, span_idx, span_mask)

    assert torch.allclose(traced_out, eager_out, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("span_mode", ["markerV0", "marker"])
def test_span_model_export_to_openvino(tmp_path, span_mode):
    """export_to_openvino converts a span model without tracing errors and preserves logits."""
    pytest.importorskip("openvino")
    torch.manual_seed(19)
    B, L, K, D, C = 1, 6, 4, 64, 4
    wrapper = _make_traceable_span_wrapper(UniEncoderSpanModel, D, K, span_mode=span_mode)
    words_emb = torch.randn(B, L, D)
    prompts_emb = torch.randn(B, C, D)
    base_si = prepare_span_idx(L, K).unsqueeze(0)
    span_mask = base_si[:, :, 1] < L
    span_idx = base_si * span_mask.unsqueeze(-1)

    class _ExportableSpanModel:
        export_to_openvino = BaseGLiNER.export_to_openvino

        def __init__(self):
            self.config = SimpleNamespace(to_json_file=lambda path: Path(path).write_text("{}", encoding="utf-8"))
            tokenizer = SimpleNamespace(
                save_pretrained=lambda path: (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")
            )
            self.data_processor = SimpleNamespace(transformer_tokenizer=tokenizer)

        def _check_export_preconditions(self):
            return None

        def _prepare_export_graph(self, **export_kwargs):
            spec = {
                "input_names": ["words_emb", "prompts_emb", "span_idx", "span_mask"],
                "output_names": ["logits"],
                "dynamic_axes": {
                    "words_emb": {0: "batch_size", 1: "num_words"},
                    "prompts_emb": {0: "batch_size", 1: "num_classes"},
                    "span_idx": {0: "batch_size", 1: "num_spans"},
                    "span_mask": {0: "batch_size", 1: "num_spans"},
                    "logits": {0: "batch_size", 1: "num_words", 3: "num_classes"},
                },
            }
            return wrapper, (words_emb, prompts_emb, span_idx, span_mask), spec

    paths = _ExportableSpanModel().export_to_openvino(tmp_path)
    assert Path(paths["openvino_path"]).is_file()
    assert Path(paths["weights_path"]).is_file()

    runtime = OpenVINOModel(model_path=paths["openvino_path"])
    with torch.no_grad():
        ref = wrapper(words_emb, prompts_emb, span_idx, span_mask).numpy()
    ov_out = runtime(
        words_emb=words_emb.numpy(),
        prompts_emb=prompts_emb.numpy(),
        span_idx=span_idx.numpy(),
        span_mask=span_mask.numpy(),
    )
    np.testing.assert_allclose(ov_out.logits, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("target", ["", "span_rep_layer", "span_rep_layer.out_project", "span_rep_layer.out_project.0"])
def test_forward_hooks_fire_in_eval_mode(target):
    """A hooked layer falls back to calling its modules, which offloading and activation capture rely on."""
    D, K = 64, 4
    model = _make_stub_span_model(UniEncoderSpanModel, D, K, torch.randn(1, 20, D), torch.randn(1, 4, D))
    span_idx = prepare_span_idx(20, K).unsqueeze(0)
    inputs = {"span_idx": span_idx, "span_mask": span_idx[:, :, 1] < 20}
    with torch.inference_mode():
        expected = model(**inputs).logits
        calls = []
        model.span_rep_layer.get_submodule(target).register_forward_hook(lambda *args: calls.append(1))
        hooked = model(**inputs).logits
    assert calls == [1]
    assert torch.allclose(hooked, expected, atol=1e-5)


def test_span_grid_check_without_is_compiling(monkeypatch):
    """torch < 2.3 has no ``torch.compiler.is_compiling``."""
    monkeypatch.delattr(torch.compiler, "is_compiling")
    span_idx = prepare_span_idx(6, 4).unsqueeze(0)
    assert is_standard_span_grid(span_idx, span_idx[:, :, 1] < 6, max_width=4)


def test_compile_does_not_specialize_on_text_length():
    """Chunking must not make ``torch.compile`` build a new graph for every text length."""
    D, K = 512, 12
    layer = SpanRepLayer(hidden_size=D, max_width=K, span_mode="markerV0", dropout=0.0).eval()
    graphs = []

    def backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module

    def score(h, span_idx, prompts):
        return layer.score_spans(h, span_idx, prompts, is_standard_grid=False)

    compiled = torch.compile(score, dynamic=True, backend=backend)
    with torch.inference_mode():
        for length in (60, 71, 83):
            span_idx = prepare_span_idx(length, K).clamp(max=length - 1).expand(4, -1, -1)
            args = (torch.randn(4, length, D), span_idx, torch.randn(4, 5, D))
            assert torch.allclose(compiled(*args), score(*args), atol=1e-4)
    assert len(graphs) == 1
