"""Correctness and edge-case tests for zero-sync forward, RNN fast paths, logit decoding, and packing fixes."""

import math
import warnings
from types import SimpleNamespace

import torch
import pytest

from gliner import GLiNER
from gliner.calibration import calibrated_sigmoid
from gliner.modeling.utils import (
    extract_prompt_features,
    extract_last_word_embeddings,
    extract_first_word_embeddings,
    extract_prompt_features_and_word_embeddings,
)
from gliner.modeling.layers import LstmSeq2SeqEncoder
from gliner.decoding.decoder import SpanDecoder, TokenDecoder
from gliner.modeling.encoder import Transformer


def _ref_extract_marked(token_embeds, words_mask, batch_size, max_text_length, embed_dim):
    out = token_embeds.new_zeros((batch_size, max_text_length, embed_dim))
    b_idx, t_idx = torch.where(words_mask > 0)
    w_idx = words_mask[b_idx, t_idx] - 1
    out[b_idx, w_idx] = token_embeds[b_idx, t_idx]
    return out


def _ref_extract_prompts(
    class_token_index, token_embeds, input_ids, attention_mask, batch_size, embed_dim, embed_ent_token=True
):
    class_token_mask = input_ids.eq(class_token_index) & attention_mask.gt(0)
    num_class_tokens = torch.sum(class_token_mask, dim=-1, keepdim=True)
    max_embed_dim = num_class_tokens.max()
    positions = torch.arange(max_embed_dim, dtype=attention_mask.dtype, device=token_embeds.device).expand(
        batch_size, -1
    )
    b_idx, t_idx = torch.where(positions < num_class_tokens)
    _, c_idx = torch.where(class_token_mask)
    if not embed_ent_token:
        c_idx = c_idx + 1
    out = torch.zeros(batch_size, max_embed_dim, embed_dim, dtype=token_embeds.dtype, device=token_embeds.device)
    mask = (positions < num_class_tokens).to(attention_mask.dtype)
    out[b_idx, t_idx] = token_embeds[b_idx, c_idx]
    return out, mask


@pytest.mark.parametrize("embed_ent_token", [True, False])
def test_zero_sync_prompt_and_word_extraction_matches_reference_and_grads(embed_ent_token):
    torch.manual_seed(0)
    B, S, D = 3, 20, 16
    class_token_id = 99

    input_ids = torch.randint(1, 50, (B, S))
    attention_mask = torch.ones(B, S, dtype=torch.long)
    # Variable prompt counts per row: 3, 1, 2
    input_ids[0, [1, 3, 5]] = class_token_id
    input_ids[1, [1]] = class_token_id
    input_ids[2, [1, 4]] = class_token_id
    attention_mask[1, 12:] = 0
    input_ids[1, 15] = class_token_id  # masked-out class token must be ignored

    words_mask = torch.zeros(B, S, dtype=torch.long)
    words_mask[0, [8, 9, 11, 14, 15]] = torch.tensor([1, 2, 3, 4, 5])
    words_mask[1, [5, 7]] = torch.tensor([1, 2])
    words_mask[2, [7, 10, 13]] = torch.tensor([1, 2, 3])
    text_lengths = torch.tensor([[5], [2], [3]])

    tok_ref = torch.randn(B, S, D, requires_grad=True)
    tok_new = tok_ref.detach().clone().requires_grad_(True)

    p_ref, pm_ref = _ref_extract_prompts(class_token_id, tok_ref, input_ids, attention_mask, B, D, embed_ent_token)
    w_ref = _ref_extract_marked(tok_ref, words_mask, B, 5, D)

    p_new, pm_new, w_new, wm_new = extract_prompt_features_and_word_embeddings(
        class_token_id,
        tok_new,
        input_ids,
        attention_mask,
        text_lengths,
        words_mask,
        embed_ent_token=embed_ent_token,
        subtoken_pooling="first",
        max_text_length=5,
        max_num_classes=3,
    )

    assert torch.equal(p_new, p_ref)
    assert torch.equal(pm_new, pm_ref)
    assert torch.equal(w_new, w_ref)
    assert wm_new.shape == (B, 5)

    # Verify autograd equivalence
    (p_ref.sum() + w_ref.sum()).backward()
    (p_new.sum() + w_new.sum()).backward()
    assert torch.equal(tok_new.grad, tok_ref.grad)

    # Also verify extract_last_word_embeddings and empty max_num_classes=0 / max_text_length=0
    assert torch.equal(extract_last_word_embeddings(tok_new.detach(), words_mask, B, 5, D), w_ref)
    empty_w = extract_first_word_embeddings(tok_new.detach(), torch.zeros_like(words_mask), B, 0, D)
    assert empty_w.shape == (B, 0, D)
    empty_p, empty_pm = extract_prompt_features(
        class_token_id, tok_new.detach(), torch.zeros_like(input_ids), attention_mask, B, D, max_num_classes=0
    )
    assert empty_p.shape == (B, 0, D) and empty_pm.shape == (B, 0)


def test_lstm_unpadded_fast_path_matches_packed():
    torch.manual_seed(1)
    cfg = SimpleNamespace(hidden_size=32)
    enc = LstmSeq2SeqEncoder(cfg).eval()

    for B, L in [(1, 15), (4, 12)]:
        x = torch.randn(B, L, 32)
        mask = torch.ones(B, L, dtype=torch.long)
        with torch.inference_mode():
            ref = enc(x, mask, lengths=None)  # goes through pack_padded_sequence
            fast_list = enc(x, mask, lengths=[L] * B)
            fast_tensor = enc(x, mask, lengths=torch.full((B,), L, dtype=torch.long))
        assert torch.allclose(fast_list, ref, atol=1e-6, rtol=1e-5)
        assert torch.allclose(fast_tensor, ref, atol=1e-6, rtol=1e-5)

    # Padded batch must still use packed path and match lengths=None
    x_pad = torch.randn(3, 10, 32)
    mask_pad = torch.zeros(3, 10, dtype=torch.long)
    mask_pad[0, :10] = 1
    mask_pad[1, :6] = 1
    mask_pad[2, :4] = 1
    with torch.inference_mode():
        ref_pad = enc(x_pad, mask_pad, lengths=None)
        with_len = enc(x_pad, mask_pad, lengths=[10, 6, 4])
    assert torch.allclose(with_len, ref_pad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("calibrated", [False, True])
def test_span_decoder_logit_path_matches_probs_path(dtype, B, calibrated):
    torch.manual_seed(42)
    L, K, C = 12, 4, 5
    cfg = SimpleNamespace(
        logit_temperature=1.7 if calibrated else 1.0,
        logit_bias=-0.35 if calibrated else 0.0,
    )
    dec = SpanDecoder(cfg)
    logits = (torch.randn(B, L, K, C) * 2.5).to(dtype)
    tokens = [[f"w{j}" for j in range(L - (i % 3))] for i in range(B)]
    # Mix full and partial per-row id_to_classes to test class padding guard
    id_to_classes = (
        [{c + 1: f"cls_{c}" for c in range(C - (i % 2))} for i in range(B)]
        if B > 1
        else {c + 1: f"cls_{c}" for c in range(C - 1)}
    )
    thresholds = [0.25 + 0.1 * i for i in range(B)] if B > 1 else 0.5
    input_spans = [[(0, 0), (1, 2), (2, 4)] for _ in range(B)]

    for spans_arg in (None, input_spans):
        for th in (0.5, thresholds, 0.0, 1.0):
            out_fast = dec.decode(
                tokens,
                id_to_classes,
                logits,
                flat_ner=True,
                threshold=th,
                multi_label=False,
                return_class_probs=False,
                input_spans=spans_arg,
            )
            probs = calibrated_sigmoid(logits, cfg)
            out_ref = dec._decode_batch(
                probs=probs,
                tokens=tokens,
                id_to_classes=id_to_classes,
                K=K,
                threshold=th,
                flat_ner=True,
                multi_label=False,
                span_label_maps=[{} for _ in range(B)],
                return_class_probs=False,
                input_spans=spans_arg,
            )
            assert out_fast == out_ref


def test_token_decoder_single_sigmoid_and_empty_shortcircuit():
    torch.manual_seed(7)
    cfg = SimpleNamespace(logit_temperature=1.2, logit_bias=0.1)
    dec = TokenDecoder(cfg)
    B, L, C = 2, 8, 3
    logits = torch.full((B, L, C, 3), -10.0)
    # Row 0 has a valid entity [1..2] of class 0; row 1 has none
    logits[0, 1, 0, 0] = 5.0  # start
    logits[0, 2, 0, 1] = 5.0  # end
    logits[0, 1:3, 0, 2] = 5.0  # inside
    tokens = [[f"w{i}" for i in range(L)] for _ in range(B)]
    id_to_classes = {1: "PER", 2: "ORG", 3: "LOC"}

    res = dec.decode(tokens, id_to_classes, model_output=logits, flat_ner=True, threshold=0.5)
    assert len(res) == 2
    assert len(res[0]) == 1 and res[0][0].start == 1 and res[0][0].end == 2 and res[0][0].entity_type == "PER"
    assert res[1] == []


def test_encoder_else_branch_passes_input_ids_with_pair_attention_mask():
    """Verify generic Transformer backbones receive input_ids when pair_attention_mask is set."""
    captured = {}

    class DummyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            captured["input_ids"] = input_ids
            captured["attention_mask"] = attention_mask
            B, S = input_ids.shape
            return (torch.zeros(B, S, 8),)

    t = Transformer.__new__(Transformer)
    torch.nn.Module.__init__(t)
    t.model = DummyBackbone()
    t.config = SimpleNamespace(fuse_layers=False)

    input_ids = torch.tensor([[1, 2, 3, 4]])
    pair_mask = torch.ones(1, 4, 4, dtype=torch.bool)
    out = t(input_ids=input_ids, attention_mask=torch.ones(1, 4, dtype=torch.long), pair_attention_mask=pair_mask)
    assert out.shape == (1, 4, 8)
    assert torch.equal(captured["input_ids"], input_ids)
    assert captured["attention_mask"].shape == (1, 1, 4, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [None, "fp16"])
def test_low_cpu_mem_usage_flattens_rnn_parameters_on_cuda(dtype):
    model = GLiNER.from_pretrained(
        "gliner-community/gliner_small-v2.5",
        map_location="cuda",
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict_entities(
            "Apple Inc. was founded by Steve Jobs in California.",
            ["person", "organization", "location"],
        )
    rnn_warnings = [w for w in caught if "contiguous chunk of memory" in str(w.message)]
    assert rnn_warnings == []


def test_span_decoder_logit_path_scores_bit_exact_across_seeds():
    # CPU sigmoid of a gathered 1-D tensor can differ by 1 ulp from the full-tensor result
    # (vectorized lanes vs scalar tail); the fast path must still match the reference exactly.
    cfg = SimpleNamespace(logit_temperature=1.7, logit_bias=-0.35)
    dec = SpanDecoder(cfg)
    B, L, K, C = 4, 12, 4, 5
    tokens = [[f"w{j}" for j in range(L)] for _ in range(B)]
    id_to_classes = {c + 1: f"cls_{c}" for c in range(C)}
    for seed in range(200):
        torch.manual_seed(seed)
        logits = torch.randn(B, L, K, C) * 2.5
        out_fast = dec.decode(tokens, id_to_classes, logits, flat_ner=True, threshold=0.3, multi_label=False)
        out_ref = dec._decode_batch(
            probs=calibrated_sigmoid(logits, cfg),
            tokens=tokens,
            id_to_classes=id_to_classes,
            K=K,
            threshold=0.3,
            flat_ner=True,
            multi_label=False,
            span_label_maps=[{} for _ in range(B)],
            return_class_probs=False,
            input_spans=None,
        )
        assert out_fast == out_ref, f"seed {seed}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("calibrated", [False, True])
def test_span_decoder_logit_path_exact_at_dtype_rounding_edges(dtype, calibrated):
    # Every fp16/bf16 logit near each threshold: the logit prefilter must keep every logit whose
    # rounded score passes, and the final check must round/promote the threshold exactly like the
    # probability path (scalar thresholds round to dtype, per-item lists compare in float32).
    temperature, bias = (1.7, -0.35) if calibrated else (1.0, 0.0)
    cfg = SimpleNamespace(logit_temperature=temperature, logit_bias=bias)
    dec = SpanDecoder(cfg)
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(dtype)
    bits = bits[torch.isfinite(bits)]
    for th in (0.3, 0.98, 0.999):
        center = temperature * (math.log(th / (1 - th)) - bias)
        f = bits.float()
        window = max(1.0, temperature)
        # Logits well above the bound are kept by both paths; the edges lie below and just above it.
        vals = bits[(f > center - 3 * window) & (f < center + 0.1 * window) & ((f.abs() >= 2**-6) | (f == 0))]
        n = vals.numel()
        cases = (
            (vals.view(1, n, 1, 1), th),
            (torch.stack([vals, vals.flip(0)]).view(2, n, 1, 1), th),
            (torch.stack([vals, vals.flip(0)]).view(2, n, 1, 1), [th, th]),
        )
        for logits, thr in cases:
            tokens = [["w"] * n for _ in range(logits.size(0))]
            out_fast = dec.decode(tokens, {1: "c"}, logits, flat_ner=False, threshold=thr, multi_label=True)
            out_ref = dec._decode_batch(
                probs=calibrated_sigmoid(logits, cfg),
                tokens=tokens,
                id_to_classes={1: "c"},
                K=1,
                threshold=thr,
                flat_ner=False,
                multi_label=True,
                span_label_maps=[{} for _ in tokens],
                return_class_probs=False,
                input_spans=None,
            )
            assert out_fast == out_ref, f"th={thr} B={logits.size(0)}"


def test_lstm_compile_does_not_specialize_on_lengths():
    """Equal-length warmup batches and padded batches must share one compiled graph."""
    lstm = LstmSeq2SeqEncoder(SimpleNamespace(hidden_size=16)).eval()
    graphs = []

    def backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module

    compiled = torch.compile(lstm, dynamic=True, backend=backend)
    counts = []
    with torch.no_grad():
        for lengths in ([6, 6, 6], [7, 7, 4], [8, 5, 8], [4, 9, 9]):
            x = torch.randn(3, max(lengths), 16)
            mask = torch.arange(max(lengths)).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
            assert torch.allclose(compiled(x, mask, lengths=lengths), lstm(x, mask, lengths=lengths), atol=1e-5)
            counts.append(len(graphs))
    assert len(set(counts)) == 1


@pytest.mark.parametrize("batch_size", [1, 2])
def test_span_decoder_accepts_input_spans_as_lists(batch_size):
    """``[start, end]`` pairs filter the same way as ``(start, end)`` pairs."""
    torch.manual_seed(0)
    decoder = SpanDecoder(SimpleNamespace())
    logits = torch.randn(batch_size, 6, 3, 2) + 2
    tokens = [["w"] * 6] * batch_size
    spans = [[(0, 1), (3, 3)]] * batch_size

    def decode(input_spans):
        return decoder.decode(tokens, {1: "a", 2: "b"}, logits, threshold=0.3, input_spans=input_spans)

    expected = decode(spans)
    assert any(expected)
    assert decode([[list(span) for span in item] for item in spans]) == expected
