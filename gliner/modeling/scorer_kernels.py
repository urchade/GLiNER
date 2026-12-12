"""Fused inference kernels for the token-level :class:`~gliner.modeling.scorers.Scorer`.

The scorer evaluates, for every (token, label) pair, a two-layer MLP over
``[t0, l0, t1 * l1]``. Done naively this materialises ``(B, L, C, 3H)`` and
``(B, L, C, 4H)`` tensors. The first layer is split instead into

    hidden[l, c] = W1a @ t0[l]  +  (W1b @ l0[c] + b1)  +  W1c @ (t1[l] * l1[c])

The first two terms are per-token and per-label. Only the third is pairwise,
and the kernel reduces it against the second layer block by block, so the
``4H`` hidden vector never reaches memory. Each kernel program owns one tile
of (token block, label, hidden block) and adds its partial scores to the
output, which keeps the GPU full for short inputs as well as long ones.

Only the forward pass is implemented; training keeps the reference path.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the optional dependency
    triton = None
    tl = None
    HAS_TRITON = False

PRECISIONS = ("ieee", "fp16", "bf16")
_NUM_SCORES = 3
# Logit written at padded tokens and labels when masks are given: sigmoid gives exactly 0.
MASKED_SCORE = -1e4


def factored_terms(scorer, token_rep: torch.Tensor, label_rep: torch.Tensor):
    """Project inputs and compute the separable first-layer terms.

    Returns ``(t1, l1, w1c_t, token_term, label_term, w2, b2)`` where
    ``token_term`` is ``(B, L, 4H)``, ``label_term`` is ``(B, C, 4H)`` and
    ``w1c_t`` is the ``(H, 4H)`` transposed pairwise block of the first layer.
    """
    hidden = token_rep.shape[-1]
    first, second = scorer.out_mlp[0], scorer.out_mlp[-1]

    token_proj = scorer.proj_token(token_rep)
    label_proj = scorer.proj_label(label_rep)
    t0, t1 = token_proj[..., :hidden], token_proj[..., hidden:]
    l0, l1 = label_proj[..., :hidden], label_proj[..., hidden:]

    w1 = first.weight
    token_term = t0 @ w1[:, :hidden].t()
    label_term = torch.addmm(first.bias, l0.reshape(-1, hidden), w1[:, hidden : 2 * hidden].t()).view(
        *l0.shape[:-1], -1
    )
    w1c_t = w1[:, 2 * hidden :].t()
    return t1, l1, w1c_t, token_term, label_term, second.weight, second.bias


def scorer_forward_factored(
    scorer,
    token_rep: torch.Tensor,
    label_rep: torch.Tensor,
    max_hidden_elements: int = 1 << 26,
    token_mask: torch.Tensor | None = None,
    label_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact scorer forward in plain PyTorch with bounded intermediate memory.

    Labels are processed in chunks so that at most ``max_hidden_elements``
    hidden activations exist at once. With masks, padded pairs are set to
    ``MASKED_SCORE`` as in the Triton path.
    """
    t1, l1, w1c_t, token_term, label_term, w2, b2 = factored_terms(scorer, token_rep, label_rep)
    batch_size, seq_len, _ = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]
    w2_t = w2.t()

    scores = t1.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES))
    chunk = max(1, max_hidden_elements // max(1, batch_size * seq_len * width))
    for start in range(0, num_classes, chunk):
        end = min(start + chunk, num_classes)
        hidden = (t1.unsqueeze(2) * l1[:, start:end].unsqueeze(1)) @ w1c_t
        hidden += token_term.unsqueeze(2)
        hidden += label_term[:, start:end].unsqueeze(1)
        hidden.relu_()
        scores[:, :, start:end] = torch.addmm(b2, hidden.view(-1, width), w2_t).view(
            batch_size, seq_len, end - start, _NUM_SCORES
        )
    if token_mask is not None:
        scores.masked_fill_(~token_mask.bool()[:, :, None, None], MASKED_SCORE)
    if label_mask is not None:
        scores.masked_fill_(~label_mask.bool()[:, None, :, None], MASKED_SCORE)
    return scores


if HAS_TRITON:

    @triton.jit
    def _token_scorer_kernel(
        t1_ptr,  # (B, L, H)
        l1_ptr,  # (B, C, H)
        w_ptr,  # (H, J) pairwise first-layer block, transposed
        tok_ptr,  # (B, L, J)
        lab_ptr,  # (B, C, J)
        w2_ptr,  # (3, J)
        tmask_ptr,  # (B, L) int8, read when HAS_MASK
        lmask_ptr,  # (B, C) int8, read when HAS_MASK
        out_ptr,  # (B, L, C, 3) float32, holds the output bias on entry
        seq_len,
        num_classes,
        H: tl.constexpr,
        J: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        PRECISION: tl.constexpr,  # dot operands: 0 float32, 1 float16, 2 bfloat16. Accumulation is float32.
        HAS_MASK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bc = tl.program_id(1)
        pid_n = tl.program_id(2)
        batch = pid_bc // num_classes
        cls = pid_bc % num_classes

        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < seq_len
        rows = batch * seq_len + offs_m
        if HAS_MASK:
            if tl.load(lmask_ptr + pid_bc) == 0:
                return
            mask_m = mask_m & (tl.load(tmask_ptr + rows, mask=mask_m, other=0) != 0)
            if tl.sum(mask_m.to(tl.int32), axis=0) == 0:
                return

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < J
        t1_rows = t1_ptr + rows[:, None] * H
        l1_row = l1_ptr + pid_bc * H

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, H, BK):
            offs_k = k + tl.arange(0, BK)
            if H % BK == 0:
                a = tl.load(t1_rows + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                scale = tl.load(l1_row + offs_k)
            else:
                mask_k = offs_k < H
                a = tl.load(t1_rows + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                scale = tl.load(l1_row + offs_k, mask=mask_k, other=0.0)
            if (H % BK == 0) and (J % BN == 0):
                w = tl.load(w_ptr + offs_k[:, None] * J + offs_n[None, :])
            else:
                w = tl.load(
                    w_ptr + offs_k[:, None] * J + offs_n[None, :],
                    mask=(offs_k < H)[:, None] & mask_n[None, :],
                    other=0.0,
                )
            if PRECISION == 1:
                acc = tl.dot(a.to(tl.float16) * scale.to(tl.float16)[None, :], w.to(tl.float16), acc)
            elif PRECISION == 2:
                acc = tl.dot(a.to(tl.bfloat16) * scale.to(tl.bfloat16)[None, :], w.to(tl.bfloat16), acc)
            else:
                a = a.to(tl.float32) * scale.to(tl.float32)[None, :]
                acc = tl.dot(a, w.to(tl.float32), acc, input_precision="ieee")

        tok_rows = tok_ptr + rows[:, None] * J
        mask_mn = mask_m[:, None] & mask_n[None, :]
        acc += tl.load(tok_rows + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
        acc += tl.load(lab_ptr + pid_bc * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        acc = tl.maximum(acc, 0.0)

        out = out_ptr + (rows * num_classes + cls) * 3
        v0 = tl.load(w2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        v1 = tl.load(w2_ptr + J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        v2 = tl.load(w2_ptr + 2 * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.atomic_add(out, tl.sum(acc * v0[None, :], axis=1), mask=mask_m)
        tl.atomic_add(out + 1, tl.sum(acc * v1[None, :], axis=1), mask=mask_m)
        tl.atomic_add(out + 2, tl.sum(acc * v2[None, :], axis=1), mask=mask_m)


# Launch parameters (block_m, block_n, block_k, num_warps, num_stages) per precision, from a sweep
# at hidden size 768. ``tune_token_scorer`` replaces them for one (device, hidden size, precision).
DEFAULT_LAUNCH = {
    "ieee": (128, 128, 16, 4, 3),
    "fp16": (64, 64, 32, 4, 3),
    "bf16": (64, 64, 32, 4, 3),
}
_TUNED_LAUNCH: dict[tuple[str, int, str], tuple[int, int, int, int, int]] = {}


def _launch_config(device: torch.device, hidden: int, precision: str) -> tuple[int, int, int, int, int]:
    if not _TUNED_LAUNCH:
        return DEFAULT_LAUNCH[precision]
    return _TUNED_LAUNCH.get((torch.cuda.get_device_name(device), hidden, precision), DEFAULT_LAUNCH[precision])


def triton_supported(token_rep: torch.Tensor) -> bool:
    """Whether the Triton kernel can run for this input."""
    return HAS_TRITON and token_rep.is_cuda and token_rep.dtype in (torch.float32, torch.float16, torch.bfloat16)


def _launch_token_scorer(
    t1: torch.Tensor,
    l1: torch.Tensor,
    w1c_t: torch.Tensor,
    token_term: torch.Tensor,
    label_term: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    token_mask: torch.Tensor | None,
    label_mask: torch.Tensor | None,
    precision: str,
    launch: list[int] | None = None,
) -> torch.Tensor:
    batch_size, seq_len, hidden = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]
    out_dtype = t1.dtype
    if batch_size * seq_len * num_classes == 0:
        return t1.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES))

    if t1.dtype == torch.float16:
        precision = "fp16"
    elif t1.dtype == torch.bfloat16:
        precision = "bf16"
    if precision != "ieee":
        # Half-width operands halve the kernel's memory traffic; the cast is tiny next to the pairwise work.
        operand_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        t1, l1, w1c_t = t1.to(operand_dtype), l1.to(operand_dtype), w1c_t.to(operand_dtype)

    # The kernel accumulates partial sums into a float32 buffer that starts at the output bias.
    scores = b2.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES), dtype=torch.float32)
    scores.copy_(b2)
    has_mask = token_mask is not None or label_mask is not None
    if has_mask:
        token_mask = (
            t1.new_ones((batch_size, seq_len), dtype=torch.int8) if token_mask is None else token_mask.to(torch.int8)
        )
        label_mask = (
            t1.new_ones((batch_size, num_classes), dtype=torch.int8)
            if label_mask is None
            else label_mask.to(torch.int8)
        )
        valid = (token_mask.unsqueeze(2) & label_mask.unsqueeze(1)).bool().unsqueeze(-1)
        scores.masked_fill_(~valid, MASKED_SCORE)
        token_mask, label_mask = token_mask.contiguous(), label_mask.contiguous()
    else:
        token_mask = label_mask = scores  # unused placeholders

    block_m, block_n, block_k, num_warps, num_stages = launch or _launch_config(t1.device, hidden, precision)
    # Short sequences get a smaller token block so programs are not mostly masked.
    block_m = min(block_m, max(16, triton.next_power_of_2(seq_len)))

    grid = (triton.cdiv(seq_len, block_m), batch_size * num_classes, triton.cdiv(width, block_n))
    _token_scorer_kernel[grid](
        t1.contiguous(),
        l1.contiguous(),
        w1c_t.contiguous(),
        token_term.contiguous(),
        label_term.contiguous(),
        w2.contiguous(),
        token_mask,
        label_mask,
        scores,
        seq_len,
        num_classes,
        H=hidden,
        J=width,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        PRECISION=PRECISIONS.index(precision),
        HAS_MASK=has_mask,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return scores.to(out_dtype)


if HAS_TRITON and hasattr(torch.library, "custom_op"):
    # A custom op is one opaque node with a known output shape, so ``torch.compile``
    # keeps the scorer inside the compiled graph instead of breaking around the launch.
    @torch.library.custom_op("gliner::token_scorer_fwd", mutates_args=())
    def token_scorer_fwd(
        t1: torch.Tensor,
        l1: torch.Tensor,
        w1c_t: torch.Tensor,
        token_term: torch.Tensor,
        label_term: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        token_mask: torch.Tensor | None,
        label_mask: torch.Tensor | None,
        precision: str,
    ) -> torch.Tensor:
        """Pairwise token-label scores of shape ``(B, L, C, 3)`` from the factored first-layer terms."""
        return _launch_token_scorer(t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision)

    @token_scorer_fwd.register_fake
    def _(t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision):  # noqa: ARG001
        return t1.new_empty((t1.shape[0], t1.shape[1], l1.shape[1], _NUM_SCORES))

else:
    # torch < 2.4 has no custom ops: keep the launch out of ``torch.compile`` tracing.
    token_scorer_fwd = torch.compiler.disable(_launch_token_scorer)


def scorer_forward_triton(
    scorer,
    token_rep: torch.Tensor,
    label_rep: torch.Tensor,
    precision: str = "ieee",
    token_mask: torch.Tensor | None = None,
    label_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scorer forward through the fused Triton kernel. Inference only.

    ``precision`` selects the matmul operands for float32 inputs: ``ieee``
    (exact), ``fp16`` or ``bf16``. Accumulation is always float32. Half
    precision inputs always use operands of their own type.

    ``token_mask`` (B, L) and ``label_mask`` (B, C) mark real tokens and
    labels. Padded pairs are skipped and their scores set to ``MASKED_SCORE``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}. Expected one of: {', '.join(PRECISIONS)}")
    return token_scorer_fwd(*factored_terms(scorer, token_rep, label_rep), token_mask, label_mask, precision)


def tune_token_scorer(
    scorer,
    precision: str = "ieee",
    seq_len: int = 512,
    num_classes: int = 25,
    repeats: int = 5,
) -> tuple[int, int, int, int, int]:
    """Time a small set of launch parameters on this GPU and keep the fastest.

    The result is used for later calls with the same device, hidden size and
    precision. Returns ``(block_m, block_n, block_k, num_warps, num_stages)``.
    """
    import time  # noqa: PLC0415
    import itertools  # noqa: PLC0415

    param = scorer.proj_token.weight
    hidden = param.shape[1]
    if param.dtype == torch.float16:
        precision = "fp16"
    elif param.dtype == torch.bfloat16:
        precision = "bf16"
    with torch.no_grad():
        token_rep = torch.randn(1, seq_len, hidden, device=param.device, dtype=param.dtype)
        label_rep = torch.randn(1, num_classes, hidden, device=param.device, dtype=param.dtype)
        terms = factored_terms(scorer, token_rep, label_rep)
        best, best_time = DEFAULT_LAUNCH[precision], float("inf")
        for launch in itertools.product((64, 128), (64, 128), (16, 32), (4, 8), (2, 3)):
            try:
                _launch_token_scorer(*terms, None, None, precision, list(launch))
            except Exception:  # e.g. a block combination that exceeds the GPU's shared memory
                continue
            torch.cuda.synchronize(param.device)
            start = time.perf_counter()
            for _ in range(repeats):
                _launch_token_scorer(*terms, None, None, precision, list(launch))
            torch.cuda.synchronize(param.device)
            elapsed = time.perf_counter() - start
            if elapsed < best_time:
                best, best_time = launch, elapsed
    _TUNED_LAUNCH[(torch.cuda.get_device_name(param.device), hidden, precision)] = best
    return best
