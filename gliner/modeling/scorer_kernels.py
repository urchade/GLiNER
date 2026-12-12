"""Fused inference kernels for the token-level :class:`~gliner.modeling.scorers.Scorer`.

The scorer evaluates, for every (token, label) pair, a two-layer MLP over
``[t0, l0, t1 * l1]``. Done naively this materialises ``(B, L, C, 3H)`` and
``(B, L, C, 4H)`` tensors. The first layer is split instead into

    hidden[l, c] = W1a @ t0[l]  +  (W1b @ l0[c] + b1)  +  W1c @ (t1[l] * l1[c])

The first two terms are per-token and per-label. Only the third is pairwise,
and the kernel reduces it against the second layer block by block, so the
``4H`` hidden vector never reaches memory.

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

PRECISIONS = ("ieee", "fp16")
_NUM_SCORES = 3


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
    scorer, token_rep: torch.Tensor, label_rep: torch.Tensor, max_hidden_elements: int = 1 << 26
) -> torch.Tensor:
    """Exact scorer forward in plain PyTorch with bounded intermediate memory.

    Labels are processed in chunks so that at most ``max_hidden_elements``
    hidden activations exist at once.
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
        b2_ptr,  # (3,)
        out_ptr,  # (B, L, C, 3)
        seq_len,
        num_classes,
        H: tl.constexpr,
        J: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        PRECISION: tl.constexpr,  # 0 ieee, 1 fp16 operands with fp32 accumulation
    ):
        pid_m = tl.program_id(0)
        pid_bc = tl.program_id(1)
        batch = pid_bc // num_classes
        cls = pid_bc % num_classes

        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < seq_len
        rows = batch * seq_len + offs_m

        t1_rows = t1_ptr + rows[:, None] * H
        l1_row = l1_ptr + pid_bc * H
        tok_rows = tok_ptr + rows[:, None] * J
        lab_row = lab_ptr + pid_bc * J

        s0 = tl.zeros((BM,), dtype=tl.float32)
        s1 = tl.zeros((BM,), dtype=tl.float32)
        s2 = tl.zeros((BM,), dtype=tl.float32)

        for n in range(0, J, BN):
            offs_n = n + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k in range(0, H, BK):
                offs_k = k + tl.arange(0, BK)
                a = tl.load(t1_rows + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                scale = tl.load(l1_row + offs_k)
                w = tl.load(w_ptr + offs_k[:, None] * J + offs_n[None, :])
                if PRECISION == 1:
                    a = a.to(tl.float16) * scale.to(tl.float16)[None, :]
                    acc = tl.dot(a, w.to(tl.float16), acc)
                else:
                    a = a.to(tl.float32) * scale.to(tl.float32)[None, :]
                    acc = tl.dot(a, w.to(tl.float32), acc, input_precision="ieee")

            acc += tl.load(tok_rows + offs_n[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            acc += tl.load(lab_row + offs_n).to(tl.float32)[None, :]
            acc = tl.maximum(acc, 0.0)

            s0 += tl.sum(acc * tl.load(w2_ptr + offs_n).to(tl.float32)[None, :], axis=1)
            s1 += tl.sum(acc * tl.load(w2_ptr + J + offs_n).to(tl.float32)[None, :], axis=1)
            s2 += tl.sum(acc * tl.load(w2_ptr + 2 * J + offs_n).to(tl.float32)[None, :], axis=1)

        out = out_ptr + (rows * num_classes + cls) * 3
        tl.store(out, (s0 + tl.load(b2_ptr).to(tl.float32)).to(out_ptr.dtype.element_ty), mask=mask_m)
        tl.store(out + 1, (s1 + tl.load(b2_ptr + 1).to(tl.float32)).to(out_ptr.dtype.element_ty), mask=mask_m)
        tl.store(out + 2, (s2 + tl.load(b2_ptr + 2).to(tl.float32)).to(out_ptr.dtype.element_ty), mask=mask_m)


def _largest_block(size: int, candidates: tuple[int, ...]) -> int:
    return next(block for block in candidates if size % block == 0)


def triton_supported(token_rep: torch.Tensor, hidden_size: int) -> bool:
    """Whether the Triton kernel can run for this input."""
    return (
        HAS_TRITON
        and token_rep.is_cuda
        and token_rep.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and hidden_size % 16 == 0
    )


def _launch_token_scorer(
    t1: torch.Tensor,
    l1: torch.Tensor,
    w1c_t: torch.Tensor,
    token_term: torch.Tensor,
    label_term: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    precision: str,
) -> torch.Tensor:
    batch_size, seq_len, hidden = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]

    scores = t1.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES))
    if scores.numel() == 0:
        return scores

    if t1.dtype == torch.float16:
        precision = "fp16"
    elif t1.dtype == torch.bfloat16:
        precision = "ieee"
    if precision == "fp16":
        # Half operands halve the kernel's memory traffic; the cast is tiny next to the pairwise work.
        t1, l1, w1c_t = t1.half(), l1.half(), w1c_t.half()

    # Short sequences get a smaller token block so programs are not mostly masked.
    block_m = min(128, max(16, triton.next_power_of_2(seq_len)))
    block_n = _largest_block(width, (128, 64, 32, 16))

    grid = (triton.cdiv(seq_len, block_m), batch_size * num_classes)
    _token_scorer_kernel[grid](
        t1.contiguous(),
        l1.contiguous(),
        w1c_t.contiguous(),
        token_term.contiguous(),
        label_term.contiguous(),
        w2.contiguous(),
        b2.contiguous(),
        scores,
        seq_len,
        num_classes,
        H=hidden,
        J=width,
        BM=block_m,
        BN=block_n,
        BK=16,
        PRECISION=PRECISIONS.index(precision),
        num_warps=4,
        num_stages=3,
    )
    return scores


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
        precision: str,
    ) -> torch.Tensor:
        """Pairwise token-label scores of shape ``(B, L, C, 3)`` from the factored first-layer terms."""
        return _launch_token_scorer(t1, l1, w1c_t, token_term, label_term, w2, b2, precision)

    @token_scorer_fwd.register_fake
    def _(t1, l1, w1c_t, token_term, label_term, w2, b2, precision):  # noqa: ARG001
        return t1.new_empty((t1.shape[0], t1.shape[1], l1.shape[1], _NUM_SCORES))

else:
    # torch < 2.4 has no custom ops: keep the launch out of ``torch.compile`` tracing.
    token_scorer_fwd = torch.compiler.disable(_launch_token_scorer)


def scorer_forward_triton(
    scorer, token_rep: torch.Tensor, label_rep: torch.Tensor, precision: str = "ieee"
) -> torch.Tensor:
    """Scorer forward through the fused Triton kernel. Inference only.

    ``precision`` selects the matmul operands for float32 inputs: ``ieee``
    (exact) or ``fp16``. Accumulation is always float32. Half precision
    inputs always use half operands.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}. Expected one of: {', '.join(PRECISIONS)}")
    return token_scorer_fwd(*factored_terms(scorer, token_rep, label_rep), precision)
