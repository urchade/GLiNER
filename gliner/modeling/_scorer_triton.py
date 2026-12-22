"""Triton kernels of the token scorer.

Importing this module imports ``triton``, which is slow, so
:mod:`gliner.modeling.scorer_kernels` loads it on first use and not on ``import gliner``.
"""

import triton
import triton.language as tl


@triton.jit
def _dropout_keep(seed, offs_m, pid_n, drop_p, J: tl.constexpr, BN: tl.constexpr):
    """Keep-mask for the ``(BM, BN)`` tile of one (batch, label) stream.

    One Philox call yields four uniforms, used for four neighbouring hidden
    units. Unit ``j`` of token ``m`` always maps to call ``(m, j // 4)``,
    lane ``j % 4``, whatever the block sizes, so the forward and backward
    kernels draw the same mask. Needs ``BN % 4 == 0``.
    """
    calls = pid_n * (BN // 4) + tl.arange(0, BN // 4)
    offsets = offs_m[:, None] * (J // 4 + 1) + calls[None, :]
    u0, u1, u2, u3 = tl.rand4x(seed, offsets)
    uniform = tl.interleave(tl.interleave(u0, u2), tl.interleave(u1, u3))
    return uniform >= drop_p


@triton.jit
def _token_scorer_kernel(
    t1_ptr,  # (B, L, H)
    l1_ptr,  # (B, C, H)
    w_ptr,  # (H, J) pairwise first-layer block, transposed
    tok_ptr,  # (B, L, J)
    lab_ptr,  # (B, C, J)
    w2_ptr,  # (3, J)
    tmask_ptr,  # (B, L) int8
    lmask_ptr,  # (B, C) int8
    out_ptr,  # (B, L, C, 3) float32, holds the output bias on entry
    seq_len,
    num_classes,
    drop_p,
    drop_scale,
    seed,
    H: tl.constexpr,
    J: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PRECISION: tl.constexpr,  # dot operands: 0 float32, 1 float16, 2 bfloat16. Accumulation is float32.
    DROPOUT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bc = tl.program_id(1)
    pid_n = tl.program_id(2)
    batch = pid_bc // num_classes
    cls = pid_bc % num_classes

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < seq_len
    rows = batch * seq_len + offs_m
    # Padded labels and fully padded token blocks cost one load each.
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
    if DROPOUT:
        # One stream per (batch, label); the offset identifies (token, hidden unit).
        keep = _dropout_keep(seed + pid_bc, offs_m, pid_n, drop_p, J, BN)
        acc = tl.where(keep, acc * drop_scale, 0.0)

    out = out_ptr + (rows * num_classes + cls) * 3
    v0 = tl.load(w2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v1 = tl.load(w2_ptr + J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v2 = tl.load(w2_ptr + 2 * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.atomic_add(out, tl.sum(acc * v0[None, :], axis=1), mask=mask_m)
    tl.atomic_add(out + 1, tl.sum(acc * v1[None, :], axis=1), mask=mask_m)
    tl.atomic_add(out + 2, tl.sum(acc * v2[None, :], axis=1), mask=mask_m)


@triton.jit
def _token_scorer_dh_kernel(
    g_ptr,  # (B, L, C, 3) float32 output gradient, zero at padded pairs
    t1_ptr,  # (B, L, H)
    l1_ptr,  # (B, C, H)
    w_ptr,  # (H, J)
    tok_ptr,  # (B, L, J)
    lab_ptr,  # (B, C, J)
    w2_ptr,  # (3, J)
    tmask_ptr,  # (B, L) int8
    lmask_ptr,  # (B, C) int8
    dh_ptr,  # (chunk, L, J) hidden-layer gradient for labels bc_start..bc_start+chunk, zero on entry
    dw2_ptr,  # (3, J) float32, accumulated
    seq_len,
    num_classes,
    bc_start,
    drop_p,
    drop_scale,
    seed,
    H: tl.constexpr,
    J: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PRECISION: tl.constexpr,
    DROPOUT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_chunk = tl.program_id(1)
    pid_n = tl.program_id(2)
    pid_bc = bc_start + pid_chunk
    batch = pid_bc // num_classes
    cls = pid_bc % num_classes

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < seq_len
    rows = batch * seq_len + offs_m
    if tl.load(lmask_ptr + pid_bc) == 0:
        return
    mask_m = mask_m & (tl.load(tmask_ptr + rows, mask=mask_m, other=0) != 0)
    if tl.sum(mask_m.to(tl.int32), axis=0) == 0:
        return

    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < J
    t1_rows = t1_ptr + rows[:, None] * H
    l1_row = l1_ptr + pid_bc * H

    # Recompute the hidden tile exactly as the forward kernel does.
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

    mask_mn = mask_m[:, None] & mask_n[None, :]
    acc += tl.load(tok_ptr + rows[:, None] * J + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
    acc += tl.load(lab_ptr + pid_bc * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    active = (acc > 0.0) & mask_mn
    if DROPOUT:
        active = active & _dropout_keep(seed + pid_bc, offs_m, pid_n, drop_p, J, BN)
    act = tl.where(active, acc * drop_scale, 0.0)

    g = g_ptr + (rows * num_classes + cls) * 3
    g0 = tl.load(g, mask=mask_m, other=0.0)
    g1 = tl.load(g + 1, mask=mask_m, other=0.0)
    g2 = tl.load(g + 2, mask=mask_m, other=0.0)
    v0 = tl.load(w2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v1 = tl.load(w2_ptr + J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v2 = tl.load(w2_ptr + 2 * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    # Second-layer weight gradient: reduce over the token block, then one small atomic add.
    tl.atomic_add(dw2_ptr + offs_n, tl.sum(act * g0[:, None], axis=0), mask=mask_n)
    tl.atomic_add(dw2_ptr + J + offs_n, tl.sum(act * g1[:, None], axis=0), mask=mask_n)
    tl.atomic_add(dw2_ptr + 2 * J + offs_n, tl.sum(act * g2[:, None], axis=0), mask=mask_n)

    # Hidden-layer gradient. Each program owns its tile of the chunk buffer, so a plain store.
    dh = (g0[:, None] * v0[None, :] + g1[:, None] * v1[None, :] + g2[:, None] * v2[None, :]) * drop_scale
    dh = tl.where(active, dh, 0.0)
    dh_rows = dh_ptr + (pid_chunk * seq_len + offs_m)[:, None] * J
    tl.store(dh_rows + offs_n[None, :], dh.to(dh_ptr.dtype.element_ty), mask=mask_mn)
