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

The Triton path is used on NVIDIA GPUs that Triton targets (compute capability
7.0 and newer). Launch parameters are tuned once per (GPU, hidden size,
precision) by a short timed sweep on first use and cached on disk. Inputs
below ``MIN_KERNEL_PAIRS`` pairs, and any GPU where the kernel fails to
compile, use the same computation in plain PyTorch.

Environment variables:
    GLINER_SCORER_AUTOTUNE=0   use the default launch parameters, never tune
    GLINER_CACHE_DIR           where the tuning results are stored

Only the forward pass is implemented; training keeps the reference path.
"""

from __future__ import annotations

import os
import json
import time
import warnings
from pathlib import Path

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
# Below this many (token, label) pairs the kernel's fixed launch cost outweighs its gain.
MIN_KERNEL_PAIRS = 512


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


def _scores_from_terms(
    t1: torch.Tensor,
    l1: torch.Tensor,
    w1c_t: torch.Tensor,
    token_term: torch.Tensor,
    label_term: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    label_mask: torch.Tensor | None = None,
    max_hidden_elements: int = 1 << 26,
) -> torch.Tensor:
    """Pairwise scores from the factored terms in plain PyTorch, chunked over labels."""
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
    terms = factored_terms(scorer, token_rep, label_rep)
    return _scores_from_terms(*terms, token_mask, label_mask, max_hidden_elements)


if HAS_TRITON:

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
        H: tl.constexpr,
        J: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        PRECISION: tl.constexpr,  # dot operands: 0 float32, 1 float16, 2 bfloat16. Accumulation is float32.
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

        out = out_ptr + (rows * num_classes + cls) * 3
        v0 = tl.load(w2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        v1 = tl.load(w2_ptr + J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        v2 = tl.load(w2_ptr + 2 * J + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.atomic_add(out, tl.sum(acc * v0[None, :], axis=1), mask=mask_m)
        tl.atomic_add(out + 1, tl.sum(acc * v1[None, :], axis=1), mask=mask_m)
        tl.atomic_add(out + 2, tl.sum(acc * v2[None, :], axis=1), mask=mask_m)


# ----------------------------------------------------------------------------- launch parameters

# (block_m, block_n, block_k, num_warps, num_stages). The first entry per precision is the
# default; the tuner times all of them and keeps the fastest. Sweeps showed sane choices
# within ~8% of each other while oversized blocks are 5-20x slower or exceed shared memory,
# so a short list is enough: the two block shapes that won the sweeps and a small, safe one.
LAUNCH_CANDIDATES = {
    "ieee": ((128, 128, 16, 4, 3), (64, 64, 32, 4, 3), (64, 64, 16, 4, 2)),
    "fp16": ((64, 64, 32, 4, 3), (128, 128, 16, 4, 3), (64, 64, 16, 4, 2)),
    "bf16": ((64, 64, 32, 4, 3), (128, 128, 16, 4, 3), (64, 64, 16, 4, 2)),
}
# Sequences up to this length use a small token block so programs are not mostly masked.
_SHORT_SEQ_LEN = 64
_SHORT_BLOCK_M = 32
# Synthetic problem timed by the tuner, and how long it may spend after the first candidate.
_TUNE_SHAPE = (1, 256, 16)
_TUNE_BUDGET_SECONDS = 8.0

_LAUNCH: dict[str, tuple[int, int, int, int, int] | None] = {}  # None: the kernel is unusable for this key
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(message, stacklevel=3)


def _tuning_file() -> Path:
    root = os.environ.get("GLINER_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "gliner"
    )
    return Path(root) / "scorer_kernel_tuning.json"


def _launch_key(device: torch.device, hidden: int, precision: str) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    version = getattr(triton, "__version__", "0")
    return f"{torch.cuda.get_device_name(device)}|cc{major}.{minor}|hidden{hidden}|{precision}|triton{version}"


def _read_tuning() -> dict:
    try:
        return json.loads(_tuning_file().read_text())
    except (OSError, ValueError):
        return {}


def _write_tuning(key: str, launch: tuple[int, ...]) -> None:
    try:
        path = _tuning_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        stored = _read_tuning()
        stored[key] = list(launch)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(stored, indent=1, sort_keys=True))
        os.replace(temporary, path)
    except OSError:
        pass  # a read-only cache directory only costs a re-tune next process


def triton_supported(token_rep: torch.Tensor) -> bool:
    """Whether the Triton kernel can run for this input: an NVIDIA GPU that Triton targets."""
    if not (HAS_TRITON and token_rep.is_cuda and token_rep.dtype in (torch.float32, torch.float16, torch.bfloat16)):
        return False
    return torch.cuda.get_device_capability(token_rep.device)[0] >= 7


def _run_kernel(
    t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision: str, launch
) -> torch.Tensor:
    """One kernel launch. Operands are already in the precision's dtype; returns float32 scores."""
    batch_size, seq_len, hidden = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]

    # The kernel accumulates partial sums into a float32 buffer that starts at the output bias.
    scores = b2.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES), dtype=torch.float32)
    scores.copy_(b2)
    token_mask = (
        t1.new_ones((batch_size, seq_len), dtype=torch.int8) if token_mask is None else token_mask.to(torch.int8)
    )
    label_mask = (
        t1.new_ones((batch_size, num_classes), dtype=torch.int8) if label_mask is None else label_mask.to(torch.int8)
    )
    valid = (token_mask.unsqueeze(2) & label_mask.unsqueeze(1)).bool().unsqueeze(-1)
    scores.masked_fill_(~valid, MASKED_SCORE)

    block_m, block_n, block_k, num_warps, num_stages = launch
    if seq_len <= _SHORT_SEQ_LEN:
        block_m = min(block_m, _SHORT_BLOCK_M)

    grid = (triton.cdiv(seq_len, block_m), batch_size * num_classes, triton.cdiv(width, block_n))
    _token_scorer_kernel[grid](
        t1.contiguous(),
        l1.contiguous(),
        w1c_t.contiguous(),
        token_term.contiguous(),
        label_term.contiguous(),
        w2.contiguous(),
        token_mask.contiguous(),
        label_mask.contiguous(),
        scores,
        seq_len,
        num_classes,
        H=hidden,
        J=width,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        PRECISION=PRECISIONS.index(precision),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return scores


def _time_candidates(w1c_t, w2, b2, term_dtype, precision: str, repeats: int = 3, budget: float | None = None):
    """Time each launch candidate on a synthetic problem. Returns ``(best or None, {candidate: seconds})``."""
    device = w1c_t.device
    hidden, width = w1c_t.shape
    batch_size, seq_len, num_classes = _TUNE_SHAPE
    generator = torch.Generator(device=device).manual_seed(0)

    def rand(*shape, dtype):
        return torch.randn(*shape, device=device, generator=generator).to(dtype)

    t1 = rand(batch_size, seq_len, hidden, dtype=w1c_t.dtype)
    l1 = rand(batch_size, num_classes, hidden, dtype=w1c_t.dtype)
    token_term = rand(batch_size, seq_len, width, dtype=term_dtype)
    label_term = rand(batch_size, num_classes, width, dtype=term_dtype)
    args = (t1, l1, w1c_t, token_term, label_term, w2, b2, None, None, precision)

    timings: dict[tuple[int, ...], float] = {}
    deadline = None
    for launch in LAUNCH_CANDIDATES[precision]:
        if deadline is not None and time.perf_counter() > deadline:
            break
        try:
            _run_kernel(*args, launch)  # compiles this specialization
            torch.cuda.synchronize(device)
            best = float("inf")
            for _ in range(repeats):
                start = time.perf_counter()
                _run_kernel(*args, launch)
                torch.cuda.synchronize(device)
                best = min(best, time.perf_counter() - start)
            timings[launch] = best
        except Exception:  # e.g. blocks that exceed this GPU's shared memory
            continue
        if deadline is None and budget is not None:
            deadline = time.perf_counter() + budget
    return (min(timings, key=timings.get) if timings else None), timings


def _launch_config(w1c_t, w2, b2, term_dtype, precision: str):
    """Launch parameters for this GPU, hidden size and precision; ``None`` when the kernel cannot run."""
    key = _launch_key(w1c_t.device, w1c_t.shape[0], precision)
    if key in _LAUNCH:
        return _LAUNCH[key]

    if os.environ.get("GLINER_SCORER_AUTOTUNE", "1") == "0":
        launch = LAUNCH_CANDIDATES[precision][0]
    else:
        stored = _read_tuning().get(key)
        if isinstance(stored, list) and len(stored) == 5:
            launch = tuple(stored)
        else:
            launch, _ = _time_candidates(w1c_t, w2, b2, term_dtype, precision, budget=_TUNE_BUDGET_SECONDS)
            if launch is None:
                _warn_once(key, "The Triton token scorer kernel could not be compiled on this GPU; using PyTorch.")
            else:
                _write_tuning(key, launch)
    _LAUNCH[key] = launch
    return launch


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
) -> torch.Tensor:
    batch_size, seq_len, _ = t1.shape
    num_classes = l1.shape[1]
    terms = (t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask)
    if batch_size * seq_len * num_classes < MIN_KERNEL_PAIRS:
        return _scores_from_terms(*terms)

    out_dtype = t1.dtype
    if t1.dtype == torch.float16:
        precision = "fp16"
    elif t1.dtype == torch.bfloat16:
        precision = "bf16"
    if precision != "ieee":
        # Half-width operands halve the kernel's memory traffic; the cast is tiny next to the pairwise work.
        operand_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        t1, l1, w1c_t = t1.to(operand_dtype), l1.to(operand_dtype), w1c_t.to(operand_dtype)

    launch = _launch_config(w1c_t, w2, b2, token_term.dtype, precision)
    if launch is not None:
        try:
            return _run_kernel(
                t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision, launch
            ).to(out_dtype)
        except Exception as error:
            key = _launch_key(w1c_t.device, w1c_t.shape[0], precision)
            _LAUNCH[key] = None
            _warn_once(key, f"The Triton token scorer kernel failed ({error!r}); using PyTorch from now on.")
    return _scores_from_terms(*terms)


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

    Inputs under ``MIN_KERNEL_PAIRS`` pairs, and GPUs where the kernel cannot
    be compiled, are computed in PyTorch with the same result.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}. Expected one of: {', '.join(PRECISIONS)}")
    return token_scorer_fwd(*factored_terms(scorer, token_rep, label_rep), token_mask, label_mask, precision)


def tune_token_scorer(scorer, precision: str = "ieee", repeats: int = 5) -> dict[tuple[int, ...], float]:
    """Time every launch candidate on this scorer's GPU now, keep the fastest and store it.

    Tuning otherwise happens by itself on the first large enough call; use this
    to do it at startup or to redo it. Returns seconds per candidate
    ``(block_m, block_n, block_k, num_warps, num_stages)``; candidates that do
    not compile on this GPU are left out.
    """
    first, second = scorer.out_mlp[0], scorer.out_mlp[-1]
    hidden = scorer.proj_token.weight.shape[1]
    if first.weight.dtype == torch.float16:
        precision = "fp16"
    elif first.weight.dtype == torch.bfloat16:
        precision = "bf16"
    with torch.no_grad():
        w1c_t = first.weight[:, 2 * hidden :].t()
        if precision != "ieee":
            w1c_t = w1c_t.to(torch.float16 if precision == "fp16" else torch.bfloat16)
        best, timings = _time_candidates(w1c_t, second.weight, second.bias, first.weight.dtype, precision, repeats)
    key = _launch_key(w1c_t.device, hidden, precision)
    _LAUNCH[key] = best
    if best is not None:
        _write_tuning(key, best)
    return timings
