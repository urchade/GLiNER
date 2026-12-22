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
precision) by a short timed sweep on first use and cached on disk. A GPU
where the kernel fails to compile uses the same computation in plain PyTorch.

Environment variables:
    GLINER_SCORER_AUTOTUNE=0   use the default launch parameters, never tune
    GLINER_CACHE_DIR           where the tuning results are stored

Training is supported too. Dropout sits between the two layers, so its mask
would be as large as the hidden tensor; the kernel draws it from a
counter-based generator (``tl.rand``) keyed by a per-call seed, and the
backward pass regenerates the same mask. The backward recomputes the hidden
tile with the same kernel structure and writes the hidden-layer gradient for a
bounded chunk of labels at a time; the two remaining matmuls of the gradient
are plain GEMMs and go through cuBLAS, which is faster for them than doing
them inside the kernel.
"""

from __future__ import annotations

import os
import json
import time
import warnings
import importlib.util
from pathlib import Path

import torch

# Triton is located here but imported on first use: importing it is slow.
HAS_TRITON = importlib.util.find_spec("triton") is not None
_KERNELS = None  # the _scorer_triton module once loaded, False when it cannot be imported


def _kernels():
    """The module holding the Triton kernels, imported on first use; ``None`` when Triton does not import."""
    global _KERNELS  # noqa: PLW0603
    if _KERNELS is None:
        try:
            from . import _scorer_triton  # noqa: PLC0415

            _KERNELS = _scorer_triton
        except Exception as error:  # pragma: no cover - depends on the optional dependency
            _KERNELS = False
            warnings.warn(f"The Triton token scorer kernel is unavailable ({error!r}); using PyTorch.", stacklevel=2)
    return _KERNELS or None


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


def _label_chunk(batch_size: int, seq_len: int, width: int, max_hidden_elements: int) -> int:
    return max(1, max_hidden_elements // max(1, batch_size * seq_len * width))


def _chunk_hidden(t1, l1, w1c_t, token_term, label_term, start, end, dropout, seed):
    """Hidden activations for labels ``start:end`` and the mask of active units (after dropout)."""
    pair = t1.unsqueeze(2) * l1[:, start:end].unsqueeze(1)
    hidden = pair @ w1c_t.to(pair.dtype)
    hidden += token_term.unsqueeze(2)
    hidden += label_term[:, start:end].unsqueeze(1)
    active = hidden > 0
    if dropout > 0:
        # One generator stream per chunk, so the backward pass can redraw the same mask.
        generator = torch.Generator(device=hidden.device).manual_seed(int(seed) + start)
        active &= torch.rand(hidden.shape, generator=generator, device=hidden.device) >= dropout
    return pair, hidden, active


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
    dropout: float = 0.0,
    seed: int = 0,
) -> torch.Tensor:
    """Pairwise scores from the factored terms in plain PyTorch, chunked over labels."""
    batch_size, seq_len, _ = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]
    w2_t = w2.t()
    scale = 1.0 / (1.0 - dropout)

    scores = t1.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES))
    chunk = _label_chunk(batch_size, seq_len, width, max_hidden_elements)
    for start in range(0, num_classes, chunk):
        end = min(start + chunk, num_classes)
        _, hidden, active = _chunk_hidden(t1, l1, w1c_t, token_term, label_term, start, end, dropout, seed)
        hidden = hidden.mul_(active) if dropout == 0 else hidden.mul_(active).mul_(scale)
        scores[:, :, start:end] = torch.addmm(b2.to(hidden.dtype), hidden.view(-1, width), w2_t.to(hidden.dtype)).view(
            batch_size, seq_len, end - start, _NUM_SCORES
        )
    if token_mask is not None:
        scores.masked_fill_(~token_mask.bool()[:, :, None, None], MASKED_SCORE)
    if label_mask is not None:
        scores.masked_fill_(~label_mask.bool()[:, None, :, None], MASKED_SCORE)
    return scores


def _grads_from_terms(
    grad: torch.Tensor,
    t1: torch.Tensor,
    l1: torch.Tensor,
    w1c_t: torch.Tensor,
    token_term: torch.Tensor,
    label_term: torch.Tensor,
    w2: torch.Tensor,
    max_hidden_elements: int = 1 << 26,
    dropout: float = 0.0,
    seed: int = 0,
):
    """Gradients of ``_scores_from_terms`` in plain PyTorch. ``grad`` is zero at padded pairs."""
    batch_size, seq_len, hidden_size = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]
    scale = 1.0 / (1.0 - dropout)

    d_t1, d_l1 = torch.zeros_like(t1), torch.zeros_like(l1)
    d_w, d_w2 = torch.zeros_like(w1c_t), torch.zeros_like(w2)
    d_tok, d_lab = torch.zeros_like(token_term), torch.zeros_like(label_term)
    chunk = _label_chunk(batch_size, seq_len, width, max_hidden_elements)
    for start in range(0, num_classes, chunk):
        end = min(start + chunk, num_classes)
        pair, hidden, active = _chunk_hidden(t1, l1, w1c_t, token_term, label_term, start, end, dropout, seed)
        g = grad[:, :, start:end].to(hidden.dtype)
        d_w2 += g.reshape(-1, _NUM_SCORES).t() @ (hidden * active).view(-1, width) * scale
        d_hidden = (g @ w2.to(g.dtype)).mul_(active).mul_(scale)
        d_tok += d_hidden.sum(2)
        d_lab[:, start:end] = d_hidden.sum(1)
        d_w += pair.view(-1, hidden_size).t() @ d_hidden.view(-1, width)
        d_pair = d_hidden @ w1c_t.t().to(d_hidden.dtype)
        d_t1 += (d_pair * l1[:, start:end].unsqueeze(1)).sum(2)
        d_l1[:, start:end] = (d_pair * t1.unsqueeze(2)).sum(1)
    return d_t1, d_l1, d_w, d_tok, d_lab, d_w2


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
    version = getattr(_kernels().triton, "__version__", "0")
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
    return torch.cuda.get_device_capability(token_rep.device)[0] >= 7 and _kernels() is not None


def _int8_masks(t1, num_classes, token_mask, label_mask):
    batch_size, seq_len, _ = t1.shape
    token_mask = (
        t1.new_ones((batch_size, seq_len), dtype=torch.int8) if token_mask is None else token_mask.to(torch.int8)
    )
    label_mask = (
        t1.new_ones((batch_size, num_classes), dtype=torch.int8) if label_mask is None else label_mask.to(torch.int8)
    )
    return token_mask.contiguous(), label_mask.contiguous()


def _blocks(launch, seq_len: int):
    block_m, block_n, block_k, num_warps, num_stages = launch
    if seq_len <= _SHORT_SEQ_LEN:
        block_m = min(block_m, _SHORT_BLOCK_M)
    return block_m, block_n, block_k, num_warps, num_stages


def _resolve_precision(t1, l1, w1c_t, precision: str):
    """Operand precision for these inputs, and the three dot operands cast to it."""
    if t1.dtype == torch.float16:
        precision = "fp16"
    elif t1.dtype == torch.bfloat16:
        precision = "bf16"
    if precision != "ieee":
        # Half-width operands halve the kernel's memory traffic; the cast is tiny next to the pairwise work.
        operand_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        t1, l1, w1c_t = t1.to(operand_dtype), l1.to(operand_dtype), w1c_t.to(operand_dtype)
    return precision, t1, l1, w1c_t


def _run_kernel(
    t1,
    l1,
    w1c_t,
    token_term,
    label_term,
    w2,
    b2,
    token_mask,
    label_mask,
    precision: str,
    launch,
    dropout: float = 0.0,
    seed: int = 0,
) -> torch.Tensor:
    """One kernel launch. Operands are already in the precision's dtype; returns float32 scores."""
    batch_size, seq_len, hidden = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]

    # The kernel accumulates partial sums into a float32 buffer that starts at the output bias.
    scores = b2.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES), dtype=torch.float32)
    scores.copy_(b2)
    token_mask, label_mask = _int8_masks(t1, num_classes, token_mask, label_mask)
    valid = (token_mask.unsqueeze(2) & label_mask.unsqueeze(1)).bool().unsqueeze(-1)
    scores.masked_fill_(~valid, MASKED_SCORE)

    block_m, block_n, block_k, num_warps, num_stages = _blocks(launch, seq_len)
    grid = (-(-seq_len // block_m), batch_size * num_classes, -(-width // block_n))
    _kernels()._token_scorer_kernel[grid](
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
        dropout,
        1.0 / (1.0 - dropout),
        seed,
        H=hidden,
        J=width,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        PRECISION=PRECISIONS.index(precision),
        DROPOUT=dropout > 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return scores


# Normalising the output gradient to this magnitude keeps the hidden gradient inside float16's
# normal range without overflowing the weight-gradient sums; the result is scaled back.
_GRAD_NORM = 2.0**-6


def _run_backward_kernel(
    grad,
    t1,
    l1,
    w1c_t,
    token_term,
    label_term,
    w2,
    token_mask,
    label_mask,
    precision: str,
    launch,
    dropout: float = 0.0,
    seed: int = 0,
    max_hidden_elements: int = 1 << 26,
):
    """Gradients for the factored terms. ``grad`` is float32 and zero at padded pairs.

    The Triton kernel writes the hidden-layer gradient for a chunk of (batch, label)
    slots; cuBLAS turns each chunk into the gradients of the pairwise operands.
    Returns float32 ``(d_t1, d_l1, d_w, d_tok, d_lab, d_w2)``.
    """
    batch_size, seq_len, hidden = t1.shape
    num_classes = l1.shape[1]
    width = w1c_t.shape[1]
    slots = batch_size * num_classes
    device = t1.device

    def zeros(*shape):
        return torch.zeros(shape, device=device, dtype=torch.float32)

    d_t1, d_l1, d_w = zeros(batch_size, seq_len, hidden), zeros(slots, hidden), zeros(hidden, width)
    d_tok, d_lab, d_w2 = zeros(batch_size, seq_len, width), zeros(slots, width), zeros(_NUM_SCORES, width)

    token_mask, label_mask = _int8_masks(t1, num_classes, token_mask, label_mask)
    block_m, block_n, block_k, num_warps, num_stages = _blocks(launch, seq_len)
    t1, l1, w1c_t = t1.contiguous(), l1.contiguous(), w1c_t.contiguous()
    token_term, label_term, w2, grad = (
        token_term.contiguous(),
        label_term.contiguous(),
        w2.contiguous(),
        grad.contiguous(),
    )
    l1_slots = l1.view(slots, hidden)
    w_t = w1c_t.t()

    chunk = min(slots, max(1, max_hidden_elements // max(1, seq_len * width)))
    d_hidden = torch.empty((chunk, seq_len, width), device=device, dtype=t1.dtype)
    for start in range(0, slots, chunk):
        count = min(chunk, slots - start)
        buffer = d_hidden[:count].zero_()
        grid = (-(-seq_len // block_m), count, -(-width // block_n))
        _kernels()._token_scorer_dh_kernel[grid](
            grad,
            t1,
            l1,
            w1c_t,
            token_term,
            label_term,
            w2,
            token_mask,
            label_mask,
            buffer,
            d_w2,
            seq_len,
            num_classes,
            start,
            dropout,
            1.0 / (1.0 - dropout),
            seed,
            H=hidden,
            J=width,
            BM=block_m,
            BN=block_n,
            BK=block_k,
            PRECISION=PRECISIONS.index(precision),
            DROPOUT=dropout > 0,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        flat = buffer.view(count * seq_len, width)
        label_part = l1_slots[start : start + count]  # (count, H)
        d_lab[start : start + count] = buffer.sum(1, dtype=torch.float32)
        d_pair = (flat @ w_t).view(count, seq_len, hidden)
        # A chunk covers whole (batch, label) slots; handle the batches it touches one at a time.
        first_batch, last_batch = start // num_classes, (start + count - 1) // num_classes
        for batch in range(first_batch, last_batch + 1):
            lo = max(start, batch * num_classes) - start
            hi = min(start + count, (batch + 1) * num_classes) - start
            tokens = t1[batch]  # (L, H)
            labels = label_part[lo:hi]  # (n, H)
            pair = (tokens.unsqueeze(0) * labels.unsqueeze(1)).view(-1, hidden)
            part = pair.t() @ buffer[lo:hi].reshape(-1, width)
            if part.dtype != torch.float32 and not torch.isfinite(part).all():
                # Half-precision sum overflowed: redo this block in float32.
                part = pair.float().t() @ buffer[lo:hi].reshape(-1, width).float()
            d_w += part
            d_tok[batch] += buffer[lo:hi].sum(0, dtype=torch.float32)
            d_t1[batch] += (d_pair[lo:hi] * labels.unsqueeze(1)).sum(0, dtype=torch.float32)
            d_l1[start + lo : start + hi] = (d_pair[lo:hi] * tokens.unsqueeze(0)).sum(1, dtype=torch.float32)

    return (
        d_t1,
        d_l1.view(batch_size, num_classes, hidden),
        d_w,
        d_tok,
        d_lab.view(batch_size, num_classes, width),
        d_w2,
    )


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


def _seed_value(seed: torch.Tensor | None) -> int:
    return 0 if seed is None else int(seed.reshape(-1)[0])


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
    dropout: float = 0.0,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, seq_len, _ = t1.shape
    num_classes = l1.shape[1]
    if batch_size * seq_len * num_classes == 0:
        return t1.new_empty((batch_size, seq_len, num_classes, _NUM_SCORES))

    seed_value = _seed_value(seed)
    precision, op_t1, op_l1, op_w = _resolve_precision(t1, l1, w1c_t, precision)
    launch = _launch_config(op_w, w2, b2, token_term.dtype, precision)
    if launch is not None:
        try:
            return _run_kernel(
                op_t1,
                op_l1,
                op_w,
                token_term,
                label_term,
                w2,
                b2,
                token_mask,
                label_mask,
                precision,
                launch,
                dropout,
                seed_value,
            ).to(t1.dtype)
        except Exception as error:
            key = _launch_key(op_w.device, op_w.shape[0], precision)
            _LAUNCH[key] = None
            _warn_once(key, f"The Triton token scorer kernel failed ({error!r}); using PyTorch from now on.")
    return _scores_from_terms(
        t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, dropout=dropout, seed=seed_value
    )


def _launch_token_scorer_bwd(
    grad: torch.Tensor,
    t1: torch.Tensor,
    l1: torch.Tensor,
    w1c_t: torch.Tensor,
    token_term: torch.Tensor,
    label_term: torch.Tensor,
    w2: torch.Tensor,
    token_mask: torch.Tensor | None,
    label_mask: torch.Tensor | None,
    precision: str,
    dropout: float = 0.0,
    seed: torch.Tensor | None = None,
):
    """Gradients of ``_launch_token_scorer`` for its seven float inputs, in their dtypes."""
    inputs = (t1, l1, w1c_t, token_term, label_term, w2)
    grad = grad.float()
    # Padded pairs hold a constant score, so no gradient flows through them.
    if token_mask is not None:
        grad = grad * token_mask.bool()[:, :, None, None]
    if label_mask is not None:
        grad = grad * label_mask.bool()[:, None, :, None]
    d_b2 = grad.sum((0, 1, 2)).to(w2.dtype)
    if grad.numel() == 0:
        return (*(x.new_zeros(x.shape) for x in inputs), d_b2)

    # The gradient is linear in ``grad``: normalise it so half-precision operands stay in range.
    norm = grad.abs().amax().clamp_min(torch.finfo(torch.float32).tiny) / _GRAD_NORM
    grad = grad / norm

    seed_value = _seed_value(seed)
    precision, op_t1, op_l1, op_w = _resolve_precision(t1, l1, w1c_t, precision)
    # Same decision as the forward pass, so both sides use the same dropout generator.
    launch = _launch_config(op_w, w2, w2, token_term.dtype, precision)
    grads = None
    if launch is not None:
        try:
            grads = _run_backward_kernel(
                grad,
                op_t1,
                op_l1,
                op_w,
                token_term,
                label_term,
                w2,
                token_mask,
                label_mask,
                precision,
                launch,
                dropout,
                seed_value,
            )
        except Exception as error:
            if dropout > 0:
                raise RuntimeError(
                    "The Triton token scorer backward failed after the forward pass drew its dropout mask in the "
                    "kernel, so the gradient cannot be computed consistently. Set the scorer's `kernel` to "
                    '"eager" (or GLINER_SCORER_KERNEL=eager) to train without the kernel.'
                ) from error
            key = _launch_key(op_w.device, op_w.shape[0], precision)
            _warn_once(key + "|bwd", f"The Triton token scorer backward failed ({error!r}); using PyTorch.")
    if grads is None:
        grads = _grads_from_terms(grad, *inputs, dropout=dropout, seed=seed_value)
    return (*((g * norm).to(x.dtype).contiguous() for g, x in zip(grads, inputs, strict=True)), d_b2)


HAS_AUTOGRAD = HAS_TRITON and hasattr(torch.library, "custom_op")

if HAS_AUTOGRAD:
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
        dropout: float,
        seed: torch.Tensor | None,
    ) -> torch.Tensor:
        """Pairwise token-label scores of shape ``(B, L, C, 3)`` from the factored first-layer terms."""
        return _launch_token_scorer(
            t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision, dropout, seed
        )

    @token_scorer_fwd.register_fake
    def _(t1, l1, w1c_t, token_term, label_term, w2, b2, token_mask, label_mask, precision, dropout, seed):  # noqa: ARG001
        return t1.new_empty((t1.shape[0], t1.shape[1], l1.shape[1], _NUM_SCORES))

    @torch.library.custom_op("gliner::token_scorer_bwd", mutates_args=())
    def token_scorer_bwd(
        grad: torch.Tensor,
        t1: torch.Tensor,
        l1: torch.Tensor,
        w1c_t: torch.Tensor,
        token_term: torch.Tensor,
        label_term: torch.Tensor,
        w2: torch.Tensor,
        token_mask: torch.Tensor | None,
        label_mask: torch.Tensor | None,
        precision: str,
        dropout: float,
        seed: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gradients of ``token_scorer_fwd`` for its seven float inputs."""
        return _launch_token_scorer_bwd(
            grad, t1, l1, w1c_t, token_term, label_term, w2, token_mask, label_mask, precision, dropout, seed
        )

    @token_scorer_bwd.register_fake
    def _(grad, t1, l1, w1c_t, token_term, label_term, w2, token_mask, label_mask, precision, dropout, seed):  # noqa: ARG001
        # ``new_empty`` with the shape, not ``empty_like``: the op returns contiguous tensors even
        # for inputs that are views (``w1c_t`` is a transpose), and the compiler checks strides.
        return (
            *(x.new_empty(x.shape) for x in (t1, l1, w1c_t, token_term, label_term, w2)),
            w2.new_empty((_NUM_SCORES,)),
        )

    def _scorer_setup_context(ctx, inputs, output):  # noqa: ARG001
        t1, l1, w1c_t, token_term, label_term, w2, _, token_mask, label_mask, precision, dropout, seed = inputs
        ctx.save_for_backward(t1, l1, w1c_t, token_term, label_term, w2, token_mask, label_mask, seed)
        ctx.args = (precision, dropout)

    def _scorer_backward(ctx, grad):
        t1, l1, w1c_t, token_term, label_term, w2, token_mask, label_mask, seed = ctx.saved_tensors
        grads = token_scorer_bwd(
            grad, t1, l1, w1c_t, token_term, label_term, w2, token_mask, label_mask, *ctx.args, seed
        )
        return (*grads, None, None, None, None, None)

    token_scorer_fwd.register_autograd(_scorer_backward, setup_context=_scorer_setup_context)

else:
    # torch < 2.4 has no custom ops: keep the launch out of ``torch.compile`` tracing. No autograd.
    token_scorer_fwd = torch.compiler.disable(_launch_token_scorer)


def scorer_forward_triton(
    scorer,
    token_rep: torch.Tensor,
    label_rep: torch.Tensor,
    precision: str = "ieee",
    token_mask: torch.Tensor | None = None,
    label_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scorer forward through the fused Triton kernel, differentiable when ``HAS_AUTOGRAD``.

    ``precision`` selects the matmul operands for float32 inputs: ``ieee``
    (exact), ``fp16`` or ``bf16``. Accumulation is always float32. Half
    precision inputs always use operands of their own type.

    ``token_mask`` (B, L) and ``label_mask`` (B, C) mark real tokens and
    labels. Padded pairs are skipped and their scores set to ``MASKED_SCORE``.

    In training mode the scorer's dropout is applied inside the kernel from a
    seed drawn from PyTorch's global generator, so ``torch.manual_seed`` makes
    it reproducible. The mask differs from the one ``nn.Dropout`` would draw.

    GPUs where the kernel cannot be compiled are computed in PyTorch with the
    same result.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}. Expected one of: {', '.join(PRECISIONS)}")
    dropout = float(scorer.out_mlp[1].p) if scorer.training else 0.0
    seed = torch.randint(0, 2**30, (1,)) if dropout > 0 else None
    return token_scorer_fwd(
        *factored_terms(scorer, token_rep, label_rep), token_mask, label_mask, precision, dropout, seed
    )


def tune_token_scorer(scorer, precision: str = "ieee", repeats: int = 5) -> dict[tuple[int, ...], float]:
    """Time every launch candidate on this scorer's GPU now, keep the fastest and store it.

    Tuning otherwise happens by itself on the first call; use this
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
