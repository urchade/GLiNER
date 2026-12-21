"""The factored and Triton scorer paths reproduce the eager token scorer."""

import json
import warnings

import torch
import pytest

from gliner.modeling import scorer_kernels as sk
from gliner.modeling.scorers import Scorer
from gliner.modeling.scorer_kernels import (
    HAS_TRITON,
    MASKED_SCORE,
    factored_terms,
    token_scorer_fwd,
    tune_token_scorer,
    scorer_forward_triton,
    scorer_forward_factored,
)

needs_triton = pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and the triton package"
)

SHAPES = [(1, 1, 1), (1, 7, 3), (2, 130, 5), (3, 64, 1), (2, 257, 17)]


@pytest.fixture(autouse=True)
def isolated_kernel_state(tmp_path_factory, monkeypatch):
    """Keep tuning results out of the user's cache."""
    monkeypatch.setenv("GLINER_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "gliner-cache"))
    monkeypatch.delenv("GLINER_SCORER_AUTOTUNE", raising=False)


def make(hidden, batch, seq_len, num_classes, device="cpu", dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    scorer = Scorer(hidden, dropout=0.3).eval().to(device=device, dtype=dtype)
    scorer.kernel = "eager"
    token_rep = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    label_rep = torch.randn(batch, num_classes, hidden, device=device, dtype=dtype)
    return scorer, token_rep, label_rep


@pytest.mark.parametrize("shape", SHAPES)
def test_factored_matches_eager(shape):
    scorer, token_rep, label_rep = make(48, *shape)
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_factored(scorer, token_rep, label_rep)
        chunked = scorer_forward_factored(scorer, token_rep, label_rep, max_hidden_elements=1)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(chunked, want, rtol=1e-4, atol=1e-5)


@needs_triton
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("hidden", [16, 20, 48, 100, 768])
def test_triton_matches_eager(shape, hidden):
    scorer, token_rep, label_rep = make(hidden, *shape, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep, "ieee")
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@needs_triton
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_triton_reduced_precision_is_close(precision):
    scorer, token_rep, label_rep = make(768, 2, 130, 5, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep, precision)
    torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)


@needs_triton
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_half_inputs(dtype):
    scorer, token_rep, label_rep = make(64, 2, 70, 4, device="cuda", dtype=dtype)
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep)
    assert got.dtype == dtype
    torch.testing.assert_close(got.float(), want.float(), rtol=5e-2, atol=5e-2)


@needs_triton
def test_triton_empty_and_autocast():
    scorer, token_rep, label_rep = make(32, 2, 9, 3, device="cuda")
    with torch.no_grad():
        assert scorer_forward_triton(scorer, token_rep[:, :0], label_rep).shape == (2, 0, 3, 3)
        want = scorer(token_rep, label_rep)
        with torch.autocast("cuda", dtype=torch.float16):
            got = scorer_forward_triton(scorer, token_rep, label_rep)
    torch.testing.assert_close(got.float(), want, rtol=5e-2, atol=5e-2)


def test_kernel_selection():
    scorer, token_rep, label_rep = make(32, 1, 4, 2)
    scorer.kernel = "auto"
    assert scorer._select_kernel(token_rep) == "eager"  # gradients enabled
    with torch.no_grad():
        assert scorer._select_kernel(token_rep) == "eager"  # CPU
        scorer.kernel = "factored"
        assert scorer._select_kernel(token_rep) == "factored"
        scorer.train()
        assert scorer._select_kernel(token_rep) == "eager"
        scorer.eval()
        scorer.kernel = "triton"
        with pytest.raises(RuntimeError):
            scorer(token_rep, label_rep)
        scorer.kernel = "nope"
        with pytest.raises(ValueError):
            scorer(token_rep, label_rep)


@needs_triton
def test_auto_uses_triton_without_grad():
    scorer, token_rep, label_rep = make(32, 2, 9, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        scorer.kernel = "auto"
        assert scorer._select_kernel(token_rep) == "triton"
        torch.testing.assert_close(scorer(token_rep, label_rep), want, rtol=1e-4, atol=1e-4)
    scorer.zero_grad()
    scorer(token_rep, label_rep).sum().backward()
    assert scorer.proj_token.weight.grad is not None


@needs_triton
@pytest.mark.skipif(not hasattr(torch.library, "custom_op"), reason="needs torch.library.custom_op")
def test_custom_op_registration():
    scorer, token_rep, label_rep = make(32, 2, 9, 3, device="cuda")
    with torch.no_grad():
        args = (*factored_terms(scorer, token_rep, label_rep), None, None, "ieee", 0.0, None)
        token_mask = torch.ones(2, 9, dtype=torch.bool, device="cuda")
        masked_args = (*args[:7], token_mask, None, "fp16", 0.3, torch.tensor([7]))
    torch.library.opcheck(token_scorer_fwd, args, test_utils=("test_schema", "test_faketensor"))
    torch.library.opcheck(token_scorer_fwd, masked_args, test_utils=("test_schema", "test_faketensor"))


@needs_triton
@pytest.mark.skipif(not hasattr(torch.library, "custom_op"), reason="needs torch.library.custom_op")
def test_compiled_scorer_keeps_kernel_in_one_graph():
    scorer, token_rep, label_rep = make(32, 2, 9, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        scorer.kernel = "auto"
        explanation = torch._dynamo.explain(scorer)(token_rep, label_rep)
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0
        targets = {str(node.target) for graph in explanation.graphs for node in graph.graph.nodes}
        assert any("token_scorer_fwd" in target for target in targets)

        compiled = torch.compile(scorer, dynamic=True)
        torch.testing.assert_close(compiled(token_rep, label_rep), want, rtol=1e-4, atol=1e-4)
        longer = torch.randn(2, 40, 32, device="cuda")
        torch.testing.assert_close(compiled(longer, label_rep), scorer(longer, label_rep), rtol=1e-4, atol=1e-4)


def padding_masks(batch, seq_len, num_classes, device):
    token_lengths = torch.tensor([seq_len, max(1, seq_len // 3), 0][:batch], device=device)
    label_counts = torch.tensor([max(1, num_classes // 2), num_classes, num_classes][:batch], device=device)
    token_mask = torch.arange(seq_len, device=device) < token_lengths[:, None]
    label_mask = torch.arange(num_classes, device=device) < label_counts[:, None]
    return token_mask, label_mask


def assert_masked_close(got, want, token_mask, label_mask, **tolerances):
    valid = (token_mask[:, :, None] & label_mask[:, None, :])[..., None].expand_as(want)
    torch.testing.assert_close(got[valid], want[valid], **tolerances)
    assert torch.all(got[~valid] == MASKED_SCORE)


def test_factored_masks():
    scorer, token_rep, label_rep = make(48, 3, 37, 6)
    token_mask, label_mask = padding_masks(3, 37, 6, "cpu")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_factored(scorer, token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)
    assert_masked_close(got, want, token_mask, label_mask, rtol=1e-4, atol=1e-5)


@needs_triton
@pytest.mark.parametrize("shape", [(3, 37, 6), (3, 300, 5), (2, 16, 1)])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.long])
def test_triton_masks_skip_padding(shape, mask_dtype):
    scorer, token_rep, label_rep = make(48, *shape, device="cuda")
    token_mask, label_mask = padding_masks(*shape, "cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        both = scorer_forward_triton(
            scorer, token_rep, label_rep, token_mask=token_mask.to(mask_dtype), label_mask=label_mask.to(mask_dtype)
        )
        only_tokens = scorer_forward_triton(scorer, token_rep, label_rep, token_mask=token_mask.to(mask_dtype))
    assert_masked_close(both, want, token_mask, label_mask, rtol=1e-4, atol=1e-4)
    assert_masked_close(only_tokens, want, token_mask, torch.ones_like(label_mask), rtol=1e-4, atol=1e-4)


@needs_triton
def test_scorer_forwards_masks_to_kernel():
    scorer, token_rep, label_rep = make(32, 2, 20, 4, device="cuda")
    token_mask, label_mask = padding_masks(2, 20, 4, "cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)
        assert not torch.any(want == MASKED_SCORE)  # eager ignores masks
        scorer.kernel = "auto"
        got = scorer(token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)
    assert_masked_close(got, want, token_mask, label_mask, rtol=1e-4, atol=1e-4)


@needs_triton
def test_tune_token_scorer_keeps_results_correct():
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        timings = tune_token_scorer(scorer, repeats=1)
        assert timings
        assert all(len(launch) == 5 and seconds > 0 for launch, seconds in timings.items())
        torch.testing.assert_close(scorer_forward_triton(scorer, token_rep, label_rep), want, rtol=1e-4, atol=1e-4)


@needs_triton
def test_autotune_runs_once_and_is_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("GLINER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(sk, "_LAUNCH", {})
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    calls = []
    original = sk._time_candidates
    monkeypatch.setattr(sk, "_time_candidates", lambda *a, **k: (calls.append(1), original(*a, **k))[1])
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep)
        scorer_forward_triton(scorer, token_rep, label_rep)
        assert len(calls) == 1  # tuned on first use, remembered afterwards
        stored = json.loads((tmp_path / "scorer_kernel_tuning.json").read_text())
        assert len(stored) == 1
        assert next(iter(stored.values())) in [list(c) for c in sk.LAUNCH_CANDIDATES["ieee"]]

        monkeypatch.setattr(sk, "_LAUNCH", {})  # a new process reads the stored result
        scorer_forward_triton(scorer, token_rep, label_rep)
        assert len(calls) == 1
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@needs_triton
def test_autotune_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("GLINER_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("GLINER_SCORER_AUTOTUNE", "0")
    monkeypatch.setattr(sk, "_LAUNCH", {})
    monkeypatch.setattr(sk, "_time_candidates", lambda *a, **k: pytest.fail("tuned with autotune disabled"))
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    assert list(sk._LAUNCH.values()) == [sk.LAUNCH_CANDIDATES["ieee"][0]]
    assert not (tmp_path / "scorer_kernel_tuning.json").exists()


@needs_triton
def test_kernel_failure_falls_back_to_pytorch(monkeypatch):
    monkeypatch.setattr(sk, "_LAUNCH", dict(sk._LAUNCH))
    monkeypatch.setattr(sk, "_WARNED", set())
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        scorer_forward_triton(scorer, token_rep, label_rep)  # tuned and working

        def broken(*args):
            raise RuntimeError("out of resource: shared memory")

        monkeypatch.setattr(sk, "_run_kernel", broken)
        with pytest.warns(UserWarning, match="using PyTorch from now on"):
            got = scorer_forward_triton(scorer, token_rep, label_rep)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # warned once, and the kernel is not retried
            again = scorer_forward_triton(scorer, token_rep, label_rep)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(again, want, rtol=1e-4, atol=1e-5)


@needs_triton
def test_no_candidate_compiles_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("GLINER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(sk, "_LAUNCH", {})
    monkeypatch.setattr(sk, "_WARNED", set())

    def broken(*args):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(sk, "_run_kernel", broken)
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        with pytest.warns(UserWarning, match="could not be compiled"):
            got = scorer_forward_triton(scorer, token_rep, label_rep)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    assert not (tmp_path / "scorer_kernel_tuning.json").exists()


# ----------------------------------------------------------------------------- training


def weighted_loss(scores, weights, token_mask=None, label_mask=None):
    """A scalar that depends on every valid score, and on no padded one."""
    if token_mask is not None:
        weights = weights * token_mask[:, :, None, None]
    if label_mask is not None:
        weights = weights * label_mask[:, None, :, None]
    return (scores.float() * weights).sum()


def scorer_grads(scorer, token_rep, label_rep, weights, kernel, token_mask=None, label_mask=None):
    scorer.kernel = kernel
    scorer.zero_grad(set_to_none=True)
    token_rep = token_rep.clone().requires_grad_(True)
    label_rep = label_rep.clone().requires_grad_(True)
    scores = scorer(token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)
    weighted_loss(scores, weights, token_mask, label_mask).backward()
    grads = {name: param.grad.clone() for name, param in scorer.named_parameters()}
    grads["token_rep"], grads["label_rep"] = token_rep.grad, label_rep.grad
    return grads


def assert_grads_close(got, want, rtol):
    assert got.keys() == want.keys()
    for name, expected in want.items():
        scale = expected.float().abs().max().clamp_min(1e-12)
        error = (got[name].float() - expected.float()).abs().max() / scale
        assert error < rtol, f"{name}: relative error {error:.2e}"


def assert_grads_aligned(got, want, min_cosine):
    """Reduced precision flips hidden units that sit near zero, so compare direction, not elements."""
    assert got.keys() == want.keys()
    for name, expected in want.items():
        # Rescale first: cosine_similarity clamps tiny norms, which breaks for very small gradients.
        scale = expected.float().abs().max().clamp_min(1e-30)
        a, b = (got[name].float() / scale).flatten(), (expected.float() / scale).flatten()
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
        assert cosine > min_cosine, f"{name}: cosine {cosine:.4f}"


@needs_triton
@pytest.mark.parametrize("shape", [(1, 5, 2), (2, 70, 3), (3, 130, 5), (2, 257, 17)])
@pytest.mark.parametrize("hidden", [16, 20, 48])
@pytest.mark.parametrize("masked", [False, True])
def test_triton_gradients_match_eager(shape, hidden, masked):
    scorer, token_rep, label_rep = make(hidden, *shape, device="cuda")
    token_mask, label_mask = padding_masks(*shape, "cuda") if masked else (None, None)
    weights = torch.randn(*shape, 3, device="cuda")
    want = scorer_grads(scorer, token_rep, label_rep, weights, "eager", token_mask, label_mask)
    got = scorer_grads(scorer, token_rep, label_rep, weights, "triton", token_mask, label_mask)
    assert_grads_close(got, want, rtol=1e-4)


@needs_triton
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_triton_gradients_reduced_precision(precision):
    scorer, token_rep, label_rep = make(64, 2, 70, 4, device="cuda")
    weights = torch.randn(2, 70, 4, 3, device="cuda")
    want = scorer_grads(scorer, token_rep, label_rep, weights, "eager")
    scorer.kernel_precision = precision
    got = scorer_grads(scorer, token_rep, label_rep, weights, "triton")
    assert_grads_aligned(got, want, min_cosine=0.99)


@needs_triton
def test_triton_gradients_survive_tiny_output_gradients():
    """Half-precision operands must not underflow when the loss gradient is very small."""
    scorer, token_rep, label_rep = make(64, 2, 70, 4, device="cuda")
    weights = torch.randn(2, 70, 4, 3, device="cuda") * 1e-9
    want = scorer_grads(scorer, token_rep, label_rep, weights, "eager")
    scorer.kernel_precision = "fp16"
    got = scorer_grads(scorer, token_rep, label_rep, weights, "triton")
    assert_grads_aligned(got, want, min_cosine=0.99)


@needs_triton
def test_backward_chunks_give_the_same_gradients():
    scorer, token_rep, label_rep = make(32, 3, 70, 5, device="cuda")
    token_mask, label_mask = padding_masks(3, 70, 5, "cuda")
    grad = torch.randn(3, 70, 5, 3, device="cuda") * (token_mask[:, :, None] & label_mask[:, None, :])[..., None]
    with torch.no_grad():
        terms = factored_terms(scorer, token_rep, label_rep)[:6]
        launch = sk.LAUNCH_CANDIDATES["ieee"][-1]
        whole = sk._run_backward_kernel(grad, *terms, token_mask, label_mask, "ieee", launch)
        for budget in (1, 70 * 128 * 4, 70 * 128 * 7):  # one slot, and chunks that straddle batches
            pieces = sk._run_backward_kernel(
                grad, *terms, token_mask, label_mask, "ieee", launch, max_hidden_elements=budget
            )
            for a, b in zip(pieces, whole, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def kernel_dropout_mask(terms, dropout, seed):
    """Read the kernel's dropout mask out through the scores, one hidden unit at a time."""
    t1, l1, w1c_t, token_term, label_term, w2, b2 = terms
    width = w1c_t.shape[1]
    columns = []
    for unit in range(width):
        probe = torch.zeros_like(w2)
        probe[0, unit] = 1.0
        scores = sk.token_scorer_fwd(
            torch.zeros_like(t1),
            l1,
            w1c_t,
            torch.ones_like(token_term),
            torch.zeros_like(label_term),
            probe,
            torch.zeros_like(b2),
            None,
            None,
            "ieee",
            dropout,
            seed,
        )
        columns.append(scores[..., 0])
    return torch.stack(columns, dim=-1)  # (B, L, C, J): 0 or 1 / (1 - dropout)


@needs_triton
def test_dropout_forward_and_backward_use_the_same_mask():
    dropout, seed = 0.3, torch.tensor([1234])
    scorer, token_rep, label_rep = make(4, 2, 40, 3, device="cuda")
    with torch.no_grad():
        terms = factored_terms(scorer, token_rep, label_rep)
        mask = kernel_dropout_mask(terms, dropout, seed)
    kept = (mask > 0).float().mean().item()
    assert abs(kept - (1 - dropout)) < 0.05
    assert torch.all((mask == 0) | torch.isclose(mask, torch.tensor(1 / (1 - dropout), device="cuda")))

    weights = torch.randn(2, 40, 3, 3, device="cuda")

    def run(compute):
        leaves = [x.detach().clone().requires_grad_(True) for x in terms]
        scores = compute(leaves)
        (scores * weights).sum().backward()
        return scores.detach(), [x.grad for x in leaves]

    def reference(leaves):
        t1, l1, w1c_t, token_term, label_term, w2, b2 = leaves
        hidden = (t1[:, :, None] * l1[:, None]) @ w1c_t + token_term[:, :, None] + label_term[:, None]
        return (torch.relu(hidden) * mask) @ w2.t() + b2

    want_scores, want_grads = run(reference)
    got_scores, got_grads = run(lambda leaves: sk.token_scorer_fwd(*leaves, None, None, "ieee", dropout, seed))
    torch.testing.assert_close(got_scores, want_scores, rtol=1e-4, atol=1e-5)
    for got, want in zip(got_grads, want_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-5)


@needs_triton
def test_training_dropout_is_seeded_by_torch():
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    scorer.train()
    scorer.kernel = "triton"
    with torch.no_grad():
        torch.manual_seed(5)
        first = scorer(token_rep, label_rep)
        second = scorer(token_rep, label_rep)
        torch.manual_seed(5)
        repeat = scorer(token_rep, label_rep)
        scorer.eval()
        evaluated = scorer(token_rep, label_rep)
    torch.testing.assert_close(first, repeat)
    assert not torch.allclose(first, second)
    assert not torch.allclose(first, evaluated)


@needs_triton
def test_auto_trains_through_the_kernel():
    scorer, token_rep, label_rep = make(32, 2, 70, 3, device="cuda")
    scorer.train()
    scorer.kernel = "auto"
    assert scorer._select_kernel(token_rep) == "triton"
    weights = torch.randn(2, 70, 3, 3, device="cuda")
    grads = scorer_grads(scorer, token_rep, label_rep, weights, "auto")
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads.values())


def test_training_without_a_supported_gpu_stays_eager():
    scorer, token_rep, label_rep = make(32, 1, 4, 2)
    scorer.train()
    for kernel in ("auto", "factored"):
        scorer.kernel = kernel
        assert scorer._select_kernel(token_rep) == "eager"
    scorer.kernel = "triton"
    with pytest.raises(RuntimeError, match="Training through the Triton scorer kernel"):
        scorer(token_rep, label_rep)


@pytest.mark.parametrize("dropout", [0.0, 0.3])
def test_pytorch_fallback_gradients_match_autograd(dropout):
    scorer, token_rep, label_rep = make(16, 2, 9, 5)
    with torch.no_grad():
        terms = factored_terms(scorer, token_rep, label_rep)
    grad = torch.randn(2, 9, 5, 3)
    leaves = [x.detach().clone().requires_grad_(True) for x in terms]
    # A tiny budget forces several label chunks, each with its own dropout stream.
    scores = sk._scores_from_terms(*leaves, max_hidden_elements=2 * 9 * 64 * 2, dropout=dropout, seed=11)
    (scores * grad).sum().backward()
    got = sk._grads_from_terms(grad, *terms[:6], max_hidden_elements=2 * 9 * 64 * 2, dropout=dropout, seed=11)
    for value, leaf in zip(got, leaves[:6], strict=True):
        torch.testing.assert_close(value, leaf.grad, rtol=1e-4, atol=1e-5)


@needs_triton
def test_training_falls_back_to_pytorch_consistently(monkeypatch):
    """With the kernel unusable, forward and backward both use PyTorch and share one dropout mask."""
    monkeypatch.setattr(sk, "_LAUNCH", {})
    monkeypatch.setattr(sk, "_WARNED", set())

    def broken(*args, **kwargs):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(sk, "_run_kernel", broken)
    scorer, token_rep, label_rep = make(16, 2, 9, 5, device="cuda")
    scorer.train()
    weights = torch.randn(2, 9, 5, 3, device="cuda")
    torch.manual_seed(3)
    with pytest.warns(UserWarning, match="using PyTorch"):
        got = scorer_grads(scorer, token_rep, label_rep, weights, "triton")

    torch.manual_seed(3)
    seed = int(torch.randint(0, 2**30, (1,)))
    scorer.zero_grad(set_to_none=True)
    tokens, labels = token_rep.clone().requires_grad_(True), label_rep.clone().requires_grad_(True)
    scores = sk._scores_from_terms(*factored_terms(scorer, tokens, labels), dropout=scorer.out_mlp[1].p, seed=seed)
    (scores * weights).sum().backward()
    want = {name: param.grad.clone() for name, param in scorer.named_parameters()}
    want["token_rep"], want["label_rep"] = tokens.grad, labels.grad
    assert_grads_close(got, want, rtol=1e-4)


@needs_triton
def test_custom_op_autograd_registration():
    scorer, token_rep, label_rep = make(16, 2, 9, 3, device="cuda")
    with torch.no_grad():
        terms = factored_terms(scorer, token_rep, label_rep)
    args = (*(x.clone().requires_grad_(True) for x in terms), None, None, "ieee", 0.0, None)
    torch.library.opcheck(
        sk.token_scorer_fwd, args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor")
    )


@needs_triton
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_gradients_under_autocast(dtype):
    scorer, token_rep, label_rep = make(64, 2, 70, 4, device="cuda")
    token_mask, label_mask = padding_masks(2, 70, 4, "cuda")
    weights = torch.randn(2, 70, 4, 3, device="cuda")
    want = scorer_grads(scorer, token_rep, label_rep, weights, "eager", token_mask, label_mask)
    with torch.autocast("cuda", dtype=dtype):
        got = scorer_grads(scorer, token_rep, label_rep, weights, "triton", token_mask, label_mask)
    assert all(g.dtype == torch.float32 for g in got.values())
    assert_grads_aligned(got, want, min_cosine=0.99)


@needs_triton
def test_backward_op_registration_with_view_inputs():
    """The first-layer weight block reaches the op as a transposed view; outputs are contiguous."""
    scorer, token_rep, label_rep = make(16, 2, 9, 3, device="cuda")
    with torch.no_grad():
        terms = factored_terms(scorer, token_rep, label_rep)
    assert not terms[2].is_contiguous()
    grad = torch.randn(2, 9, 3, 3, device="cuda")
    args = (grad, *terms[:6], None, None, "ieee", 0.0, None)
    torch.library.opcheck(sk.token_scorer_bwd, args, test_utils=("test_schema", "test_faketensor"))
    assert all(out.is_contiguous() for out in sk.token_scorer_bwd(*args))


@needs_triton
@pytest.mark.parametrize("dropout", [0.0, 0.3])
def test_compiled_scorer_trains_through_the_kernel(dropout, monkeypatch):
    scorer, token_rep, label_rep = make(32, 2, 40, 3, device="cuda")
    scorer.out_mlp[1].p = dropout
    scorer.train()
    scorer.kernel = "triton"
    token_mask, label_mask = padding_masks(2, 40, 3, "cuda")
    weights = torch.randn(2, 40, 3, 3, device="cuda")

    seeds, launches = [], []
    launch_forward, launch_backward = sk._launch_token_scorer, sk._run_backward_kernel
    monkeypatch.setattr(sk, "_launch_token_scorer", lambda *args: (seeds.append(args[11]), launch_forward(*args))[1])
    monkeypatch.setattr(
        sk, "_run_backward_kernel", lambda *args, **kwargs: (launches.append(1), launch_backward(*args, **kwargs))[1]
    )

    def run(compute):
        scorer.zero_grad(set_to_none=True)
        tokens = token_rep.clone().requires_grad_(True)
        scores = compute(tokens)
        weighted_loss(scores, weights, token_mask, label_mask).backward()
        grads = {name: param.grad.clone() for name, param in scorer.named_parameters()}
        grads["token_rep"] = tokens.grad
        return grads

    explanation = torch._dynamo.explain(scorer)(
        token_rep.clone().requires_grad_(True), label_rep, token_mask=token_mask, label_mask=label_mask
    )
    assert explanation.graph_count == 1
    assert explanation.graph_break_count == 0

    compiled = torch.compile(scorer, dynamic=True)
    got = run(lambda tokens: compiled(tokens, label_rep, token_mask=token_mask, label_mask=label_mask))
    assert launches  # the backward kernel ran inside the compiled graph
    seed = seeds[-1]  # the compiled graph draws its own dropout seed; reuse it for the reference
    want = run(
        lambda tokens: sk.token_scorer_fwd(
            *factored_terms(scorer, tokens, label_rep), token_mask, label_mask, "ieee", dropout, seed
        )
    )
    assert_grads_close(got, want, rtol=1e-4)
