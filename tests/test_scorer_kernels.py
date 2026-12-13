"""The factored and Triton scorer paths reproduce the reference token scorer."""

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
    """Run the kernel on every size, and keep tuning results out of the user's cache."""
    monkeypatch.setenv("GLINER_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "gliner-cache"))
    monkeypatch.delenv("GLINER_SCORER_AUTOTUNE", raising=False)
    monkeypatch.setattr(sk, "MIN_KERNEL_PAIRS", 0)


def make(hidden, batch, seq_len, num_classes, device="cpu", dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    scorer = Scorer(hidden, dropout=0.3).eval().to(device=device, dtype=dtype)
    scorer.kernel = "reference"
    token_rep = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    label_rep = torch.randn(batch, num_classes, hidden, device=device, dtype=dtype)
    return scorer, token_rep, label_rep


@pytest.mark.parametrize("shape", SHAPES)
def test_factored_matches_reference(shape):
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
def test_triton_matches_reference(shape, hidden):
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
    assert scorer._select_kernel(token_rep) == "reference"  # gradients enabled
    with torch.no_grad():
        assert scorer._select_kernel(token_rep) == "reference"  # CPU
        scorer.kernel = "factored"
        assert scorer._select_kernel(token_rep) == "factored"
        scorer.train()
        assert scorer._select_kernel(token_rep) == "reference"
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
        args = (*factored_terms(scorer, token_rep, label_rep), None, None, "ieee")
        token_mask = torch.ones(2, 9, dtype=torch.bool, device="cuda")
        masked_args = (*args[:7], token_mask, None, "fp16")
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
        assert not torch.any(want == MASKED_SCORE)  # reference ignores masks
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
def test_small_inputs_skip_the_kernel(monkeypatch):
    monkeypatch.setattr(sk, "MIN_KERNEL_PAIRS", 512)
    launches = []
    original = sk._run_kernel
    monkeypatch.setattr(sk, "_run_kernel", lambda *a: (launches.append(1), original(*a))[1])
    scorer, token_rep, label_rep = make(32, 1, 20, 4, device="cuda")
    token_mask, label_mask = padding_masks(1, 20, 4, "cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)
        assert not launches
        scorer_forward_triton(scorer, token_rep.expand(8, -1, -1), label_rep.expand(8, -1, -1))
        assert launches
    assert_masked_close(got, want, token_mask, label_mask, rtol=1e-4, atol=1e-5)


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
