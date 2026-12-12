"""The factored and Triton scorer paths reproduce the reference token scorer."""

import torch
import pytest

from gliner.modeling.scorers import Scorer
from gliner.modeling.scorer_kernels import (
    HAS_TRITON,
    factored_terms,
    token_scorer_fwd,
    scorer_forward_triton,
    scorer_forward_factored,
)

needs_triton = pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and the triton package"
)

SHAPES = [(1, 1, 1), (1, 7, 3), (2, 130, 5), (3, 64, 1), (2, 257, 17)]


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
@pytest.mark.parametrize("hidden", [16, 48, 768])
def test_triton_matches_reference(shape, hidden):
    scorer, token_rep, label_rep = make(hidden, *shape, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep, "ieee")
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@needs_triton
def test_triton_fp16_precision_is_close():
    scorer, token_rep, label_rep = make(768, 2, 130, 5, device="cuda")
    with torch.no_grad():
        want = scorer(token_rep, label_rep)
        got = scorer_forward_triton(scorer, token_rep, label_rep, "fp16")
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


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
        args = (*factored_terms(scorer, token_rep, label_rep), "ieee")
    torch.library.opcheck(token_scorer_fwd, args, test_utils=("test_schema", "test_faketensor"))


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
