import torch
import pytest

from gliner.modeling.loss_functions import focal_loss_with_logits


@pytest.mark.parametrize(
    "dtype,gamma,margin", [(torch.float32, 1.5, 0.0), (torch.float16, 2.0, 0.0), (torch.float32, 0.5, 0.2)]
)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_ignored_targets_match_removing_them(dtype, gamma, margin, reduction):
    logits = torch.tensor([-2.0, 0.4, 1.1], dtype=dtype, requires_grad=True)
    targets = torch.tensor([-100.0, 1.0, 0.0], dtype=dtype)
    valid_logits = logits[1:].detach().requires_grad_()

    options = {"gamma": gamma, "prob_margin": margin, "reduction": reduction}
    loss = focal_loss_with_logits(logits, targets, **options)
    expected = focal_loss_with_logits(valid_logits, targets[1:], **options)
    if reduction == "none":
        assert loss[0].item() == 0.0
        torch.testing.assert_close(loss[1:], expected)
    else:
        torch.testing.assert_close(loss, expected)

    loss.sum().backward()
    expected.sum().backward()
    assert logits.grad[0].item() == 0.0
    torch.testing.assert_close(logits.grad[1:], valid_logits.grad)


def test_mean_with_all_targets_ignored_is_differentiable_zero():
    logits = torch.tensor([1.0, -2.0], requires_grad=True)
    targets = torch.full_like(logits, -1)
    loss = focal_loss_with_logits(logits, targets, ignore_index=-1, reduction="mean")

    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
