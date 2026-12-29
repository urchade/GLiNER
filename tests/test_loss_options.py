"""Every model should apply the negative sampling and probability margin options of the trainer."""

import torch
import pytest

from gliner.modeling.base import (
    BiEncoderSpanModel,
    BiEncoderTokenModel,
    UniEncoderSpanModel,
    UniEncoderTokenModel,
    UniEncoderTokenRelexModel,
    UniEncoderSpanDecoderModel,
    UniEncoderTokenDecoderModel,
)
from gliner.modeling.loss_functions import focal_loss_with_logits

MODELS = [
    UniEncoderSpanModel,
    BiEncoderSpanModel,
    UniEncoderSpanDecoderModel,
    UniEncoderTokenModel,
    BiEncoderTokenModel,
    UniEncoderTokenDecoderModel,
    UniEncoderTokenRelexModel,
]


@pytest.fixture(params=MODELS, ids=lambda model_cls: model_cls.__name__)
def case(request):
    """A model without layers (the loss does not need them) and random loss inputs."""
    model_cls = request.param
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)

    torch.manual_seed(0)
    # (batch, words, widths, classes) for span models, (batch, words, classes, start/end/inside) for token models.
    scores = torch.randn(2, 6, 3, 3)
    labels = torch.zeros_like(scores)
    labels[0, 1, 0, 0] = 1.0
    labels[1, 4, 2, 1] = 1.0
    word_mask = torch.ones(2, 6) if "Token" in model_cls.__name__ else torch.ones(2, 6, 3)
    return model, (scores, labels, torch.ones(2, 3), word_mask)


@pytest.mark.parametrize("masking", ["global", "label", "span"])
def test_negatives_are_dropped(case, masking):
    model, (scores, labels, class_mask, word_mask) = case
    all_losses = focal_loss_with_logits(scores, labels, alpha=-1, gamma=0)

    class_dim = 2 if word_mask.dim() == 2 else 3
    if masking == "global":
        kept = labels == 1
    elif masking == "label":
        kept = labels.sum(dim=1 if class_dim == 2 else (1, 2), keepdim=True).expand_as(labels) > 0
    else:
        kept = labels.sum(dim=class_dim, keepdim=True).expand_as(labels) > 0

    loss = model.loss(scores, labels, class_mask, word_mask, negatives=0.0, masking=masking)
    torch.testing.assert_close(loss, all_losses[kept].sum())


def test_prob_margin_is_used(case):
    model, (scores, labels, class_mask, word_mask) = case
    loss = model.loss(scores, labels, class_mask, word_mask, gamma=1.0, prob_margin=0.2)
    expected = focal_loss_with_logits(scores, labels, alpha=-1, gamma=1.0, prob_margin=0.2, reduction="sum")
    torch.testing.assert_close(loss, expected)
