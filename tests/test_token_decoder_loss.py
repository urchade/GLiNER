import math

import torch
import pytest

from gliner.config import UniEncoderTokenDecoderConfig
from gliner.modeling.base import UniEncoderTokenDecoderModel


@pytest.mark.parametrize("token_weight", [0.0, 0.5])
def test_token_decoder_weights_each_loss_once(token_weight):
    config = UniEncoderTokenDecoderConfig(
        hidden_size=16,
        encoder_config={"model_type": "bert", "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2},
        labels_decoder="gpt2",
        labels_decoder_config={"model_type": "gpt2", "n_embd": 16, "n_layer": 1, "n_head": 2},
        token_loss_coef=token_weight,
        span_loss_coef=2.0,
        decoder_loss_coef=0.25,
    )
    model = UniEncoderTokenDecoderModel(config, local_files_only=True)
    scores = torch.zeros(1, 1, 1, 3, requires_grad=True)
    spans = torch.zeros(1, 1, 1, requires_grad=True)
    mask = torch.ones(1, 1)
    loss = model.loss(
        scores,
        torch.ones_like(scores),
        mask,
        mask,
        span_logits=spans,
        span_labels=torch.ones_like(spans),
        span_mask=mask,
        decoder_loss=torch.tensor(4.0),
    )

    # Each of the three token channels and the one span contribute log(2) at zero logits.
    assert loss.item() == pytest.approx((3 * token_weight + 2.0) * math.log(2) + 0.25 * 4.0)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.full_like(scores, -0.5 * token_weight))
    torch.testing.assert_close(spans.grad, -torch.ones_like(spans))
