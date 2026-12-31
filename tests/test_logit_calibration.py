"""Tests for entity and relation logit calibration settings."""

from types import SimpleNamespace

import torch
import pytest

from gliner.calibration import calibration_metrics, get_logit_calibration, set_logit_calibration


@pytest.mark.parametrize("kind,prefix", [("entity", ""), ("relation", "rel_")])
@pytest.mark.parametrize("field", ["temperature", "bias"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_config(kind, prefix, field, value):
    config = SimpleNamespace(**{f"{prefix}logit_{field}": value})
    with pytest.raises(ValueError, match=field):
        get_logit_calibration(config, kind)


@pytest.mark.parametrize("field", ["temperature", "bias"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_updates_without_changing_config(field, value):
    config = SimpleNamespace(logit_temperature=2.0, logit_bias=-1.0)
    settings = {"temperature": 1.0, "bias": 0.0, field: value}
    with pytest.raises(ValueError, match=field):
        set_logit_calibration(config, **settings)
    assert get_logit_calibration(config) == (2.0, -1.0)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_calibration_rejects_nonpositive_bin_count(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        calibration_metrics(torch.zeros(2), torch.ones(2), n_bins=n_bins)


def test_weighted_calibration_with_empty_bins_and_endpoints():
    # Entries at 0.5 and 0.6 share a bin. Their signed errors must cancel
    # before taking the absolute value. Values of exactly 1 use the last bin.
    probabilities = torch.tensor([[0.0, 0.5, 0.6], [0.1, 0.8, 1.0]], dtype=torch.float64)
    labels = torch.tensor([[1, 1, 0], [0, 1, 0]])
    weights = torch.tensor([[2, 3, 2], [1, 0, 4]])

    metrics = calibration_metrics(torch.logit(probabilities), labels, weights, n_bins=4, min_confidence=0.5)

    assert metrics["ece"] == pytest.approx((1.9 + 0.3 + 4.0) / 12.0)
    assert metrics["ece_confident"] == pytest.approx((0.3 + 4.0) / 9.0)
