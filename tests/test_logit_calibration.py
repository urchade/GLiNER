"""Tests for entity and relation logit calibration settings."""

from types import SimpleNamespace

import pytest

from gliner.calibration import get_logit_calibration, set_logit_calibration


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
