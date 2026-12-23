import sys
import importlib
from unittest.mock import MagicMock, patch

import pytest

from gliner import GLiNER  # noqa: F401  (import torch and transformers before patching sys.modules)

# gliner.multitask imports optional packages that CI does not install. Mocks stand in for the
# missing ones only while it is imported.
_mocks = {}
for _name in ("datasets", "sklearn.metrics", "evaluate"):
    try:
        importlib.import_module(_name)
    except ModuleNotFoundError:
        _mocks[_name] = MagicMock()
with patch.dict(sys.modules, _mocks):
    from gliner.multitask import GLiNERRelationExtractor


class _RecordingModel:
    def __init__(self):
        self.thresholds = []

    def to(self, device):
        return self

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        self.thresholds.append(threshold)
        return [[] for _ in texts]


@pytest.mark.parametrize(
    ("init_kwargs", "call_kwargs", "expected"),
    [
        ({"ner_threshold": 0.9, "rel_threshold": 0.8}, {}, [0.9, 0.8]),
        ({}, {"threshold": 0.3}, [0.3, 0.3]),
        ({}, {"ner_threshold": 0.1, "threshold": 0.3}, [0.1, 0.3]),
        ({"ner_threshold": 0.9}, {"threshold": 0.0}, [0.0, 0.0]),
        ({}, {}, [0.5, 0.5]),
    ],
    ids=["constructor", "threshold", "specific-wins", "zero", "default"],
)
def test_relation_extractor_thresholds(init_kwargs, call_kwargs, expected):
    model = _RecordingModel()
    extractor = GLiNERRelationExtractor(model=model, device="cpu", **init_kwargs)

    extractor("Musk founded SpaceX.", relations=["founded"], **call_kwargs)

    assert model.thresholds == expected  # entity step, then relation step
