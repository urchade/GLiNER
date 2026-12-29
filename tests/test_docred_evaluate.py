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
    from gliner.multitask import relation_extraction


class _PredictFirstDocument:
    """Predicts the gold triple for the first document and nothing for the others."""

    def __init__(self):
        self.thresholds = []

    def to(self, device):
        return self

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        self.thresholds.append(threshold)
        first = {"start": 70, "end": 76, "text": "SpaceX", "label": labels[0][0], "score": 0.9}
        return [[first]] + [[] for _ in texts[1:]]


def test_docred_evaluate_scores_each_document_separately():
    document = {
        "sents": [["Musk", "founded", "SpaceX"]],
        "vertexSet": [[{"name": "Musk"}], [{"name": "SpaceX"}]],
        "labels": {"head": [0], "tail": [1], "relation_text": ["founded"]},
    }
    model = _PredictFirstDocument()
    evaluator = relation_extraction.GLiNERDocREDEvaluator(model=model, device="cpu")

    # a list is enough as a dataset here and keeps `datasets` optional
    with patch.object(relation_extraction, "Dataset", list):
        metrics = evaluator.evaluate(dataset=[document, document], threshold=0.9)

    # Two documents hold one gold fact each and one of the two facts is predicted.
    assert metrics == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "true positives": 1,
        "false positives": 0,
        "false negatives": 1,
    }
    assert model.thresholds == [0.9]


def test_docred_filters_both_prompts_and_gold_by_relation():
    ignored = {
        "sents": [["Ada", "lives", "in", "London"]],
        "vertexSet": [[{"name": "Ada"}], [{"name": "London"}]],
        "labels": {"head": [0], "tail": [1], "relation_text": ["lives in"]},
    }
    mixed = {
        "sents": [["Musk", "founded", "SpaceX", "in", "California"]],
        "vertexSet": [[{"name": "Musk"}], [{"name": "SpaceX"}], [{"name": "California"}]],
        "labels": {"head": [1, 0], "tail": [2, 1], "relation_text": ["located in", "founded"]},
    }
    model = _PredictFirstDocument()
    evaluator = relation_extraction.GLiNERDocREDEvaluator(model=model, device="cpu")

    with (
        patch.object(relation_extraction, "Dataset", list),
        patch.object(model, "inference", wraps=model.inference) as inference,
    ):
        metrics = evaluator.evaluate(dataset=[ignored, mixed, mixed], labels=["founded"])

    texts, prompts = inference.call_args.args
    assert len(texts) == 2
    assert prompts == [["Musk <> founded"], ["Musk <> founded"]]
    assert metrics["true positives"] == 1
    assert metrics["false positives"] == 0
    assert metrics["false negatives"] == 1
    assert metrics["f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("labels", [[], ["founded"]])
def test_docred_no_matching_relations_skips_inference(labels):
    document = {
        "sents": [["Ada", "lives", "in", "London"]],
        "vertexSet": [[{"name": "Ada"}], [{"name": "London"}]],
        "labels": {"head": [0], "tail": [1], "relation_text": ["lives in"]},
    }
    model = _PredictFirstDocument()
    evaluator = relation_extraction.GLiNERDocREDEvaluator(model=model, device="cpu")

    with patch.object(relation_extraction, "Dataset", list):
        metrics = evaluator.evaluate(dataset=[document], labels=labels)

    assert model.thresholds == []
    assert all(value == 0 for value in metrics.values())
