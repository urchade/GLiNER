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
    from gliner.multitask import GLiNERQuestionAnswerer


class _RecordingModel:
    def __init__(self):
        self.prompts = []

    def to(self, device):
        return self

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        self.prompts.extend(texts)
        return [[] for _ in texts]


def _ask(texts, questions):
    model = _RecordingModel()
    answerer = GLiNERQuestionAnswerer(model=model, device="cpu", prompt="{}")
    results = answerer(texts, questions=questions)
    assert len(results) == len(model.prompts)
    return model.prompts


@pytest.mark.parametrize(
    ("texts", "questions", "prompts"),
    [
        ("ctx", ["qA", "qB", "qC"], ["qA \n ctx", "qB \n ctx", "qC \n ctx"]),
        (["ctx A", "ctx B"], ["qA", "qB"], ["qA \n ctx A", "qB \n ctx B"]),
        (["ctx A", "ctx B"], "q", ["q \n ctx A", "q \n ctx B"]),
        (["ctx A", "ctx B"], ["q"], ["q \n ctx A", "q \n ctx B"]),
        ([], [], []),
        ([], ["qA", "qB"], []),
    ],
    ids=["one-text-many-questions", "paired", "string", "one-question-list", "no-texts", "no-texts-two-questions"],
)
def test_question_answerer_matches_questions_to_texts(texts, questions, prompts):
    assert _ask(texts, questions) == prompts


@pytest.mark.parametrize("questions", [["qA", "qB"], []])
def test_question_answerer_rejects_unmatched_questions(questions):
    with pytest.raises(ValueError, match="Cannot match"):
        _ask(["ctx A", "ctx B", "ctx C"], questions)
