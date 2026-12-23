import re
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
    from gliner.multitask import GLiNERSummarizer, GLiNEROpenExtractor, GLiNERRelationExtractor

TEXT = "SpaceX was founded in 2002."


class _FindSpaceX:
    """Returns every occurrence of "SpaceX" in each input, with character offsets."""

    def to(self, device):
        return self

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        label = labels[0][0] if isinstance(labels[0], list) else labels[0]
        return [
            [
                {"start": m.start(), "end": m.end(), "text": m.group(), "label": label, "score": 0.9}
                for m in re.finditer("SpaceX", text)
            ]
            for text in texts
        ]


@pytest.mark.parametrize("prompt", ["", "Find SpaceX rivals"])
def test_open_extractor_returns_offsets_into_the_input_text(prompt):
    extractor = GLiNEROpenExtractor(model=_FindSpaceX(), device="cpu", prompt=prompt)

    entities = extractor(TEXT, labels=["company"])[0]

    assert [(e["start"], e["end"], e["label"]) for e in entities] == [(0, 6, "company")]
    assert TEXT[entities[0]["start"] : entities[0]["end"]] == entities[0]["text"]


def test_summarizer_does_not_copy_its_prompt():
    summarizer = GLiNERSummarizer(model=_FindSpaceX(), device="cpu", prompt="Summarize SpaceX news:")

    assert summarizer(TEXT) == ["SpaceX"]


def test_relation_extractor_drops_targets_from_its_prompt():
    extractor = GLiNERRelationExtractor(model=_FindSpaceX(), device="cpu", prompt="SpaceX facts:", return_index=True)

    relations = extractor(TEXT, relations=["founded"])[0]

    assert [(r["start"], r["end"], r["target"]) for r in relations] == [(0, 6, "SpaceX")]
