"""Distillation of relation-extraction models must train on entities and relations."""

import pytest

from tests.test_evaluate_labels import RELEX, ENTITY_TYPES, RELATION_TYPES, _build
from tests.test_distill_word_level import _model


@pytest.mark.parametrize("cls", RELEX)
def test_predicted_relations_become_training_samples(cls, monkeypatch):
    model, datasets = _build(cls), []
    texts = ["Alice joined Acme .", "Acme in Paris"]
    entities, relations = model.inference(texts, ENTITY_TYPES, RELATION_TYPES, threshold=0.0)
    assert all(entities) and all(relations)
    monkeypatch.setattr(model, "train_model", lambda train_dataset, **_: datasets.append(train_dataset))

    model.compress_prompt_embeddings(texts, ENTITY_TYPES, RELATION_TYPES, distill=True, distill_threshold=0.0)

    (samples,) = datasets
    for sample, predicted in zip(samples, relations, strict=True):
        words = sample["tokenized_text"]
        spans = [" ".join(words[start : end + 1]) for start, end, _ in sample["ner"]]
        assert [(spans[head], relation, spans[tail]) for head, tail, relation in sample["relations"]] == [
            (relation["head"]["text"], relation["relation"], relation["tail"]["text"]) for relation in predicted
        ]
    collator = model.data_collator_class(model.config, data_processor=model.data_processor, prepare_labels=True)
    assert model.model(**collator(samples)).loss.isfinite()


@pytest.mark.parametrize("cls", RELEX)
def test_relation_labels_stay_optional(cls, monkeypatch):
    model, datasets = _build(cls), []
    monkeypatch.setattr(model, "train_model", lambda train_dataset, **_: datasets.append(train_dataset))
    model.compress_prompt_embeddings(["Alice joined Acme ."], ENTITY_TYPES, distill=True, distill_threshold=0.0)

    ((sample,),) = datasets
    assert sample["ner"]
    assert sample["relations"] == sample["rel_labels"] == []


def test_relations_point_to_the_entities_that_stay():
    cut, alice, acme = ({"start": start, "end": end, "label": "x"} for start, end in [(1, 5), (0, 5), (13, 17)])
    relations = [
        {"head": alice, "tail": acme, "relation": "works at"},
        {"head": cut, "tail": acme, "relation": "works at"},
    ]
    sample = _model()._predictions_to_word_level("Alice joined Acme", [cut, alice, acme], relations)

    assert sample["ner"] == [(0, 0, "x"), (2, 2, "x")]
    assert sample["relations"] == [(0, 1, "works at")]
