"""``evaluate`` without explicit labels must score every example against the same candidates."""

import random
from copy import deepcopy

import pytest
from tokenizers import Tokenizer
from transformers import BertConfig, PreTrainedTokenizerFast
from tokenizers.models import WordLevel
from tokenizers.processors import BertProcessing
from tokenizers.pre_tokenizers import WhitespaceSplit

from gliner.model import (
    BiEncoderSpanGLiNER,
    BiEncoderTokenGLiNER,
    UniEncoderSpanGLiNER,
    UniEncoderTokenGLiNER,
    UniEncoderSpanRelexGLiNER,
    UniEncoderTokenRelexGLiNER,
)

WORDS = "[PAD] [UNK] [CLS] [SEP] <<ENT>> <<SEP>> <<REL>> Alice joined Acme in Paris . It rained person company city"
ENTITY_TYPES = ["city", "company", "person"]
RELATION_TYPES = ["based in", "works at"]
EXAMPLES = [
    {
        "tokenized_text": ["Alice", "joined", "Acme", "."],
        "ner": [[0, 0, "person"], [2, 2, "company"]],
        "relations": [[0, 1, "works at"]],
    },
    {"tokenized_text": ["It", "rained", "."], "ner": [], "relations": []},
    {
        "tokenized_text": ["Acme", "in", "Paris"],
        "ner": [[0, 0, "company"], [2, 2, "city"]],
        "relations": [[0, 1, "based in"]],
    },
]
RELEX = [UniEncoderSpanRelexGLiNER, UniEncoderTokenRelexGLiNER]
NER = [UniEncoderSpanGLiNER, UniEncoderTokenGLiNER, BiEncoderSpanGLiNER, BiEncoderTokenGLiNER]


def _build(cls):
    vocab = {word: index for index, word in enumerate(WORDS.split())}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        additional_special_tokens=["<<ENT>>", "<<SEP>>", "<<REL>>"],
    )
    encoder_config = BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
    ).to_dict()
    bi_encoder = cls in (BiEncoderSpanGLiNER, BiEncoderTokenGLiNER)
    labels_encoder = {"labels_encoder": "local-bert", "labels_encoder_config": deepcopy(encoder_config)}
    config = cls.config_class(
        model_name="local-bert",
        encoder_config=encoder_config,
        hidden_size=16,
        vocab_size=len(tokenizer),
        class_token_index=vocab["<<ENT>>"],
        rel_token_index=vocab["<<REL>>"],
        num_rnn_layers=0,
        max_width=2,
        max_neg_type_ratio=1,
        dropout=0.0,
        **(labels_encoder if bi_encoder else {}),
        **({"relations_layer": "dot"} if cls in RELEX else {}),
    )
    processor = cls.data_processor_class(config, tokenizer, None, *([tokenizer] if bi_encoder else []))
    return cls(config, model=cls.model_class(config, from_pretrained=False), data_processor=processor)


def _candidates(model, examples, **kwargs):
    """Return the entity and relation types each example was decoded with."""
    entities, relations = [], []
    decode = model.decoder.decode

    def per_example(mapping, size):
        return [list(m.values()) for m in (mapping if isinstance(mapping, list) else [mapping] * size)]

    def record(tokens, id_to_classes, *args, **decode_kwargs):
        entities.extend(per_example(id_to_classes, len(tokens)))
        if decode_kwargs.get("rel_id_to_classes") is not None:
            relations.extend(per_example(decode_kwargs["rel_id_to_classes"], len(tokens)))
        return decode(tokens, id_to_classes, *args, **decode_kwargs)

    model.decoder.decode = record
    try:
        model.evaluate(examples, **kwargs)
    finally:
        model.decoder.decode = decode
    return entities, relations


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("cls", NER + RELEX)
def test_every_example_gets_all_annotated_types(cls, batch_size):
    model, original = _build(cls), deepcopy(EXAMPLES)
    for seed in range(3):
        random.seed(seed)
        entities, relations = _candidates(model, EXAMPLES, batch_size=batch_size)
        assert entities == [ENTITY_TYPES] * 3
        assert relations == ([RELATION_TYPES] * 3 if cls in RELEX else [])
    assert original == EXAMPLES


@pytest.mark.parametrize("cls", NER + RELEX)
def test_examples_keep_their_own_labels_and_negatives(cls):
    examples = deepcopy(EXAMPLES)
    examples[0].update(ner_labels=["person"], ner_negatives=["river"], rel_labels=["works at"], rel_negatives=["owns"])
    entities, relations = _candidates(_build(cls), examples, batch_size=2)
    assert entities == [["person", "river"], ENTITY_TYPES, ENTITY_TYPES]
    if cls in RELEX:
        assert relations == [["works at", "owns"], RELATION_TYPES, RELATION_TYPES]


@pytest.mark.parametrize("cls", RELEX)
def test_entity_and_relation_types_are_resolved_independently(cls):
    model = _build(cls)
    assert _candidates(model, EXAMPLES, entity_types=["person"]) == ([["person"]] * 3, [RELATION_TYPES] * 3)
    assert _candidates(model, EXAMPLES, relation_types=["owns"]) == ([ENTITY_TYPES] * 3, [["owns"]] * 3)


@pytest.mark.parametrize("cls", RELEX)
def test_training_augmentation_does_not_change_the_evaluation_data(cls):
    model = _build(cls)
    model.config.augment_data_prob = 1.0
    model.data_processor.augment_example = lambda *_: pytest.fail("evaluation data was augmented")
    model.evaluate(EXAMPLES)


@pytest.mark.parametrize("cls", NER + RELEX)
def test_data_without_annotations_keeps_the_empty_label(cls):
    entities, _ = _candidates(_build(cls), [EXAMPLES[1]] * 2)
    assert entities == [[""]] * 2


def test_warns_when_there_are_more_types_than_max_types():
    model = _build(UniEncoderSpanGLiNER)
    model.config.max_types = 2
    with pytest.warns(UserWarning, match="max_types") as record:
        entities, _ = _candidates(model, EXAMPLES)
    assert entities == [ENTITY_TYPES] * 3
    assert any(w.filename == __file__ for w in record if "max_types" in str(w.message))


@pytest.mark.parametrize("cls", [UniEncoderSpanGLiNER, UniEncoderTokenGLiNER, *RELEX])
def test_compressed_prompts_are_evaluated_in_their_stored_order(cls):
    model = _build(cls)
    stored, stored_relations = ENTITY_TYPES[::-1], RELATION_TYPES[::-1]
    relation_labels = {"rel_labels": stored_relations} if cls in RELEX else {}
    model.compress_prompt_embeddings(["Alice joined Acme ."], stored, **relation_labels)

    entities, relations = _candidates(model, EXAMPLES, batch_size=2)
    assert entities == [stored] * 3
    assert relations == ([stored_relations] * 3 if cls in RELEX else [])


@pytest.mark.parametrize("cls", NER + RELEX)
def test_requested_types_are_not_penalised_for_other_gold_annotations(cls):
    model = _build(cls)

    def predict_gold(tokens, id_to_classes, *args, **kwargs):
        entities = [[(s, e, label) for s, e, label in x["ner"] if label == "person"] for x in EXAMPLES]
        if kwargs.get("rel_id_to_classes") is None:
            return entities
        return entities, [[] for _ in EXAMPLES]

    model.decoder.decode = predict_gold
    result = model.evaluate(EXAMPLES, entity_types=["person"])
    _, f1 = result[0] if cls in RELEX else result
    assert f1 == 1.0


@pytest.mark.parametrize("cls", RELEX)
def test_requested_relation_types_are_not_penalised_for_other_gold_relations(cls):
    model = _build(cls)
    entities = [[tuple(entity) for entity in x["ner"]] for x in EXAMPLES]
    model.decoder.decode = lambda *args, **kwargs: (entities, [[(0, "works at", 1, 1.0)], [], []])

    _, (_, f1) = model.evaluate(EXAMPLES, relation_types=["works at"])

    assert f1 == 1.0
