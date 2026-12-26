"""Relation labels must reach the entity pairs that the span relex model scores."""

import pytest
from tokenizers import Tokenizer
from transformers import BertConfig, PreTrainedTokenizerFast
from tokenizers.models import WordLevel
from tokenizers.processors import BertProcessing
from tokenizers.pre_tokenizers import WhitespaceSplit

from gliner.config import UniEncoderSpanRelexConfig
from gliner.modeling import base
from gliner.data_processing.collator import RelationExtractionSpanDataCollator
from gliner.data_processing.processor import RelationExtractionSpanProcessor

TOKENS = ["Alice", "runs", "Acme", "in", "Kyiv"]
ALICE, ACME, KYIV = (0, 0), (2, 2), (4, 4)


def make_setup(relations_layer):
    specials = ["<<ENT>>", "<<SEP>>", "<<REL>>"]
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", *specials, *TOKENS]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=64,
        additional_special_tokens=specials,
    )
    encoder_config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    ).to_dict()
    config = UniEncoderSpanRelexConfig(
        model_name="local-bert",
        encoder_config=encoder_config,
        hidden_size=16,
        vocab_size=len(tokenizer),
        class_token_index=vocab["<<ENT>>"],
        rel_token_index=vocab["<<REL>>"],
        num_rnn_layers=0,
        max_width=2,
        max_neg_type_ratio=0,
        dropout=0.0,
        augment_data_prob=0.0,
        relations_layer=relations_layer,
    )
    processor = RelationExtractionSpanProcessor(config, tokenizer, None)
    collator = RelationExtractionSpanDataCollator(config, data_processor=processor)
    return processor, collator, base.UniEncoderSpanRelexModel(config, from_pretrained=False)


def scored_relations(monkeypatch, relations_layer, examples):
    """Run a training step and return the (head span, tail span, type) triples labeled 1 in each row."""
    processor, collator, model = make_setup(relations_layer)
    seen = {}

    def record(owner, name, key, index=None):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            seen[key] = args if index is None else result[index]
            return result

        monkeypatch.setattr(owner, name, wrapper)

    record(model, "represent_spans", "spans", index=3)
    record(base, "build_all_entity_pairs" if relations_layer == "none" else "build_entity_pairs", "pairs", index=0)
    record(model, "rel_loss", "loss_args")
    mappings = []
    original_mappings = processor.batch_generate_class_mappings

    def record_mappings(*args, **kwargs):
        mappings.append(original_mappings(*args, **kwargs))
        return mappings[-1]

    monkeypatch.setattr(processor, "batch_generate_class_mappings", record_mappings)

    assert model(**collator(examples)).loss.isfinite()

    _, labels, mask = seen["loss_args"][:3]
    id_to_relation = mappings[-1][3]
    rows = [set() for _ in examples]
    for row, pair, relation in (labels * mask).nonzero().tolist():
        head, tail = (tuple(seen["spans"][row, entity].tolist()) for entity in seen["pairs"][row, pair].tolist())
        rows[row].add((head, tail, id_to_relation[row][relation + 1]))
    return rows


@pytest.mark.parametrize("relations_layer", ["none", "dot"])
@pytest.mark.parametrize(
    ("example", "expected"),
    [
        pytest.param(
            {
                "ner": [[0, 0, "person"], [0, 0, "founder"], [2, 2, "company"], [4, 4, "city"]],
                "relations": [[0, 2, "works for"], [2, 3, "based in"]],
            },
            {(ALICE, ACME, "works for"), (ACME, KYIV, "based in")},
            id="two_types_on_one_span",
        ),
        pytest.param(
            {
                "ner": [[0, 0, "person"], [2, 2, "company"], [4, 4, "city"]],
                "ner_labels": ["company", "city"],
                "relations": [[0, 1, "works for"], [1, 2, "based in"]],
            },
            {(ACME, KYIV, "based in")},
            id="type_not_prompted",
        ),
        pytest.param(
            {
                "ner": [[0, 0, "person"], [0, 0, "founder"], [2, 2, "company"], [4, 4, "city"]],
                "relations": [[0, 1, "same as"], [0, 2, "works for"], [2, 3, "based in"]],
            },
            {(ALICE, ACME, "works for"), (ACME, KYIV, "based in")},
            id="relation_within_one_span",
        ),
    ],
)
def test_relation_labels_match_scored_pairs(monkeypatch, relations_layer, example, expected):
    plain = {
        "tokenized_text": TOKENS,
        "ner": [[0, 0, "person"], [2, 2, "company"], [4, 4, "city"]],
        "relations": [[0, 1, "works for"], [1, 2, "based in"]],
    }
    rows = scored_relations(monkeypatch, relations_layer, [{"tokenized_text": TOKENS, **example}, plain])
    assert rows == [expected, {(ALICE, ACME, "works for"), (ACME, KYIV, "based in")}]
