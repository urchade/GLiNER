"""Label generation must not depend on how texts are batched, and must handle texts without entities."""

from types import SimpleNamespace

import torch
import pytest
from transformers import LlamaConfig, LlamaForCausalLM

from gliner.model import UniEncoderSpanDecoderGLiNER
from gliner.modeling.base import UniEncoderSpanDecoderModel, UniEncoderTokenDecoderModel
from gliner.modeling.decoder import Decoder

DIM = 32
MAX_WIDTH = 4
VOCAB = 64


def _model(cls):
    """Build ``cls`` without its encoder, around a tiny random label decoder."""
    torch.manual_seed(0)
    lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=DIM,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            bos_token_id=None,
            eos_token_id=1,
            pad_token_id=0,
        )
    ).eval()
    decoder = Decoder.__new__(Decoder)
    torch.nn.Module.__init__(decoder)
    decoder.decoder_layer = SimpleNamespace(model=lm)

    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(decoder_mode="span", max_width=MAX_WIDTH, hidden_size=DIM)
    model.decoder = decoder
    return model


def _text(num_words, spans, seed):
    gen = torch.Generator().manual_seed(seed)
    return {
        "spans": spans,
        "rep": torch.randn(num_words, MAX_WIDTH, DIM, generator=gen),
        "embeds": torch.randn(num_words * 2, DIM, generator=gen),
        # Two subtokens per word; words are numbered from 1 and 0 is padding.
        "words_mask": torch.arange(1, num_words + 1).repeat_interleave(2),
    }


def _select(model, texts):
    """Collate ``texts`` as (start, width) selections and run the model's span selection."""
    B, L = len(texts), max(t["rep"].size(0) for t in texts)
    rep = torch.zeros(B, L, MAX_WIDTH, DIM)
    embeds = torch.zeros(B, L * 2, DIM)
    words_mask = torch.zeros(B, L * 2, dtype=torch.long)
    logits = torch.full((B, L, MAX_WIDTH, 1), -10.0)
    span_mask = torch.zeros(B, L, MAX_WIDTH, dtype=torch.bool)
    for b, t in enumerate(texts):
        n = t["rep"].size(0)
        rep[b, :n], embeds[b, : 2 * n], words_mask[b, : 2 * n] = t["rep"], t["embeds"], t["words_mask"]
        span_mask[b, :n] = True
        for start, width in t["spans"]:
            logits[b, start, width] = 10.0

    prompts, prompts_mask = torch.zeros(B, 1, DIM), torch.ones(B, 1)
    if isinstance(model, UniEncoderTokenDecoderModel):
        starts = torch.arange(L).view(-1, 1).expand(L, MAX_WIDTH)
        span_idx = torch.stack([starts, starts + torch.arange(MAX_WIDTH)], dim=-1).view(1, -1, 2).expand(B, -1, 2)
        return model.select_token_decoder_embedding(
            prompts,
            prompts_mask,
            span_logits=logits.view(B, -1, 1),
            span_rep=rep.view(B, -1, DIM),
            span_idx=span_idx,
            span_mask=span_mask.view(B, -1),
            decoder_text_embeds=embeds,
            decoder_words_mask=words_mask,
        )
    return model.select_span_decoder_embedding(
        prompts, prompts_mask, rep, logits, span_mask, decoder_text_embeds=embeds, decoder_words_mask=words_mask
    )


def _generate(model, texts):
    embedding, mask, _ = _select(model, texts)
    ids = model.generate_labels(embedding, mask, max_new_tokens=8, eos_token_id=1, pad_token_id=0)
    return [[i for i in row if i not in (0, 1)] for row in ids.tolist()]


MODELS = pytest.mark.parametrize("cls", [UniEncoderSpanDecoderModel, UniEncoderTokenDecoderModel])


@MODELS
def test_generated_labels_do_not_depend_on_batching(cls):
    model = _model(cls)
    spans = [(0, 0), (3, 3), (6, 1)]
    # One span at a time is the reference: nothing is padded.
    lengths_and_seeds = [(10, 1), (30, 2)]
    alone = [_generate(model, [_text(n, [s], seed)])[0] for n, seed in lengths_and_seeds for s in spans]
    batched = _generate(model, [_text(n, spans, seed) for n, seed in lengths_and_seeds])

    assert batched == alone


@MODELS
def test_decoder_input_is_sized_by_selected_spans(cls):
    """Neither unselected candidates nor the padding of a short text may size the decoder input."""
    model = _model(cls)
    embedding, mask, sel_idx = _select(model, [_text(50, [(0, 0), (5, 2)], 1), _text(5, [(1, 0)], 2)])

    # 2 spans at most; 3 words * 2 subtokens + the span representation.
    assert embedding.shape == (2, 2, 7, DIM)
    assert mask.sum(-1).tolist() == [[3, 7], [3, 0]]
    assert sel_idx.tolist() == [[0, 5 * MAX_WIDTH + 2], [MAX_WIDTH, -1]]


@MODELS
def test_decoder_reads_the_words_of_the_span(cls):
    text = _text(6, [(0, 1), (3, 0)], 1)
    embedding, mask, _ = _select(_model(cls), [text])

    # Two subtokens per word, after the span representation.
    assert torch.equal(embedding[0, 0][mask[0, 0]][1:], text["embeds"][:4])
    assert torch.equal(embedding[0, 1][mask[0, 1]][1:], text["embeds"][6:8])


@MODELS
def test_selection_without_entities_returns_none(cls):
    assert _select(_model(cls), [_text(5, [], 1), _text(8, [], 2)]) == (None, None, None)


@MODELS
def test_text_without_entities_next_to_one_with_entities(cls):
    model = _model(cls)
    text = _text(8, [(0, 0), (2, 1)], 2)
    assert _generate(model, [_text(5, [], 1), text]) == _generate(model, [text])


@pytest.mark.parametrize(
    "embedding, mask",
    [
        (None, None),
        (torch.zeros(2, 0, 1, DIM), torch.zeros(2, 0, 1)),
        (torch.zeros(2, 3, 1, DIM), torch.zeros(2, 3, 1)),
    ],
)
def test_gliner_generate_labels_without_spans(embedding, mask):
    gliner = UniEncoderSpanDecoderGLiNER.__new__(UniEncoderSpanDecoderGLiNER)
    torch.nn.Module.__init__(gliner)
    gliner.model = _model(UniEncoderSpanDecoderModel)
    gliner.data_processor = SimpleNamespace(
        decoder_tokenizer=SimpleNamespace(
            eos_token_id=1, pad_token_id=0, batch_decode=lambda ids, **_: [str(row) for row in ids.tolist()]
        )
    )
    output = SimpleNamespace(decoder_embedding=embedding, decoder_embedding_mask=mask)

    assert gliner.generate_labels(output) == []
