"""Fixed-shape feature extraction matches boolean-indexing results and exports without NonZero."""

import io

import torch
import pytest
from tokenizers import Tokenizer
from transformers import BertConfig, PreTrainedTokenizerFast
from tokenizers.models import WordPiece
from tokenizers.processors import BertProcessing
from tokenizers.pre_tokenizers import WhitespaceSplit

from gliner.model import UniEncoderSpanGLiNER
from gliner.config import UniEncoderSpanConfig
from gliner.modeling.utils import extract_prompts_mask, extract_prompt_features, extract_word_embeddings
from gliner.data_processing.processor import UniEncoderSpanProcessor

CLASS_TOKEN = 7


def reference_word_embeddings(token_embeds, words_mask, attention_mask, max_text_length, pooling):
    batch_size, _, embed_dim = token_embeds.shape
    out = token_embeds.new_zeros((batch_size, max_text_length, embed_dim))
    if pooling in ("first", "last"):
        b, t = torch.where(words_mask > 0)
        out[b, words_mask[b, t] - 1] = token_embeds[b, t]
        return out
    valid = (words_mask > 0) & attention_mask.bool() & (words_mask <= max_text_length)
    for b in range(batch_size):
        for w in range(max_text_length):
            sel = token_embeds[b][valid[b] & (words_mask[b] == w + 1)]
            if len(sel):
                out[b, w] = sel.mean(0) if pooling == "mean" else sel.amax(0)
    return out


def reference_prompt_features(token_embeds, input_ids, attention_mask, embed_ent_token):
    batch_size, _, embed_dim = token_embeds.shape
    class_mask = input_ids.eq(CLASS_TOKEN) & attention_mask.gt(0)
    counts = class_mask.sum(-1, keepdim=True)
    positions = torch.arange(counts.max()).expand(batch_size, -1)
    b, target = torch.where(positions < counts)
    _, cls = torch.where(class_mask)
    if not embed_ent_token:
        cls = cls + 1
    out = token_embeds.new_zeros((batch_size, int(counts.max()), embed_dim))
    out[b, target] = token_embeds[b, cls]
    return out, (positions < counts).to(attention_mask.dtype)


def random_batch(seed, pooling):
    g = torch.Generator().manual_seed(seed)
    batch_size, seq_len, embed_dim = 3, 24, 5
    token_embeds = torch.randn(batch_size, seq_len, embed_dim, generator=g)
    input_ids = torch.randint(10, 100, (batch_size, seq_len), generator=g)
    attention_mask = torch.zeros(batch_size, seq_len, dtype=torch.long)
    words_mask = torch.zeros(batch_size, seq_len, dtype=torch.long)
    text_lengths = torch.zeros(batch_size, 1, dtype=torch.long)
    for b, (n_types, n_words) in enumerate([(3, 6), (1, 2), (2, 9)]):
        input_ids[b, 1 : 2 * n_types + 1 : 2] = CLASS_TOKEN
        start = 2 * n_types + 2
        pos = start
        for w in range(1, n_words + 1):
            n_sub = int(torch.randint(1, 3, (1,), generator=g))
            if pooling in ("first", "last"):
                words_mask[b, pos if pooling == "first" else pos + n_sub - 1] = w
            else:
                words_mask[b, pos : pos + n_sub] = w
            pos += n_sub
        attention_mask[b, : pos + 1] = 1
        text_lengths[b] = n_words
    return token_embeds, input_ids, attention_mask, words_mask, text_lengths


@pytest.mark.parametrize("pooling", ["first", "last", "mean", "max"])
@pytest.mark.parametrize("seed", range(5))
def test_word_embeddings_match_reference(pooling, seed):
    token_embeds, _, attention_mask, words_mask, text_lengths = random_batch(seed, pooling)
    max_len = int(text_lengths.max())
    got, _ = extract_word_embeddings(
        token_embeds, words_mask, attention_mask, 3, max_len, token_embeds.shape[-1], text_lengths, pooling
    )
    want = reference_word_embeddings(token_embeds, words_mask, attention_mask, max_len, pooling)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("embed_ent_token", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_prompt_features_match_reference(embed_ent_token, seed):
    token_embeds, input_ids, attention_mask, _, _ = random_batch(seed, "first")
    got, got_mask = extract_prompt_features(
        CLASS_TOKEN, token_embeds, input_ids, attention_mask, 3, token_embeds.shape[-1], embed_ent_token
    )
    want, want_mask = reference_prompt_features(token_embeds, input_ids, attention_mask, embed_ent_token)
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(got_mask, want_mask)


def test_prompt_features_narrow_prompts_mask_keeps_leading_prompts():
    token_embeds, input_ids, attention_mask, _, _ = random_batch(0, "first")
    narrow = extract_prompts_mask(input_ids, attention_mask, CLASS_TOKEN)[:, :1]
    got, _ = extract_prompt_features(
        CLASS_TOKEN, token_embeds, input_ids, attention_mask, 3, token_embeds.shape[-1], prompts_mask=narrow
    )
    want, _ = reference_prompt_features(token_embeds, input_ids, attention_mask, True)
    torch.testing.assert_close(got, want[:, :1])


class _Extractor(torch.nn.Module):
    def __init__(self, pooling):
        super().__init__()
        self.pooling = pooling

    def forward(self, token_embeds, input_ids, attention_mask, words_mask, text_lengths):
        batch_size, _, embed_dim = token_embeds.shape
        prompts, _ = extract_prompt_features(
            CLASS_TOKEN, token_embeds, input_ids, attention_mask, batch_size, embed_dim
        )
        words, _ = extract_word_embeddings(
            token_embeds,
            words_mask,
            attention_mask,
            batch_size,
            text_lengths.max(),
            embed_dim,
            text_lengths,
            self.pooling,
        )
        return prompts, words


@pytest.mark.parametrize("pooling", ["first", "mean", "max"])
def test_onnx_export_has_no_nonzero_and_matches_eager(pooling):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    buf = io.BytesIO()
    names = ["token_embeds", "input_ids", "attention_mask", "words_mask", "text_lengths"]
    dynamic_axes = {name: {0: "batch", 1: "seq"} for name in names[:4]}
    torch.onnx.export(
        _Extractor(pooling),
        random_batch(0, pooling),
        buf,
        input_names=names,
        dynamic_axes=dynamic_axes,
        opset_version=19,
        dynamo=False,
    )
    ops = {node.op_type for node in onnx.load_from_string(buf.getvalue()).graph.node}
    assert "NonZero" not in ops

    session = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    inputs = random_batch(1, pooling)
    got = session.run(None, {name: t.numpy() for name, t in zip(names, inputs, strict=True)})
    want = _Extractor(pooling)(*inputs)
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(torch.from_numpy(g), w)


SHAPE_INPUTS = {
    "ConstantOfShape": [0],
    "Range": [0, 1, 2],
    "Expand": [1],
    "Reshape": [1],
    "Slice": [1, 2, 3, 4],
    "Tile": [1],
}


def value_dependent_shape_ops(graph):
    """Return nodes whose output shape depends on graph input values rather than input shapes."""
    depends = {i.name for i in graph.input}
    found = []
    for node in graph.node:
        if node.op_type == "Shape":
            continue
        found += [
            node.op_type
            for k in SHAPE_INPUTS.get(node.op_type, [])
            if node.input[k : k + 1] and node.input[k] in depends
        ]
        if node.op_type == "NonZero" or any(name in depends for name in node.input):
            depends.update(node.output)
        if node.op_type == "NonZero":
            found.append(node.op_type)
    return found


@pytest.fixture
def tiny_span_gliner():
    words = ["Alice", "Bob", "joined", "Acme", "in", "Paris", "person", "org", "city", "date", "yesterday"]
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "<<ENT>>", "<<SEP>>", *words])}
    backend = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=64,
        additional_special_tokens=["<<ENT>>", "<<SEP>>"],
    )
    encoder_config = BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
    ).to_dict()
    config = UniEncoderSpanConfig(
        model_name="local-bert",
        encoder_config=encoder_config,
        hidden_size=16,
        vocab_size=len(tokenizer),
        class_token_index=vocab["<<ENT>>"],
        num_rnn_layers=1,
        max_width=3,
        dropout=0.0,
    )
    torch.manual_seed(0)
    processor = UniEncoderSpanProcessor(config, tokenizer, None)
    return UniEncoderSpanGLiNER(config, tokenizer=tokenizer, data_processor=processor).eval()


def export_and_compare(model, path, **export_kwargs):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model.export_to_onnx(path, labels=["person", "org"], text="Alice joined Acme", **export_kwargs)
    texts = ["Alice joined Acme in Paris yesterday", "Bob joined"]
    labels = ["person", "org", "city", "date"]
    tokens, _, _ = model.prepare_inputs(texts)
    collator = model.data_collator_class(model.config, data_processor=model.data_processor, prepare_labels=False)
    batch = collator(model.prepare_base_input(tokens), entity_types=labels)
    with torch.no_grad():
        want = model.model(**model._forward_inputs(batch)).logits
    session = ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    feed = model._runtime_inputs(batch, names)
    got = session.run(None, {name: feed[name].numpy() for name in names})[0]
    torch.testing.assert_close(torch.from_numpy(got), want, rtol=1e-4, atol=1e-5)
    return names, onnx.load(str(path / "model.onnx")).graph


def test_span_model_static_shapes_export_matches_eager(tiny_span_gliner, tmp_path):
    names, graph = export_and_compare(tiny_span_gliner, tmp_path, static_shapes=True)
    assert "prompts_mask" in names
    assert value_dependent_shape_ops(graph) == []


def test_span_model_default_export_keeps_inputs_and_matches_eager(tiny_span_gliner, tmp_path):
    names, graph = export_and_compare(tiny_span_gliner, tmp_path)
    assert "prompts_mask" not in names
    assert "NonZero" not in {node.op_type for node in graph.node}


def test_span_model_precomputed_prompts_export_matches_eager(tiny_span_gliner, tmp_path):
    tiny_span_gliner.config.precomputed_prompts_mode = True
    labels = ["person", "org", "city", "date"]
    tiny_span_gliner.model.set_precomputed_prompts(labels, torch.randn(len(labels), 16))
    names, _ = export_and_compare(tiny_span_gliner, tmp_path, static_shapes=True)
    assert "prompts_mask" not in names


def test_span_model_spec_override_without_prompts_mask_exports(tiny_span_gliner, tmp_path, monkeypatch):
    spec = tiny_span_gliner._get_onnx_input_spec()
    monkeypatch.setattr(type(tiny_span_gliner), "_get_onnx_input_spec", lambda self: spec)
    names, _ = export_and_compare(tiny_span_gliner, tmp_path)
    assert "prompts_mask" not in names
    for run in ("a", "b"):
        names, _ = export_and_compare(tiny_span_gliner, tmp_path / run, static_shapes=True)
        assert names.count("prompts_mask") == 1


def test_static_shapes_rejected_on_unsupported_model(tiny_span_gliner, tmp_path, monkeypatch):
    monkeypatch.setattr(type(tiny_span_gliner), "_supports_static_shapes", False)
    with pytest.raises(ValueError, match="static_shapes"):
        tiny_span_gliner.export_to_onnx(tmp_path, static_shapes=True)
