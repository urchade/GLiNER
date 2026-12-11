"""Tests for lazy loading of heavy optional and architecture-specific imports."""

import sys
import subprocess
from unittest.mock import patch

import gliner.model as gliner_model


def test_import_gliner_skips_heavy_optional_modules():
    """Importing ``gliner`` must not eagerly load optional or backbone-specific modules."""
    code = """
import sys
import gliner

forbidden = [
    "flashdeberta",
    "triton",
    "pyximport",
    "Cython",
    "peft",
    "llm2vec",
    "turbot5",
    "onnxruntime",
    "transformers.models.deberta_v2.modeling_deberta_v2",
    "transformers.models.modernbert.modeling_modernbert",
    "transformers.models.t5.modeling_t5",
    "transformers.integrations.hub_kernels",
    "torch._dynamo",
]
loaded = [mod for mod in forbidden if mod in sys.modules]
assert not loaded, f"Eagerly loaded heavy modules on `import gliner`: {loaded}"
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"Subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"


def test_lazy_labels_trie_resolves_on_demand():
    """Accessing LabelsTrie from gliner.decoding.trie resolves lazily."""
    from gliner.decoding.trie import LabelsTrie  # noqa: PLC0415

    trie = LabelsTrie([[1, 2, 3]])
    assert trie.get([1]) == [2]


def test_lazy_decoder_model_mapping_resolves():
    """Accessing DECODER_MODEL_MAPPING on gliner.modeling.encoder remains supported."""
    from gliner.modeling import encoder  # noqa: PLC0415

    assert isinstance(encoder.DECODER_MODEL_MAPPING, dict)


def test_lazy_auto_tokenizer_supports_mock_patch():
    """`patch('gliner.model.AutoTokenizer.from_pretrained')` continues to work."""
    with patch("gliner.model.AutoTokenizer.from_pretrained", return_value="mock-tok") as mocked:
        result = gliner_model._get_auto_tokenizer().from_pretrained("dummy")
    assert result == "mock-tok"
    mocked.assert_called_once_with("dummy")


def test_decoder_config_without_llm2vec_falls_back_to_auto_model():
    """Without llm2vec, Llama/Mistral/Gemma/Qwen2 configs still load through AutoModel."""
    from types import SimpleNamespace  # noqa: PLC0415

    from transformers import LlamaConfig  # noqa: PLC0415

    from gliner.modeling import encoder  # noqa: PLC0415

    enc_cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2
    )
    cfg = SimpleNamespace(
        encoder_config=enc_cfg, labels_encoder_config=None, vocab_size=-1, _attn_implementation=None, fuse_layers=False
    )
    with patch.object(encoder, "IS_LLM2VEC", False):
        transformer = encoder.Transformer("unused", cfg, from_pretrained=False)
    assert type(transformer.model).__name__ == "LlamaModel"
