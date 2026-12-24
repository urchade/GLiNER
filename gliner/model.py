import re
import json
import logging
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Mapping, Optional
from pathlib import Path
from threading import RLock
from contextlib import contextmanager

import torch
import transformers
from tqdm import tqdm
from torch import nn
from packaging import version
from safetensors import safe_open
from huggingface_hub import (
    PyTorchModelHubMixin,
    hf_hub_download,
    snapshot_download,
    try_to_load_from_cache,
)
from torch.utils.data import DataLoader
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence
from huggingface_hub.errors import EntryNotFoundError

from .utils import is_module_available
from .config import (
    GLiNERConfig,
    BaseGLiNERConfig,
    BiEncoderSpanConfig,
    StreamingSpanConfig,
    BiEncoderTokenConfig,
    UniEncoderSpanConfig,
    UniEncoderTokenConfig,
    UniEncoderSpanRelexConfig,
    UniEncoderTokenRelexConfig,
    UniEncoderSpanDecoderConfig,
    UniEncoderTokenDecoderConfig,
)
from .runtime import OpenVINOModel, BaseRuntimeModel, ONNXRuntimeModel
from .decoding import (
    SpanDecoder,
    TokenDecoder,
    SpanRelexDecoder,
    TokenRelexDecoder,
    SpanGenerativeDecoder,
    TokenGenerativeDecoder,
)
from .streaming import StreamingBatch, AsyncStreamingEngine, _PersistentBatchState
from .evaluation import BaseNEREvaluator, BaseRelexEvaluator, resolve_label_candidates
from .infer_packing import InferencePackingConfig
from .modeling.base import (
    BaseModel,
    BiEncoderSpanModel,
    StreamingSpanModel,
    BiEncoderTokenModel,
    UniEncoderSpanModel,
    UniEncoderTokenModel,
    UniEncoderSpanRelexModel,
    UniEncoderTokenRelexModel,
    UniEncoderSpanDecoderModel,
    UniEncoderTokenDecoderModel,
)
from .modeling.cache import (
    DEFAULT_CACHE_INITIAL_CAPACITY,
    CacheState,
    SessionCacheManager,
    create_reusable_cache,
    split_past_key_values,
    stack_past_key_values,
)
from .modeling.utils import extract_prompts_mask, extract_prompt_features
from .data_processing import (
    BaseProcessor,
    BiEncoderSpanProcessor,
    StreamingSpanProcessor,
    BiEncoderTokenProcessor,
    UniEncoderSpanProcessor,
    UniEncoderTokenProcessor,
    UniEncoderSpanDecoderProcessor,
    RelationExtractionSpanProcessor,
    UniEncoderTokenDecoderProcessor,
    RelationExtractionTokenProcessor,
)
from .modeling.span_rep import SpanRepLayer, is_standard_span_grid
from .modeling.calibrator import GLiNERCalibrator, calibrator_mode, apply_calibrator, build_calibrator
from .data_processing.utils import prepare_streaming_span_idx
from .data_processing.collator import (
    BiEncoderSpanDataCollator,
    StreamingSpanDataCollator,
    BiEncoderTokenDataCollator,
    UniEncoderSpanDataCollator,
    UniEncoderTokenDataCollator,
    UniEncoderSpanDecoderDataCollator,
    RelationExtractionSpanDataCollator,
    UniEncoderTokenDecoderDataCollator,
    RelationExtractionTokenDataCollator,
)
from .data_processing.tokenizer import WordsSplitter


def _get_auto_tokenizer():
    """Return ``transformers.AutoTokenizer``, resolving it lazily on first use."""
    tok = globals().get("AutoTokenizer")
    if tok is None:
        from transformers import AutoTokenizer as _AutoTokenizer  # noqa: PLC0415

        globals()["AutoTokenizer"] = _AutoTokenizer
        tok = _AutoTokenizer
    return tok


def __getattr__(name: str) -> Any:
    if name == "AutoTokenizer":
        return _get_auto_tokenizer()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


EntityLabels = str | List[str] | Mapping[str, str] | List[List[str]] | List[Mapping[str, str]]


def _normalize_label_set(labels):
    """Return model-facing prompts and the corresponding public label names."""
    if isinstance(labels, Mapping):
        prompts = []
        names = []
        for name, prompt in labels.items():
            if not isinstance(name, str) or not isinstance(prompt, str):
                raise TypeError("Label description mappings must contain only string keys and values")
            names.append(name)
            prompts.append(prompt)
        if len(set(prompts)) != len(prompts):
            raise ValueError("Label descriptions must be unique within each label set")
        return prompts, names

    if isinstance(labels, str):
        labels = [labels]

    normalized = list(dict.fromkeys(labels))
    return normalized, normalized


def _normalize_labels(labels, num_texts, valid_to_orig_idx):
    """Normalize shared or per-text labels while preserving empty-text alignment."""
    is_per_text = (
        isinstance(labels, list)
        and bool(labels)
        and any(isinstance(label_set, (list, Mapping)) for label_set in labels)
    )
    if not is_per_text:
        return _normalize_label_set(labels)

    if len(labels) != num_texts:
        raise ValueError(f"Per-text labels must have length {num_texts}, got {len(labels)}")
    if not all(isinstance(label_set, (list, Mapping)) for label_set in labels):
        raise TypeError("Per-text labels must contain only lists or label description mappings")

    normalized = [_normalize_label_set(label_set) for label_set in labels]
    prompts = [normalized[index][0] for index in valid_to_orig_idx]
    names = [normalized[index][1] for index in valid_to_orig_idx]
    return prompts, names


def _has_label_descriptions(labels):
    return isinstance(labels, Mapping) or (
        isinstance(labels, list) and any(isinstance(label_set, Mapping) for label_set in labels)
    )


def _entity_types_for_chunk(entity_types, indices):
    """Select the label sets belonging to the rows in one DataLoader chunk.

    ``entity_types`` is either a single flat list shared by every row, or -- when ``inference`` is
    called with ``labels=List[List[str]]`` -- one list per row. Only the per-row form may be
    sliced; slicing the shared form would silently drop labels.
    """
    if entity_types and isinstance(entity_types[0], list):
        return [entity_types[i] for i in indices]
    return entity_types


def _remap_id_to_classes(batch, entity_types, label_names):
    """Replace prompt text in decoder mappings with public label names."""
    id_to_classes = batch.get("id_to_classes")
    if id_to_classes is None or label_names is None:
        return

    mappings = id_to_classes if isinstance(id_to_classes, list) else [id_to_classes]
    per_text = bool(entity_types) and isinstance(entity_types[0], list)
    prompt_sets = entity_types if per_text else [entity_types] * len(mappings)
    name_sets = label_names if per_text else [label_names] * len(mappings)

    remapped = []
    for mapping, prompts, names in zip(mappings, prompt_sets, name_sets, strict=False):
        prompt_to_name = dict(zip(prompts, names, strict=False))
        remapped.append({class_id: prompt_to_name.get(prompt, prompt) for class_id, prompt in mapping.items()})

    batch["id_to_classes"] = remapped if isinstance(id_to_classes, list) else remapped[0]


def _labels_for_batch(labels, indices):
    """Select the labels of a batch from one shared label list or one list per example."""
    if labels and isinstance(labels[0], list):
        return [labels[index] for index in indices]
    return labels


def _model_output_tensor(model_output, name: str) -> torch.Tensor | None:
    """Return an optional model-output value as a torch tensor."""
    value = getattr(model_output, name, None)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value)


def _assign_vector_rows(requests, attribute: str) -> None:
    """Bulk-copy selected embedding rows to decoded objects as float32 NumPy views."""
    if not requests:
        return
    objects, tensors = zip(*requests, strict=False)
    values = torch.stack(tensors).detach().to(device="cpu", dtype=torch.float32).numpy()
    for obj, value in zip(objects, values, strict=False):
        setattr(obj, attribute, value)


def _assign_vector_tensor(objects, values: torch.Tensor, attribute: str) -> None:
    """Bulk-copy an already stacked embedding tensor to decoded objects."""
    if not objects:
        return
    numpy_values = values.detach().to(device="cpu", dtype=torch.float32).numpy()
    for obj, value in zip(objects, numpy_values, strict=False):
        setattr(obj, attribute, value)


def _attach_entity_vectors(
    decoded: List[List[Any]],
    model_output: Any,
    config: Any,
    return_vectors: bool,
    return_label_vectors: bool,
) -> None:
    """Attach requested entity and label representations to final decoded spans."""
    if not return_vectors and not return_label_vectors:
        return
    if not any(decoded):
        return

    words_embedding = _model_output_tensor(model_output, "words_embedding")
    prompts_embedding = _model_output_tensor(model_output, "prompts_embedding")
    span_embeddings = _model_output_tensor(model_output, "span_embeddings")
    is_token_level = getattr(config, "span_mode", None) == "token_level"

    if return_vectors and is_token_level and words_embedding is None:
        raise RuntimeError("Token-level span vectors require words_embedding in the model output")
    if return_vectors and not is_token_level and span_embeddings is None:
        raise RuntimeError("Span vectors require span_embeddings in the model output")
    if return_label_vectors and prompts_embedding is None:
        raise RuntimeError("Label vectors require prompts_embedding in the model output")

    flattened_span_embeddings = None
    if return_vectors and not is_token_level:
        if span_embeddings.ndim == 4:
            flattened_span_embeddings = span_embeddings.flatten(1, 2)
        elif span_embeddings.ndim == 3:
            flattened_span_embeddings = span_embeddings
        else:
            raise RuntimeError(
                "span_embeddings must have shape [batch, spans, hidden] or [batch, words, widths, hidden]"
            )

    vector_objects = []
    vector_batch_indices = []
    vector_span_indices = []
    vector_starts = []
    vector_ends = []
    label_objects = []
    label_batch_indices = []
    label_class_indices = []
    for batch_index, spans in enumerate(decoded):
        for span in spans:
            if return_vectors:
                if is_token_level:
                    if span.start < 0 or span.end < span.start or span.end >= words_embedding.size(1):
                        raise RuntimeError(f"Decoded span [{span.start}, {span.end}] is outside the word embeddings")
                    vector_starts.append(span.start)
                    vector_ends.append(span.end)
                else:
                    span_index = getattr(span, "span_index", None)
                    if span_index is None:
                        raise RuntimeError("Decoded span is missing its model span index")
                    vector_span_indices.append(span_index)
                vector_objects.append(span)
                vector_batch_indices.append(batch_index)

            if return_label_vectors:
                class_index = getattr(span, "class_index", None)
                if class_index is None:
                    raise RuntimeError("Decoded span is missing its model class index")
                label_objects.append(span)
                label_batch_indices.append(batch_index)
                label_class_indices.append(class_index)

    if vector_objects:
        vector_batches = torch.tensor(
            vector_batch_indices,
            dtype=torch.long,
            device=words_embedding.device if is_token_level else span_embeddings.device,
        )
        if is_token_level:
            starts = torch.tensor(vector_starts, dtype=torch.long, device=words_embedding.device)
            ends = torch.tensor(vector_ends, dtype=torch.long, device=words_embedding.device)
            prefix = words_embedding.cumsum(dim=1, dtype=torch.float32)
            prefix = torch.cat((torch.zeros_like(prefix[:, :1]), prefix), dim=1)
            vector_values = prefix[vector_batches, ends + 1] - prefix[vector_batches, starts]
            vector_values = vector_values / (ends - starts + 1).unsqueeze(-1)
        else:
            span_indices = torch.tensor(vector_span_indices, dtype=torch.long, device=span_embeddings.device)
            vector_values = flattened_span_embeddings[vector_batches, span_indices]
        _assign_vector_tensor(vector_objects, vector_values, "vector")

    if label_objects:
        label_batches = torch.tensor(label_batch_indices, dtype=torch.long, device=prompts_embedding.device)
        label_indices = torch.tensor(label_class_indices, dtype=torch.long, device=prompts_embedding.device)
        _assign_vector_tensor(label_objects, prompts_embedding[label_batches, label_indices], "label_vector")


def _attach_relation_vectors(
    decoded_relations: List[List[Any]],
    model_output: Any,
    return_vectors: bool,
    return_label_vectors: bool,
) -> None:
    """Attach scorer-side representations to final decoded relations."""
    if not return_vectors and not return_label_vectors:
        return
    if not any(decoded_relations):
        return

    relation_embeddings = _model_output_tensor(model_output, "relation_embeddings")
    relation_head_embeddings = _model_output_tensor(model_output, "relation_head_embeddings")
    relation_tail_embeddings = _model_output_tensor(model_output, "relation_tail_embeddings")
    relation_prompts = _model_output_tensor(model_output, "rel_prompts_embedding")

    if (
        return_vectors
        and relation_embeddings is None
        and (relation_head_embeddings is None or relation_tail_embeddings is None)
    ):
        raise RuntimeError("Relation vectors require relation representations in the model output")
    if return_label_vectors and relation_prompts is None:
        raise RuntimeError("Relation label vectors require rel_prompts_embedding in the model output")

    vector_requests = []
    head_requests = []
    tail_requests = []
    label_requests = []
    for batch_index, relations in enumerate(decoded_relations):
        for relation in relations:
            pair_index = getattr(relation, "pair_index", None)
            class_index = getattr(relation, "class_index", None)
            if return_vectors and pair_index is None:
                raise RuntimeError("Decoded relation is missing its model pair index")

            if return_vectors:
                if relation_embeddings is not None:
                    vector_requests.append((relation, relation_embeddings[batch_index, pair_index]))
                else:
                    head_requests.append((relation, relation_head_embeddings[batch_index, pair_index]))
                    tail_requests.append((relation, relation_tail_embeddings[batch_index, pair_index]))

            if return_label_vectors:
                if class_index is None:
                    raise RuntimeError("Decoded relation is missing its model class index")
                label_requests.append((relation, relation_prompts[batch_index, class_index]))

    _assign_vector_rows(vector_requests, "vector")
    _assign_vector_rows(head_requests, "head_relation_vector")
    _assign_vector_rows(tail_requests, "tail_relation_vector")
    _assign_vector_rows(label_requests, "label_vector")


def _get_trainer_classes():
    """Lazily import Trainer/TrainingArguments.

    transformers.Trainer triggers a torch.distributed import that deadlocks on
    macOS ARM when multiple OpenMP runtimes are present -- only load it when
    train_model()/create_training_args() are actually called.
    """
    from .training import Trainer, TrainingArguments  # noqa: PLC0415

    return Trainer, TrainingArguments


if TYPE_CHECKING:
    # Only for static analysis / IDEs -- see _get_trainer_classes for why this
    # isn't a real top-level import.
    from .training import Trainer, TrainingArguments


logger = logging.getLogger(__name__)


class BaseGLiNER(ABC, nn.Module, PyTorchModelHubMixin):
    config_class: type = None
    model_class: type = None
    data_processor_class: type = None
    data_collator_class: type = None
    decoder_class: type = None
    # Whether a calibration head (gliner/modeling/calibrator.py) can be attached.
    supports_calibrator: bool = True

    def __init__(
        self,
        config: BaseGLiNERConfig,
        model: BaseModel | BaseRuntimeModel | None = None,
        tokenizer: BaseModel | None = None,
        data_processor: BaseProcessor | None = None,
        backbone_from_pretrained: bool | None = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        **kwargs,
    ):
        """Initialize a BaseGLiNER model.

        Args:
            config: Model configuration object.
            model: Pre-initialized model instance. If None, creates a new model.
            tokenizer: Pre-initialized tokenizer. If None, creates a new tokenizer.
            data_processor: Pre-initialized data processor. If None, creates a new processor.
            backbone_from_pretrained: Whether to load the backbone from pretrained weights.
            cache_dir: Directory for caching downloaded models.
            local_files_only: Only load local or cached files.
            **kwargs: Additional keyword arguments passed to model creation.
        """
        super().__init__()
        self.config = config

        if model is not None:
            self.model = model
        else:
            self.model = self._create_model(
                config, backbone_from_pretrained, cache_dir, local_files_only=local_files_only, **kwargs
            )

        if data_processor is not None:
            self.data_processor = data_processor
        else:
            self.data_processor = self._create_data_processor(
                config, cache_dir, tokenizer, local_files_only=local_files_only, **kwargs
            )

        if isinstance(self.model, BaseRuntimeModel):
            self.runtime = self.model.runtime_name
            self.runtime_model = True
        else:
            self.runtime = "torch"
            self.runtime_model = False
        # Backwards-compatible public state. Internal control flow must use
        # ``runtime_model`` because OpenVINO has the same host-input behavior.
        self.onnx_model = self.runtime == "onnxruntime"

        self.decoder = self.decoder_class(config)

        self._keys_to_ignore_on_save = None
        self._inference_packing_config: InferencePackingConfig | None = None

        self._calibrator_hook = None
        self.calibrator_enabled = True
        if getattr(config, "use_calibrator", False):
            if self.runtime_model:
                warnings.warn(
                    "This model has a calibration head, but it is not applied with the "
                    f"'{self.runtime}' runtime; scores are uncalibrated.",
                    stacklevel=2,
                )
            elif self.supports_calibrator:
                self._attach_calibrator(build_calibrator(config))

    # ------------------------------------------------------------------
    # Calibration head
    # ------------------------------------------------------------------

    def _core_model(self) -> nn.Module:
        """The underlying model, looking through torch.compile wrappers."""
        return getattr(self.model, "_orig_mod", self.model)

    @property
    def calibrator(self) -> GLiNERCalibrator | None:
        """The attached calibration head, or None."""
        if self.runtime_model:
            return None
        return getattr(self._core_model(), "calibrator", None)

    def add_calibrator(
        self,
        word_dim: int | None = None,
        label_dim: int | None = None,
        **calibrator_kwargs: Any,
    ) -> GLiNERCalibrator:
        """Attach a fresh calibration head and record it in the config.

        The head starts as the identity (beta = 1, bias = 0); fit it with
        ``gliner.calibration.fit_calibrator`` or ``scripts/calibrate.py --method head``.

        Args:
            word_dim: Size of ``words_embedding``. Defaults to ``config.hidden_size``.
            label_dim: Size of ``prompts_embedding``. Defaults to ``config.hidden_size``.
            **calibrator_kwargs: Overrides for ``calibrator_*`` config fields, e.g.
                ``hidden_size=256``, ``beta_max=5.0``, ``use_bias=True``,
                ``candidate_threshold=0.01``.

        Returns:
            The new calibrator module.
        """
        if self.runtime_model:
            raise RuntimeError("A calibration head can only be attached to a PyTorch-backed model.")
        if not self.supports_calibrator:
            raise NotImplementedError(f"{type(self).__name__} does not support a calibration head.")
        for key, value in calibrator_kwargs.items():
            attr = f"calibrator_{key}"
            if not hasattr(self.config, attr):
                raise TypeError(f"Unknown calibrator option '{key}'")
            setattr(self.config, attr, value)
        self.config.calibrator_word_dim = word_dim or self.config.calibrator_word_dim or self.config.hidden_size
        self.config.calibrator_label_dim = label_dim or self.config.calibrator_label_dim or self.config.hidden_size
        self.config.calibrator_mode = self.config.calibrator_mode or calibrator_mode(self.config)
        self.config.use_calibrator = True

        reference = next(self._core_model().parameters())
        calibrator = build_calibrator(self.config).to(device=reference.device)
        self._attach_calibrator(calibrator)
        return calibrator

    def remove_calibrator(self) -> None:
        """Detach the calibration head and mark the config as uncalibrated."""
        core = self._core_model()
        if hasattr(core, "calibrator"):
            del core.calibrator
        if self._calibrator_hook is not None:
            self._calibrator_hook.remove()
            self._calibrator_hook = None
        self.config.use_calibrator = False

    def _attach_calibrator(self, calibrator: GLiNERCalibrator) -> None:
        # Registered as a child of the core model so save_pretrained / from_pretrained carry it.
        self._core_model().calibrator = calibrator
        if self._calibrator_hook is None:
            # A forward hook covers every inference path that calls self.model(...).
            self._calibrator_hook = self._core_model().register_forward_hook(self._calibrator_forward_hook)

    def _calibrator_forward_hook(self, module: nn.Module, args: Any, output: Any) -> Any:
        calibrator = getattr(module, "calibrator", None)
        if calibrator is None or not self.calibrator_enabled or module.training:
            return None
        # Training / loss computation (labels given) always sees raw logits.
        if getattr(output, "loss", None) is not None or not hasattr(output, "logits"):
            return None
        return apply_calibrator(calibrator, output)

    @contextmanager
    def calibrator_disabled(self):
        """Context manager that temporarily returns uncalibrated logits."""
        previous = self.calibrator_enabled
        self.calibrator_enabled = False
        try:
            yield self
        finally:
            self.calibrator_enabled = previous

    @abstractmethod
    def _create_model(self, config, backbone_from_pretrained, cache_dir, **kwargs):
        """
        Create model instance. Must be implemented by child classes.

        Returns:
            Model instance
        """
        pass

    @abstractmethod
    def _create_data_processor(self, config, cache_dir, tokenizer=None, **kwargs):
        """
        Create data processor instance. Must be implemented by child classes.

        Returns:
            Data processor instance
        """
        pass

    @abstractmethod
    def resize_embeddings(self):
        pass

    @abstractmethod
    def inference(self):
        pass

    @abstractmethod
    def evaluate(self):
        pass

    def forward(self, *args, **kwargs):
        """Forward pass through the model.

        Args:
            *args: Positional arguments passed to the model.
            **kwargs: Keyword arguments passed to the model.

        Returns:
            Model output from the forward pass.
        """
        output = self.model(*args, **kwargs)
        return output

    @property
    def device(self):
        """Get the device where the model is located.

        Returns:
            Torch device object (CPU or CUDA).
        """
        if self.is_runtime_model:
            return self.model.device
        device = next(self.model.parameters()).device
        return device

    @property
    def is_runtime_model(self) -> bool:
        """Whether inference is delegated to ONNX Runtime or OpenVINO.

        The legacy fallback keeps lightweight subclasses and integrations that
        set only ``onnx_model`` working during the namespace migration.
        """
        return bool(getattr(self, "runtime_model", False) or getattr(self, "onnx_model", False))

    def configure_inference_packing(self, config: InferencePackingConfig | None) -> None:
        """Configure default packing behavior for inference calls.

        Passing ``None`` disables packing by default. Individual inference
        methods accept a ``packing_config`` argument to override this setting
        on a per-call basis.

        Args:
            config: Inference packing configuration or None to disable packing.
        """
        self._inference_packing_config = config

    def compile(self):
        """Compile the model using torch.compile for optimization.

        Uses ``dynamic=True`` to generate shape-generic kernels, which avoids
        recompilation on variable-length NER inputs. Also enables
        ``capture_scalar_outputs`` to trace through data-dependent shape
        operations (e.g., computing max number of entity types per batch).

        Best combined with ``quantize()`` for maximum throughput (~1.9x over fp32).

        FlashDeBERTa versions that register their attention kernels as
        ``torch.library`` custom ops (``flashdeberta.ops.library``) are compiled
        together with the rest of the model. Older versions cannot be traced, so
        their encoder forward is wrapped with ``torch.compiler.disable`` and the
        rest of the model (span representation, scoring, etc.) is still compiled.
        """
        if self.is_runtime_model:
            raise RuntimeError(
                "torch.compile is only available for PyTorch-backed models; "
                "configure optimization through the selected external runtime instead."
            )

        torch._dynamo.config.capture_scalar_outputs = True

        flashdeberta_compilable = is_module_available("flashdeberta") and is_module_available(
            "flashdeberta.ops.library"
        )
        if not flashdeberta_compilable:
            try:
                bert_layer = self.model.token_rep_layer.bert_layer
                encoder = bert_layer.model
                # Look through wrappers such as PolyLoRA (``base_model``).
                encoder = getattr(encoder, "base_model", encoder)
                if encoder.__class__.__name__ == "FlashDebertaV2Model":
                    bert_layer.forward = torch.compiler.disable(bert_layer.forward)
            except AttributeError:
                pass  # non-standard architecture, skip

        self.model = torch.compile(self.model, dynamic=True)

    # Decoding metadata the collators add to a batch. The model forward never reads it,
    # and keeping it out of the call keeps it out of torch.compile guards: per-request
    # label sets turn ``id_to_classes`` from a dict into a list of dicts, which aborts the
    # process in torch 2.10's guard check instead of recompiling.
    _DECODE_ONLY_KEYS = frozenset(
        {"tokens", "entities", "id_to_classes", "relations", "rel_id_to_classes", "rel_class_to_ids"}
    )

    def _forward_inputs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """The entries of a collated batch that the model forward takes."""
        if self.is_runtime_model:
            return self._runtime_inputs(batch, self.model.input_names)
        return {key: value for key, value in batch.items() if key not in self._DECODE_ONLY_KEYS}

    def _runtime_inputs(self, batch: Dict[str, Any], input_names: List[str]) -> Dict[str, Any]:
        """The batch entries an exported graph takes, adding ``prompts_mask`` when the graph declares it."""
        inputs = dict(batch)
        if "prompts_mask" in input_names and "prompts_mask" not in inputs:
            inputs["prompts_mask"] = extract_prompts_mask(
                batch["input_ids"], batch["attention_mask"], self.config.class_token_index
            )
        return inputs

    _supports_static_shapes = False

    _PRECISION_ALIASES = {"fp16", "float16", "half", "bf16", "bfloat16"}

    _DTYPE_MAP = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }

    # Variants the loader knows how to *download* selectively. The default
    # (fp32) is represented as `variant=None` and matches the canonical
    # ``model.safetensors`` filename. fp16/bf16 map to the transformers
    # convention ``model.{variant}.safetensors``.
    _VARIANT_TO_DTYPE = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    _VARIANT_ALIASES = {
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
    }

    _RUNTIME_ALIASES = {
        "torch": "torch",
        "pytorch": "torch",
        "onnx": "onnxruntime",
        "ort": "onnxruntime",
        "onnxruntime": "onnxruntime",
        "ov": "openvino",
        "openvino": "openvino",
    }

    @classmethod
    def _normalize_runtime(cls, runtime: str | None, load_onnx_model: bool = False) -> str:
        """Resolve the canonical inference runtime, including legacy ONNX arguments."""
        if runtime is None:
            return "onnxruntime" if load_onnx_model else "torch"
        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be str or None, got {type(runtime).__name__}")

        key = runtime.lower()
        if key not in cls._RUNTIME_ALIASES:
            raise ValueError(
                f"Unknown runtime {runtime!r}. Supported runtimes are 'torch', 'onnxruntime', and 'openvino'."
            )

        normalized = cls._RUNTIME_ALIASES[key]
        if load_onnx_model and normalized != "onnxruntime":
            raise ValueError(
                "load_onnx_model=True conflicts with "
                f"runtime={runtime!r}; use runtime='onnxruntime' or remove the legacy argument."
            )
        return normalized

    @staticmethod
    def _validate_runtime_only_options(
        runtime: str,
        *,
        variant,
        dtype,
        quantize,
        compile_torch_model: bool,
        low_cpu_mem_usage: bool,
    ) -> None:
        """Reject PyTorch-only loading options for external runtime artifacts."""
        if runtime == "torch":
            return

        incompatible = []
        if variant is not None:
            incompatible.append("variant")
        if dtype is not None:
            incompatible.append("dtype")
        if quantize is not None:
            incompatible.append("quantize")
        if compile_torch_model:
            incompatible.append("compile_torch_model")
        if low_cpu_mem_usage:
            incompatible.append("low_cpu_mem_usage")
        if incompatible:
            joined = ", ".join(incompatible)
            raise ValueError(f"{joined} only apply to the PyTorch runtime; selected runtime={runtime!r}.")

    @staticmethod
    def _validate_runtime_architecture(config: BaseGLiNERConfig, runtime: str) -> None:
        """Reject architectures that cannot be represented by one exported graph."""
        if runtime == "torch":
            return

        is_streaming = isinstance(config, StreamingSpanConfig) or getattr(config, "model_type", None) == (
            "gliner_streaming_span"
        )
        has_generative_decoder = getattr(config, "labels_decoder", None) is not None
        if is_streaming or has_generative_decoder:
            architecture = "streaming" if is_streaming else "generative-decoder"
            raise NotImplementedError(f"The {runtime!r} runtime does not support {architecture} GLiNER architectures.")

    @classmethod
    def _normalize_variant(cls, variant) -> str | None:
        """Canonicalize a variant string to ``"fp16"``, ``"bf16"``, or ``None``.

        ``None`` selects the default (fp32) ``model.safetensors``. Anything
        else is canonicalized via :attr:`_VARIANT_ALIASES`. Unknown values —
        including ``"fp32"`` and integer dtypes — raise ``ValueError`` with a
        message pointing the caller at ``dtype=`` for in-memory casts.
        """
        if variant is None:
            return None
        if not isinstance(variant, str):
            raise TypeError(f"variant must be str or None, got {type(variant).__name__}")
        key = variant.lower()
        if key in {"fp32", "float32", "float"}:
            raise ValueError(
                "variant='fp32' is not a separate download — drop variant= to load the default `model.safetensors`."
            )
        if key not in cls._VARIANT_ALIASES:
            raise ValueError(
                f"Unknown variant {variant!r}. Supported: {sorted(set(cls._VARIANT_ALIASES))}. "
                f"For int8, use `quantize='int8'` (no separate download)."
            )
        return cls._VARIANT_ALIASES[key]

    @staticmethod
    def _variant_allow_patterns(variant: str) -> list:
        """Return ``snapshot_download(allow_patterns=...)`` for a variant.

        Includes the single-file variant safetensors, the sharded variant
        index, the actual sharded variant safetensors files, and the configs
        and tokenizer assets every load needs. The default
        ``model.safetensors`` and ``pytorch_model.bin`` are deliberately
        excluded so the caller pays I/O only for the requested variant.

        Sharded checkpoint convention (transformers-style):
            ``model-00001-of-NNNNN.{variant}.safetensors``
            ``model.{variant}.safetensors.index.json``
        """
        return [
            "*.json",
            "*.txt",
            "spiece.model",
            "sentencepiece.bpe.model",
            # Single-file variant.
            f"model.{variant}.safetensors",
            # Sharded variant: index file + per-shard files.
            f"model.{variant}.safetensors.index.json",
            f"model-*-of-*.{variant}.safetensors",
        ]

    @classmethod
    def _variant_available(
        cls,
        model_id: str,
        variant: str,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
    ) -> bool | None:
        """Probe whether ``model.{variant}.safetensors`` is published.

        Resolution order (matches the ``transformers`` / ``huggingface_hub``
        idiom — cheapest checks first, no list-files round-trip):

        1. ``model_id`` is a local directory → ``Path.exists()``.
        2. The file is in the local HF cache for this repo+revision →
           ``try_to_load_from_cache``. Pure local lookup, no network.
        3. ``local_files_only=True`` → return ``None`` (uncertain) without
           hitting the network.
        4. ``hf_hub_download`` for the variant filename: success means the
           file exists (and is now cached, so the subsequent
           ``snapshot_download`` reuses it); ``EntryNotFoundError`` means
           the publisher hasn't uploaded a variant.

        Returns:
            ``True`` / ``False`` when known, or ``None`` when availability
            cannot be determined (offline + uncached, transient API failure,
            gated repo without auth). ``None`` is treated as "try the narrow
            download and let it fail loudly".
        """
        target = f"model.{variant}.safetensors"

        # 1. Local directory.
        model_dir = Path(model_id)
        if model_dir.exists() and model_dir.is_dir():
            return (model_dir / target).exists()

        # 2. Already cached for this repo+revision? Pure local — no network.
        # try_to_load_from_cache validates the repo_id format; an
        # HFValidationError here means the input isn't a valid repo_id at
        # all (e.g. a non-existent local path), so treat as uncertain.
        # ``cache_dir`` must match what ``snapshot_download`` will use, or the
        # probe and the actual download diverge (and we'd download the variant
        # twice).
        try:
            cached = try_to_load_from_cache(repo_id=model_id, filename=target, revision=revision, cache_dir=cache_dir)
        except Exception:
            return None
        if isinstance(cached, str):
            return True

        # 3. Offline mode: can't probe further.
        if local_files_only:
            return None

        # 4. Try-and-recover via hf_hub_download. Success caches the file so
        # the subsequent snapshot_download reuses it (no double download).
        # cache_dir must propagate so the probe and snapshot_download share
        # the same store.
        try:
            hf_hub_download(
                repo_id=model_id,
                filename=target,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
            )
            return True
        except EntryNotFoundError:
            return False
        except Exception:
            # Auth / network / repo-not-found / gated — surface as uncertain
            # and let the subsequent download path produce the canonical error.
            return None

    @classmethod
    def _resolve_variant(
        cls,
        model_id: str,
        variant: str | None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
    ) -> str | None:
        """Probe for variant availability; warn and fall back to ``None`` if missing.

        When the publisher has uploaded ``model.{variant}.safetensors`` this
        returns ``variant`` unchanged so the caller proceeds with the narrow
        download (the I/O win). When the file is definitively absent, this
        returns ``None`` and emits a ``UserWarning`` — the caller should fall
        back to the default fp32 file plus an in-memory cast (via ``dtype=``).
        Uncertain probes (``available is None``) pass through unchanged so
        the narrow download is attempted.
        """
        if variant is None:
            return None
        available = cls._variant_available(
            model_id,
            variant,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        if available is False:
            # TODO(strict-variant): once half-precision variant files have been
            # published for the flagship GLiNER models on the Hub, flip this
            # branch to raise ``EntryNotFoundError`` (or a wrapped equivalent)
            # instead of warning + falling back. That matches
            # ``transformers.PreTrainedModel.from_pretrained(variant=...)``,
            # which is strict — explicit > implicit. The soft-fallback was a
            # transitional choice taken because, at PR-merge time, no GLiNER
            # repo on the Hub shipped a variant file, so a strict surface
            # would have been broken-on-arrival for every caller.
            warnings.warn(
                f"variant={variant!r} requested but 'model.{variant}.safetensors' is not "
                f"published in {model_id!r}. Falling back to the default fp32 file with "
                f"dtype={variant!r} cast on read — bytes-on-the-wire are not reduced. To "
                f"silence this, ask the publisher to upload the variant or pass variant=None.",
                UserWarning,
                stacklevel=3,
            )
            return None
        return variant

    @classmethod
    def _resolve_model_file(cls, model_dir: Path, variant: str | None) -> tuple:
        """Pick the model file on disk, with graceful fallback if variant is missing.

        Returns ``(model_file: Path, effective_variant: Optional[str])``.
        ``effective_variant`` is ``None`` when we fell back from a requested
        variant to the fp32 file — the caller already has ``torch_dtype`` set
        from the variant, so cast-on-read still produces the right precision.

        Raises:
            FileNotFoundError: if no usable model file exists.
        """
        if variant is not None:
            variant_file = model_dir / f"model.{variant}.safetensors"
            if variant_file.exists():
                return variant_file, variant
            # Variant requested but missing — try fp32 fallback alongside.
            fallback = model_dir / "model.safetensors"
            if not fallback.exists():
                fallback = model_dir / "pytorch_model.bin"
            if fallback.exists():
                warnings.warn(
                    f"Variant file 'model.{variant}.safetensors' not found in {model_dir}; "
                    f"loading '{fallback.name}' and casting to {variant} on read.",
                    UserWarning,
                    stacklevel=3,
                )
                return fallback, None
            raise FileNotFoundError(
                f"Neither 'model.{variant}.safetensors' nor 'model.safetensors' "
                f"nor 'pytorch_model.bin' found in {model_dir}."
            )
        # No variant requested — original behavior.
        model_file = model_dir / "model.safetensors"
        if not model_file.exists():
            model_file = model_dir / "pytorch_model.bin"
        if not model_file.exists():
            raise FileNotFoundError(f"No model file found in {model_dir}")
        return model_file, None

    @classmethod
    def _parse_dtype(cls, dtype) -> torch.dtype | None:
        if dtype is None:
            return None
        if isinstance(dtype, torch.dtype):
            resolved = dtype
        elif isinstance(dtype, str):
            key = dtype.lower()
            if key not in cls._DTYPE_MAP:
                raise ValueError(f"Unknown dtype {dtype!r}. Supported: {sorted(cls._DTYPE_MAP.keys())}")
            resolved = cls._DTYPE_MAP[key]
        else:
            raise TypeError(f"dtype must be str or torch.dtype, got {type(dtype).__name__}")
        # ``instance.model.to(dtype)`` only accepts floating-point/complex dtypes;
        # reject e.g. torch.int8 / torch.bool up front with a clearer error than
        # the one PyTorch raises deep in the load path.
        if not resolved.is_floating_point:
            raise ValueError(
                f"dtype must be a floating-point dtype (e.g. torch.bfloat16, torch.float16, "
                f"torch.float32), got {resolved}. For int8 quantization use `quantize='int8'`."
            )
        return resolved

    def quantize(self, dtype: str = "int8") -> None:
        """Apply int8 or fp8 quantization to the model.

        Only ``"int8"`` and ``"fp8"`` are accepted; for precision changes (fp16/bf16), use
        ``dtype=`` on :meth:`GLiNER.from_pretrained` or ``model.to(torch_dtype)``
        — those are downcasts, not quantization, and were removed from this API.

        Args:
            dtype: ``"int8"`` or ``"fp8"``.

                ``"int8"``: on CPU, uses PyTorch's built-in dynamic
                quantization with FBGEMM int8 kernels (~1.6x speedup). On GPU,
                uses ``torchao`` int8 weight-only quantization (~50% memory
                reduction, no speed gain; requires the ``torchao`` package).
                Stock DeBERTa-based models lose accuracy with int8; use this
                with models fine-tuned with quantization-aware training (QAT).

                ``"fp8"``: rowwise-scaled FP8 linear layers in the encoder(s) via
                ``torchao``, plus FP8 Q·Kᵀ attention when the encoder is FlashDeBERTa.
                Needs a GPU with FP8 tensor cores (compute capability 8.9+) and is
                meant to run under :meth:`compile`. Works on PolyLoRA-wrapped
                encoders: the base layers are converted, the adapters are not.

        Raises:
            RuntimeError: If the model is an ONNX model (use ONNX quantization instead).
            ValueError: If *dtype* is not ``"int8"``. Precision aliases (fp16/bf16) raise
                with a migration message pointing at ``dtype=`` / ``model.to(...)``.
            ImportError: If ``torchao`` is not installed and int8 on GPU is requested.

        Examples:
            >>> model = GLiNER.from_pretrained("urchade/gliner_small-v2.1", map_location="cuda")
            >>> model.quantize("int8")  # int8 (torchao on GPU, FBGEMM on CPU)
            >>> # For precision-only changes, prefer:
            >>> model = GLiNER.from_pretrained("urchade/gliner_small-v2.1", dtype="bf16")
        """
        if self.is_runtime_model:
            raise RuntimeError(
                "Cannot apply PyTorch quantization to an ONNX/OpenVINO runtime-backed model. "
                "Quantize the exported artifact with tooling for the selected runtime."
            )

        if not isinstance(dtype, str):
            raise TypeError(
                f"`quantize()` expects a string ('int8' or 'fp8'), "
                f"got {type(dtype).__name__}. For precision changes use `dtype=` "
                f"on `GLiNER.from_pretrained` or `model.to(torch_dtype)`."
            )

        dtype_lower = dtype.lower()
        if dtype_lower in self._PRECISION_ALIASES:
            torch_name = "bfloat16" if dtype_lower in {"bf16", "bfloat16"} else "float16"
            raise ValueError(
                f"`quantize({dtype!r})` is no longer supported — these values were precision "
                f"downcasts, not quantization. Use `GLiNER.from_pretrained(..., dtype={dtype!r})` "
                f"for an efficient load, or `model.to(torch.{torch_name})` post-load. "
                f"`quantize('int8')` and `quantize('fp8')` are the supported values."
            )
        if dtype_lower == "fp8":
            self._apply_fp8_quantization()
            return
        if dtype_lower != "int8":
            raise ValueError(
                f"Unknown quantize dtype {dtype!r}. Only 'int8' and 'fp8' are supported; "
                f"use `dtype=` on `GLiNER.from_pretrained` for precision changes."
            )
        self._apply_int8_quantization()

    _FP8_SKIP_MARKERS = ("lora_A", "lora_B", "lora_embedding", "lora_magnitude")

    @classmethod
    def _fp8_module_filter(cls, module: nn.Module, fqn: str) -> bool:
        """Linear layers with FP8-friendly sizes; no LoRA adapter matrices."""
        if not isinstance(module, nn.Linear):
            return False
        if any(marker in fqn for marker in cls._FP8_SKIP_MARKERS):
            return False
        return module.in_features % 16 == 0 and module.out_features % 16 == 0

    def _apply_fp8_quantization(self) -> None:
        """Quantize the encoder(s) for FP8 inference.

        Linear layers use torchao rowwise-scaled FP8 (per-token activation and
        per-channel weight scales). FlashDeBERTa encoders also run Q·Kᵀ in FP8.
        Heads stay in high precision. Under PolyLoRA the base layer of every
        multi-LoRA linear is converted and the adapters stay as they are.
        """
        if self.device.type != "cuda":
            raise RuntimeError("fp8 quantization requires a CUDA device.")
        if torch.cuda.get_device_capability(self.device) < (8, 9):
            raise RuntimeError("fp8 quantization requires a GPU with compute capability 8.9+ (Ada, Hopper or newer).")
        if not is_module_available("torchao"):
            raise ImportError("fp8 quantization requires the 'torchao' package. Install it with: pip install torchao")
        from torchao.quantization import PerRow, Float8DynamicActivationFloat8WeightConfig, quantize_  # noqa: PLC0415

        encoders = {
            name: module
            for name, module in self._get_freezable_components().items()
            if name in {"text_encoder", "labels_encoder"}
        }
        if not encoders:
            raise RuntimeError("fp8 quantization needs a transformer encoder; none was found on this model.")

        # Padded tokens can be all zeros: a lower bound on the activation amax keeps
        # their rowwise scale finite instead of 0 / 0.
        config = Float8DynamicActivationFloat8WeightConfig(
            granularity=PerRow(), activation_value_lb=1e-12, set_inductor_config=False
        )
        for name, encoder in encoders.items():
            quantize_(encoder, config, filter_fn=self._fp8_module_filter)
            logger.info("Applied fp8 rowwise quantization to %s linear layers via torchao.", name)

            if is_module_available("flashdeberta"):
                from flashdeberta import FlashDisentangledSelfAttention  # noqa: PLC0415
                from flashdeberta.quantization import set_attention_precision  # noqa: PLC0415

                if any(isinstance(m, FlashDisentangledSelfAttention) for m in encoder.modules()):
                    set_attention_precision(encoder, "fp8_qk")
                    logger.info("Enabled fp8 Q·Kᵀ attention in the FlashDeBERTa %s.", name)

    def _apply_int8_quantization(self) -> None:
        """Apply int8 quantization using the best backend for the current device.

        - **CPU**: Uses ``torch.ao.quantization.quantize_dynamic`` with FBGEMM
          int8 kernels.  ~1.6x faster than fp32, no extra dependencies.
        - **GPU**: Uses ``torchao.quantize_`` with ``Int8WeightOnlyConfig``.
          Requires the ``torchao`` package.
        """
        if self.device.type == "cpu":
            self.model = torch.ao.quantization.quantize_dynamic(self.model, {nn.Linear}, dtype=torch.qint8)
            logger.info("Applied int8 dynamic quantization to all nn.Linear layers (CPU).")
        else:
            if is_module_available("torchao"):
                import torchao  # noqa: PLC0415
                from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415
            else:
                raise ImportError(
                    "int8 quantization on GPU requires the 'torchao' package. Install it with: pip install torchao"
                ) from None

            torchao.quantize_(self.model, Int8WeightOnlyConfig())
            logger.info("Applied int8 weight-only quantization via torchao (GPU).")

    def _get_special_tokens(self):
        """Get special tokens to add to tokenizer.

        Can be overridden by child classes.

        Returns:
            List of special tokens
        """
        tokens = ["[FLERT]", self.config.ent_token, self.config.sep_token]
        return tokens

    def prepare_state_dict(self, state_dict):
        """Prepare state dict for saving, handling torch.compile artifacts.

        Args:
            state_dict: Original state dictionary from the model.

        Returns:
            Cleaned state dictionary with torch.compile prefixes removed.
        """
        new_state_dict = {}
        for key, tensor in state_dict.items():
            _key = re.sub(r"_orig_mod\.", "", key)
            new_state_dict[_key] = tensor
        return new_state_dict

    @staticmethod
    def _prepare_safetensors_state_dict(state_dict):
        """Make a state dict safe to serialize without duplicating tied weights.

        ``safetensors.torch.save_model`` handles exact parameter aliases, but it
        rejects tensors that cover only part of their backing storage. CUDA RNN
        flattening can leave LSTM parameters in exactly that form after the
        first forward pass. This helper preserves exact aliases as metadata and
        clones only tensors whose storage layout cannot be saved directly.

        Returns:
            A tuple of ``(tensors, metadata)`` suitable for ``save_file``.
        """
        tensors = {}
        metadata = {}
        aliases = {}
        retained_storages = set()

        for name, tensor in state_dict.items():
            if not torch.is_tensor(tensor):
                raise TypeError(f"State dict entry {name!r} is not a tensor: {type(tensor).__name__}")

            storage_key = None
            alias_key = None
            if tensor.device.type != "meta" and tensor.layout == torch.strided and tensor.numel() > 0:
                storage = tensor.untyped_storage()
                storage_key = (tensor.device, storage.data_ptr(), storage.nbytes())
                alias_key = (
                    *storage_key,
                    tensor.data_ptr(),
                    tensor.storage_offset(),
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    tensor.dtype,
                )

            kept_name = aliases.get(alias_key) if alias_key is not None else None
            if kept_name is not None:
                metadata[name] = kept_name
                continue
            if alias_key is not None:
                aliases[alias_key] = name

            must_clone = not tensor.is_contiguous()
            if storage_key is not None:
                storage = tensor.untyped_storage()
                covers_storage = (
                    tensor.data_ptr() == storage.data_ptr()
                    and tensor.numel() * tensor.element_size() == storage.nbytes()
                )
                must_clone = must_clone or not covers_storage or storage_key in retained_storages
                if not must_clone:
                    retained_storages.add(storage_key)

            tensor_to_save = tensor
            if must_clone:
                tensor_to_save = tensor.detach().clone(memory_format=torch.contiguous_format)

            tensors[name] = tensor_to_save

        return tensors, metadata

    def save_pretrained(
        self,
        save_directory: str | Path,
        *,
        config: BaseGLiNERConfig | None = None,
        repo_id: str | None = None,
        push_to_hub: bool = False,
        safe_serialization: bool = False,
        **push_to_hub_kwargs,
    ) -> str | None:
        """Save model weights and configuration to local directory.

        Args:
            save_directory: Path to directory for saving.
            config: Model configuration. Uses self.config if None.
            repo_id: Repository ID for hub upload.
            push_to_hub: Whether to push to HuggingFace Hub.
            safe_serialization: Whether to use safetensors format.
            **push_to_hub_kwargs: Additional arguments for push_to_hub.

        Returns:
            Repository URL if pushed to hub, None otherwise.
        """
        if self.is_runtime_model:
            raise RuntimeError(
                "save_pretrained() is only available for PyTorch-backed models. "
                "Copy the runtime artifact, GLiNER config, and tokenizer files together instead."
            )

        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        if safe_serialization:
            # Saving the original module avoids leaking torch.compile's
            # ``_orig_mod.`` prefix into checkpoint keys.
            model_to_save = getattr(self.model, "_orig_mod", self.model)
            model_state_dict = self.prepare_state_dict(model_to_save.state_dict())
            model_state_dict, metadata = self._prepare_safetensors_state_dict(model_state_dict)
            save_file(
                model_state_dict,
                save_directory / "model.safetensors",
                metadata=metadata or None,
            )
        else:
            model_state_dict = self.prepare_state_dict(self.model.state_dict())
            torch.save(model_state_dict, save_directory / "pytorch_model.bin")

        # Save config
        if config is None:
            config = self.config
        if config is not None:
            config.to_json_file(save_directory / "gliner_config.json")

        # Save tokenizer
        self.data_processor.transformer_tokenizer.save_pretrained(save_directory)
        for name in ("labels_tokenizer", "decoder_tokenizer"):
            auxiliary_tokenizer = getattr(self.data_processor, name, None)
            if auxiliary_tokenizer is not None:
                auxiliary_tokenizer.save_pretrained(save_directory / name)

        # Push to hub if requested
        if push_to_hub:
            kwargs = push_to_hub_kwargs.copy()
            if config is not None:
                kwargs["config"] = config
            if repo_id is None:
                repo_id = save_directory.name
            return self.push_to_hub(repo_id=repo_id, **kwargs)

        return None

    @classmethod
    def _load_config(cls, config_file: Path, **config_overrides) -> object:
        """
        Load configuration from file with optional overrides.

        Args:
            config_file: Path to config file
            **config_overrides: Config parameters to override

        Returns:
            Config instance
        """
        with open(config_file) as f:
            config_dict = json.load(f)

        config_dict.pop("model_type", None)

        # Apply overrides
        for key, value in config_overrides.items():
            if value is not None:
                config_dict[key] = value

        # Use specific config class if defined, otherwise auto-detect
        if cls.config_class is not None:
            config = cls.config_class(**config_dict)
        else:
            config = GLiNERConfig(**config_dict)

        return config

    @staticmethod
    def _set_tokenizer_spec_tokens(tokenizer):
        # Opt in to bos/eos only when the tokenizer actually defines them
        # (spm-based models where transformers v5 stopped adding them, #324).
        # Never assign False: on transformers>=5 every tokenizer exposes
        # add_bos_token/add_eos_token, and assigning them rebuilds the backend
        # post-processor — for cls/sep-style tokenizers (ModernBERT etc.),
        # whose bos/eos ids are None, that strips [CLS]/[SEP] and silently
        # degrades predictions to near-zero scores.
        if hasattr(tokenizer, "add_bos_token") and tokenizer.bos_token_id is not None:
            tokenizer.add_bos_token = True
        if hasattr(tokenizer, "add_eos_token") and tokenizer.eos_token_id is not None:
            tokenizer.add_eos_token = True
        return tokenizer

    @classmethod
    def _get_tokenizer_source(cls, config: GLiNERConfig) -> str:
        """Return the model identifier used to initialize the input tokenizer."""
        return config.model_name

    @classmethod
    def _load_tokenizer(
        cls,
        config: GLiNERConfig,
        model_dir: Path,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ):
        """
        Load tokenizer from directory.

        Args:
            config: GLiNER config instance
            model_dir: Directory containing tokenizer files
            cache_dir: Cache directory for downloads
            local_files_only: Only use local files

        Returns:
            Tokenizer instance or None
        """
        tokenizer_config_path = model_dir / "tokenizer_config.json"

        if tokenizer_config_path.is_file():
            tokenizer = _get_auto_tokenizer().from_pretrained(
                model_dir, cache_dir=cache_dir, local_files_only=local_files_only
            )
        else:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                cls._get_tokenizer_source(config),
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )

        return cls._set_tokenizer_spec_tokens(tokenizer)

    @staticmethod
    def _materialize_meta_buffers(module: nn.Module) -> tuple:
        """Re-materialize non-persistent buffers left on meta after assign-load.

        Walks the module tree and replaces any buffer still on the meta device
        after a meta-init + ``load_state_dict(assign=True)`` sequence.

        Non-persistent buffers (registered with ``persistent=False``) are not
        in the saved state dict, so they survive as meta tensors after the
        load. This helper restores the ones we recognize:

        - ``position_ids`` — ``arange(0, max_pos).unsqueeze(0)`` (BERT/DeBERTa).
        - ``token_type_ids`` — ``zeros((1, max_pos))`` (BERT-family default).

        For *unrecognized* buffers (e.g. RoPE's ``inv_freq``, where the
        canonical value depends on a per-architecture ``base`` we can't
        recover from the buffer alone), this returns them in
        ``unrecognized`` so the caller can fall back to the standard load
        path rather than ship a model with broken inference.

        Returns ``(materialized: list[str], unrecognized: list[str])``.
        """
        materialized: list = []
        unrecognized: list = []
        for name, buf in list(module.named_buffers()):
            if not buf.is_meta:
                continue
            *parents, leaf = name.split(".")
            parent_mod = module
            for p in parents:
                parent_mod = getattr(parent_mod, p)
            if leaf == "position_ids":
                # Standard transformers convention: arange(0, max_pos).expand(1, -1)
                value = torch.arange(0, buf.shape[-1], dtype=buf.dtype).unsqueeze(0).contiguous()
                parent_mod.register_buffer(leaf, value, persistent=False)
                materialized.append(name)
            elif leaf == "token_type_ids":
                # BERT-family default: zeros, broadcast to (1, max_pos).
                value = torch.zeros(buf.shape, dtype=buf.dtype)
                parent_mod.register_buffer(leaf, value, persistent=False)
                materialized.append(name)
            else:
                # Unrecognized non-persistent buffer. We can't safely zero-fill
                # because the canonical value may be load-bearing (e.g. RoPE
                # ``inv_freq`` is computed from ``base ** (arange(0, dim, 2) / dim)``
                # and zeros would break attention). Surface to caller for fallback.
                unrecognized.append(name)
        return materialized, unrecognized

    @classmethod
    def _load_state_dict(
        cls,
        model_file: Path,
        map_location: str = "cpu",
        dtype: torch.dtype | None = None,
    ):
        """
        Load state dict from file.

        Args:
            model_file: Path to model file
            map_location: Device to map tensors to
            dtype: If set, floating-point tensors are cast to this dtype during
                loading so the state dict never fully materializes at the
                on-disk precision.

        Returns:
            State dict
        """
        if model_file.suffix == ".safetensors" or str(model_file).endswith(".safetensors"):
            state_dict = {}
            with safe_open(model_file, framework="pt", device=map_location) as f:
                metadata = f.metadata() or {}
                for key in f.keys():  # noqa: SIM118
                    tensor = f.get_tensor(key)
                    if dtype is not None and tensor.is_floating_point() and tensor.dtype != dtype:
                        tensor = tensor.to(dtype)
                    state_dict[key] = tensor

            # ``safetensors.torch.save_model`` stores every omitted shared
            # tensor as metadata[omitted_name] = saved_name. Recreate those
            # aliases so the existing PyTorch load paths, including strict and
            # meta-device loading, continue to receive a complete state dict.
            # Other metadata (for example {"format": "pt"}) is ignored because
            # its value is not a tensor name in the checkpoint.
            for omitted_name, saved_name in metadata.items():
                if omitted_name not in state_dict and saved_name in state_dict:
                    state_dict[omitted_name] = state_dict[saved_name]
        else:
            state_dict = torch.load(model_file, map_location=torch.device(map_location), weights_only=True)
            if dtype is not None:
                for k, v in state_dict.items():
                    if torch.is_tensor(v) and v.is_floating_point() and v.dtype != dtype:
                        state_dict[k] = v.to(dtype)
        return state_dict

    @classmethod
    def _download_model(
        cls,
        model_id: str,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        proxies: dict | None = None,
        resume_download: bool = False,
        token: str | bool | None = None,
        local_files_only: bool = False,
        variant: str | None = None,
    ) -> Path:
        """
        Download model from HuggingFace Hub or use local directory.

        Args:
            model_id: Model identifier or local path
            revision: Model revision
            cache_dir: Cache directory
            force_download: Force redownload
            proxies: Proxy configuration
            resume_download: Resume interrupted downloads
            token: HF token
            local_files_only: Only use local files
            variant: If set, restrict the download to ``model.{variant}.safetensors``
                (plus configs/tokenizer assets) via ``snapshot_download``'s
                ``allow_patterns``. Must be canonicalized via
                :meth:`_normalize_variant` by the caller.

        Returns:
            Path to model directory
        """
        model_dir = Path(model_id)

        if not model_dir.exists():
            allow_patterns = cls._variant_allow_patterns(variant) if variant else None
            model_dir = Path(
                snapshot_download(
                    repo_id=model_id,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                    allow_patterns=allow_patterns,
                )
            )

        return model_dir

    @staticmethod
    def _token_missing_from_tokenizer(tokenizer, token: str) -> bool:
        """Check whether a special token is absent from the tokenizer vocabulary.

        A token is considered missing when it cannot be converted to an id, or
        when it silently maps to the unknown-token id.
        """
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            return True
        unk_token_id = getattr(tokenizer, "unk_token_id", None)
        return unk_token_id is not None and token_id == unk_token_id and token != getattr(tokenizer, "unk_token", None)

    @classmethod
    def validate_special_token_config(cls, config_instance, tokenizer) -> None:
        """Validate explicit ``class_token_index``/``vocab_size`` against the tokenizer.

        When these values are hardcoded in the config, GLiNER trusts them and does
        not add its special tokens (``ent_token``, ``sep_token``). If the tokenizer
        does not actually contain those tokens, the class-token mask never matches
        and training proceeds with ``loss=0`` without any error (see issue #332).
        This check fails fast with actionable guidance instead.

        Args:
            config_instance: Model configuration with explicit special-token indices.
            tokenizer: The transformer tokenizer that will be used by the model.

        Raises:
            ValueError: If ``class_token_index`` is out of range for the tokenizer,
                or if ``ent_token`` is missing from the tokenizer vocabulary.
        """
        tokenizer_size = len(tokenizer)

        if not (0 <= config_instance.class_token_index < tokenizer_size):
            raise ValueError(
                f"class_token_index={config_instance.class_token_index} is out of range for the "
                f"tokenizer (len={tokenizer_size}). The configured index assumes GLiNER special "
                f"tokens that are not present in this tokenizer. Set class_token_index: -1 and "
                f"vocab_size: -1 in your config to let GLiNER add the special tokens and detect "
                f"the indices automatically."
            )

        ent_token = getattr(config_instance, "ent_token", None)
        if ent_token is not None and cls._token_missing_from_tokenizer(tokenizer, ent_token):
            raise ValueError(
                f"The entity marker token {ent_token!r} is not present in the tokenizer "
                f"vocabulary, but class_token_index={config_instance.class_token_index} and "
                f"vocab_size={config_instance.vocab_size} are set explicitly. Training in this "
                f"state produces an empty entity prompt and a constant zero loss. Set "
                f"class_token_index: -1 and vocab_size: -1 in your config so GLiNER adds "
                f"{ent_token!r} and detects its index automatically."
            )

        for optional_token_attr in ("sep_token", "rel_token"):
            optional_token = getattr(config_instance, optional_token_attr, None)
            if optional_token is not None and cls._token_missing_from_tokenizer(tokenizer, optional_token):
                warnings.warn(
                    f"The special token {optional_token!r} ({optional_token_attr}) is not present "
                    f"in the tokenizer vocabulary. Prompts will be built from its subword pieces, "
                    f"which can degrade quality. Consider setting class_token_index: -1 and "
                    f"vocab_size: -1 so GLiNER adds all special tokens automatically.",
                    UserWarning,
                    stacklevel=2,
                )

        if ent_token is not None:
            ent_token_id = tokenizer.convert_tokens_to_ids(ent_token)
            if ent_token_id is not None and ent_token_id != config_instance.class_token_index:
                warnings.warn(
                    f"class_token_index={config_instance.class_token_index} does not match the "
                    f"tokenizer id of {ent_token!r} ({ent_token_id}). The class-token mask will "
                    f"match a different token, which can silently disable learning.",
                    UserWarning,
                    stacklevel=2,
                )

        if config_instance.vocab_size != tokenizer_size:
            warnings.warn(
                f"config.vocab_size={config_instance.vocab_size} differs from the tokenizer size "
                f"({tokenizer_size}). Embedding lookups may be misaligned or fail at runtime.",
                UserWarning,
                stacklevel=2,
            )

    @staticmethod
    def _resize_token_embeddings(instance, config_instance, tokenizer, resize_token_embeddings=True):
        add_tokens = instance._get_special_tokens()
        missing_architecture_indices = getattr(config_instance, "sep_token_index", 0) == -1
        # Resize token embeddings if needed
        if resize_token_embeddings and (
            config_instance.class_token_index == -1 or config_instance.vocab_size == -1 or missing_architecture_indices
        ):
            if tokenizer is not None:
                tokenizer.add_tokens(add_tokens, special_tokens=True)
            instance.resize_embeddings()
        elif tokenizer is not None and config_instance.class_token_index != -1 and config_instance.vocab_size != -1:
            # Explicit indices: verify they are consistent with the tokenizer to
            # avoid silent zero-loss training (issue #332).
            instance.validate_special_token_config(config_instance, tokenizer)

    @classmethod
    def load_from_config(
        cls,
        config: str | Path | GLiNERConfig | dict,
        cache_dir: str | Path | None = None,
        load_tokenizer: bool = True,
        resize_token_embeddings: bool = True,
        backbone_from_pretrained: bool = True,
        compile_torch_model: bool = False,
        quantize: str | None = None,
        map_location: str = "cpu",
        # Config overrides
        max_length: int | None = None,
        max_width: int | None = None,
        post_fusion_schema: str | None = None,
        _attn_implementation: str | None = None,
        **model_kwargs,
    ):
        """Initialize a model from configuration without loading pretrained weights.

        This method creates a new model instance from scratch using the provided configuration.
        The backbone encoder can optionally be loaded from pretrained weights, but the GLiNER-specific
        layers are always randomly initialized.

        Args:
            config: Model configuration (GLiNERConfig object, path to config file, or dict).
            cache_dir: Cache directory for downloads.
            load_tokenizer: Whether to load tokenizer.
            resize_token_embeddings: Whether to resize token embeddings.
            backbone_from_pretrained: Whether to load the backbone encoder from pretrained weights.
            compile_torch_model: Whether to compile with torch.compile.
            quantize: ``"int8"`` (int8 dynamic quantization: torchao on GPU, FBGEMM
                on CPU) or ``"fp8"`` (FP8 encoder, see :meth:`quantize`). For
                precision-only changes (fp16/bf16), use ``dtype=``. ``None`` to disable.
            map_location: Device to map model to.
            max_length: Override max_length in config.
            max_width: Override max_width in config.
            post_fusion_schema: Override post_fusion_schema in config.
            _attn_implementation: Override attention implementation.
            **model_kwargs: Additional model initialization arguments.

        Returns:
            Initialized model instance with randomly initialized weights (except backbone if specified).

        Examples:
            >>> config = GLiNERConfig(model_name="microsoft/deberta-v3-small")
            >>> model = GLiNER.load_from_config(config)
            >>> model = GLiNER.load_from_config("path/to/gliner_config.json")
            >>> # Load with pretrained backbone but random GLiNER layers
            >>> model = GLiNER.load_from_config(config, backbone_from_pretrained=True)
        """
        # Load config from various sources
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            if not config_path.exists():
                raise FileNotFoundError(f"Config file not found: {config}")
            with open(config_path) as f:
                config_dict = json.load(f)
        elif isinstance(config, dict):
            config_dict = config.copy()
        elif isinstance(config, BaseGLiNERConfig):
            config_dict = config.to_dict()
        else:
            raise TypeError(f"config must be a GLiNERConfig object, path to config file, or dict. Got {type(config)}")
        config_dict.pop("model_type", None)
        # Apply config overrides
        if max_length is not None:
            config_dict["max_len"] = max_length
        if max_width is not None:
            config_dict["max_width"] = max_width
        if post_fusion_schema is not None:
            config_dict["post_fusion_schema"] = post_fusion_schema
        if _attn_implementation is not None:
            config_dict["_attn_implementation"] = _attn_implementation

        # Create config instance using the class's config_class
        if cls.config_class is not None:
            config_instance = cls.config_class(**config_dict)
        else:
            config_instance = GLiNERConfig(**config_dict)

        # Load tokenizer if requested
        tokenizer = None
        if load_tokenizer:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                cls._get_tokenizer_source(config_instance),
                cache_dir=cache_dir,
                local_files_only=model_kwargs.get("local_files_only", False),
            )
            cls._set_tokenizer_spec_tokens(tokenizer)
        # Create model instance from scratch
        instance = cls(
            config_instance,
            tokenizer=tokenizer,
            backbone_from_pretrained=backbone_from_pretrained,
            cache_dir=cache_dir,
            **model_kwargs,
        )

        cls._resize_token_embeddings(instance, config_instance, tokenizer, resize_token_embeddings)

        # Move to device
        instance.model.to(map_location)

        # Compile if requested
        if compile_torch_model:
            if "cuda" in map_location:
                logger.info("Compiling torch model...")
                instance.compile()
            else:
                warnings.warn(
                    "Cannot compile model on CPU. Set `map_location='cuda'` to compile.",
                    stacklevel=2,
                )

        if quantize:
            dtype = quantize if isinstance(quantize, str) else "fp16"
            instance.quantize(dtype)

        instance.eval()
        return instance

    @classmethod
    # Keep positional compatibility for downstream callers of this public loading API.
    def from_pretrained(  # noqa: PLR0917, RUF100
        cls,
        model_id: str,
        model_dir: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        proxies: dict | None = None,
        resume_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        map_location: str = "cpu",
        strict: bool = False,
        load_tokenizer: bool | None = None,
        resize_token_embeddings: bool | None = True,
        compile_torch_model: bool | None = False,
        quantize: str | None = None,
        dtype: str | torch.dtype | None = None,
        low_cpu_mem_usage: bool = False,
        variant: str | None = None,
        load_onnx_model: bool | None = False,
        onnx_model_file: str | None = "model.onnx",
        session_options=None,
        # Config overrides
        max_length: int | None = None,
        max_width: int | None = None,
        post_fusion_schema: str | None = None,
        _attn_implementation: str | None = None,
        runtime: str | None = None,
        runtime_model_file: str | None = None,
        runtime_options: dict | None = None,
        **model_kwargs,
    ):
        """Load pretrained model from HuggingFace Hub or local directory.

        Args:
            model_id: Model identifier or local path.
            model_dir: Override model directory path.
            revision: Model revision.
            cache_dir: Cache directory.
            force_download: Force redownload.
            proxies: Proxy configuration.
            resume_download: Resume interrupted downloads.
            local_files_only: Only use local files.
            token: HF token for private repos.
            map_location: Device to map model to.
            strict: Enforce strict state_dict loading.
            load_tokenizer: Whether to load tokenizer.
            resize_token_embeddings: Whether to resize embeddings.
            compile_torch_model: Whether to compile with torch.compile.
            quantize: ``"int8"`` (int8 dynamic quantization: torchao on GPU, FBGEMM
                on CPU) or ``"fp8"`` (FP8 encoder, see :meth:`quantize`). For
                precision-only changes (fp16/bf16), use ``dtype=``. ``None`` to disable.
            dtype: Target floating-point dtype for the loaded weights (e.g.
                ``torch.bfloat16``, ``"bf16"``, ``"fp16"``). When set, the model
                shell is pre-cast and each state-dict tensor is cast during
                reading, so the full fp32 copy is never materialized — peak
                host memory is roughly half of the default path for bf16/fp16.
                Prefer this over ``quantize`` for plain precision changes.
            low_cpu_mem_usage: If True, build the model under
                ``torch.device("meta")`` and use ``load_state_dict(assign=True)``
                to swap loaded tensors into place. Skips the random-init
                compute, the fp32 random-init shell, and the post-init cast
                pass — the model goes from "shape descriptor" to "loaded
                weights" in one shot. Non-persistent buffers (e.g. DeBERTa's
                ``position_ids``) are re-materialized after the load.
                Default ``False`` for now (opt-in); enable for cold-start /
                serverless deployments where every 100ms matters.
            variant: If set (``"fp16"`` or ``"bf16"``), prefer
                ``model.{variant}.safetensors`` over the default fp32 file.
                Best-effort: the loader probes the Hub (or local path) for the
                variant file before downloading. If it is published, only the
                variant file is fetched (~half the bytes vs fp32) and loaded
                directly. If it is not published, a ``UserWarning`` is emitted
                and the loader falls back to the default fp32 file plus an
                in-memory cast — same outcome as ``dtype={variant!r}`` alone,
                no I/O win, no error. ``dtype`` is inferred from ``variant``
                when not set; passing both with mismatched precisions raises.
                ``None`` (default) preserves the prior behavior verbatim.
            load_onnx_model: Whether to load ONNX model instead of PyTorch.
            onnx_model_file: Path to ONNX model file.
            session_options: ONNX runtime session options.
            max_length: Override max_length in config.
            max_width: Override max_width in config.
            post_fusion_schema: Override post_fusion_schema in config.
            _attn_implementation: Override attention implementation.
            runtime: Inference runtime: ``"torch"``, ``"onnxruntime"``, or
                ``"openvino"``. ``None`` preserves the legacy
                ``load_onnx_model`` behavior.
            runtime_model_file: Runtime artifact relative to the model directory.
                Both ONNX Runtime and OpenVINO can load ``model.onnx``;
                OpenVINO also accepts an IR ``.xml`` file with its matching ``.bin``.
            runtime_options: Backend-specific construction options. ONNX Runtime
                accepts ``session``, ``session_options``, and ``providers``;
                OpenVINO accepts ``compiled_model``, ``device_name``, ``config``,
                and ``core``.
            **model_kwargs: Additional model initialization arguments.

        Returns:
            Loaded model instance.
        """
        runtime = cls._normalize_runtime(runtime, load_onnx_model=bool(load_onnx_model))
        cls._validate_runtime_only_options(
            runtime,
            variant=variant,
            dtype=dtype,
            quantize=quantize,
            compile_torch_model=bool(compile_torch_model),
            low_cpu_mem_usage=low_cpu_mem_usage,
        )

        # Resolve variant + dtype up front so the download path can be
        # narrowed *before* hitting the network. Must happen before any
        # snapshot_download call so allow_patterns can apply.
        variant = cls._normalize_variant(variant) if runtime == "torch" else None
        torch_dtype = cls._parse_dtype(dtype) if runtime == "torch" else None
        if variant is not None:
            variant_dtype = cls._VARIANT_TO_DTYPE[variant]
            if torch_dtype is None:
                torch_dtype = variant_dtype
            elif torch_dtype != variant_dtype:
                raise ValueError(
                    f"variant={variant!r} requires dtype={variant_dtype}; got dtype={torch_dtype}. "
                    f"Drop dtype= to inherit from variant, or unset variant= to load the default file."
                )
            # Probe Hub/disk for variant availability. If the file isn't
            # published, this warns and returns None — we then fall back to
            # the default fp32 download path with `torch_dtype` already set,
            # so cast-on-read produces the requested precision (no I/O win,
            # but the model still loads). Skip if a model_dir was provided
            # by the caller (they've already resolved the location); the
            # file-resolution step below handles missing files there.
            if model_dir is None:
                variant = cls._resolve_variant(
                    model_id,
                    variant,
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=local_files_only,
                )

        # Download or locate model
        if model_dir is None:
            model_dir = cls._download_model(
                model_id,
                revision,
                cache_dir,
                force_download,
                proxies,
                resume_download,
                token,
                local_files_only,
                variant=variant,
            )
        else:
            model_dir = Path(model_dir)

        # Load config
        config_file = model_dir / "gliner_config.json"
        if not config_file.exists():
            raise FileNotFoundError(f"No config file found in {model_dir}")

        config = cls._load_config(
            config_file,
            max_len=max_length,
            max_width=max_width,
            post_fusion_schema=post_fusion_schema,
            _attn_implementation=_attn_implementation,
        )
        cls._validate_runtime_architecture(config, runtime)

        # Load tokenizer
        if load_tokenizer is None:
            load_tokenizer = True

        tokenizer = None
        if load_tokenizer:
            tokenizer = cls._load_tokenizer(config, model_dir, cache_dir, local_files_only=local_files_only)

        # Auxiliary tokenizers saved with the model take precedence over Hub identifiers.
        for name in ("labels_tokenizer", "decoder_tokenizer"):
            tokenizer_dir = model_dir / name
            if name not in model_kwargs and (tokenizer_dir / "tokenizer_config.json").is_file():
                model_kwargs[name] = _get_auto_tokenizer().from_pretrained(
                    tokenizer_dir, cache_dir=cache_dir, local_files_only=local_files_only
                )

        if runtime == "torch":
            # Find the model file. _resolve_model_file picks the variant file
            # if present, falls back to the default fp32 file with a warning if
            # the variant is missing (e.g. caller passed model_dir directly to
            # a local path without a variant file). torch_dtype is already set
            # from the variant earlier, so the cast-on-read in _load_state_dict
            # still produces the requested precision after a fallback.
            model_file, _ = cls._resolve_model_file(model_dir, variant)

            instance = None
            if low_cpu_mem_usage:
                # Build the model graph on meta device — no real allocation,
                # no random-init compute. Shape descriptors only.
                with torch.device("meta"):
                    meta_instance = cls(
                        config,
                        tokenizer=tokenizer,
                        backbone_from_pretrained=False,
                        local_files_only=local_files_only,
                        cache_dir=cache_dir,
                        **model_kwargs,
                    )
                cls._resize_token_embeddings(meta_instance, config, tokenizer, resize_token_embeddings)

                # Read state dict (cast on read if dtype was set), then swap
                # tensors directly into the meta-shell parameter slots.
                state_dict = cls._load_state_dict(model_file, map_location, dtype=torch_dtype)
                incompat = meta_instance.model.load_state_dict(state_dict, assign=True, strict=strict)
                del state_dict

                # Materialize non-persistent buffers (position_ids etc.) that
                # the state dict didn't carry.
                _materialized, unrecognized = cls._materialize_meta_buffers(meta_instance.model)

                # Detect parameters left on meta. With strict=True, missing
                # keys would have raised at load_state_dict; with strict=False
                # (the default) they don't, leaving the parameter on the meta
                # device. The standard path keeps random-init values for these
                # params, which is what the caller would have seen without
                # low_cpu_mem_usage=True. The subsequent .to(map_location)
                # would otherwise raise ``NotImplementedError: Cannot copy out
                # of meta tensor`` and fail the load entirely.
                meta_param_names = [n for n, p in meta_instance.model.named_parameters() if p.is_meta]

                if unrecognized or meta_param_names:
                    # Cases that meta-init can't safely handle: unrecognized
                    # non-persistent buffers (e.g. RoPE inv_freq whose base
                    # varies per-architecture), or parameters that the state
                    # dict didn't supply (strict=False + missing keys). Fall
                    # back to the standard load path — cost is one full
                    # standard load; benefit is no silent correctness bug
                    # and no spurious crash on .to(map_location).
                    if unrecognized:
                        short_names = sorted({n.rsplit(".", 1)[-1] for n in unrecognized})
                        reason = (
                            f"the model has non-persistent buffer(s) {short_names} that "
                            f"_materialize_meta_buffers does not recognize "
                            f"(e.g. RoPE inv_freq for ModernBERT)"
                        )
                    else:
                        # Truncate to keep the warning readable; the missing-key
                        # set can be large for genuinely incomplete checkpoints.
                        sample = sorted(meta_param_names)[:5]
                        more = f" (and {len(meta_param_names) - 5} more)" if len(meta_param_names) > 5 else ""
                        reason = (
                            f"the checkpoint is missing parameter(s) {sample}{more}; "
                            f"the standard load path would have kept the random-init "
                            f"values for these"
                        )
                    warnings.warn(
                        f"low_cpu_mem_usage=True is not supported for this load: "
                        f"{reason}. Falling back to the standard load path so "
                        f"inference is correct. Pass low_cpu_mem_usage=False to "
                        f"silence this warning.",
                        UserWarning,
                        stacklevel=2,
                    )
                    del meta_instance
                else:
                    # All buffers recognized and all params materialized —
                    # meta path succeeded.
                    del incompat
                    meta_instance.model.to(map_location)
                    # load_state_dict(..., assign=True) replaces RNN weight tensors
                    # individually, leaving cuDNN parameters non-contiguous until
                    # flatten_parameters() compacts them once at load time.
                    for module in meta_instance.model.modules():
                        if isinstance(module, torch.nn.RNNBase):
                            module.flatten_parameters()
                    instance = meta_instance

            if instance is None:
                # Standard path: random-init shell at fp32, optional cast, load.
                # Reached when low_cpu_mem_usage=False, OR when the meta-init
                # path detected unrecognized non-persistent buffers and fell
                # back automatically.
                instance = cls(
                    config,
                    tokenizer=tokenizer,
                    backbone_from_pretrained=False,
                    local_files_only=local_files_only,
                    cache_dir=cache_dir,
                    **model_kwargs,
                )
                cls._resize_token_embeddings(instance, config, tokenizer, resize_token_embeddings)
                if torch_dtype is not None:
                    # Pre-cast the random-init shell so the model never exists at
                    # fp32 alongside the loaded state dict. ``.to(floating_dtype)``
                    # only touches floating-point params/buffers.
                    instance.model.to(torch_dtype)
                state_dict = cls._load_state_dict(model_file, map_location, dtype=torch_dtype)
                instance.model.load_state_dict(state_dict, strict=strict)
                del state_dict
                instance.model.to(map_location)

            if compile_torch_model:
                if "cuda" in map_location:
                    logger.info("Compiling torch model...")
                    instance.compile()
                else:
                    warnings.warn("Cannot compile model on CPU. Set `map_location='cuda'` to compile.", stacklevel=2)

            if quantize:
                if quantize is True:
                    raise ValueError(
                        "`quantize=True` is no longer supported. Use `quantize='int8'` for "
                        "int8 quantization, or `dtype='fp16'`/`'bf16'` on `from_pretrained` "
                        "for precision-only changes."
                    )
                instance.quantize(quantize)

            instance.eval()
        else:
            if runtime_options is None:
                options = {}
            elif isinstance(runtime_options, dict):
                options = runtime_options.copy()
            else:
                raise TypeError(f"runtime_options must be a dictionary or None, got {type(runtime_options).__name__}")

            if runtime_model_file is not None and onnx_model_file not in {None, "model.onnx", runtime_model_file}:
                raise ValueError(
                    "runtime_model_file conflicts with the legacy onnx_model_file argument; provide only one."
                )
            artifact_name = runtime_model_file or onnx_model_file or "model.onnx"
            model_file = model_dir / artifact_name

            if runtime == "onnxruntime":
                injected_session = options.pop("session", None)
                option_session_options = options.pop("session_options", None)
                if session_options is not None and option_session_options is not None:
                    raise ValueError(
                        "session_options was provided both directly and through runtime_options; provide only one."
                    )
                effective_session_options = (
                    option_session_options if option_session_options is not None else session_options
                )
                providers = options.pop("providers", None)
                if providers is None and injected_session is None:
                    providers = ["CPUExecutionProvider"]
                    if "cuda" in map_location:
                        if not torch.cuda.is_available():
                            raise RuntimeError("CUDA is not available but `map_location` is set to 'cuda'.")
                        providers = ["CUDAExecutionProvider"]
                if options:
                    raise ValueError(f"Unknown ONNX Runtime options: {sorted(options)}")
                if injected_session is None and not model_file.exists():
                    raise FileNotFoundError(f"The ONNX model can't be loaded from {model_file}.")
                model = ONNXRuntimeModel(
                    session=injected_session,
                    model_path=None if injected_session is not None else model_file,
                    session_options=effective_session_options,
                    providers=providers,
                )
            else:
                if session_options is not None:
                    raise ValueError(
                        "session_options only applies to ONNX Runtime; pass OpenVINO compile properties in "
                        "runtime_options['config']."
                    )
                if str(map_location).lower() != "cpu":
                    raise ValueError(
                        "map_location does not select an OpenVINO device; use "
                        "runtime_options={'device_name': 'GPU'} (or CPU/AUTO/NPU)."
                    )
                compiled_model = options.pop("compiled_model", None)
                device_name = options.pop("device_name", "CPU")
                compile_config = options.pop("config", None)
                core = options.pop("core", None)
                if options:
                    raise ValueError(f"Unknown OpenVINO options: {sorted(options)}")
                if compiled_model is None and not model_file.exists():
                    raise FileNotFoundError(f"The OpenVINO model can't be loaded from {model_file}.")
                model = OpenVINOModel(
                    compiled_model=compiled_model,
                    model_path=None if compiled_model is not None else model_file,
                    device_name=device_name,
                    config=compile_config,
                    core=core,
                )

            instance = cls(
                config,
                tokenizer=tokenizer,
                model=model,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                **model_kwargs,
            )

        return instance

    def _check_export_preconditions(self):
        if self.is_runtime_model:
            raise RuntimeError(
                "This instance already wraps an external runtime model. Export is intended for PyTorch-based models."
            )
        if not hasattr(self, "data_processor") or not hasattr(self, "data_collator_class"):
            raise RuntimeError("Model is not fully initialized (missing data_processor or data_collator).")

    def _build_dummy_batch(
        self,
        labels: list[str] | None = None,
        text: str = "Model export dummy input.",
    ) -> dict[str, torch.Tensor]:
        """
        Build a single CPU batch using the model's own preprocessing stack.

        Concrete exporters can call this and then select the keys they need.
        """
        if labels is None or len(labels) == 0:
            labels = ["person", "organization", "country"]

        if isinstance(text, str):
            texts = [text]
        else:
            texts = text

        tokens, _, _ = self.prepare_inputs(texts)
        input_x = self.prepare_base_input(tokens)

        collator = self.data_collator_class(
            self.config,
            data_processor=self.data_processor,
            return_tokens=False,
            return_entities=False,
            return_id_to_classes=False,
            prepare_labels=False,
        )

        def collate_fn(batch, entity_types=labels):
            try:
                return collator(batch, entity_types=entity_types)
            except TypeError:
                return collator(batch)

        loader = DataLoader(input_x, batch_size=1, shuffle=False, collate_fn=collate_fn)
        batch = next(iter(loader))

        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor):
                batch[k] = v.to("cpu")

        return batch

    def _run_torch_onnx_export(
        self,
        wrapper: nn.Module,
        all_inputs: tuple,
        input_names: list[str],
        output_names: list[str],
        dynamic_axes: dict[str, dict[int, str]],
        onnx_path: Path,
        opset: int,
    ):
        wrapper.eval()
        torch.onnx.export(
            wrapper,
            all_inputs,
            f=str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            dynamo=False,
        )

    def _maybe_quantize_onnx(
        self,
        onnx_path: Path,
        quantized_path: Path,
        quantize: bool,
    ) -> Path | None:
        if not quantize:
            return None

        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415
        except Exception:
            warnings.warn("onnxruntime.quantization is not available; skipping quantization.", stacklevel=2)
            return None

        try:
            quantize_dynamic(
                model_input=str(onnx_path),
                model_output=str(quantized_path),
                weight_type=QuantType.QUInt8,
            )
            return quantized_path
        except Exception as e:
            warnings.warn(f"Quantization failed: {e}", stacklevel=2)
            return None

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Define ONNX input specification for this model type.

        Must be implemented by child classes that support ONNX export.

        Returns:
            Dictionary with:
                - input_names: List of input tensor names
                - output_names: List of output tensor names
                - dynamic_axes: Dynamic axis specifications
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _get_onnx_input_spec() or override export_to_onnx() entirely."
        )

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """
        Create ONNX export wrapper.

        Default implementation creates a simple passthrough wrapper.
        Override this method for custom wrapper logic.

        Args:
            core_model: The model to wrap

        Returns:
            Wrapped model for ONNX export
        """

        class DefaultWrapper(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core

            def forward(self, *args, **kwargs):
                out = self.core(*args, **kwargs)
                return out.logits if hasattr(out, "logits") else out[0]

        return DefaultWrapper(core_model)

    def _get_onnx_export_kwargs(self) -> dict[str, Any]:
        """Get additional kwargs for ONNX export (e.g., labels for bi-encoders).

        Override in child classes as needed.

        Returns:
            Dictionary of kwargs to pass to _build_dummy_batch
        """
        return {}

    def _prepare_onnx_batch(self, batch: dict[str, torch.Tensor], **export_kwargs) -> tuple[tuple, dict[str, Any]]:
        """
        Prepare batch for ONNX export. Can be overridden for special preprocessing.

        Args:
            batch: Dummy batch from _build_dummy_batch
            **export_kwargs: Additional export arguments

        Returns:
            Tuple of (input_tuple, updated_spec) where input_tuple contains the actual
            inputs to pass to the wrapper and updated_spec may have modified input_names/dynamic_axes
        """
        spec = export_kwargs.get("spec") or self._get_onnx_input_spec()
        batch = self._runtime_inputs(batch, spec["input_names"])
        all_inputs = tuple(batch[name] for name in spec["input_names"])
        return all_inputs, spec

    def _prepare_export_graph(self, **export_kwargs) -> tuple[nn.Module, tuple, dict[str, Any]]:
        """Build the wrapped PyTorch graph and example inputs shared by model exporters."""
        static_shapes = export_kwargs.pop("static_shapes", False)
        if static_shapes and not self._supports_static_shapes:
            raise ValueError(f"{self.__class__.__name__} does not support static_shapes export.")
        batch_kwargs = {**self._get_onnx_export_kwargs(), **export_kwargs}
        batch = self._build_dummy_batch(**batch_kwargs)
        if static_shapes:
            export_kwargs["static_shapes"] = True
        core = self.model.to("cpu").eval()
        all_inputs, spec = self._prepare_onnx_batch(batch, **export_kwargs)
        wrapper = self._create_onnx_wrapper(core).eval()
        return wrapper, all_inputs, spec

    def export_to_onnx(
        self,
        save_dir: str | Path,
        onnx_filename: str = "model.onnx",
        quantized_filename: str = "model_quantized.onnx",
        quantize: bool = False,
        opset: int = 19,
        **export_kwargs,
    ) -> dict[str, str | None]:
        """Unified ONNX export method using specifications from child classes.

        Args:
            save_dir: Directory to save ONNX files.
            onnx_filename: Name of the ONNX model file.
            quantized_filename: Name of the quantized model file.
            quantize: Whether to create a quantized version.
            opset: ONNX opset version.
            **export_kwargs: Additional export arguments (model-specific).

        Returns:
            Dictionary with paths to exported models:
                - onnx_path: Path to standard ONNX model
                - quantized_path: Path to quantized model (if quantize=True)
        """
        self._check_export_preconditions()
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = save_dir / onnx_filename

        wrapper, all_inputs, spec = self._prepare_export_graph(**export_kwargs)

        # Export
        self._run_torch_onnx_export(
            wrapper,
            all_inputs,
            spec["input_names"],
            spec["output_names"],
            spec["dynamic_axes"],
            onnx_path,
            opset,
        )

        # Save Config file
        self.config.to_json_file(save_dir / "gliner_config.json")
        # Save Tokenizer file
        self.data_processor.transformer_tokenizer.save_pretrained(save_dir)

        # Quantize if requested
        q_path = self._maybe_quantize_onnx(onnx_path, save_dir / quantized_filename, quantize)

        return {
            "onnx_path": str(onnx_path),
            "quantized_path": str(q_path) if q_path is not None else None,
        }

    def export_to_openvino(
        self,
        save_dir: str | Path,
        openvino_filename: str = "model.xml",
        *,
        compress_to_fp16: bool = False,
        **export_kwargs,
    ) -> dict[str, str]:
        """Convert the PyTorch model directly to OpenVINO IR.

        Args:
            save_dir: Directory in which to save the model and tokenizer files.
            openvino_filename: Name of the OpenVINO IR ``.xml`` file.
            compress_to_fp16: Whether OpenVINO should compress floating-point weights to FP16.
            **export_kwargs: Additional model-specific export arguments.

        Returns:
            Paths to the OpenVINO graph and weights under ``openvino_path`` and
            ``weights_path``.
        """
        save_dir = Path(save_dir)
        openvino_path = save_dir / openvino_filename
        if openvino_path.suffix.lower() != ".xml":
            raise ValueError(f"OpenVINO IR file must use the .xml extension: {openvino_path}")
        self._check_export_preconditions()

        from .runtime.openvino import _require_openvino  # noqa: PLC0415

        ov = _require_openvino()
        wrapper, example_inputs, spec = self._prepare_export_graph(**export_kwargs)

        input_shapes = []
        for name, value in zip(spec["input_names"], example_inputs, strict=True):
            dynamic_axes = spec["dynamic_axes"].get(name, {})
            shape = ov.PartialShape(
                [-1 if axis in dynamic_axes else int(size) for axis, size in enumerate(value.shape)]
            )
            input_shapes.append(shape)

        openvino_model = ov.convert_model(wrapper, example_input=example_inputs, input=input_shapes)
        for port, name in zip(openvino_model.inputs, spec["input_names"], strict=True):
            port.get_tensor().set_names({name})
        for port, name in zip(openvino_model.outputs, spec["output_names"], strict=True):
            port.get_tensor().set_names({name})

        save_dir.mkdir(parents=True, exist_ok=True)
        openvino_path.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(openvino_model, openvino_path, compress_to_fp16=compress_to_fp16)
        self.config.to_json_file(save_dir / "gliner_config.json")
        self.data_processor.transformer_tokenizer.save_pretrained(save_dir)

        return {
            "openvino_path": str(openvino_path),
            "weights_path": str(openvino_path.with_suffix(".bin")),
        }

    def _create_data_collator(self, **kwargs):
        """
        Create data collator. Override in child classes if needed.

        Returns:
            Data collator instance
        """
        return self.data_collator_class(self.config, data_processor=self.data_processor, prepare_labels=True, **kwargs)

    def _get_freezable_components(self):
        """
        Get dictionary mapping component names to their actual modules.

        Returns:
            dict: Mapping of component names to module objects
        """
        components = {}

        # Text encoder (always present)
        if (
            hasattr(self, "model")
            and hasattr(self.model, "token_rep_layer")
            and hasattr(self.model.token_rep_layer, "bert_layer")
        ):
            components["text_encoder"] = self.model.token_rep_layer.bert_layer.model

        # Labels encoder (optional)
        if (
            getattr(self.config, "labels_encoder", None) is not None
            and hasattr(self.model, "token_rep_layer")
            and hasattr(self.model.token_rep_layer, "labels_encoder")
        ):
            components["labels_encoder"] = self.model.token_rep_layer.labels_encoder.model

        # Decoder (optional)
        if (
            getattr(self.config, "labels_decoder", None) is not None
            and hasattr(self.model, "decoder")
            and hasattr(self.model.decoder, "decoder_layer")
        ):
            components["decoder"] = self.model.decoder.decoder_layer.model

        return components

    def freeze_component(self, component_name: str):
        """
        Freeze a specific component of the model.

        Args:
            component_name: Name of component to freeze (e.g., 'text_encoder', 'labels_encoder', 'decoder')
        """
        components = self._get_freezable_components()
        if component_name in components:
            components[component_name].requires_grad_(False)
            logger.info("Frozen: %s", component_name)
        else:
            available = ", ".join(components.keys())
            warnings.warn(f"Component '{component_name}' not found. Available components: {available}", stacklevel=2)

    def unfreeze_component(self, component_name: str):
        """
        Unfreeze a specific component of the model.

        Args:
            component_name: Name of component to unfreeze
        """
        components = self._get_freezable_components()
        if component_name in components:
            components[component_name].requires_grad_(True)
            logger.info("Unfrozen: %s", component_name)
        else:
            available = ", ".join(components.keys())
            warnings.warn(f"Component '{component_name}' not found. Available components: {available}", stacklevel=2)

    @classmethod
    # Keep positional compatibility for downstream callers of this public training API.
    def create_training_args(  # noqa: PLR0917, RUF100
        cls,
        output_dir: str | Path,
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        others_lr: float | None = None,
        others_weight_decay: float | None = None,
        focal_loss_alpha: float = -1,
        focal_loss_gamma: float = 0.0,
        rel_focal_loss_alpha: float | None = None,
        rel_focal_loss_gamma: float | None = None,
        focal_loss_prob_margin: float = 0.0,
        loss_reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        lr_scheduler_type: str = "linear",
        warmup_ratio: float = 0.1,
        per_device_train_batch_size: int = 8,
        per_device_eval_batch_size: int = 8,
        max_grad_norm: float = 1.0,
        max_steps: int = 10000,
        save_steps: int = 1000,
        save_total_limit: int = 10,
        logging_steps: int = 10,
        use_cpu: bool = False,
        bf16: bool = False,
        dataloader_num_workers: int = 1,
        report_to: str = "none",
        **kwargs,
    ) -> "TrainingArguments":
        """Create training arguments with sensible defaults.

        Args:
            output_dir: Directory to save model checkpoints.
            learning_rate: Learning rate for main parameters.
            weight_decay: Weight decay for main parameters.
            others_lr: Learning rate for other parameters.
            others_weight_decay: Weight decay for other parameters.
            focal_loss_alpha: Alpha for focal loss.
            focal_loss_gamma: Gamma for focal loss.
            rel_focal_loss_alpha: Alpha for relation focal loss. Defaults to entity alpha.
            rel_focal_loss_gamma: Gamma for relation focal loss. Defaults to entity gamma.
            focal_loss_prob_margin: Probability margin for focal loss.
            loss_reduction: Loss reduction method.
            negatives: Negative sampling ratio.
            masking: Masking strategy.
            lr_scheduler_type: Learning rate scheduler type.
            warmup_ratio: Warmup ratio.
            per_device_train_batch_size: Training batch size.
            per_device_eval_batch_size: Evaluation batch size.
            max_grad_norm: Maximum gradient norm.
            max_steps: Maximum training steps.
            save_steps: Save checkpoint every N steps.
            save_total_limit: Maximum number of checkpoints to keep.
            logging_steps: Log every N steps.
            use_cpu: Whether to use CPU.
            bf16: Whether to use bfloat16.
            dataloader_num_workers: Number of dataloader workers.
            report_to: Where to report metrics.
            **kwargs: Additional training arguments, e.g. ``loss_type``
                ('focal', 'bce', 'dice', 'ce', 'ce_calibrated') and ``ce_calib_weight``.

        Returns:
            TrainingArguments instance.
        """
        _, TrainingArguments = _get_trainer_classes()
        return TrainingArguments(
            output_dir=output_dir,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            others_lr=others_lr or learning_rate,
            others_weight_decay=others_weight_decay or weight_decay,
            focal_loss_gamma=focal_loss_gamma,
            focal_loss_alpha=focal_loss_alpha,
            rel_focal_loss_alpha=rel_focal_loss_alpha,
            rel_focal_loss_gamma=rel_focal_loss_gamma,
            focal_loss_prob_margin=focal_loss_prob_margin,
            loss_reduction=loss_reduction,
            negatives=negatives,
            masking=masking,
            lr_scheduler_type=lr_scheduler_type,
            warmup_ratio=warmup_ratio,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            max_grad_norm=max_grad_norm,
            max_steps=max_steps,
            save_steps=save_steps,
            save_total_limit=save_total_limit,
            dataloader_num_workers=dataloader_num_workers,
            logging_steps=logging_steps,
            use_cpu=use_cpu,
            report_to=report_to,
            bf16=bf16,
            **kwargs,
        )

    def train_model(
        self,
        train_dataset,
        eval_dataset,
        training_args: Optional["TrainingArguments"] = None,
        freeze_components: list[str] | None = None,
        compile_model: bool = False,
        output_dir: str | Path | None = None,
        **training_kwargs,
    ) -> "Trainer":
        """Train the model.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.
            training_args: Training arguments (created with defaults if None).
            freeze_components: List of component names to freeze (e.g., ['text_encoder', 'decoder']).
            compile_model: Whether to compile model with torch.compile.
            output_dir: Output directory (required if training_args is None).
            **training_kwargs: Additional kwargs for creating training args.

        Returns:
            Trained Trainer instance.
        """
        # Create training arguments if not provided
        if training_args is None:
            if output_dir is None:
                raise ValueError("Either training_args or output_dir must be provided")
            training_args = self.create_training_args(output_dir=output_dir, **training_kwargs)

        # Compile model if requested
        if compile_model:
            self.compile()

        # Freeze components if specified
        if freeze_components:
            for component_name in freeze_components:
                self.freeze_component(component_name)

        # Create data collator
        data_collator = self._create_data_collator()

        # Create trainer with version-conditional tokenizer argument
        # transformers < 5.0 requires tokenizer, >= 5.0 does not
        trainer_kwargs = {
            "model": self,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "data_collator": data_collator,
        }

        if version.parse(transformers.__version__) < version.parse("5.0.0"):
            trainer_kwargs["tokenizer"] = self.data_processor.transformer_tokenizer
        else:
            trainer_kwargs["processing_class"] = self.data_processor.transformer_tokenizer

        Trainer, _ = _get_trainer_classes()
        trainer = Trainer(**trainer_kwargs)

        # Train
        trainer.train()

        return trainer


class BaseEncoderGLiNER(BaseGLiNER):
    def _create_model(self, config, backbone_from_pretrained, cache_dir, **kwargs):
        model_kwargs = {
            key: value for key, value in kwargs.items() if key not in {"labels_tokenizer", "decoder_tokenizer"}
        }
        self.model = self.model_class(config, backbone_from_pretrained, cache_dir=cache_dir, **model_kwargs)
        return self.model

    def _create_data_processor(
        self, config, cache_dir, tokenizer=None, words_splitter=None, local_files_only=False, **kwargs
    ):
        if tokenizer is None:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                config.model_name, cache_dir=cache_dir, local_files_only=local_files_only
            )
            self._set_tokenizer_spec_tokens(tokenizer)
        self.data_processor = self.data_processor_class(config, tokenizer, words_splitter)
        return self.data_processor

    def set_class_indices(self):
        """Set the class token index in the configuration based on tokenizer vocabulary."""
        self.config.class_token_index = len(self.data_processor.transformer_tokenizer) - 2

    def resize_embeddings(self, set_class_token_index=True):
        """Resize token embeddings to match tokenizer vocabulary size.

        Args:
            set_class_token_index: Whether to update the class token index.
        """
        if set_class_token_index:
            self.set_class_indices()

        if len(self.data_processor.transformer_tokenizer) != self.config.vocab_size:
            new_num_tokens = len(self.data_processor.transformer_tokenizer)
            model_embeds = self.model.token_rep_layer.resize_token_embeddings(new_num_tokens, None)
            self.config.vocab_size = model_embeds.num_embeddings
            if hasattr(self.config, "encoder_config"):
                self.config.encoder_config.vocab_size = model_embeds.num_embeddings

    def prepare_inputs(self, texts: List[str]):
        """Prepare inputs for the model by tokenizing and creating index mappings.

        Args:
            texts: The input texts to process.

        Returns:
            Tuple containing:
                - all_tokens: List of tokenized texts
                - all_start_token_idx_to_text_idx: Start position mappings
                - all_end_token_idx_to_text_idx: End position mappings
        """
        splitter = self.data_processor.words_splitter
        split_batch = getattr(splitter, "split_batch", None)
        if split_batch is not None:
            return split_batch(texts)

        all_tokens = []
        all_start_token_idx_to_text_idx = []
        all_end_token_idx_to_text_idx = []

        for text in texts:
            tokens = []
            start_token_idx_to_text_idx = []
            end_token_idx_to_text_idx = []
            for token, start, end in splitter(text):
                tokens.append(token)
                start_token_idx_to_text_idx.append(start)
                end_token_idx_to_text_idx.append(end)
            all_tokens.append(tokens)
            all_start_token_idx_to_text_idx.append(start_token_idx_to_text_idx)
            all_end_token_idx_to_text_idx.append(end_token_idx_to_text_idx)
        return all_tokens, all_start_token_idx_to_text_idx, all_end_token_idx_to_text_idx

    def prepare_base_input(self, all_tokens: List[List[str]]) -> List[Dict[str, Any]]:
        """Prepare base input format for data collation.

        Args:
            all_tokens: List of tokenized texts.

        Returns:
            List of input dictionaries ready for collation.
        """
        input_x = [{"tokenized_text": tk, "ner": None} for tk in all_tokens]
        return input_x

    def _filter_valid_texts(self, texts: List[str]) -> Tuple[List[str], List[int]]:
        """Filter out empty or whitespace-only strings from input texts.

        Args:
            texts: List of input texts.

        Returns:
            Tuple containing:
                - valid_texts: List of non-empty texts
                - valid_to_orig_idx: Mapping from valid text index to original text index
        """
        valid_texts = []
        valid_to_orig_idx = []

        for i, text in enumerate(texts):
            if isinstance(text, str) and text.strip():
                valid_texts.append(text)
                valid_to_orig_idx.append(i)

        return valid_texts, valid_to_orig_idx

    def _convert_spans_to_word_indices(
        self,
        input_spans: List[List[Dict]],
        all_start_token_idx_to_text_idx: List[List[int]],
        all_end_token_idx_to_text_idx: List[List[int]],
    ) -> List[List[Tuple[int, int]]]:
        """Convert character-level input spans to word-level (start, end) tuples.

        Args:
            input_spans: Per-text list of span dicts with 'start' and 'end' char positions.
            all_start_token_idx_to_text_idx: Per-text mapping from word index to char start.
            all_end_token_idx_to_text_idx: Per-text mapping from word index to char end.

        Returns:
            Per-text list of (word_start, word_end) tuples. Spans that don't align
            to word boundaries are silently dropped.
        """
        word_input_spans = []
        for text_i, spans in enumerate(input_spans):
            # Build reverse lookups: char position -> word index
            start_char_to_word = {
                char_pos: word_idx for word_idx, char_pos in enumerate(all_start_token_idx_to_text_idx[text_i])
            }
            end_char_to_word = {
                char_pos: word_idx for word_idx, char_pos in enumerate(all_end_token_idx_to_text_idx[text_i])
            }

            word_spans = []
            for span in spans:
                word_start = start_char_to_word.get(span["start"])
                word_end = end_char_to_word.get(span["end"])
                if word_start is not None and word_end is not None and word_end >= word_start:
                    word_spans.append((word_start, word_end))
            word_input_spans.append(word_spans)
        return word_input_spans

    def _map_entities_to_original(
        self,
        outputs: List[List[Any]],
        valid_to_orig_idx: List[int],
        all_start_token_idx_to_text_idx: List[List[int]],
        all_end_token_idx_to_text_idx: List[List[int]],
        valid_texts: List[str],
        num_original_texts: int,
    ) -> List[List[Dict[str, Any]]]:
        """Map entity predictions back to original text indices.

        Args:
            outputs: Decoded outputs from model.
            valid_to_orig_idx: Mapping from valid index to original index.
            all_start_token_idx_to_text_idx: Start position mappings.
            all_end_token_idx_to_text_idx: End position mappings.
            valid_texts: Valid (non-empty) texts.
            num_original_texts: Total number of original texts.

        Returns:
            List of entity predictions aligned with original input.
        """
        all_entities = [[] for _ in range(num_original_texts)]

        for valid_i, output in enumerate(outputs):
            orig_i = valid_to_orig_idx[valid_i]
            start_token_idx_to_text_idx = all_start_token_idx_to_text_idx[valid_i]
            end_token_idx_to_text_idx = all_end_token_idx_to_text_idx[valid_i]

            entities = []
            for span in output:
                # Use Span object attributes
                start_text_idx = start_token_idx_to_text_idx[span.start]
                end_text_idx = end_token_idx_to_text_idx[span.end]

                entity = {
                    "start": start_text_idx,
                    "end": end_text_idx,
                    "text": valid_texts[valid_i][start_text_idx:end_text_idx],
                    "label": span.entity_type,
                    "score": span.score,
                }

                if span.class_probs is not None:
                    entity["class_probs"] = span.class_probs

                if getattr(span, "vector", None) is not None:
                    entity["vector"] = span.vector

                if getattr(span, "label_vector", None) is not None:
                    entity["label_vector"] = span.label_vector

                entities.append(entity)

            all_entities[orig_i] = entities

        return all_entities

    def _process_batches(
        self,
        data_loader,
        threshold,
        flat_ner,
        multi_label,
        packing_config=None,
        return_class_probs=False,
        word_input_spans=None,
        return_vectors=False,
        return_label_vectors=False,
        **external_inputs,
    ):
        """Shared batch processing logic using modular run_batch and decode_batch."""
        outputs = []
        batch_offset = 0

        for batch in data_loader:
            run_kwargs = {
                "threshold": threshold,
                "packing_config": packing_config,
                "move_to_device": True,
                **external_inputs,
            }
            if return_vectors:
                run_kwargs["return_vectors"] = True
            model_output = self.run_batch(batch, **run_kwargs)

            batch_input_spans = None
            if word_input_spans is not None:
                current_batch_size = len(batch["tokens"])
                batch_input_spans = word_input_spans[batch_offset : batch_offset + current_batch_size]
                batch_offset += current_batch_size

            decode_kwargs = {
                "threshold": threshold,
                "flat_ner": flat_ner,
                "multi_label": multi_label,
                "return_class_probs": return_class_probs,
                "input_spans": batch_input_spans,
            }
            if return_vectors:
                decode_kwargs["return_vectors"] = True
            if return_label_vectors:
                decode_kwargs["return_label_vectors"] = True
            decoded = self.decode_batch(model_output, batch, **decode_kwargs)
            outputs.extend(decoded)

        return outputs

    def prepare_batch(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        input_spans: List[List[Dict]] | None = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Prepare raw inputs for inference (tokenization and normalization).

        This method handles text normalization, tokenization, and span conversion.
        Use this as the first step in the inference pipeline.

        Args:
            texts: Single text string or list of texts.
            labels: Entity labels as strings, a label-to-description mapping, or per-text label sets.
            input_spans: Optional pre-defined spans to classify (character positions).
            **kwargs: Additional keyword arguments passed to the data processor.

        Returns:
            Dictionary containing:
                - input_x: List of input dicts ready for collation
                - tokens: Tokenized texts
                - start_token_map: Per-text mapping from token idx to char start
                - end_token_map: Per-text mapping from token idx to char end
                - word_input_spans: Spans converted to word indices (or None)
                - entity_types: Model-facing entity prompts
                - label_names: Public entity label names
                - valid_texts: Non-empty texts that will be processed
                - valid_to_orig_idx: Mapping from valid indices to original indices
                - num_original: Total number of original texts
        """
        if isinstance(texts, str):
            texts = [texts]

        if getattr(getattr(self, "config", None), "precomputed_prompts_mode", False) and _has_label_descriptions(
            labels
        ):
            raise ValueError("Label descriptions are not supported with precomputed prompt embeddings")

        num_original = len(texts)
        valid_texts, valid_to_orig_idx = self._filter_valid_texts(texts)
        entity_types, label_names = _normalize_labels(labels, num_original, valid_to_orig_idx)

        if not valid_texts:
            return {
                "input_x": [],
                "tokens": [],
                "start_token_map": [],
                "end_token_map": [],
                "word_input_spans": None,
                "entity_types": [],
                "label_names": [],
                "valid_texts": [],
                "valid_to_orig_idx": [],
                "num_original": num_original,
            }

        tokens, start_token_map, end_token_map = self.prepare_inputs(valid_texts)

        word_input_spans = None
        if input_spans is not None:
            valid_input_spans = [input_spans[i] for i in valid_to_orig_idx]
            word_input_spans = self._convert_spans_to_word_indices(valid_input_spans, start_token_map, end_token_map)

        input_x = self.prepare_base_input(tokens)

        return {
            "input_x": input_x,
            "tokens": tokens,
            "start_token_map": start_token_map,
            "end_token_map": end_token_map,
            "word_input_spans": word_input_spans,
            "entity_types": entity_types,
            "label_names": label_names,
            "valid_texts": valid_texts,
            "valid_to_orig_idx": valid_to_orig_idx,
            "num_original": num_original,
        }

    def collate_batch(
        self,
        input_x: List[Dict[str, Any]],
        entity_types: List[str] | List[List[str]],
        collator: Any | None = None,
        label_names: List[str] | List[List[str]] | None = None,
    ) -> Dict[str, Any]:
        """Collate prepared inputs into a tensor batch.

        Args:
            input_x: List of input dicts from prepare_batch.
            entity_types: Entity type labels.
            collator: Optional pre-created collator instance. If None, creates one.
            label_names: Optional public names corresponding to model-facing entity prompts.

        Returns:
            Collated batch dictionary with tensors ready for the model.
        """
        if collator is None:
            collator = self.data_collator_class(
                self.config,
                data_processor=self.data_processor,
                return_tokens=True,
                return_entities=True,
                return_id_to_classes=True,
                prepare_labels=False,
            )

        batch = collator(input_x, entity_types=entity_types)
        _remap_id_to_classes(batch, entity_types, label_names)
        return batch

    def _detect_standard_span_grid(
        self,
        batch: Dict[str, Any],
        external_inputs: Dict[str, Any] | None = None,
    ) -> bool | None:
        """Verify on CPU whether ``span_idx`` matches the standard sliding-window grid.

        Called before moving tensors to GPU so layout verification never triggers a
        device-to-host sync or a ``torch.compile`` graph break.
        """
        if self.is_runtime_model:
            return None
        core_model = self._core_model()
        span_rep_layer = getattr(core_model, "span_rep_layer", None)
        if (
            core_model.training
            or hasattr(core_model, "decoder")
            or not isinstance(span_rep_layer, SpanRepLayer)
            or not span_rep_layer.supports_direct_scoring()
        ):
            return None
        external_inputs = external_inputs or {}
        if "is_standard_span_grid" in external_inputs or "is_standard_span_grid" in batch:
            return None
        span_idx = external_inputs.get("span_idx", batch.get("span_idx"))
        if span_idx is None:
            return None
        span_mask = external_inputs.get("span_mask", batch.get("span_mask"))
        max_width = getattr(self.config, "max_width", None)
        if not max_width:
            return None
        return is_standard_span_grid(span_idx, span_mask, max_width)

    @torch.inference_mode()
    def run_batch(
        self,
        batch: Dict[str, Any],
        threshold: float = 0.5,
        packing_config: InferencePackingConfig | None = None,
        move_to_device: bool = True,
        return_vectors: bool = False,
        **external_inputs,
    ) -> Any:
        """Run model forward pass on a collated batch.

        Args:
            batch: Collated batch from collate_batch.
            threshold: Confidence threshold for predictions.
            packing_config: Optional inference packing configuration.
            move_to_device: Whether to move tensors to model device.
            return_vectors: Whether to retain span representations for decoding.
            **external_inputs: Additional inputs to pass to the model.

        Returns:
            Model output containing logits and span information.
        """
        labels_gather_indices = batch.get("labels_gather_indices")
        if (
            self.is_runtime_model
            and isinstance(labels_gather_indices, torch.Tensor)
            and labels_gather_indices.shape[0] > 1
        ):
            raise ValueError(
                "Batched per-row labels are not supported by existing bi-encoder ONNX graphs; "
                "use inference() or collate singleton batches"
            )

        standard_span_grid = None if return_vectors else self._detect_standard_span_grid(batch, external_inputs)

        if move_to_device and not self.is_runtime_model:
            device = self.device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        model_inputs = {**self._forward_inputs(batch), **external_inputs}
        if standard_span_grid is not None:
            model_inputs["is_standard_span_grid"] = standard_span_grid
        if packing_config is not None:
            model_inputs["packing_config"] = packing_config

        if return_vectors:
            model_inputs = {**model_inputs, "return_embeddings": True}
        model_output = self.model(**model_inputs, threshold=threshold)
        return model_output

    def decode_batch(
        self,
        model_output: Any,
        batch: Dict[str, Any],
        threshold: float | List[float] = 0.5,
        flat_ner: bool | List[bool] = True,
        multi_label: bool | List[bool] = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
    ) -> List[List[Any]]:
        """Decode model output into entity predictions.

        Args:
            model_output: Output from run_batch.
            batch: The collated batch (needs 'tokens' and 'id_to_classes').
            threshold: Confidence threshold for predictions.
            flat_ner: Whether to use flat NER (no overlapping entities).
            multi_label: Whether to allow multiple labels per span.
            return_class_probs: Whether to include class probabilities.
            input_spans: Optional word-level input spans to classify.
            return_vectors: Whether to attach a contextual vector to every returned span.
            return_label_vectors: Whether to attach the matched scoring-time label vector.

        Returns:
            List of entity lists (one per text in batch).
        """
        model_logits = model_output[0]
        if not isinstance(model_logits, torch.Tensor):
            model_logits = torch.from_numpy(model_logits)

        decoded = self.decoder.decode(
            batch["tokens"],
            batch["id_to_classes"],
            model_logits,
            span_idx=model_output.span_idx,
            span_mask=model_output.span_mask,
            span_logits=model_output.span_logits,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )
        _attach_entity_vectors(
            decoded,
            model_output,
            self.config,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
        )
        return decoded

    def map_entities_to_text(
        self,
        decoded: List[List[Any]],
        valid_texts: List[str],
        valid_to_orig_idx: List[int],
        start_token_map: List[List[int]],
        end_token_map: List[List[int]],
        num_original: int,
    ) -> List[List[Dict[str, Any]]]:
        """Map decoded entities back to character positions in original texts.

        Args:
            decoded: Decoded entity spans from decode_batch.
            valid_texts: List of valid (non-empty) texts.
            valid_to_orig_idx: Mapping from valid indices to original indices.
            start_token_map: Per-text token-to-char-start mapping.
            end_token_map: Per-text token-to-char-end mapping.
            num_original: Total number of original texts.

        Returns:
            List of entity dicts aligned with original input texts.
        """
        return self._map_entities_to_original(
            decoded,
            valid_to_orig_idx,
            start_token_map,
            end_token_map,
            valid_texts,
            num_original,
        )

    def create_collator(self) -> Any:
        """Create a data collator instance for batch collation.

        Useful for serve.py to create a reusable collator.

        Returns:
            Configured data collator instance.
        """
        return self.data_collator_class(
            self.config,
            data_processor=self.data_processor,
            return_tokens=True,
            return_entities=True,
            return_id_to_classes=True,
            prepare_labels=False,
        )

    @torch.no_grad()
    def inference(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        batch_size: int = 8,
        packing_config: InferencePackingConfig | None = None,
        input_spans: List[List[Dict]] | None = None,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **external_inputs,
    ) -> List[List[Dict[str, Any]]]:
        """Predict entities for a batch of texts.

        Args:
            texts: A list of input texts to predict entities for or a single text string.
            labels: Shared or per-text entity labels, optionally mapped to descriptions.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            multi_label: Whether to allow multiple labels per token. Defaults to False.
            batch_size: Batch size for processing. Defaults to 8.
            packing_config: Configuration describing how to pack encoder inputs. When None
                the instance-level configuration set via configure_inference_packing is used.
            input_spans: Input entity spans that should be classified by the model.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **external_inputs: Additional inputs to pass to the model.

        Returns:
            List of lists with predicted entities, where each entity is a dictionary containing:
                - start: Start character position
                - end: End character position
                - text: Entity text
                - label: Entity type
                - score: Confidence score
                - class_probs: (optional) Dictionary mapping class names to probabilities (top 5)
        """
        self.eval()

        if (return_vectors or return_label_vectors) and self.is_runtime_model:
            raise NotImplementedError(
                "Entity and label vectors are not available from the current ONNX/OpenVINO exports"
            )

        prepared = self.prepare_batch(texts, labels, input_spans)

        if not prepared["valid_texts"]:
            return [[] for _ in range(prepared["num_original"])]

        collator = self.create_collator()

        def collate_fn(indices):
            entity_types = _entity_types_for_chunk(prepared["entity_types"], indices)
            label_names = prepared.get("label_names")
            label_names = entity_types if label_names is None else _entity_types_for_chunk(label_names, indices)
            batch = self.collate_batch(
                [prepared["input_x"][i] for i in indices],
                entity_types,
                collator,
            )
            _remap_id_to_classes(batch, entity_types, label_names)
            return batch

        loader_batch_size = batch_size
        entity_types = prepared["entity_types"]
        has_per_row_entity_types = bool(entity_types and isinstance(entity_types[0], list))
        needs_per_row_label_layout = has_per_row_entity_types and (
            not entity_types[0] or any(row != entity_types[0] for row in entity_types[1:])
        )
        if (
            self.is_runtime_model
            and isinstance(self.data_processor, (BiEncoderSpanProcessor, BiEncoderTokenProcessor))
            and needs_per_row_label_layout
        ):
            # Existing bi-encoder ONNX graphs expose one shared label matrix and
            # cannot consume the per-row gather metadata used by the PyTorch model.
            loader_batch_size = 1

        num_examples = len(prepared["input_x"])
        data_loader = (
            collate_fn(range(start, min(start + loader_batch_size, num_examples)))
            for start in range(0, num_examples, loader_batch_size)
        )

        active_packing = packing_config if packing_config is not None else self._inference_packing_config

        outputs = self._process_batches(
            data_loader,
            threshold,
            flat_ner,
            multi_label,
            packing_config=active_packing,
            return_class_probs=return_class_probs,
            word_input_spans=prepared["word_input_spans"],
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **external_inputs,
        )

        all_entities = self.map_entities_to_text(
            outputs,
            prepared["valid_texts"],
            prepared["valid_to_orig_idx"],
            prepared["start_token_map"],
            prepared["end_token_map"],
            prepared["num_original"],
        )

        return all_entities

    def predict_entities(
        self,
        text: str,
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Predict entities for a single text input.

        Args:
            text: The input text to predict entities for.
            labels: The labels to predict.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            multi_label: Whether to allow multiple labels per entity. Defaults to False.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **kwargs: Additional arguments passed to inference.

        Returns:
            List of entity predictions as dictionaries.
        """
        return self.inference(
            [text],
            labels,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **kwargs,
        )[0]

    def batch_predict_entities(
        self,
        texts: List[str],
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """Predict entities for multiple texts.

        DEPRECATED: Use `inference` instead.

        This method will be removed in a future release. It now forwards to
        `GLiNER.inference(...)` to perform inference.

        Args:
            texts: Input texts.
            labels: Labels to predict.
            flat_ner: Use flat NER. Defaults to True.
            threshold: Confidence threshold. Defaults to 0.5.
            multi_label: Allow multiple labels per token/entity. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **kwargs: Extra arguments forwarded to inference (e.g., batch_size).

        Returns:
            List of entity predictions for each text.
        """
        warnings.warn(
            "GLiNER.batch_predict_entities is deprecated and will be removed in a future release. "
            "Please use GLiNER.inference instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.inference(
            texts,
            labels,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **kwargs,
        )

    def _evaluation_labels(
        self,
        test_data: List[Dict[str, Any]],
        annotation_key: str = "ner",
        label_prefix: str = "ner",
    ) -> List[str] | List[List[str]]:
        """Return the labels to evaluate ``test_data`` against when none are given."""
        is_ner = annotation_key == "ner"
        if getattr(self.config, "precomputed_prompts_mode", False):
            stored = getattr(self.config, "id_to_classes" if is_ner else "rel_id_to_classes", None)
            if stored:
                return list(stored.values())

        labels = resolve_label_candidates(test_data, annotation_key, label_prefix)
        per_example = bool(labels) and isinstance(labels[0], list)

        largest = max(map(len, labels)) if per_example else len(labels)
        if largest > self.config.max_types:
            warnings.warn(
                f"Evaluating with {largest} {annotation_key} candidate types per example, more than the "
                f"{self.config.max_types} (max_types) the model is trained with. Pass the label types "
                "explicitly to evaluate a smaller set.",
                stacklevel=4,  # evaluate() is wrapped by torch.no_grad
            )

        if is_ner:
            # Same fallback as in training when there are no candidate entity types.
            return [example_labels or [""] for example_labels in labels] if per_example else labels or [""]
        return labels

    @torch.no_grad()
    def evaluate(
        self,
        test_data: List[Dict[str, Any]],
        flat_ner: bool = False,
        multi_label: bool = False,
        threshold: float = 0.5,
        batch_size: int = 12,
        entity_types: List[str] | None = None,
    ) -> Tuple[Any, float]:
        """Evaluate the model on a given test dataset.

        Args:
            test_data: The test data containing text and entity annotations.
            flat_ner: Whether to use flat NER. Defaults to False.
            multi_label: Whether to use multi-label classification. Defaults to False.
            threshold: The threshold for predictions. Defaults to 0.5.
            batch_size: The batch size for evaluation. Defaults to 12.
            entity_types: Optional list of entity types to evaluate. If None, every example is evaluated
                against all types annotated in the test data, or against its own `ner_labels` if it has
                them. Defaults to None.

        Returns:
            Tuple containing the evaluation output and the F1 score.
        """
        self.eval()
        if entity_types is None:
            entity_types = self._evaluation_labels(test_data)

        # Create the data loader
        collator = self.create_collator()

        def collate_fn(indices):
            batch = [test_data[index] for index in indices]
            return self.collate_batch(batch, _labels_for_batch(entity_types, indices), collator)

        data_loader = torch.utils.data.DataLoader(
            range(len(test_data)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn
        )

        all_preds = self._process_batches(data_loader, threshold, flat_ner, multi_label)
        all_trues = []

        # Iterate over data batches
        for batch in data_loader:
            all_trues.extend(batch["entities"])

        # Evaluate the predictions
        evaluator = BaseNEREvaluator(all_trues, all_preds)
        out, f1 = evaluator.evaluate()

        return out, f1

    def compress_prompt_embeddings(
        self,
        texts: List[str],
        labels: List[str],
        rel_labels: List[str] | None = None,
        batch_size: int = 8,
        distill: bool = False,
        distill_threshold: float = 0.3,
        distill_epochs: int = 3,
        distill_lr: float = 1e-5,
        distill_batch_size: int | None = None,
        distill_output_dir: str = "./distill_ckpt",
        distill_train_kwargs: Dict[str, Any] | None = None,
    ) -> None:
        """Precompute averaged prompt embeddings for each label.

        Runs the normal forward pass over (texts, labels) pairs, extracts the
        per-label prompt embedding from each example, and stores the mean per
        label on the underlying model. Sets ``config.precomputed_prompts_mode``
        to True so subsequent inference/training will skip label-prepending and
        look up the stored embeddings instead. Relation labels are supported for
        relation-extraction models via ``rel_labels``.

        When ``distill=True``, the raw (pre-compression) model first generates
        pseudo-labels over ``texts``; the method then compresses prompt
        embeddings and fine-tunes the compressed model on those pseudo-labels
        so quality recovers end-to-end in a single call.

        Args:
            texts: List of raw input texts used as contexts for averaging.
            labels: Entity labels to compress.
            rel_labels: Optional relation labels (relex models only).
            batch_size: Batch size used while running the model.
            distill: If True, generate pseudo-labels with the raw model over
                ``texts`` and fine-tune the compressed model on them.
            distill_threshold: Confidence threshold for pseudo-label generation.
            distill_epochs: Number of fine-tuning epochs.
            distill_lr: Fine-tuning learning rate.
            distill_batch_size: Batch size for fine-tuning (defaults to ``batch_size``).
            distill_output_dir: Output directory passed to ``train_model``.
            distill_train_kwargs: Extra kwargs forwarded to ``train_model``.
        """
        if not texts or not labels:
            raise ValueError("`texts` and `labels` must both be non-empty.")

        distill_data = None
        if distill:
            self.eval()
            with torch.no_grad():
                distill_data = self._pseudo_label(texts, labels, rel_labels, distill_threshold, batch_size)

        self._compute_prompt_embeddings(
            texts=texts,
            labels=labels,
            rel_labels=rel_labels,
            batch_size=batch_size,
        )

        if distill_data:
            train_kwargs = {
                "num_train_epochs": distill_epochs,
                "max_steps": -1,
                "per_device_train_batch_size": distill_batch_size or batch_size,
                "learning_rate": distill_lr,
                "save_strategy": "no",
                "report_to": "none",
                "logging_steps": 10,
                "remove_unused_columns": False,
            }
            if distill_train_kwargs:
                train_kwargs.update(distill_train_kwargs)
            self.train_model(
                train_dataset=distill_data,
                eval_dataset=None,
                output_dir=distill_output_dir,
                **train_kwargs,
            )
            self.eval()

    def _pseudo_label(
        self, texts: List[str], labels: List[str], rel_labels: List[str] | None, threshold: float, batch_size: int
    ) -> List[Dict[str, Any]]:
        """Return ``texts`` as training samples annotated with the model's own predictions."""
        preds = self.inference(texts, labels, flat_ner=True, threshold=threshold, batch_size=batch_size)
        samples = [self._predictions_to_word_level(t, p) for t, p in zip(texts, preds, strict=False)]
        for sample in samples:
            sample["ner_labels"] = labels
        return samples

    def _predictions_to_word_level(
        self, text: str, preds: List[Dict[str, Any]], relations: List[Dict[str, Any]] | None = None
    ) -> Dict[str, Any]:
        """Convert char-offset predictions to the model's word-level NER format.

        Word boundaries come from the same splitter used at inference. Splitting
        on whitespace keeps punctuation attached to the previous word, so a
        predicted span such as ``Honolulu`` in ``Honolulu,`` matches neither
        word and is dropped from the distillation set.

        Relations refer to their head and tail by position in ``ner``. A relation
        is dropped if its head or tail is dropped.
        """
        pieces = list(self.data_processor.words_splitter(text))
        words = [token for token, _, _ in pieces]
        start_to_widx = {}
        end_to_widx = {}
        for index, (_, start, end) in enumerate(pieces):
            start_to_widx.setdefault(start, index)
            end_to_widx.setdefault(end, index)
        ner = []
        ner_index = {}
        for pred in preds:
            start, end, label = pred["start"], pred["end"], pred["label"].lower()
            span_text = text[start:end]
            start += len(span_text) - len(span_text.lstrip())
            end -= len(span_text) - len(span_text.rstrip())
            word_start = start_to_widx.get(start)
            word_end = end_to_widx.get(end)
            if word_start is not None and word_end is not None and word_end >= word_start:
                ner_index[pred["start"], pred["end"]] = len(ner)
                ner.append((word_start, word_end, label))
        sample = {"tokenized_text": words, "ner": ner}
        if relations is not None:
            sample["relations"] = []
            for relation in relations:
                head, tail = (
                    ner_index.get((relation[role]["start"], relation[role]["end"])) for role in ("head", "tail")
                )
                if head is not None and tail is not None:
                    sample["relations"].append((head, tail, relation["relation"]))
        return sample

    @torch.no_grad()
    def _compute_prompt_embeddings(
        self,
        texts: List[str],
        labels: List[str],
        rel_labels: List[str] | None = None,
        batch_size: int = 8,
    ) -> None:
        self.eval()
        device = self.device
        D = self.config.hidden_size

        # Force the normal (non-precomputed) code path while we compute the stats.
        prev_mode = getattr(self.config, "precomputed_prompts_mode", None)
        self.config.precomputed_prompts_mode = False
        try:
            labels = list(dict.fromkeys(labels))
            rel_labels = list(dict.fromkeys(rel_labels)) if rel_labels else None

            L = len(labels)
            L_rel = len(rel_labels) if rel_labels else 0
            ent_sum = torch.zeros(L, D, device=device)
            rel_sum = torch.zeros(L_rel, D, device=device) if L_rel else None

            tokens, _, _ = self.prepare_inputs(texts)
            input_x = self.prepare_base_input(tokens)

            collator_kwargs = {
                "return_tokens": True,
                "return_entities": True,
                "return_id_to_classes": True,
                "prepare_labels": False,
            }
            if rel_labels is not None:
                collator_kwargs["return_rel_id_to_classes"] = True

            collator = self.data_collator_class(self.config, data_processor=self.data_processor, **collator_kwargs)

            def collate_fn(batch):
                if rel_labels is not None:
                    return collator(batch, entity_types=labels, relation_types=rel_labels)
                return collator(batch, entity_types=labels)

            loader = DataLoader(input_x, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

            for batch in tqdm(loader, desc="Compressing prompts"):
                batch_gpu = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                input_ids = batch_gpu["input_ids"]
                attention_mask = batch_gpu["attention_mask"]

                # Encode once; pull pre-projection prompt embeddings directly.
                token_embeds = self.model.token_rep_layer(input_ids, attention_mask)
                batch_size_e, _, embed_dim_e = token_embeds.shape

                prompts_emb, _ = extract_prompt_features(
                    self.config.class_token_index,
                    token_embeds,
                    input_ids,
                    attention_mask,
                    batch_size_e,
                    embed_dim_e,
                    self.config.embed_ent_token,
                )
                # prompts_emb is (B, L, D) in the canonical `labels` order since we
                ent_sum = ent_sum + prompts_emb.detach().sum(dim=0).to(device)

                if rel_labels is not None and getattr(self.config, "rel_token_index", None) is not None:
                    rel_emb, _ = extract_prompt_features(
                        self.config.rel_token_index,
                        token_embeds,
                        input_ids,
                        attention_mask,
                        batch_size_e,
                        embed_dim_e,
                        self.config.embed_rel_token,
                    )
                    rel_sum = rel_sum + rel_emb.detach().sum(dim=0).to(device)

            avg = ent_sum / len(texts)
            self.model.set_precomputed_prompts(labels, avg, rel=False)
            self.config.id_to_classes = {i + 1: label for i, label in enumerate(labels)}

            if rel_labels is not None:
                rel_avg = rel_sum / len(texts)
                self.model.set_precomputed_prompts(rel_labels, rel_avg, rel=True)
                self.config.rel_id_to_classes = {i + 1: label for i, label in enumerate(rel_labels)}

        except Exception:
            self.config.precomputed_prompts_mode = prev_mode
            raise

        self.config.precomputed_prompts_mode = True


class BaseBiEncoderGLiNER(BaseEncoderGLiNER):
    def _create_data_processor(
        self, config, cache_dir, tokenizer=None, words_splitter=None, local_files_only=False, **kwargs
    ):
        labels_tokenizer = kwargs.get("labels_tokenizer")
        if labels_tokenizer is None:
            labels_tokenizer = _get_auto_tokenizer().from_pretrained(
                config.labels_encoder, cache_dir=cache_dir, local_files_only=local_files_only
            )
        if tokenizer is None:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                config.model_name, cache_dir=cache_dir, local_files_only=local_files_only
            )
            self._set_tokenizer_spec_tokens(tokenizer)

        self.data_processor = self.data_processor_class(
            config, tokenizer, words_splitter, labels_tokenizer=labels_tokenizer
        )
        return self.data_processor

    def resize_embeddings(self, **kwargs):
        warnings.warn("Resizing embeddings is not supported for bi-encoder models.", stacklevel=2)

    @torch.no_grad()
    def encode_labels(self, labels: List[str], batch_size: int = 8) -> torch.FloatTensor:
        """Compute embeddings for labels using the label encoder.

        Args:
            labels: A list of labels to encode.
            batch_size: Batch size for processing labels.

        Returns:
            Tensor containing label embeddings with shape (num_labels, hidden_size).

        Raises:
            NotImplementedError: If the model doesn't have a label encoder.
        """
        if self.config.labels_encoder is None:
            raise NotImplementedError("Labels pre-encoding is supported only for bi-encoder model.")

        # Create a DataLoader for efficient batching
        dataloader = DataLoader(labels, batch_size=batch_size, collate_fn=lambda x: x)

        labels_embeddings = []

        for batch in tqdm(dataloader, desc="Encoding labels"):
            tokenized_labels = self.data_processor.labels_tokenizer(
                batch, return_tensors="pt", truncation=True, padding="max_length"
            ).to(self.device)
            with torch.no_grad():  # Disable gradient calculation for inference
                curr_labels_embeddings = self.model.token_rep_layer.encode_labels(**tokenized_labels)
            labels_embeddings.append(curr_labels_embeddings)

        return torch.cat(labels_embeddings, dim=0)

    @torch.no_grad()
    def batch_predict_with_embeds(
        self,
        texts: List[str],
        labels_embeddings: torch.Tensor,
        labels: List[str],
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        batch_size: int = 8,
        packing_config: InferencePackingConfig | None = None,
        input_spans: List[List[Dict]] | None = None,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
    ) -> List[List[Dict[str, Any]]]:
        """Predict entities for a batch of texts using pre-computed label embeddings.

        Args:
            texts: A list of input texts to predict entities for.
            labels_embeddings: Pre-computed embeddings for the labels.
            labels: List of label strings corresponding to the embeddings.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            multi_label: Whether to allow multiple labels per token. Defaults to False.
            batch_size: Batch size for processing. Defaults to 8.
            packing_config: Configuration describing how to pack encoder inputs. When None
                the instance-level configuration set via configure_inference_packing is used.
            input_spans: Input entity spans to limit predictions to. Each span is a dict
                with 'start' and 'end' character positions.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.

        Returns:
            List of lists with predicted entities.
        """
        embedding_input = (
            {"labels_embeddings": labels_embeddings} if self.is_runtime_model else {"labels_embeds": labels_embeddings}
        )
        all_entities = self.inference(
            texts,
            labels,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            batch_size=batch_size,
            packing_config=packing_config,
            input_spans=input_spans,
            return_class_probs=return_class_probs,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **embedding_input,
        )

        return all_entities

    def predict_with_embeds(
        self,
        text,
        labels_embeddings,
        labels,
        flat_ner=True,
        threshold=0.5,
        multi_label=False,
        return_class_probs=False,
        *,
        return_vectors=False,
        return_label_vectors=False,
        **kwargs,
    ):
        """Predict entities for a single text input using pre-computed label embeddings.

        Args:
            text: The input text to predict entities for.
            labels_embeddings: Pre-computed embeddings for the labels.
            labels: List of label strings corresponding to the embeddings.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            multi_label: Whether to allow multiple labels per entity. Defaults to False.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **kwargs: Additional arguments passed to batch_predict_with_embeds.

        Returns:
            List of entity predictions.
        """
        return self.batch_predict_with_embeds(
            [text],
            labels_embeddings,
            labels,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **kwargs,
        )[0]

    def _get_onnx_export_kwargs(self) -> dict[str, Any]:
        """Provide default labels for bi-encoder ONNX export."""
        return {"labels": ["organization", "person", "country"]}

    def _get_base_input_names(self) -> list[str]:
        """Get base input names (text-related inputs).

        Override in child classes for different architectures.
        """
        raise NotImplementedError

    def _get_label_input_names(self) -> list[str]:
        """Get label encoder input names."""
        return ["labels_input_ids", "labels_attention_mask"]

    def _get_embedding_input_name(self) -> str:
        """Get name for pre-computed embeddings input."""
        return "labels_embeddings"

    def _get_base_dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Get base dynamic axes (text-related).

        Override in child classes for different architectures.
        """
        raise NotImplementedError

    def _get_label_dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Get label encoder dynamic axes."""
        return {
            "labels_input_ids": {0: "num_labels", 1: "label_seq_length"},
            "labels_attention_mask": {0: "num_labels", 1: "label_seq_length"},
        }

    def _get_embedding_dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Get pre-computed embeddings dynamic axes."""
        return {
            "labels_embeddings": {0: "num_labels", 1: "hidden_size"},
        }

    def _get_output_spec(self) -> dict[str, Any]:
        """Get output specification.

        Override in child classes for different output shapes.
        """
        raise NotImplementedError

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Build full input spec with label encoder.

        This is the default spec (without pre-computed embeddings).
        """
        base_names = self._get_base_input_names()
        label_names = self._get_label_input_names()

        base_axes = self._get_base_dynamic_axes()
        label_axes = self._get_label_dynamic_axes()
        output_spec = self._get_output_spec()

        return {
            "input_names": base_names + label_names,
            "output_names": ["logits"],
            "dynamic_axes": {**base_axes, **label_axes, **output_spec},
        }

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """
        Create flexible wrapper that handles both modes.

        The wrapper signature adapts based on input spec.
        """
        input_names = self._get_onnx_input_spec()["input_names"]

        class BiEncoderWrapper(nn.Module):
            def __init__(self, core, param_names):
                super().__init__()
                self.core = core
                self.param_names = param_names

            def forward(self, *args):
                # Build kwargs from positional args
                kwargs = dict(zip(self.param_names, args, strict=False))
                out = self.core(**kwargs)
                return out.logits if hasattr(out, "logits") else out[0]

        return BiEncoderWrapper(core_model, input_names)

    def _prepare_onnx_batch(
        self,
        batch: Dict[str, torch.Tensor],
        from_labels_embeddings: bool = False,
        labels: list[str] | None = None,
        **export_kwargs,
    ) -> tuple[tuple, Dict[str, Any]]:
        """
        Prepare batch for bi-encoder export with optional pre-computed embeddings.

        Args:
            batch: Dummy batch
            from_labels_embeddings: If True, use pre-computed embeddings mode
            labels: Labels for embedding computation
            **export_kwargs: Additional arguments

        Returns:
            Tuple of (inputs, spec)
        """
        if from_labels_embeddings:
            if not hasattr(self, "encode_labels"):
                raise RuntimeError("from_labels_embeddings=True requires encode_labels() method")

            # Compute embeddings
            if labels is None:
                labels = batch.get("labels", ["organization", "person", "country"])
            labels_embeds = self.encode_labels(labels).to("cpu")

            # Build spec with embeddings
            base_names = self._get_base_input_names()
            embed_name = self._get_embedding_input_name()

            base_axes = self._get_base_dynamic_axes()
            embed_axes = self._get_embedding_dynamic_axes()
            output_spec = self._get_output_spec()

            spec = {
                "input_names": [*base_names, embed_name],
                "output_names": ["logits"],
                "dynamic_axes": {**base_axes, **embed_axes, **output_spec},
            }

            # Build inputs
            all_inputs = tuple(labels_embeds if name == embed_name else batch[name] for name in spec["input_names"])

            return all_inputs, spec
        else:
            # Use default spec (full bi-encoder)
            return super()._prepare_onnx_batch(batch, **export_kwargs)


class UniEncoderSpanGLiNER(BaseEncoderGLiNER):
    config_class = UniEncoderSpanConfig
    model_class = UniEncoderSpanModel
    data_processor_class = UniEncoderSpanProcessor
    data_collator_class = UniEncoderSpanDataCollator
    decoder_class = SpanDecoder
    _supports_static_shapes = True

    def _prepare_onnx_batch(self, batch, static_shapes: bool = False, **export_kwargs):
        """Add the ``prompts_mask`` input when ``static_shapes`` asks for a graph sized from input shapes."""
        spec = self._get_onnx_input_spec()
        if static_shapes and "prompts_mask" not in spec["input_names"]:
            spec = {
                **spec,
                "input_names": [*spec["input_names"], "prompts_mask"],
                "dynamic_axes": {**spec["dynamic_axes"], "prompts_mask": {0: "batch_size", 1: "num_classes"}},
            }
        return super()._prepare_onnx_batch(batch, spec=spec, **export_kwargs)

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Define ONNX input specification for UniEncoderSpan model."""
        return {
            "input_names": [
                "input_ids",
                "attention_mask",
                "words_mask",
                "text_lengths",
                "span_idx",
                "span_mask",
            ],
            "output_names": ["logits"],
            "dynamic_axes": {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "words_mask": {0: "batch_size", 1: "sequence_length"},
                "text_lengths": {0: "batch_size", 1: "value"},
                "span_idx": {0: "batch_size", 1: "num_spans", 2: "idx"},
                "span_mask": {0: "batch_size", 1: "num_spans"},
                "logits": {
                    0: "batch_size",
                    1: "sequence_length",
                    2: "num_spans",
                    3: "num_classes",
                },
            },
        }

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """Create wrapper for UniEncoderSpan ONNX export."""

        class UniEncoderSpanWrapper(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core

            def forward(
                self,
                input_ids,
                attention_mask,
                words_mask,
                text_lengths,
                span_idx,
                span_mask,
                prompts_mask=None,
            ):
                out = self.core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    words_mask=words_mask,
                    text_lengths=text_lengths,
                    span_idx=span_idx,
                    span_mask=span_mask,
                    prompts_mask=prompts_mask,
                )
                return out.logits if hasattr(out, "logits") else out[0]

        return UniEncoderSpanWrapper(core_model)


class StreamingSpanGLiNER(BaseEncoderGLiNER):
    """Causal-decoder span model with optional per-session streaming state."""

    # Session logits are merged across calls, so a per-call head would be inconsistent.
    supports_calibrator = False

    config_class = StreamingSpanConfig
    model_class = StreamingSpanModel
    data_processor_class = StreamingSpanProcessor
    data_collator_class = StreamingSpanDataCollator
    decoder_class = SpanDecoder

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._session_cache = SessionCacheManager()
        self._stream_execution_lock = RLock()

    @classmethod
    def _get_tokenizer_source(cls, config):
        return config.model_name

    def _get_special_tokens(self):
        return [self.config.label_token, self.config.sep_token]

    def _create_data_processor(
        self, config, cache_dir, tokenizer=None, words_splitter=None, local_files_only=False, **kwargs
    ):
        if tokenizer is None:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                config.model_name, cache_dir=cache_dir, local_files_only=local_files_only
            )
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
            else:
                tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        if words_splitter is None:
            words_splitter = WordsSplitter(config.words_splitter_type)
        self.data_processor = self.data_processor_class(config, tokenizer, words_splitter)
        return self.data_processor

    @staticmethod
    def _resize_token_embeddings(instance, _config_instance, tokenizer, resize_token_embeddings=True):
        """Match the real decoder embedding rows before checkpoint weights load.

        StreamingSpan checkpoints can have valid saved special-token indices while
        an older or absent nested decoder config still advertises the backbone's
        pre-extension vocabulary.  The generic sentinel check cannot detect that
        shape mismatch, so this architecture always compares the actual module to
        its tokenizer when resizing is enabled.
        """
        if not resize_token_embeddings:
            return
        if tokenizer is not None:
            tokenizer.add_tokens(instance._get_special_tokens(), special_tokens=True)
        instance.resize_embeddings()

    def set_class_indices(self):
        tokenizer = self.data_processor.transformer_tokenizer
        label_token_id = tokenizer.convert_tokens_to_ids(self.config.label_token)
        sep_token_id = tokenizer.convert_tokens_to_ids(self.config.sep_token)
        if label_token_id is None or label_token_id == tokenizer.unk_token_id:
            raise ValueError(f"Label token {self.config.label_token!r} is not registered in the tokenizer")
        if sep_token_id is None or sep_token_id == tokenizer.unk_token_id:
            raise ValueError(f"Separator token {self.config.sep_token!r} is not registered in the tokenizer")
        self.config.class_token_index = label_token_id
        self.config.sep_token_index = sep_token_id

    def resize_embeddings(self, set_class_token_index=True):
        if set_class_token_index:
            self.set_class_indices()
        tokenizer_size = len(self.data_processor.transformer_tokenizer)
        decoder_model = self.model.token_rep_layer.decoder_layer.model
        if decoder_model.get_input_embeddings().num_embeddings != tokenizer_size:
            embedding_weight = decoder_model.get_input_embeddings().weight
            if embedding_weight.is_meta:
                # Mean/covariance initialization calls Tensor.item(), which is
                # unavailable on shape-only meta tensors. Checkpoint loading
                # replaces every resized row immediately afterward.
                decoder_model.resize_token_embeddings(tokenizer_size, mean_resizing=False)
            else:
                decoder_model.resize_token_embeddings(tokenizer_size)
        embedding_size = decoder_model.get_input_embeddings().num_embeddings
        self.config.vocab_size = embedding_size
        self.config.decoder_config = decoder_model.config
        self.config.decoder_config.vocab_size = embedding_size

    def _get_freezable_components(self):
        components = super()._get_freezable_components()
        components["decoder_backbone"] = self.model.token_rep_layer.decoder_layer.model
        components["labels_encoder"] = self.model.labels_encoder
        return components

    def clear_session(self, session_id: str | List[str]) -> None:
        """Remove one or more cached inference sessions."""
        self._session_cache.clear(session_id)

    def clear_sessions(self) -> None:
        """Remove every cached inference session."""
        self._session_cache.clear()

    def create_streaming_batch(self, session_ids: List[str], labels: List[str]):
        """Create a persistent fixed-order streaming batch."""
        return StreamingBatch(self, session_ids, labels)

    def create_async_streaming_engine(
        self,
        *,
        max_batch_size: int = 32,
        batch_wait_timeout_ms: float = 2.0,
        queue_capacity: int = 4096,
    ):
        """Create an asynchronous dynamic-microbatch streaming engine."""
        return AsyncStreamingEngine(
            self,
            max_batch_size=max_batch_size,
            batch_wait_timeout_ms=batch_wait_timeout_ms,
            queue_capacity=queue_capacity,
        )

    @property
    def session_count(self) -> int:
        """Return the number of currently cached sessions."""
        return len(self._session_cache)

    def _collate_session_tokens(self, tokens, labels, include_prompt):
        return self._collate_session_batch(
            [list(tokens)],
            [list(labels)],
            include_prompt=include_prompt,
        )

    def _collate_session_batch(
        self,
        tokens_batch,
        labels_batch,
        *,
        include_prompt,
        span_candidates=None,
    ):
        """Collate one streaming step for multiple independent session rows."""
        if len(tokens_batch) != len(labels_batch):
            raise ValueError("tokens_batch and labels_batch must have the same length")
        if not tokens_batch:
            raise ValueError("At least one streaming row is required")

        include_flags = (
            [include_prompt] * len(tokens_batch) if isinstance(include_prompt, bool) else list(include_prompt)
        )
        if len(include_flags) != len(tokens_batch):
            raise ValueError("include_prompt must have one value per streaming row")

        class_to_ids = []
        id_to_classes = []
        for labels in labels_batch:
            class_to_id = {label: index + 1 for index, label in enumerate(labels)}
            class_to_ids.append(class_to_id)
            id_to_classes.append({index: label for label, index in class_to_id.items()})

        if span_candidates is None:
            span_candidates = [
                prepare_streaming_span_idx(
                    0,
                    len(tokens),
                    self.config.max_width,
                    recompute_all=True,
                )
                for tokens in tokens_batch
            ]
        if len(span_candidates) != len(tokens_batch):
            raise ValueError("span_candidates must have one value per streaming row")

        span_idx = pad_sequence(
            [candidate[0] for candidate in span_candidates],
            batch_first=True,
            padding_value=0,
        )
        span_mask = pad_sequence(
            [candidate[1].bool() for candidate in span_candidates],
            batch_first=True,
            padding_value=False,
        )
        raw_batch = {
            "tokens": [list(tokens) for tokens in tokens_batch],
            "classes_to_id": class_to_ids,
            "id_to_classes": id_to_classes,
            "span_idx": span_idx,
            "span_mask": span_mask,
            "seq_length": torch.tensor(
                [[len(tokens)] for tokens in tokens_batch],
                dtype=torch.long,
            ),
        }
        model_input = self.data_processor.collate_fn(
            raw_batch,
            prepare_labels=False,
            include_prompt=include_flags,
            truncation=False,
        )
        model_input.update(
            {
                "span_idx": raw_batch["span_idx"],
                "span_mask": raw_batch["span_mask"],
                "text_lengths": raw_batch["seq_length"],
                "tokens": raw_batch["tokens"],
                "id_to_classes": raw_batch["id_to_classes"],
            }
        )
        return model_input

    def _decoder_context_limit(self) -> int | None:
        configured = getattr(self.config, "max_cache_length", None)
        decoder_config = self.model.token_rep_layer.decoder_layer.model.config
        backbone_limit = getattr(decoder_config, "max_position_embeddings", None)
        if backbone_limit is None:
            backbone_limit = getattr(decoder_config, "n_positions", None)
        if configured is None:
            return backbone_limit
        return min(configured, backbone_limit) if backbone_limit is not None else configured

    def _create_session_cache(self):
        decoder_config = self.model.token_rep_layer.decoder_layer.model.config
        return create_reusable_cache(
            decoder_config,
            max_cache_length=self._decoder_context_limit(),
        )

    def _validate_context_length(self, length: int, session_id: str) -> None:
        limit = self._decoder_context_limit()
        if limit is not None and length > limit:
            raise ValueError(
                f"Session {session_id!r} would contain {length} decoder tokens, exceeding "
                f"the configured context limit of {limit}. Clear the session before continuing."
            )

    @staticmethod
    def _compact_row(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        compact = values[valid]
        return compact, torch.ones(compact.size(0), dtype=torch.bool, device=compact.device)

    @staticmethod
    def _reserve_word_cache(
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        compact = values[valid]
        capacity = max(DEFAULT_CACHE_INITIAL_CAPACITY, compact.size(0))
        storage = compact.new_empty(capacity, compact.size(-1))
        storage_mask = torch.zeros(capacity, dtype=torch.bool, device=compact.device)
        storage[: compact.size(0)].copy_(compact)
        storage_mask[: compact.size(0)] = True
        return storage, storage_mask

    @staticmethod
    def _merge_session_span_logits(
        previous: Dict[Tuple[int, int], torch.Tensor],
        model_output: Any,
        *,
        replace_all: bool = False,
        batch_index: int = 0,
        class_count: int | None = None,
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Update the CPU span-score history with candidates from one session call."""
        logits = model_output.logits
        if not isinstance(logits, torch.Tensor):
            logits = torch.as_tensor(logits)
        if logits.dim() == 4:
            logits = logits.flatten(1, 2)
        if logits.dim() != 3:
            raise ValueError("Session span logits must have shape (batch, num_spans, num_classes)")
        if not 0 <= batch_index < logits.size(0):
            raise IndexError("batch_index is outside the model output batch")

        span_idx = model_output.span_idx.view(logits.size(0), -1, 2)
        span_mask = model_output.span_mask.view(logits.size(0), -1).bool()
        if span_idx.size(1) != logits.size(1) or span_mask.size(1) != logits.size(1):
            raise ValueError("Session span indices, mask, and logits must describe the same candidates")

        row_mask = span_mask[batch_index]
        valid_idx = span_idx[batch_index, row_mask].detach().cpu()
        valid_logits = logits[batch_index, row_mask]
        if class_count is not None:
            valid_logits = valid_logits[..., :class_count]
        valid_logits = valid_logits.detach().cpu()
        merged = {} if replace_all else previous.copy()
        for boundary, scores in zip(valid_idx.tolist(), valid_logits, strict=False):
            merged[(int(boundary[0]), int(boundary[1]))] = scores.clone()
        return merged

    def _state_from_output(
        self,
        session_id,
        labels,
        batch,
        model_output,
        text,
        tokens,
        char_starts,
        char_ends,
        *,
        batch_index=0,
        past_key_values=None,
        label_names=None,
    ):
        current_attention = (
            batch["label_attention_mask"] if "label_attention_mask" in batch else batch["attention_mask"]
        )
        valid_tokens = current_attention[batch_index].bool()
        input_ids = batch["input_ids"][batch_index][valid_tokens]
        token_word_mask = batch["words_mask"][batch_index][valid_tokens]

        raw_words, raw_word_mask = self._reserve_word_cache(
            model_output.past_word_embeddings[batch_index],
            model_output.past_word_mask[batch_index],
        )
        raw_prompts, prompt_mask = self._compact_row(
            model_output.cached_prompts_embedding[batch_index],
            model_output.cached_prompts_mask[batch_index],
        )
        cached_length = input_ids.size(0)
        return CacheState(
            past_key_values=(model_output.past_key_values if past_key_values is None else past_key_values),
            input_ids=input_ids.detach(),
            attention_mask=torch.ones_like(input_ids),
            token_word_mask=token_word_mask.detach(),
            past_word_embeddings=raw_words.detach(),
            past_word_mask=raw_word_mask.detach(),
            prompts_embedding=raw_prompts.detach(),
            prompts_mask=prompt_mask.detach(),
            cached_length=cached_length,
            next_position_id=cached_length,
            session_id=session_id,
            labels=tuple(labels),
            label_names=tuple(label_names) if label_names is not None else None,
            text=text,
            tokens=list(tokens),
            char_starts=list(char_starts),
            char_ends=list(char_ends),
            span_logits=self._merge_session_span_logits(
                {},
                model_output,
                replace_all=True,
                batch_index=batch_index,
                class_count=len(labels),
            ),
        )

    def _decode_session_output(
        self,
        state,
        threshold,
        flat_ner,
        multi_label,
        return_class_probs,
    ):
        if not state.span_logits:
            return []

        label_names = state.label_names if state.label_names is not None else state.labels
        id_to_classes = {index + 1: label for index, label in enumerate(label_names)}
        ordered_scores = sorted(state.span_logits.items())
        span_idx = torch.tensor(
            [[boundary for boundary, _ in ordered_scores]],
            dtype=torch.long,
        )
        span_logits = torch.stack([scores for _, scores in ordered_scores]).float().unsqueeze(0)
        span_mask = torch.ones(span_idx.shape[:2], dtype=torch.bool)
        decoded = self.decoder.decode(
            [state.tokens],
            id_to_classes,
            span_logits,
            span_idx=span_idx,
            span_mask=span_mask,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
        )[0]

        entities = []
        for span in decoded:
            if span.start < 0 or span.end >= len(state.char_ends):
                continue
            start = state.char_starts[span.start]
            end = state.char_ends[span.end]
            entity = {
                "start": start,
                "end": end,
                "text": state.text[start:end],
                "label": span.entity_type,
                "score": span.score,
            }
            if span.class_probs is not None:
                entity["class_probs"] = span.class_probs
            entities.append(entity)
        return entities

    def _prepare_session_item(self, text, labels, session_id, recompute, label_names=None):
        """Prepare semantic and token metadata for one streaming append."""
        label_names = tuple(labels if label_names is None else label_names)
        state = self._session_cache.get(session_id)
        if state is not None and not recompute:
            previous_names = state.label_names if state.label_names is not None else state.labels
            if state.labels != tuple(labels) or previous_names != label_names:
                raise ValueError(
                    f"Labels for session {session_id!r} changed. Pass recompute=True or clear the session."
                )

        current_tokens, current_starts, current_ends = self.prepare_inputs([text])
        current_tokens = current_tokens[0]
        current_starts = current_starts[0]
        current_ends = current_ends[0]
        char_offset = len(state.text) if state is not None else 0
        return {
            "session_id": session_id,
            "labels": tuple(labels),
            "label_names": label_names,
            "state": state,
            "current_tokens": current_tokens,
            "current_starts": current_starts,
            "current_ends": current_ends,
            "combined_text": (state.text if state is not None else "") + text,
            "combined_tokens": (state.tokens if state is not None else []) + current_tokens,
            "combined_starts": (state.char_starts if state is not None else [])
            + [char_offset + value for value in current_starts],
            "combined_ends": (state.char_ends if state is not None else [])
            + [char_offset + value for value in current_ends],
            "full_recompute": state is None or recompute,
        }

    def _run_full_session_batch(self, items):
        """Run cold or explicitly recomputed sessions in one model forward."""
        tokens_batch = [item["combined_tokens"] for item in items]
        labels_batch = [list(item["labels"]) for item in items]
        batch = self._collate_session_batch(
            tokens_batch,
            labels_batch,
            include_prompt=True,
        )
        batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
        }
        token_counts = batch["attention_mask"].sum(dim=1).tolist()
        for item, token_count in zip(items, token_counts, strict=False):
            self._validate_context_length(int(token_count), item["session_id"])

        model_output = self.model(
            **batch,
            past_key_values=self._create_session_cache(),
        )
        row_caches = split_past_key_values(
            model_output.past_key_values,
            [int(length) for length in token_counts],
            config=self.model.token_rep_layer.decoder_layer.model.config,
            max_cache_length=self._decoder_context_limit(),
        )
        batch["label_attention_mask"] = batch["attention_mask"]

        states = []
        for row, (item, row_cache) in enumerate(zip(items, row_caches, strict=False)):
            states.append(
                self._state_from_output(
                    item["session_id"],
                    item["labels"],
                    batch,
                    model_output,
                    item["combined_text"],
                    item["combined_tokens"],
                    item["combined_starts"],
                    item["combined_ends"],
                    batch_index=row,
                    past_key_values=row_cache,
                    label_names=item["label_names"],
                )
            )
        for state in states:
            self._session_cache.put(state)
        return states

    @staticmethod
    def _stack_session_word_cache(states, capacity):
        reference = states[0].past_word_embeddings
        embeddings = reference.new_empty(
            len(states),
            capacity,
            reference.size(-1),
        )
        mask = torch.zeros(
            len(states),
            capacity,
            dtype=torch.bool,
            device=reference.device,
        )
        for row, state in enumerate(states):
            valid = state.past_word_mask.bool()
            compact = state.past_word_embeddings[valid]
            embeddings[row, : compact.size(0)].copy_(compact)
            mask[row, : compact.size(0)] = True
        return embeddings, mask

    @staticmethod
    def _stack_session_prompts(states):
        max_prompts = max(state.prompts_embedding.size(0) for state in states)
        reference = states[0].prompts_embedding
        embeddings = reference.new_zeros(
            len(states),
            max_prompts,
            reference.size(-1),
        )
        mask = torch.zeros(
            len(states),
            max_prompts,
            dtype=torch.bool,
            device=reference.device,
        )
        for row, state in enumerate(states):
            valid = state.prompts_mask.bool()
            compact = state.prompts_embedding[valid]
            embeddings[row, : compact.size(0)].copy_(compact)
            mask[row, : compact.size(0)] = True
        return embeddings, mask

    @staticmethod
    def _reserve_batched_word_cache(values, mask):
        capacity = max(DEFAULT_CACHE_INITIAL_CAPACITY, values.size(1))
        if capacity == values.size(1):
            return values.detach(), mask.bool().detach()
        storage = values.new_empty(values.size(0), capacity, values.size(2))
        storage_mask = torch.zeros(
            values.size(0),
            capacity,
            dtype=torch.bool,
            device=values.device,
        )
        storage[:, : values.size(1)].copy_(values)
        storage_mask[:, : mask.size(1)] = mask.bool()
        return storage.detach(), storage_mask.detach()

    def _prepare_persistent_batch_items(
        self,
        state,
        session_ids,
        labels,
        texts,
    ):
        items = []
        for row, (session_id, text) in enumerate(zip(session_ids, texts, strict=False)):
            previous = None if state is None else state.sessions[row]
            current_tokens, current_starts, current_ends = self.prepare_inputs([text])
            current_tokens = current_tokens[0]
            current_starts = current_starts[0]
            current_ends = current_ends[0]
            char_offset = len(previous.text) if previous is not None else 0
            items.append(
                {
                    "session_id": session_id,
                    "labels": tuple(labels),
                    "previous": previous,
                    "current_tokens": current_tokens,
                    "combined_text": (previous.text if previous is not None else "") + text,
                    "combined_tokens": (previous.tokens if previous is not None else []) + current_tokens,
                    "combined_starts": (previous.char_starts if previous is not None else [])
                    + [char_offset + value for value in current_starts],
                    "combined_ends": (previous.char_ends if previous is not None else [])
                    + [char_offset + value for value in current_ends],
                }
            )
        return items

    def _decode_persistent_batch_state(
        self,
        state,
        threshold,
        flat_ner,
        multi_label,
        return_class_probs,
    ):
        return [
            self._decode_session_output(
                session,
                threshold,
                flat_ner,
                multi_label,
                return_class_probs,
            )
            for session in state.sessions
        ]

    @torch.inference_mode()
    def _run_persistent_stream_batch(
        self,
        state,
        session_ids,
        labels,
        texts,
        *,
        threshold,
        flat_ner,
        multi_label,
        return_class_probs,
        recompute,
    ):
        """Advance a fixed-order batch while retaining one batched KV cache."""
        with self._stream_execution_lock:
            if state is not None and state.batch_size != len(session_ids):
                raise ValueError("Persistent streaming batch size cannot change")
            if state is not None and tuple(session.session_id for session in state.sessions) != tuple(session_ids):
                raise ValueError("Persistent streaming session order cannot change")

            if state is not None and not recompute and not any(text.strip() for text in texts):
                return state, self._decode_persistent_batch_state(
                    state,
                    threshold,
                    flat_ner,
                    multi_label,
                    return_class_probs,
                )
            if state is None and not any(text.strip() for text in texts):
                return None, [[] for _ in texts]

            items = self._prepare_persistent_batch_items(
                state,
                session_ids,
                labels,
                texts,
            )
            full_recompute = state is None or recompute

            if full_recompute:
                batch = self._collate_session_batch(
                    [item["combined_tokens"] for item in items],
                    [list(item["labels"]) for item in items],
                    include_prompt=True,
                )
                batch = {
                    key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                    for key, value in batch.items()
                }
                token_counts = batch["attention_mask"].sum(dim=1).long()
                for item, token_count in zip(items, token_counts.tolist(), strict=False):
                    self._validate_context_length(int(token_count), item["session_id"])
                model_output = self.model(
                    **batch,
                    past_key_values=self._create_session_cache(),
                )
                past_words, past_word_mask = self._reserve_batched_word_cache(
                    model_output.past_word_embeddings,
                    model_output.past_word_mask,
                )
                sessions = []
                for row, (item, token_count) in enumerate(zip(items, token_counts.tolist(), strict=False)):
                    sessions.append(
                        CacheState(
                            cached_length=int(token_count),
                            next_position_id=int(token_count),
                            session_id=item["session_id"],
                            labels=item["labels"],
                            text=item["combined_text"],
                            tokens=item["combined_tokens"],
                            char_starts=item["combined_starts"],
                            char_ends=item["combined_ends"],
                            span_logits=self._merge_session_span_logits(
                                {},
                                model_output,
                                replace_all=True,
                                batch_index=row,
                                class_count=len(item["labels"]),
                            ),
                        )
                    )
                new_state = _PersistentBatchState(
                    past_key_values=model_output.past_key_values,
                    attention_mask=batch["attention_mask"].detach(),
                    past_word_embeddings=past_words,
                    past_word_mask=past_word_mask,
                    prompts_embedding=model_output.cached_prompts_embedding.detach(),
                    prompts_mask=model_output.cached_prompts_mask.bool().detach(),
                    cached_lengths=token_counts.to(self.device),
                    next_position_ids=token_counts.to(self.device),
                    sessions=sessions,
                )
                return new_state, self._decode_persistent_batch_state(
                    new_state,
                    threshold,
                    flat_ner,
                    multi_label,
                    return_class_probs,
                )

            span_candidates = []
            for item in items:
                previous = item["previous"]
                if not item["current_tokens"]:
                    span_candidates.append(
                        (
                            torch.zeros((0, 2), dtype=torch.long),
                            torch.zeros(0, dtype=torch.bool),
                        )
                    )
                    continue
                right_context_width = getattr(self.config, "right_context_width", None)
                if right_context_width is None:
                    right_context_width = self.config.max_width
                span_candidates.append(
                    prepare_streaming_span_idx(
                        previous.word_length,
                        len(item["current_tokens"]),
                        self.config.max_width,
                        recompute_all=self.model.span_rep_layer.uses_bidirectional_context,
                        right_context_width=right_context_width,
                    )
                )

            batch = self._collate_session_batch(
                [item["current_tokens"] for item in items],
                [list(item["labels"]) for item in items],
                include_prompt=False,
                span_candidates=span_candidates,
            )
            batch = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
            }
            current_attention = batch["attention_mask"]
            current_counts = current_attention.sum(dim=1).long()
            for item, previous, current_count in zip(items, state.sessions, current_counts.tolist(), strict=False):
                self._validate_context_length(
                    previous.cached_length + int(current_count),
                    item["session_id"],
                )

            physical_length = state.physical_length + batch["input_ids"].size(1)
            context_limit = self._decoder_context_limit()
            if context_limit is not None and physical_length > context_limit:
                raise ValueError(
                    f"Persistent streaming batch would contain {physical_length} physical cache positions, "
                    f"exceeding the configured context limit of {context_limit}. Reset the batch before continuing."
                )

            full_attention = torch.cat([state.attention_mask, current_attention], dim=1)
            position_ids = state.next_position_ids.unsqueeze(1) + torch.arange(
                batch["input_ids"].size(1),
                device=self.device,
            ).unsqueeze(0)
            past_word_lengths = torch.tensor(
                [session.word_length for session in state.sessions],
                dtype=torch.long,
                device=self.device,
            )
            model_output = self.model(
                input_ids=batch["input_ids"],
                attention_mask=full_attention,
                label_attention_mask=current_attention,
                past_word_length=past_word_lengths,
                past_key_values=state.past_key_values,
                past_word_embeddings=state.past_word_embeddings,
                past_word_mask=state.past_word_mask,
                prompts_embedding=state.prompts_embedding,
                prompts_embedding_mask=state.prompts_mask,
                words_mask=batch["words_mask"],
                text_lengths=batch["text_lengths"],
                span_idx=batch["span_idx"],
                span_mask=batch["span_mask"],
                position_ids=position_ids,
            )

            sessions = []
            for row, (item, previous, current_count) in enumerate(
                zip(items, state.sessions, current_counts.tolist(), strict=False)
            ):
                sessions.append(
                    CacheState(
                        cached_length=previous.cached_length + int(current_count),
                        next_position_id=previous.next_position + int(current_count),
                        session_id=item["session_id"],
                        labels=item["labels"],
                        text=item["combined_text"],
                        tokens=item["combined_tokens"],
                        char_starts=item["combined_starts"],
                        char_ends=item["combined_ends"],
                        span_logits=self._merge_session_span_logits(
                            previous.span_logits,
                            model_output,
                            batch_index=row,
                            class_count=len(item["labels"]),
                        ),
                    )
                )

            new_state = _PersistentBatchState(
                past_key_values=model_output.past_key_values,
                attention_mask=full_attention.detach(),
                past_word_embeddings=model_output.past_word_embeddings.detach(),
                past_word_mask=model_output.past_word_mask.bool().detach(),
                prompts_embedding=model_output.cached_prompts_embedding.detach(),
                prompts_mask=model_output.cached_prompts_mask.bool().detach(),
                cached_lengths=state.cached_lengths + current_counts,
                next_position_ids=state.next_position_ids + current_counts,
                sessions=sessions,
            )
            return new_state, self._decode_persistent_batch_state(
                new_state,
                threshold,
                flat_ner,
                multi_label,
                return_class_probs,
            )

    def _run_incremental_session_batch(self, items):
        """Run equal-cache-length warm sessions in one model forward."""
        cached_states = [item["state"].to(self.device) for item in items]
        cached_lengths = {state.cached_length for state in cached_states}
        if len(cached_lengths) != 1:
            raise ValueError("Incremental session batches require equal cached token lengths")
        cached_length = cached_states[0].cached_length

        span_candidates = []
        for item, state in zip(items, cached_states, strict=False):
            right_context_width = getattr(self.config, "right_context_width", None)
            if right_context_width is None:
                right_context_width = self.config.max_width
            span_candidates.append(
                prepare_streaming_span_idx(
                    state.word_length,
                    len(item["current_tokens"]),
                    self.config.max_width,
                    recompute_all=self.model.span_rep_layer.uses_bidirectional_context,
                    right_context_width=right_context_width,
                )
            )

        batch = self._collate_session_batch(
            [item["current_tokens"] for item in items],
            [list(item["labels"]) for item in items],
            include_prompt=False,
            span_candidates=span_candidates,
        )
        batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
        }
        current_attention = batch["attention_mask"]
        current_token_counts = [int(value) for value in current_attention.sum(dim=1).tolist()]
        for item, state, token_count in zip(items, cached_states, current_token_counts, strict=False):
            self._validate_context_length(
                state.cached_length + token_count,
                item["session_id"],
            )

        current_width = batch["input_ids"].size(1)
        full_attention = torch.cat(
            [torch.stack([state.attention_mask for state in cached_states]), current_attention],
            dim=1,
        )
        position_starts = torch.tensor(
            [state.next_position for state in cached_states],
            dtype=torch.long,
            device=self.device,
        )
        position_ids = position_starts.unsqueeze(1) + torch.arange(
            current_width,
            device=self.device,
        ).unsqueeze(0)

        past_word_lengths = torch.tensor(
            [state.word_length for state in cached_states],
            dtype=torch.long,
            device=self.device,
        )
        required_word_capacity = max(
            DEFAULT_CACHE_INITIAL_CAPACITY,
            *(
                state.word_length + len(item["current_tokens"])
                for item, state in zip(items, cached_states, strict=False)
            ),
        )
        past_word_embeddings, past_word_mask = self._stack_session_word_cache(
            cached_states,
            required_word_capacity,
        )
        prompts_embedding, prompts_mask = self._stack_session_prompts(cached_states)
        batched_cache = stack_past_key_values(
            [state.past_key_values for state in cached_states],
            config=self.model.token_rep_layer.decoder_layer.model.config,
            max_cache_length=self._decoder_context_limit(),
        )

        model_output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=full_attention,
            label_attention_mask=current_attention,
            past_word_length=past_word_lengths,
            past_key_values=batched_cache,
            past_word_embeddings=past_word_embeddings,
            past_word_mask=past_word_mask,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_mask,
            words_mask=batch["words_mask"],
            text_lengths=batch["text_lengths"],
            span_idx=batch["span_idx"],
            span_mask=batch["span_mask"],
            position_ids=position_ids,
        )
        total_token_lengths = [cached_length + count for count in current_token_counts]
        row_caches = split_past_key_values(
            model_output.past_key_values,
            total_token_lengths,
            config=self.model.token_rep_layer.decoder_layer.model.config,
            max_cache_length=self._decoder_context_limit(),
        )

        states = []
        for row, (item, cached, row_cache, current_token_count) in enumerate(
            zip(items, cached_states, row_caches, current_token_counts, strict=False)
        ):
            valid_current = current_attention[row].bool()
            current_ids = batch["input_ids"][row][valid_current]
            current_word_mask = batch["words_mask"][row][valid_current].clone()
            current_word_mask[current_word_mask > 0] += cached.word_length
            raw_words, raw_word_mask = self._reserve_word_cache(
                model_output.past_word_embeddings[row],
                model_output.past_word_mask[row],
            )
            raw_prompts, prompt_mask = self._compact_row(
                model_output.cached_prompts_embedding[row],
                model_output.cached_prompts_mask[row],
            )
            state = CacheState(
                past_key_values=row_cache,
                input_ids=torch.cat([cached.input_ids, current_ids]).detach(),
                attention_mask=torch.ones(
                    cached.cached_length + current_token_count,
                    dtype=torch.long,
                    device=self.device,
                ),
                token_word_mask=torch.cat([cached.token_word_mask, current_word_mask]).detach(),
                past_word_embeddings=raw_words.detach(),
                past_word_mask=raw_word_mask.detach(),
                prompts_embedding=raw_prompts.detach(),
                prompts_mask=prompt_mask.detach(),
                cached_length=cached.cached_length + current_token_count,
                next_position_id=cached.next_position + current_token_count,
                session_id=item["session_id"],
                labels=item["labels"],
                label_names=item["label_names"],
                text=item["combined_text"],
                tokens=item["combined_tokens"],
                char_starts=item["combined_starts"],
                char_ends=item["combined_ends"],
                span_logits=self._merge_session_span_logits(
                    item["state"].span_logits,
                    model_output,
                    batch_index=row,
                    class_count=len(item["labels"]),
                ),
            )
            states.append(state)
        for state in states:
            self._session_cache.put(state)
        return states

    @torch.inference_mode()
    def _run_session_items_batched(self, requests, *, return_exceptions=False):
        """Batch compatible session appends and return results in request order."""
        with self._stream_execution_lock:
            if not requests:
                return []
            session_ids = [request["session_id"] for request in requests]
            if len(set(session_ids)) != len(session_ids):
                raise ValueError("Duplicate session IDs in one streaming batch are ambiguous")

            prepared = [None] * len(requests)
            results = [None] * len(requests)
            for index, request in enumerate(requests):
                try:
                    prepared[index] = self._prepare_session_item(
                        request["text"],
                        request["labels"],
                        request["session_id"],
                        request.get("recompute", False),
                        label_names=request.get("label_names"),
                    )
                except Exception as error:
                    results[index] = error

            groups = {}
            for index, item in enumerate(prepared):
                if item is None:
                    continue
                key = (
                    (
                        "full",
                        0,
                    )
                    if item["full_recompute"]
                    else (
                        "incremental",
                        item["state"].cached_length,
                    )
                )
                groups.setdefault(key, []).append(index)

            for (kind, _), indices in groups.items():
                group_items = [prepared[index] for index in indices]
                try:
                    if kind == "full":
                        group_states = self._run_full_session_batch(group_items)
                    else:
                        group_states = self._run_incremental_session_batch(group_items)
                except Exception as error:
                    for index in indices:
                        results[index] = error
                    continue

                for index, state in zip(indices, group_states, strict=False):
                    request = requests[index]
                    try:
                        results[index] = self._decode_session_output(
                            state,
                            request.get("threshold", 0.5),
                            request.get("flat_ner", True),
                            request.get("multi_label", False),
                            request.get("return_class_probs", False),
                        )
                    except Exception as error:
                        results[index] = error

            if not return_exceptions:
                for result in results:
                    if isinstance(result, Exception):
                        raise result
            return results

    def _run_session_item(
        self,
        text,
        labels,
        session_id,
        recompute,
        threshold,
        flat_ner,
        multi_label,
        return_class_probs,
    ):
        item = self._prepare_session_item(text, labels, session_id, recompute)
        state = item["state"]
        current_tokens = item["current_tokens"]
        combined_text = item["combined_text"]
        combined_tokens = item["combined_tokens"]
        combined_starts = item["combined_starts"]
        combined_ends = item["combined_ends"]

        full_recompute = item["full_recompute"]
        if full_recompute:
            batch = self._collate_session_tokens(combined_tokens, labels, include_prompt=True)
            batch = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
            }
            token_count = int(batch["attention_mask"].sum().item())
            self._validate_context_length(token_count, session_id)
            model_output = self.model(**batch, past_key_values=self._create_session_cache())
            batch["label_attention_mask"] = batch["attention_mask"]
            new_state = self._state_from_output(
                session_id,
                labels,
                batch,
                model_output,
                combined_text,
                combined_tokens,
                combined_starts,
                combined_ends,
            )
        else:
            batch = self._collate_session_tokens(current_tokens, labels, include_prompt=False)
            batch = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
            }
            current_attention = batch["attention_mask"]
            current_token_count = int(current_attention.sum().item())
            self._validate_context_length(state.cached_length + current_token_count, session_id)

            past_words = state.word_length
            new_words = len(current_tokens)
            recompute_spans = self.model.span_rep_layer.uses_bidirectional_context
            right_context_width = getattr(self.config, "right_context_width", None)
            if right_context_width is None:
                right_context_width = self.config.max_width
            span_idx, span_mask = prepare_streaming_span_idx(
                past_words,
                new_words,
                self.config.max_width,
                recompute_all=recompute_spans,
                right_context_width=right_context_width,
            )
            batch["span_idx"] = span_idx.unsqueeze(0).to(self.device)
            batch["span_mask"] = span_mask.unsqueeze(0).to(self.device)

            cached = state.to(self.device)
            full_attention = torch.cat(
                [cached.attention_mask.unsqueeze(0), current_attention],
                dim=1,
            )
            position_ids = torch.arange(
                cached.next_position,
                cached.next_position + batch["input_ids"].size(1),
                device=self.device,
            ).unsqueeze(0)
            try:
                model_output = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=full_attention,
                    label_attention_mask=current_attention,
                    # Same-device CacheState.to() returns this exact cache object.
                    # ReusableDynamicLayer writes only the newly appended KV slice
                    # and retains its backing storage until a capacity boundary.
                    past_word_length=past_words,
                    past_key_values=cached.past_key_values,
                    past_word_embeddings=cached.past_word_embeddings.unsqueeze(0),
                    past_word_mask=cached.past_word_mask.unsqueeze(0),
                    prompts_embedding=cached.prompts_embedding.unsqueeze(0),
                    prompts_embedding_mask=cached.prompts_mask.unsqueeze(0),
                    words_mask=batch["words_mask"],
                    text_lengths=batch["text_lengths"],
                    span_idx=batch["span_idx"],
                    span_mask=batch["span_mask"],
                    position_ids=position_ids,
                )
            except Exception:
                # KV layers append in place, so a partially failed decoder pass
                # cannot safely be retried from the previous session metadata.
                self.clear_session(session_id)
                raise

            valid_current = current_attention[0].bool()
            current_ids = batch["input_ids"][0][valid_current]
            current_word_mask = batch["words_mask"][0][valid_current].clone()
            current_word_mask[current_word_mask > 0] += past_words
            raw_words = model_output.past_word_embeddings[0]
            raw_word_mask = model_output.past_word_mask[0]
            raw_prompts, prompt_mask = self._compact_row(
                model_output.cached_prompts_embedding[0],
                model_output.cached_prompts_mask[0],
            )
            new_state = CacheState(
                past_key_values=model_output.past_key_values,
                input_ids=torch.cat([cached.input_ids, current_ids]).detach(),
                attention_mask=torch.ones(
                    cached.cached_length + current_token_count,
                    dtype=torch.long,
                    device=self.device,
                ),
                token_word_mask=torch.cat([cached.token_word_mask, current_word_mask]).detach(),
                past_word_embeddings=raw_words.detach(),
                past_word_mask=raw_word_mask.detach(),
                prompts_embedding=raw_prompts.detach(),
                prompts_mask=prompt_mask.detach(),
                cached_length=cached.cached_length + current_token_count,
                next_position_id=cached.next_position + current_token_count,
                session_id=session_id,
                labels=tuple(labels),
                text=combined_text,
                tokens=combined_tokens,
                char_starts=combined_starts,
                char_ends=combined_ends,
                span_logits=self._merge_session_span_logits(state.span_logits, model_output),
            )

        self._session_cache.put(new_state)
        return self._decode_session_output(
            new_state,
            threshold,
            flat_ner,
            multi_label,
            return_class_probs,
        )

    @torch.no_grad()
    def inference(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        batch_size: int = 8,
        packing_config: InferencePackingConfig | None = None,
        input_spans: List[List[Dict]] | None = None,
        return_class_probs: bool = False,
        session_id: List[str] | None = None,
        recompute: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **external_inputs,
    ):
        """Run stateless inference or append to cached streaming-span sessions.

        Session calls reuse the causal decoder cache and rescore spans within
        ``config.right_context_width`` of the newest word.  ``recompute=True``
        takes precedence and refreshes every span over the combined session.
        Returned entities are a complete session snapshot, including any
        revisions or removals caused by the newly appended context.
        Labels support shared or per-text label-to-description mappings, just
        as in stateless inference. Changing names or descriptions in an existing
        session requires ``recompute=True`` or clearing the session.
        """
        if session_id is None:
            return super().inference(
                texts,
                labels,
                flat_ner=flat_ner,
                threshold=threshold,
                multi_label=multi_label,
                batch_size=batch_size,
                packing_config=packing_config,
                input_spans=input_spans,
                return_class_probs=return_class_probs,
                return_vectors=return_vectors,
                return_label_vectors=return_label_vectors,
                **external_inputs,
            )
        if return_vectors or return_label_vectors:
            raise NotImplementedError(
                "Entity and label vectors are not yet available for stateful streaming inference; "
                "use stateless inference or recompute outside a session"
            )
        if external_inputs:
            raise ValueError("external model inputs are not supported with session inference")
        if packing_config is not None:
            raise ValueError("inference packing is not supported with session inference")
        if input_spans is not None:
            raise ValueError("input_spans are not supported with session inference")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(session_id, list) or not all(isinstance(value, str) for value in session_id):
            raise TypeError("session_id must be a list of strings")
        if len(session_id) != len(texts):
            raise ValueError("session_id must have one value per input text")
        if len(set(session_id)) != len(session_id):
            raise ValueError("Duplicate session IDs in one inference call are ambiguous")
        if not isinstance(recompute, bool):
            raise TypeError("recompute must be a boolean")

        normalized_labels, label_names = _normalize_labels(labels, len(texts), list(range(len(texts))))
        per_text_labels = bool(normalized_labels) and isinstance(normalized_labels[0], list)
        if not normalized_labels or (per_text_labels and any(not label_set for label_set in normalized_labels)):
            raise ValueError("At least one label is required")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.eval()
        outputs = [[] for _ in texts]
        requests = []
        request_indices = []
        for index, (text, current_session) in enumerate(zip(texts, session_id, strict=False)):
            if not isinstance(text, str) or not text.strip():
                continue
            request_indices.append(index)
            requests.append(
                {
                    "text": text,
                    "labels": normalized_labels[index] if per_text_labels else normalized_labels,
                    "label_names": label_names[index] if per_text_labels else label_names,
                    "session_id": current_session,
                    "recompute": recompute,
                    "threshold": threshold,
                    "flat_ner": flat_ner,
                    "multi_label": multi_label,
                    "return_class_probs": return_class_probs,
                }
            )

        for offset in range(0, len(requests), batch_size):
            request_batch = requests[offset : offset + batch_size]
            decoded_batch = self._run_session_items_batched(request_batch)
            for index, decoded in zip(
                request_indices[offset : offset + batch_size],
                decoded_batch,
                strict=False,
            ):
                outputs[index] = decoded
        return outputs


class UniEncoderTokenGLiNER(BaseEncoderGLiNER):
    config_class = UniEncoderTokenConfig
    model_class = UniEncoderTokenModel
    data_processor_class = UniEncoderTokenProcessor
    data_collator_class = UniEncoderTokenDataCollator
    decoder_class = TokenDecoder

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Define ONNX input specification for UniEncoderToken model."""
        return {
            "input_names": [
                "input_ids",
                "attention_mask",
                "words_mask",
                "text_lengths",
            ],
            "output_names": ["logits"],
            "dynamic_axes": {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "words_mask": {0: "batch_size", 1: "sequence_length"},
                "text_lengths": {0: "batch_size", 1: "value"},
                "logits": {
                    0: "position",
                    1: "batch_size",
                    2: "sequence_length",
                    3: "num_classes",
                },
            },
        }

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """Create wrapper for UniEncoderToken ONNX export."""

        class UniEncoderTokenWrapper(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core

            def forward(
                self,
                input_ids,
                attention_mask,
                words_mask,
                text_lengths,
            ):
                out = self.core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    words_mask=words_mask,
                    text_lengths=text_lengths,
                )
                return out.logits if hasattr(out, "logits") else out[0]

        return UniEncoderTokenWrapper(core_model)


class BiEncoderSpanGLiNER(BaseBiEncoderGLiNER):
    config_class = BiEncoderSpanConfig
    model_class = BiEncoderSpanModel
    data_processor_class = BiEncoderSpanProcessor
    data_collator_class = BiEncoderSpanDataCollator
    decoder_class = SpanDecoder

    def _get_base_input_names(self) -> list[str]:
        """Base inputs for span-based bi-encoder."""
        return [
            "input_ids",
            "attention_mask",
            "words_mask",
            "text_lengths",
            "span_idx",
            "span_mask",
        ]

    def _get_base_dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Base dynamic axes for span-based bi-encoder."""
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "words_mask": {0: "batch_size", 1: "sequence_length"},
            "text_lengths": {0: "batch_size", 1: "value"},
            "span_idx": {0: "batch_size", 1: "num_spans", 2: "idx"},
            "span_mask": {0: "batch_size", 1: "num_spans"},
        }

    def _get_output_spec(self) -> dict[str, Any]:
        """Output specification for span-based model."""
        return {
            "logits": {
                0: "batch_size",
                1: "sequence_length",
                2: "num_spans",
                3: "num_classes",
            },
        }


class BiEncoderTokenGLiNER(BaseBiEncoderGLiNER):
    config_class = BiEncoderTokenConfig
    model_class = BiEncoderTokenModel
    data_processor_class = BiEncoderTokenProcessor
    data_collator_class = BiEncoderTokenDataCollator
    decoder_class = TokenDecoder

    def _get_base_input_names(self) -> list[str]:
        """Base inputs for token-based bi-encoder."""
        return [
            "input_ids",
            "attention_mask",
            "words_mask",
            "text_lengths",
        ]

    def _get_base_dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Base dynamic axes for token-based bi-encoder."""
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "words_mask": {0: "batch_size", 1: "sequence_length"},
            "text_lengths": {0: "batch_size", 1: "value"},
        }

    def _get_output_spec(self) -> dict[str, Any]:
        """Output specification for token-based model."""
        return {
            "logits": {
                0: "position",
                1: "batch_size",
                2: "sequence_length",
                3: "num_classes",
            },
        }


class UniEncoderSpanDecoderGLiNER(BaseEncoderGLiNER):
    """GLiNER model with span-based encoding and label decoding capabilities.

    Supports generating textual labels for entities.
    """

    config_class = UniEncoderSpanDecoderConfig  # Uses base config with labels_decoder settings
    model_class = UniEncoderSpanDecoderModel
    data_processor_class = UniEncoderSpanDecoderProcessor
    data_collator_class = UniEncoderSpanDecoderDataCollator
    decoder_class = SpanGenerativeDecoder

    def _create_data_processor(
        self, config, cache_dir, tokenizer=None, words_splitter=None, local_files_only=False, **kwargs
    ):
        """Create data processor with decoder tokenizer."""
        if tokenizer is None:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                config.model_name, cache_dir=cache_dir, local_files_only=local_files_only
            )
            self._set_tokenizer_spec_tokens(tokenizer)

        if words_splitter is None:
            words_splitter = WordsSplitter(config.words_splitter_type)

        # Load decoder tokenizer
        decoder_tokenizer = kwargs.get("decoder_tokenizer")
        if decoder_tokenizer is None and config.labels_decoder is not None:
            decoder_tokenizer = _get_auto_tokenizer().from_pretrained(
                config.labels_decoder, cache_dir=cache_dir, add_prefix_space=True, local_files_only=local_files_only
            )
            if decoder_tokenizer.pad_token is None:
                decoder_tokenizer.pad_token = decoder_tokenizer.eos_token

        self.data_processor = self.data_processor_class(
            config, tokenizer, words_splitter, decoder_tokenizer=decoder_tokenizer
        )
        return self.data_processor

    def set_labels_trie(self, labels: List[str]):
        """Initialize the labels trie for constrained generation.

        Args:
            labels: Labels that will be used for constrained generation.

        Returns:
            Trie structure for constrained beam search.

        Raises:
            NotImplementedError: If the model doesn't have a decoder.
        """
        if self.data_processor.decoder_tokenizer is None:
            raise NotImplementedError("Label trie is implemented only for models with decoder.")

        tokenized_labels = []
        for label in labels:
            tokens = self.data_processor.decoder_tokenizer.encode(label)
            if tokens[0] == self.data_processor.decoder_tokenizer.bos_token_id:
                tokens = tokens[1:]
            tokens.append(self.data_processor.decoder_tokenizer.eos_token_id)
            tokenized_labels.append(tokens)

        from .decoding.trie import LabelsTrie  # noqa: PLC0415

        trie = LabelsTrie(tokenized_labels)
        return trie

    def generate_labels(self, model_output, **gen_kwargs):
        """Generate textual class labels for each entity span.

        Args:
            model_output: Model output containing decoder_embedding and decoder_embedding_mask.
            **gen_kwargs: Generation parameters (max_new_tokens, temperature, etc.).

        Returns:
            List of generated label strings.
        """
        dec_embeds = model_output.decoder_embedding
        if dec_embeds is None:
            return []

        dec_mask = model_output.decoder_embedding_mask

        gen_ids = self.model.generate_labels(
            dec_embeds,
            dec_mask,
            max_new_tokens=gen_kwargs.pop("max_new_tokens", 15),
            eos_token_id=self.data_processor.decoder_tokenizer.eos_token_id,
            pad_token_id=self.data_processor.decoder_tokenizer.pad_token_id,
            do_sample=gen_kwargs.pop("do_sample", True),
            temperature=gen_kwargs.pop("temperature", 0.01),
            num_return_sequences=gen_kwargs.pop("num_return_sequences", 1),
            **gen_kwargs,
        )

        gen_texts = self.data_processor.decoder_tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return gen_texts

    @torch.inference_mode()
    def run_batch(
        self,
        batch: Dict[str, Any],
        threshold: float = 0.5,
        packing_config: InferencePackingConfig | None = None,
        move_to_device: bool = True,
        gen_constraints: List[str] | None = None,
        num_gen_sequences: int = 1,
        return_vectors: bool = False,
        **gen_kwargs,
    ) -> Any:
        """Run model forward pass on a collated batch with label generation.

        Args:
            batch: Collated batch from collate_batch.
            threshold: Confidence threshold for predictions.
            packing_config: Optional inference packing configuration.
            move_to_device: Whether to move tensors to model device.
            gen_constraints: Labels to constrain generation.
            num_gen_sequences: Number of label sequences to generate per span.
            return_vectors: Whether to retain span representations for decoding.
            **gen_kwargs: Additional generation parameters.

        Returns:
            Model output with generated labels attached.
        """
        standard_span_grid = None if return_vectors else self._detect_standard_span_grid(batch)

        if move_to_device and not self.is_runtime_model:
            device = self.device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        model_inputs = self._forward_inputs(batch)
        if standard_span_grid is not None:
            model_inputs["is_standard_span_grid"] = standard_span_grid
        if packing_config is not None:
            model_inputs["packing_config"] = packing_config
        if return_vectors:
            model_inputs["return_embeddings"] = True
        model_output = self.model(**model_inputs, threshold=threshold)

        # Generate labels if decoder is available
        gen_labels = None
        if self.config.labels_decoder is not None:
            labels_trie = self.set_labels_trie(gen_constraints) if gen_constraints else None
            gen_kwargs_copy = gen_kwargs.copy()
            gen_labels = self.generate_labels(
                model_output, labels_trie=labels_trie, num_return_sequences=num_gen_sequences, **gen_kwargs_copy
            )

        # Attach generated labels to model output for decode_batch
        model_output.gen_labels = gen_labels
        model_output.num_gen_sequences = num_gen_sequences

        return model_output

    def decode_batch(
        self,
        model_output: Any,
        batch: Dict[str, Any],
        threshold: float | List[float] = 0.5,
        flat_ner: bool | List[bool] = True,
        multi_label: bool | List[bool] = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
    ) -> List[List[Any]]:
        """Decode model output into entity predictions with generated labels.

        Args:
            model_output: Output from run_batch (includes gen_labels).
            batch: The collated batch (needs 'tokens' and 'id_to_classes').
            threshold: Confidence threshold for predictions.
            flat_ner: Whether to use flat NER (no overlapping entities).
            multi_label: Whether to allow multiple labels per span.
            return_class_probs: Whether to include class probabilities.
            input_spans: Optional word-level input spans to classify.
            return_vectors: Whether to attach a contextual vector to every returned span.
            return_label_vectors: Whether to attach the matched scoring-time label vector.

        Returns:
            List of entity lists (one per text in batch).
        """
        model_logits = model_output.logits
        if not isinstance(model_logits, torch.Tensor):
            model_logits = torch.from_numpy(model_logits)

        decoded = self.decoder.decode(
            batch["tokens"],
            batch["id_to_classes"],
            model_logits,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            gen_labels=model_output.gen_labels,
            sel_idx=model_output.decoder_span_idx,
            num_gen_sequences=model_output.num_gen_sequences,
            span_logits=model_output.span_logits,
            span_idx=model_output.span_idx,
            span_mask=model_output.span_mask,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )
        _attach_entity_vectors(
            decoded,
            model_output,
            self.config,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
        )
        return decoded

    def _process_batches(
        self,
        data_loader,
        threshold,
        flat_ner,
        multi_label,
        packing_config=None,
        return_class_probs=False,
        word_input_spans=None,
        gen_constraints=None,
        num_gen_sequences=1,
        return_vectors=False,
        return_label_vectors=False,
        **gen_kwargs,
    ):
        """Batch processing logic with label generation support."""
        outputs = []
        batch_offset = 0

        for batch in data_loader:
            model_output = self.run_batch(
                batch,
                threshold=threshold,
                packing_config=packing_config,
                move_to_device=True,
                gen_constraints=gen_constraints,
                num_gen_sequences=num_gen_sequences,
                return_vectors=return_vectors,
                **gen_kwargs,
            )

            batch_input_spans = None
            if word_input_spans is not None:
                current_batch_size = len(batch["tokens"])
                batch_input_spans = word_input_spans[batch_offset : batch_offset + current_batch_size]
                batch_offset += current_batch_size

            decoded = self.decode_batch(
                model_output,
                batch,
                threshold=threshold,
                flat_ner=flat_ner,
                multi_label=multi_label,
                return_class_probs=return_class_probs,
                input_spans=batch_input_spans,
                return_vectors=return_vectors,
                return_label_vectors=return_label_vectors,
            )
            outputs.extend(decoded)

        return outputs

    def map_entities_to_text(
        self,
        decoded: List[List[Any]],
        valid_texts: List[str],
        valid_to_orig_idx: List[int],
        start_token_map: List[List[int]],
        end_token_map: List[List[int]],
        num_original: int,
    ) -> List[List[Dict[str, Any]]]:
        """Map decoded entities back to character positions with generated labels.

        Args:
            decoded: Decoded entity spans from decode_batch.
            valid_texts: List of valid (non-empty) texts.
            valid_to_orig_idx: Mapping from valid indices to original indices.
            start_token_map: Per-text token-to-char-start mapping.
            end_token_map: Per-text token-to-char-end mapping.
            num_original: Total number of original texts.

        Returns:
            List of entity dicts aligned with original input texts.
        """
        all_entities = [[] for _ in range(num_original)]

        for valid_i, output in enumerate(decoded):
            orig_i = valid_to_orig_idx[valid_i]
            start_token_idx_to_text_idx = start_token_map[valid_i]
            end_token_idx_to_text_idx = end_token_map[valid_i]
            entities = []

            for span in output:
                start_text_idx = start_token_idx_to_text_idx[span.start]
                end_text_idx = end_token_idx_to_text_idx[span.end]

                entity = {
                    "start": start_text_idx,
                    "end": end_text_idx,
                    "text": valid_texts[valid_i][start_text_idx:end_text_idx],
                    "label": span.entity_type,
                    "score": span.score,
                }

                if span.generated_labels is not None:
                    entity["generated_labels"] = span.generated_labels

                if span.class_probs is not None:
                    entity["class_probs"] = span.class_probs

                if getattr(span, "vector", None) is not None:
                    entity["vector"] = span.vector

                if getattr(span, "label_vector", None) is not None:
                    entity["label_vector"] = span.label_vector

                entities.append(entity)

            all_entities[orig_i] = entities

        return all_entities

    @torch.no_grad()
    def inference(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        batch_size: int = 8,
        gen_constraints: List[str] | None = None,
        num_gen_sequences: int = 1,
        packing_config: InferencePackingConfig | None = None,
        input_spans: List[List[Dict]] | None = None,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **gen_kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """Predict entities with optional label generation.

        Args:
            texts: Input texts (string or list of strings).
            labels: Entity type labels.
            flat_ner: Whether to use flat NER.
            threshold: Confidence threshold.
            multi_label: Allow multiple labels per span.
            batch_size: Batch size for processing.
            gen_constraints: Labels to constrain generation.
            num_gen_sequences: Number of label sequences to generate per span.
            packing_config: Inference packing configuration.
            input_spans: Input entity spans to limit predictions to. Each span is a dict
                with 'start' and 'end' character positions.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **gen_kwargs: Additional generation parameters.

        Returns:
            List of entity predictions with optional generated labels.
        """
        self.eval()

        if (return_vectors or return_label_vectors) and self.is_runtime_model:
            raise NotImplementedError("Entity and label vectors are not available from the current runtime exports")

        prepared = self.prepare_batch(texts, labels, input_spans)

        if not prepared["valid_texts"]:
            return [[] for _ in range(prepared["num_original"])]

        collator = self.create_collator()

        def collate_fn(indices):
            entity_types = _entity_types_for_chunk(prepared["entity_types"], indices)
            label_names = prepared.get("label_names")
            label_names = entity_types if label_names is None else _entity_types_for_chunk(label_names, indices)
            batch = self.collate_batch(
                [prepared["input_x"][i] for i in indices],
                entity_types,
                collator,
            )
            _remap_id_to_classes(batch, entity_types, label_names)
            return batch

        num_examples = len(prepared["input_x"])
        data_loader = (
            collate_fn(range(start, min(start + batch_size, num_examples)))
            for start in range(0, num_examples, batch_size)
        )

        active_packing = packing_config if packing_config is not None else self._inference_packing_config

        outputs = self._process_batches(
            data_loader,
            threshold,
            flat_ner,
            multi_label,
            packing_config=active_packing,
            return_class_probs=return_class_probs,
            word_input_spans=prepared["word_input_spans"],
            gen_constraints=gen_constraints,
            num_gen_sequences=num_gen_sequences,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **gen_kwargs,
        )

        all_entities = self.map_entities_to_text(
            outputs,
            prepared["valid_texts"],
            prepared["valid_to_orig_idx"],
            prepared["start_token_map"],
            prepared["end_token_map"],
            prepared["num_original"],
        )

        return all_entities

    def predict_entities(
        self,
        text: str,
        labels: EntityLabels,
        flat_ner: bool = True,
        threshold: float = 0.5,
        multi_label: bool = False,
        gen_constraints: List[str] | None = None,
        num_gen_sequences: int = 1,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **gen_kwargs,
    ) -> List[Dict[str, Any]]:
        """Predict entities for a single text input with optional label generation.

        Args:
            text: The input text to predict entities for.
            labels: The labels to predict.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            multi_label: Whether to allow multiple labels per entity. Defaults to False.
            gen_constraints: Labels to constrain generation.
            num_gen_sequences: Number of label sequences to generate per span.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **gen_kwargs: Additional generation parameters.

        Returns:
            List of entity predictions as dictionaries.
        """
        return self.inference(
            [text],
            labels,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            gen_constraints=gen_constraints,
            num_gen_sequences=num_gen_sequences,
            return_class_probs=return_class_probs,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **gen_kwargs,
        )[0]

    def export_to_onnx(
        self,
        save_dir: str | Path,
        onnx_filename: str = "model.onnx",
        quantized_filename: str = "model_quantized.onnx",
        quantize: bool = False,
        opset: int = 19,
    ) -> dict[str, str | None]:
        """
        ONNX export not supported for encoder-decoder models.

        Raises:
            NotImplementedError: Always raised as this model type cannot be exported to ONNX
        """
        raise NotImplementedError(
            "ONNX export is not supported for encoder-decoder GLiNER models "
            "(UniEncoderSpanDecoderGLiNER) because of the generative decoder head. "
            "The decoder requires iterative generation which is not suitable for "
            "static ONNX graph export. Consider:\n"
            "1. Export the encoder-only variant (UniEncoderSpanGLiNER)\n"
            "2. Use PyTorch for inference with this model\n"
            "3. Implement a custom ONNX pipeline with separate encoder/decoder exports"
        )


class UniEncoderTokenDecoderGLiNER(UniEncoderSpanDecoderGLiNER):
    """GLiNER model with token-based encoding and label decoding capabilities.

    Combines token-level BIO tagging with a decoder that generates entity type
    labels autoregressively.
    """

    config_class = UniEncoderTokenDecoderConfig
    model_class = UniEncoderTokenDecoderModel
    data_processor_class = UniEncoderTokenDecoderProcessor
    data_collator_class = UniEncoderTokenDecoderDataCollator
    decoder_class = TokenGenerativeDecoder


class UniEncoderSpanRelexGLiNER(BaseEncoderGLiNER):
    """GLiNER model for both entity recognition and relation extraction.

    Performs joint entity and relation prediction, allowing the model to simultaneously
    detect entities and the relationships between them in a single forward pass.
    """

    config_class = UniEncoderSpanRelexConfig
    model_class = UniEncoderSpanRelexModel
    data_processor_class = RelationExtractionSpanProcessor
    data_collator_class = RelationExtractionSpanDataCollator
    decoder_class = SpanRelexDecoder

    def _create_data_processor(
        self, config, cache_dir, tokenizer=None, words_splitter=None, local_files_only=False, **kwargs
    ):
        """Create relation extraction data processor."""
        if tokenizer is None:
            tokenizer = _get_auto_tokenizer().from_pretrained(
                config.model_name, cache_dir=cache_dir, local_files_only=local_files_only
            )
            self._set_tokenizer_spec_tokens(tokenizer)

        if words_splitter is None:
            words_splitter = WordsSplitter(config.words_splitter_type)

        self.data_processor = self.data_processor_class(config, tokenizer, words_splitter)
        return self.data_processor

    def _get_special_tokens(self):
        """Get special tokens to add to tokenizer.

        Can be overridden by child classes.

        Returns:
            List of special tokens
        """
        tokens = [self.config.ent_token, self.config.sep_token, self.config.rel_token]
        return tokens

    def set_class_indices(self):
        """Set the class token indices for entities and relations in the configuration."""
        self.config.class_token_index = len(self.data_processor.transformer_tokenizer) - 3

        self.config.rel_token_index = len(self.data_processor.transformer_tokenizer) - 1

    def prepare_batch(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        input_spans: List[List[Dict]] | None = None,
        relations: str | List[str] | List[List[str]] | None = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Prepare raw inputs for inference including relation types.

        Args:
            texts: Single text string or list of texts.
            labels: Shared or per-text entity labels, optionally mapped to descriptions.
            input_spans: Optional pre-defined spans to classify (character positions).
            relations: Relation type labels - string, list of strings, or per-text label lists.
            **kwargs: Additional keyword arguments passed to the parent prepare_batch.

        Returns:
            Dictionary containing prepared inputs plus relation_types.
        """
        prepared = super().prepare_batch(texts, labels, input_spans)

        if relations is None:
            relation_types = []
        elif isinstance(relations, str):
            relation_types = list(dict.fromkeys([relations]))
        elif relations and isinstance(relations[0], list):
            num_original = len(texts) if not isinstance(texts, str) else 1
            valid_to_orig_idx = prepared["valid_to_orig_idx"]
            if len(relations) != num_original:
                raise ValueError(f"Per-text relations must have length {num_original}, got {len(relations)}")
            all_relation_types = [list(dict.fromkeys(rels)) for rels in relations]
            relation_types = [all_relation_types[i] for i in valid_to_orig_idx]
        else:
            relation_types = list(dict.fromkeys(relations))

        prepared["relation_types"] = relation_types

        return prepared

    def collate_batch(
        self,
        input_x: List[Dict[str, Any]],
        entity_types: List[str] | List[List[str]],
        collator: Any | None = None,
        relation_types: List[str] | List[List[str]] | None = None,
        label_names: List[str] | List[List[str]] | None = None,
    ) -> Dict[str, Any]:
        """Collate prepared inputs into a tensor batch with relation types.

        Args:
            input_x: List of input dicts from prepare_batch.
            entity_types: Entity type labels.
            collator: Optional pre-created collator instance.
            relation_types: Relation type labels (list or per-text lists).
            label_names: Optional public names corresponding to model-facing entity prompts.

        Returns:
            Collated batch dictionary with tensors ready for the model.
        """
        if collator is None:
            collator = self.create_collator()

        if relation_types is None:
            relation_types = []

        batch = collator(input_x, entity_types=entity_types, relation_types=relation_types)
        _remap_id_to_classes(batch, entity_types, label_names)
        return batch

    def create_collator(self) -> Any:
        """Create a data collator instance for relation extraction.

        Returns:
            Configured data collator instance.
        """
        return self.data_collator_class(
            self.config,
            data_processor=self.data_processor,
            return_tokens=True,
            return_entities=True,
            return_id_to_classes=True,
            return_rel_id_to_classes=True,
            prepare_labels=False,
        )

    @torch.inference_mode()
    def run_batch(
        self,
        batch: Dict[str, Any],
        threshold: float = 0.5,
        adjacency_threshold: float | None = None,
        packing_config: InferencePackingConfig | None = None,
        move_to_device: bool = True,
        return_vectors: bool = False,
        **external_inputs,
    ) -> Any:
        """Run model forward pass on a collated batch.

        Args:
            batch: Collated batch from collate_batch.
            threshold: Confidence threshold for predictions.
            adjacency_threshold: Threshold for adjacency matrix reconstruction.
            packing_config: Optional inference packing configuration.
            move_to_device: Whether to move tensors to model device.
            return_vectors: Whether to retain entity and relation representations for decoding.
            **external_inputs: Additional inputs to pass to the model.

        Returns:
            Model output containing logits and relation information.
        """
        if adjacency_threshold is None:
            adjacency_threshold = threshold

        if move_to_device and not self.is_runtime_model:
            device = self.device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        model_inputs = {**self._forward_inputs(batch), **external_inputs}
        if packing_config is not None:
            model_inputs["packing_config"] = packing_config

        if return_vectors:
            model_inputs = {**model_inputs, "return_embeddings": True}
        model_output = self.model(**model_inputs, threshold=threshold, adjacency_threshold=adjacency_threshold)
        return model_output

    def decode_batch(
        self,
        model_output: Any,
        batch: Dict[str, Any],
        threshold: float | List[float] = 0.5,
        relation_threshold: float | List[float] | None = None,
        flat_ner: bool | List[bool] = True,
        multi_label: bool | List[bool] = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
    ) -> Tuple[List[List[Any]], List[List[Any]]]:
        """Decode model output into entity and relation predictions.

        Args:
            model_output: Output from run_batch.
            batch: The collated batch.
            threshold: Confidence threshold for entity predictions.
            relation_threshold: Confidence threshold for relation predictions.
            flat_ner: Whether to use flat NER.
            multi_label: Whether to allow multiple labels per span.
            return_class_probs: Whether to include class probabilities.
            input_spans: Optional word-level input spans to classify.
            return_vectors: Whether to attach entity and relation representations.
            return_label_vectors: Whether to attach matched entity and relation label vectors.

        Returns:
            Tuple of (entity_outputs, relation_outputs) where each is a list per text.
        """
        if relation_threshold is None:
            relation_threshold = threshold

        model_logits = model_output.logits
        if not isinstance(model_logits, torch.Tensor):
            model_logits = torch.from_numpy(model_logits)

        rel_idx = model_output.rel_idx
        if not isinstance(rel_idx, torch.Tensor):
            rel_idx = torch.from_numpy(rel_idx)

        rel_logits = model_output.rel_logits
        if not isinstance(rel_logits, torch.Tensor):
            rel_logits = torch.from_numpy(rel_logits)

        rel_mask = model_output.rel_mask
        if not isinstance(rel_mask, torch.Tensor):
            rel_mask = torch.from_numpy(rel_mask)

        entity_spans = getattr(model_output, "entity_spans", None)
        if entity_spans is not None and not isinstance(entity_spans, torch.Tensor):
            entity_spans = torch.from_numpy(entity_spans)

        decoded_results = self.decoder.decode(
            batch["tokens"],
            batch["id_to_classes"],
            model_logits,
            rel_idx=rel_idx,
            rel_logits=rel_logits,
            rel_mask=rel_mask,
            flat_ner=flat_ner,
            threshold=threshold,
            relation_threshold=relation_threshold,
            multi_label=multi_label,
            rel_id_to_classes=batch["rel_id_to_classes"],
            entity_spans=entity_spans,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )

        if len(decoded_results) == 2:
            decoded_entities, decoded_relations = decoded_results
        else:
            decoded_entities = decoded_results
            decoded_relations = [[] for _ in range(len(batch["tokens"]))]

        _attach_entity_vectors(
            decoded_entities,
            model_output,
            self.config,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
        )
        _attach_relation_vectors(
            decoded_relations,
            model_output,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
        )

        return decoded_entities, decoded_relations

    def _process_batches(
        self,
        data_loader,
        threshold,
        flat_ner,
        multi_label,
        packing_config=None,
        return_class_probs=False,
        word_input_spans=None,
        adjacency_threshold=None,
        relation_threshold=None,
        return_relations=True,
        return_vectors=False,
        return_label_vectors=False,
        **external_inputs,
    ):
        """Batch processing logic for entity and relation extraction."""
        all_entity_outputs = []
        all_relation_outputs = []
        batch_offset = 0

        for batch in data_loader:
            model_output = self.run_batch(
                batch,
                threshold=threshold,
                adjacency_threshold=adjacency_threshold,
                packing_config=packing_config,
                move_to_device=True,
                return_vectors=return_vectors,
                **external_inputs,
            )

            batch_input_spans = None
            if word_input_spans is not None:
                current_batch_size = len(batch["tokens"])
                batch_input_spans = word_input_spans[batch_offset : batch_offset + current_batch_size]
                batch_offset += current_batch_size

            decoded_entities, decoded_relations = self.decode_batch(
                model_output,
                batch,
                threshold=threshold,
                relation_threshold=relation_threshold,
                flat_ner=flat_ner,
                multi_label=multi_label,
                return_class_probs=return_class_probs,
                input_spans=batch_input_spans,
                return_vectors=return_vectors,
                return_label_vectors=return_label_vectors,
            )

            all_entity_outputs.extend(decoded_entities)
            if return_relations:
                all_relation_outputs.extend(decoded_relations)
            else:
                for _ in range(len(batch["tokens"])):
                    all_relation_outputs.append(None)

        return all_entity_outputs, all_relation_outputs

    def map_entities_to_text(
        self,
        decoded: List[List[Any]],
        valid_texts: List[str],
        valid_to_orig_idx: List[int],
        start_token_map: List[List[int]],
        end_token_map: List[List[int]],
        num_original: int,
    ) -> List[List[Dict[str, Any]]]:
        """Map decoded entities back to character positions in original texts.

        Args:
            decoded: Decoded entity spans from decode_batch.
            valid_texts: List of valid (non-empty) texts.
            valid_to_orig_idx: Mapping from valid indices to original indices.
            start_token_map: Per-text token-to-char-start mapping.
            end_token_map: Per-text token-to-char-end mapping.
            num_original: Total number of original texts.

        Returns:
            List of entity dicts aligned with original input texts.
        """
        all_entities = [[] for _ in range(num_original)]

        for valid_i, output in enumerate(decoded):
            orig_i = valid_to_orig_idx[valid_i]
            start_token_idx_to_text_idx = start_token_map[valid_i]
            end_token_idx_to_text_idx = end_token_map[valid_i]
            entities = []

            for span in output:
                start_text_idx = start_token_idx_to_text_idx[span.start]
                end_text_idx = end_token_idx_to_text_idx[span.end]

                entity = {
                    "start": start_text_idx,
                    "end": end_text_idx,
                    "text": valid_texts[valid_i][start_text_idx:end_text_idx],
                    "label": span.entity_type,
                    "score": span.score,
                }

                if span.class_probs is not None:
                    entity["class_probs"] = span.class_probs

                if getattr(span, "vector", None) is not None:
                    entity["vector"] = span.vector

                if getattr(span, "label_vector", None) is not None:
                    entity["label_vector"] = span.label_vector

                entities.append(entity)

            all_entities[orig_i] = entities

        return all_entities

    def map_relations_to_text(
        self,
        relation_outputs: List[List[Any]],
        entity_outputs: List[List[Any]],
        valid_texts: List[str],
        valid_to_orig_idx: List[int],
        start_token_map: List[List[int]],
        end_token_map: List[List[int]],
        num_original: int,
    ) -> List[List[Dict[str, Any]]]:
        """Map relation predictions back to character positions.

        Args:
            relation_outputs: Decoded relations per text.
            entity_outputs: Decoded entities per text (for getting span info).
            valid_texts: List of valid (non-empty) texts.
            valid_to_orig_idx: Mapping from valid indices to original indices.
            start_token_map: Per-text token-to-char-start mapping.
            end_token_map: Per-text token-to-char-end mapping.
            num_original: Total number of original texts.

        Returns:
            List of relation dicts aligned with original input texts.
        """
        return self._process_relations(
            relation_outputs,
            entity_outputs,
            start_token_map,
            end_token_map,
            valid_texts,
            valid_to_orig_idx,
            num_original,
        )

    @torch.no_grad()
    def inference(
        self,
        texts: str | List[str],
        labels: EntityLabels,
        relations: str | List[str] | List[List[str]] = [],
        flat_ner: bool = True,
        threshold: float = 0.5,
        adjacency_threshold: float | None = None,
        relation_threshold: float | None = None,
        multi_label: bool = False,
        batch_size: int = 8,
        packing_config: InferencePackingConfig | None = None,
        input_spans: List[List[Dict]] | None = None,
        return_relations: bool = True,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
    ) -> List[List[Dict[str, Any]]] | Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]]]:
        """Predict entities and relations.

        Args:
            texts: Input texts (str or List[str]).
            labels: Shared or per-text entity labels, optionally mapped to descriptions.
            relations: Relation type labels - string, list of strings, or per-text label lists.
            flat_ner: Whether to use flat NER (no nested entities).
            threshold: Confidence threshold for entities.
            adjacency_threshold: Confidence threshold for adjacency matrix reconstruction (defaults to threshold).
            relation_threshold: Confidence threshold for relations (defaults to threshold).
            multi_label: Allow multiple labels per span.
            batch_size: Batch size for processing.
            packing_config: Inference packing configuration.
            input_spans: Input entity spans to limit predictions to. Each span is a dict
                with 'start' and 'end' character positions.
            return_relations: Whether to return relation predictions.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include contextual entity and relation representations.
            return_label_vectors: Whether to include matched entity and relation label vectors.

        Returns:
            Tuple of (entities, relations) if return_relations=True, else just entities.
        """
        self.eval()

        if (return_vectors or return_label_vectors) and self.is_runtime_model:
            raise NotImplementedError(
                "Entity, label, and relation vectors are not available from the current ONNX/OpenVINO exports"
            )

        prepared = self.prepare_batch(texts, labels, input_spans, relations)

        if not prepared["valid_texts"]:
            if return_relations:
                return [[] for _ in range(prepared["num_original"])], [[] for _ in range(prepared["num_original"])]
            return [[] for _ in range(prepared["num_original"])]

        if relation_threshold is None:
            relation_threshold = threshold

        if adjacency_threshold is None:
            adjacency_threshold = threshold

        collator = self.create_collator()

        def collate_fn(indices):
            entity_types = _entity_types_for_chunk(prepared["entity_types"], indices)
            label_names = prepared.get("label_names")
            label_names = entity_types if label_names is None else _entity_types_for_chunk(label_names, indices)
            batch = self.collate_batch(
                [prepared["input_x"][i] for i in indices],
                entity_types,
                collator,
                _entity_types_for_chunk(prepared["relation_types"], indices),
            )
            _remap_id_to_classes(batch, entity_types, label_names)
            return batch

        num_examples = len(prepared["input_x"])
        data_loader = (
            collate_fn(range(start, min(start + batch_size, num_examples)))
            for start in range(0, num_examples, batch_size)
        )

        active_packing = packing_config if packing_config is not None else self._inference_packing_config

        entity_outputs, relation_outputs = self._process_batches(
            data_loader,
            threshold,
            flat_ner,
            multi_label,
            packing_config=active_packing,
            return_class_probs=return_class_probs,
            word_input_spans=prepared["word_input_spans"],
            adjacency_threshold=adjacency_threshold,
            relation_threshold=relation_threshold,
            return_relations=return_relations,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
        )

        all_entities = self.map_entities_to_text(
            entity_outputs,
            prepared["valid_texts"],
            prepared["valid_to_orig_idx"],
            prepared["start_token_map"],
            prepared["end_token_map"],
            prepared["num_original"],
        )

        if return_relations:
            all_relations = self.map_relations_to_text(
                relation_outputs,
                entity_outputs,
                prepared["valid_texts"],
                prepared["valid_to_orig_idx"],
                prepared["start_token_map"],
                prepared["end_token_map"],
                prepared["num_original"],
            )
            return all_entities, all_relations

        return all_entities

    def _pseudo_label(
        self, texts: List[str], labels: List[str], rel_labels: List[str] | None, threshold: float, batch_size: int
    ) -> List[Dict[str, Any]]:
        """Return ``texts`` as training samples annotated with predicted entities and relations."""
        rel_labels = rel_labels or []
        preds = self.inference(
            texts, labels, relations=rel_labels, flat_ner=True, threshold=threshold, batch_size=batch_size
        )
        samples = [self._predictions_to_word_level(*sample) for sample in zip(texts, *preds, strict=False)]
        for sample in samples:
            sample.update(ner_labels=labels, rel_labels=rel_labels)
        return samples

    def predict_entities(
        self,
        text: str,
        labels: EntityLabels,
        relations: List[str] = [],
        flat_ner: bool = True,
        threshold: float = 0.5,
        adjacency_threshold: float | None = None,
        multi_label: bool = False,
        return_class_probs: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Predict entities for a single text input.

        Args:
            text: The input text to predict entities for.
            labels: The entity labels to predict.
            relations: The relation labels (used for context but entities only returned).
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for predictions. Defaults to 0.5.
            adjacency_threshold: Threshold for adjacency matrix reconstruction. Defaults to threshold.
            multi_label: Whether to allow multiple labels per entity. Defaults to False.
            return_class_probs: Whether to include class probabilities in output. Defaults to False.
            return_vectors: Whether to include a contextual vector for each returned entity.
            return_label_vectors: Whether to include the matched label vector for each entity.
            **kwargs: Additional arguments passed to inference.

        Returns:
            List of entity predictions as dictionaries.
        """
        return self.inference(
            [text],
            labels,
            relations=relations,
            flat_ner=flat_ner,
            threshold=threshold,
            adjacency_threshold=adjacency_threshold,
            multi_label=multi_label,
            return_relations=False,
            return_class_probs=return_class_probs,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **kwargs,
        )[0]

    def predict_relations(
        self,
        text: str,
        labels: EntityLabels,
        relations: List[str],
        flat_ner: bool = True,
        threshold: float = 0.5,
        adjacency_threshold: float | None = None,
        relation_threshold: float | None = None,
        multi_label: bool = False,
        *,
        return_vectors: bool = False,
        return_label_vectors: bool = False,
        **kwargs,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Predict entities and relations for a single text input.

        Args:
            text: The input text to predict entities and relations for.
            labels: The entity labels to predict.
            relations: The relation labels to predict.
            flat_ner: Whether to use flat NER. Defaults to True.
            threshold: Confidence threshold for entities. Defaults to 0.5.
            adjacency_threshold: Threshold for adjacency matrix reconstruction. Defaults to threshold.
            relation_threshold: Confidence threshold for relations. Defaults to threshold.
            multi_label: Whether to allow multiple labels per entity. Defaults to False.
            return_vectors: Whether to include contextual entity and relation representations.
            return_label_vectors: Whether to include matched entity and relation label vectors.
            **kwargs: Additional arguments passed to inference.

        Returns:
            Tuple of (entities, relations) for the single text.
        """
        entities, rels = self.inference(
            [text],
            labels,
            relations=relations,
            flat_ner=flat_ner,
            threshold=threshold,
            adjacency_threshold=adjacency_threshold,
            relation_threshold=relation_threshold,
            multi_label=multi_label,
            return_relations=True,
            return_vectors=return_vectors,
            return_label_vectors=return_label_vectors,
            **kwargs,
        )
        return entities[0], rels[0]

    def _process_relations(
        self,
        relation_outputs,
        all_entity_outputs,
        all_start_token_idx_to_text_idx,
        all_end_token_idx_to_text_idx,
        valid_texts,
        valid_to_orig_idx=None,
        num_original_texts=None,
    ):
        """
        Process relation predictions into readable format.

        Args:
            relation_outputs: List of relation tuples per example, where each tuple is
                            (head_idx, relation_label, tail_idx, score)
            all_entity_outputs: List of entity outputs per example (token-level)
            all_start_token_idx_to_text_idx: Token to text index mappings (start)
            all_end_token_idx_to_text_idx: Token to text index mappings (end)
            valid_texts: Valid (non-empty) input texts
            valid_to_orig_idx: Mapping from valid index to original index (optional)
            num_original_texts: Total number of original texts (optional)

        Returns:
            List of relation lists, one per example
        """
        # If no mapping provided, assume 1:1 mapping
        if valid_to_orig_idx is None:
            valid_to_orig_idx = list(range(len(valid_texts)))
        if num_original_texts is None:
            num_original_texts = len(valid_texts)

        all_relations = [[] for _ in range(num_original_texts)]

        for valid_i, rel_tuples in enumerate(relation_outputs):
            orig_i = valid_to_orig_idx[valid_i]

            if rel_tuples is None or len(rel_tuples) == 0:
                continue

            relations = []
            entities_list = all_entity_outputs[valid_i]  # Token-level entities: (start, end, type, score)
            start_token_idx_to_text_idx = all_start_token_idx_to_text_idx[valid_i]
            end_token_idx_to_text_idx = all_end_token_idx_to_text_idx[valid_i]

            # Process each relation tuple from decoder
            for relation_output in rel_tuples:
                head_idx, relation_label, tail_idx, score = relation_output
                # Validate entity indices
                if head_idx >= len(entities_list) or tail_idx >= len(entities_list):
                    continue

                # Get head and tail entities (using Span objects)
                head_span = entities_list[head_idx]
                tail_span = entities_list[tail_idx]

                # Convert token indices to text indices
                head_start_text = start_token_idx_to_text_idx[head_span.start]
                head_end_text = end_token_idx_to_text_idx[head_span.end]
                tail_start_text = start_token_idx_to_text_idx[tail_span.start]
                tail_end_text = end_token_idx_to_text_idx[tail_span.end]

                relation = {
                    "head": {
                        "start": head_start_text,
                        "end": head_end_text,
                        "text": valid_texts[valid_i][head_start_text:head_end_text],
                        "type": head_span.entity_type,
                        "entity_idx": head_idx,
                    },
                    "tail": {
                        "start": tail_start_text,
                        "end": tail_end_text,
                        "text": valid_texts[valid_i][tail_start_text:tail_end_text],
                        "type": tail_span.entity_type,
                        "entity_idx": tail_idx,
                    },
                    "relation": relation_label,
                    "score": score,
                }

                if getattr(relation_output, "vector", None) is not None:
                    relation["vector"] = relation_output.vector
                if getattr(relation_output, "label_vector", None) is not None:
                    relation["label_vector"] = relation_output.label_vector
                if getattr(relation_output, "head_relation_vector", None) is not None:
                    relation["head_relation_vector"] = relation_output.head_relation_vector
                if getattr(relation_output, "tail_relation_vector", None) is not None:
                    relation["tail_relation_vector"] = relation_output.tail_relation_vector

                relations.append(relation)

            all_relations[orig_i] = relations

        return all_relations

    @torch.no_grad()
    def evaluate(
        self,
        test_data: List[Dict[str, Any]],
        flat_ner: bool = False,
        multi_label: bool = False,
        threshold: float = 0.5,
        adjacency_threshold: float | None = None,
        relation_threshold: float | None = None,
        batch_size: int = 12,
        entity_types: List[str] | None = None,
        relation_types: List[str] | None = None,
    ) -> Tuple[Tuple[Any, float], Tuple[Any, float]]:
        """Evaluate the model on both NER and relation extraction tasks.

        Args:
            test_data: The test data containing text, entity, and relation annotations.
            flat_ner: Whether to use flat NER. Defaults to False.
            multi_label: Whether to use multi-label classification. Defaults to False.
            threshold: The threshold for entity predictions. Defaults to 0.5.
            adjacency_threshold: Threshold for adjacency matrix reconstruction. Defaults to threshold.
            relation_threshold: The threshold for relation predictions. Defaults to threshold.
            batch_size: The batch size for evaluation. Defaults to 12.
            entity_types: Optional list of entity types to evaluate. If None, every example is evaluated
                against all types annotated in the test data, or against its own `ner_labels` if it has
                them. Defaults to None.
            relation_types: Optional list of relation types to evaluate. If None, every example is
                evaluated against all relation types annotated in the test data, or against its own
                `rel_labels` if it has them. Defaults to None.

        Returns:
            Tuple of ((ner_output, ner_f1), (rel_output, rel_f1)) containing:
            - ner_output: Formatted string with NER P, R, F1
            - ner_f1: NER F1 score
            - rel_output: Formatted string with relation extraction P, R, F1
            - rel_f1: Relation extraction F1 score
        """
        self.eval()

        if relation_threshold is None:
            relation_threshold = threshold

        if adjacency_threshold is None:
            adjacency_threshold = threshold

        if entity_types is None:
            entity_types = self._evaluation_labels(test_data)
        if relation_types is None:
            relation_types = self._evaluation_labels(test_data, "relations", "rel")

        # Create the data loader
        collator = self.data_collator_class(
            self.config,
            data_processor=self.data_processor,
            return_tokens=True,
            return_entities=True,
            return_relations=True,
            return_id_to_classes=True,
            return_rel_id_to_classes=True,
            prepare_labels=False,
        )

        def collate_fn(indices):
            return collator(
                [test_data[index] for index in indices],
                entity_types=_labels_for_batch(entity_types, indices),
                relation_types=_labels_for_batch(relation_types, indices),
            )

        data_loader = torch.utils.data.DataLoader(
            range(len(test_data)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn
        )

        all_entity_preds = []
        all_relation_preds = []
        all_true_entities = []
        all_true_relations = []

        # Iterate over data batches
        for batch in data_loader:
            if not self.is_runtime_model:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}  # noqa: PLW2901

            # Get model predictions
            model_inputs = self._forward_inputs(batch)
            model_output = self.model(**model_inputs, threshold=threshold, adjacency_threshold=adjacency_threshold)

            # Extract logits and relation outputs
            model_logits = model_output.logits
            if not isinstance(model_logits, torch.Tensor):
                model_logits = torch.from_numpy(model_logits)

            rel_idx = model_output.rel_idx
            if not isinstance(rel_idx, torch.Tensor):
                rel_idx = torch.from_numpy(rel_idx)

            rel_logits = model_output.rel_logits
            if not isinstance(rel_logits, torch.Tensor):
                rel_logits = torch.from_numpy(rel_logits)

            rel_mask = model_output.rel_mask
            if not isinstance(rel_mask, torch.Tensor):
                rel_mask = torch.from_numpy(rel_mask)

            entity_spans = getattr(model_output, "entity_spans", None)
            if entity_spans is not None and not isinstance(entity_spans, torch.Tensor):
                entity_spans = torch.from_numpy(entity_spans)

            # Decode predictions
            decoded_results = self.decoder.decode(
                batch["tokens"],
                batch["id_to_classes"],
                model_logits,
                rel_idx=rel_idx,
                rel_logits=rel_logits,
                rel_mask=rel_mask,
                flat_ner=flat_ner,
                threshold=threshold,
                relation_threshold=relation_threshold,
                multi_label=multi_label,
                rel_id_to_classes=batch["rel_id_to_classes"],
                entity_spans=entity_spans,
            )

            # Unpack results
            if len(decoded_results) == 2:
                decoded_entities, decoded_relations = decoded_results
            else:
                decoded_entities = decoded_results
                decoded_relations = [[] for _ in range(len(decoded_entities))]

            all_entity_preds.extend(decoded_entities)
            all_relation_preds.extend(decoded_relations)

            # Extract ground truth
            all_true_entities.extend(batch["entities"])
            all_true_relations.extend(batch.get("relations", [[] for _ in range(len(batch["entities"]))]))

        # Evaluate NER
        ner_evaluator = BaseNEREvaluator(all_true_entities, all_entity_preds)
        ner_output, ner_f1 = ner_evaluator.evaluate()

        # Evaluate Relations
        # Format data for relation evaluator: list of (entities, relations) tuples
        all_true_rel_data = list(zip(all_true_entities, all_true_relations, strict=False))
        all_pred_rel_data = list(zip(all_entity_preds, all_relation_preds, strict=False))

        rel_evaluator = BaseRelexEvaluator(all_true_rel_data, all_pred_rel_data)
        rel_output, rel_f1 = rel_evaluator.evaluate()

        return (ner_output, ner_f1), (rel_output, rel_f1)

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Define ONNX input specification for UniEncoderSpanRelex model."""
        return {
            "input_names": [
                "input_ids",
                "attention_mask",
                "words_mask",
                "text_lengths",
                "span_idx",
                "span_mask",
            ],
            "output_names": ["logits", "rel_idx", "rel_logits", "rel_mask"],
            "dynamic_axes": {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "words_mask": {0: "batch_size", 1: "sequence_length"},
                "text_lengths": {0: "batch_size", 1: "value"},
                "span_idx": {0: "batch_size", 1: "num_spans", 2: "idx"},
                "span_mask": {0: "batch_size", 1: "num_spans"},
                "logits": {
                    0: "batch_size",
                    1: "sequence_length",
                    2: "num_spans",
                    3: "num_ent_classes",
                },
                "rel_idx": {
                    0: "batch_size",
                    1: "num_pairs",
                    2: "pair_index",
                },
                "rel_logits": {
                    0: "batch_size",
                    1: "num_pairs",
                    2: "num_rel_classes",
                },
                "rel_mask": {
                    0: "batch_size",
                    1: "num_pairs",
                },
            },
        }

    def _get_onnx_export_kwargs(self) -> dict[str, Any]:
        """Provide default labels for relation extraction ONNX export."""
        return {"labels": ["head", "tail"]}

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """Create wrapper for UniEncoderSpanRelex ONNX export."""

        class UniEncoderSpanRelexWrapper(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core

            def forward(
                self,
                input_ids,
                attention_mask,
                words_mask,
                text_lengths,
                span_idx,
                span_mask,
            ):
                out = self.core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    words_mask=words_mask,
                    text_lengths=text_lengths,
                    span_idx=span_idx,
                    span_mask=span_mask,
                )
                # Return all outputs for relation extraction
                return out.logits, out.rel_idx, out.rel_logits, out.rel_mask

        return UniEncoderSpanRelexWrapper(core_model)


class UniEncoderTokenRelexGLiNER(UniEncoderSpanRelexGLiNER):
    """GLiNER model for both entity recognition and relation extraction.

    Performs joint entity and relation prediction, allowing the model to simultaneously
    detect entities and the relationships between them in a single forward pass.
    """

    config_class = UniEncoderTokenRelexConfig
    model_class = UniEncoderTokenRelexModel
    data_processor_class = RelationExtractionTokenProcessor
    data_collator_class = RelationExtractionTokenDataCollator
    decoder_class = TokenRelexDecoder

    def _get_onnx_input_spec(self) -> dict[str, Any]:
        """Define ONNX input specification for UniEncoderSpanRelex model."""
        return {
            "input_names": [
                "input_ids",
                "attention_mask",
                "words_mask",
                "text_lengths",
            ],
            "output_names": ["logits", "rel_idx", "rel_logits", "rel_mask"],
            "dynamic_axes": {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "words_mask": {0: "batch_size", 1: "sequence_length"},
                "text_lengths": {0: "batch_size", 1: "value"},
                "logits": {
                    0: "batch_size",
                    1: "sequence_length",
                    2: "num_ent_classes",
                    3: "num_idx_classes",
                },
                "rel_idx": {
                    0: "batch_size",
                    1: "num_pairs",
                    2: "pair_index",
                },
                "rel_logits": {
                    0: "batch_size",
                    1: "num_pairs",
                    2: "num_rel_classes",
                },
                "rel_mask": {
                    0: "batch_size",
                    1: "num_pairs",
                },
            },
        }

    def _get_onnx_export_kwargs(self) -> dict[str, Any]:
        """Provide default labels for relation extraction ONNX export."""
        return {"labels": ["head", "tail"]}

    def _create_onnx_wrapper(self, core_model: nn.Module) -> nn.Module:
        """Create wrapper for UniEncoderSpanRelex ONNX export."""

        class UniEncoderTokenRelexWrapper(nn.Module):
            def __init__(self, core):
                super().__init__()
                self.core = core

            def forward(
                self,
                input_ids,
                attention_mask,
                words_mask,
                text_lengths,
            ):
                out = self.core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    words_mask=words_mask,
                    text_lengths=text_lengths,
                )
                # Return all outputs for relation extraction
                return out.logits, out.rel_idx, out.rel_logits, out.rel_mask

        return UniEncoderTokenRelexWrapper(core_model)


class GLiNER(nn.Module, PyTorchModelHubMixin):
    """Meta GLiNER class that automatically instantiates the appropriate GLiNER variant.

    This class provides a unified interface for all GLiNER models, automatically switching to
    specialized model types based on the model configuration. It supports various NER architectures
    including uni-encoder, bi-encoder, decoder-based, and relation extraction models.

    The class automatically detects the model type based on:
        - span_mode: Token-level vs span-level
        - labels_encoder: Uni-encoder vs bi-encoder
        - labels_decoder: Standard vs decoder-based
        - relations_layer: NER-only vs joint entity-relation extraction

    Attributes:
        model: The loaded GLiNER model instance (automatically typed).
        config: Model configuration.
        data_processor: Data processor for the model.
        decoder: Decoder for predictions.

    Examples:
        Load a pretrained uni-encoder span model:
        >>> model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

        Load a bi-encoder model:
        >>> model = GLiNER.from_pretrained("knowledgator/gliner-bi-small-v1.0")

        Load from local configuration:
        >>> config = GLiNERConfig.from_pretrained("config.json")
        >>> model = GLiNER.from_config(config)

        Initialize from scratch:
        >>> config = GLiNERConfig(model_name="microsoft/deberta-v3-small")
        >>> model = GLiNER(config)
    """

    def __init__(self, config: str | Path | GLiNERConfig, **kwargs):
        """Initialize a GLiNER model with automatic type detection.

        This constructor determines the appropriate GLiNER variant based on the configuration
        and replaces itself with an instance of that variant.

        Args:
            config: Model configuration (GLiNERConfig object, path to config file, or dict).
            **kwargs: Additional arguments passed to the specific GLiNER variant.

        Examples:
            >>> config = GLiNERConfig(model_name="bert-base-cased")
            >>> model = GLiNER(config)
            >>> model = GLiNER("path/to/gliner_config.json")
        """
        super().__init__()

        # Load config if it's a path or dict
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            if config_path.exists():
                with open(config_path) as f:
                    config_dict = json.load(f)
                config = self._config_from_dict(config_dict)
            else:
                raise FileNotFoundError(f"Config file not found: {config}")
        elif isinstance(config, dict):
            config = self._config_from_dict(config)

        # Determine the appropriate GLiNER class based on config
        gliner_class = self._get_gliner_class(config)

        # Create instance of the appropriate class
        new_instance = gliner_class(config, **kwargs)

        # Replace this instance with the specific GLiNER variant
        self.__class__ = type(new_instance)
        self.__dict__ = new_instance.__dict__

    @staticmethod
    def _get_gliner_class(config: GLiNERConfig):
        """Determine the appropriate GLiNER class based on configuration."""
        if isinstance(config, StreamingSpanConfig) or getattr(config, "model_type", None) == "gliner_streaming_span":
            return StreamingSpanGLiNER

        is_token_level = config.span_mode == "token_level"
        has_labels_encoder = config.labels_encoder is not None
        has_labels_decoder = config.labels_decoder is not None
        has_relations = config.relations_layer is not None

        if has_relations:
            if is_token_level:
                return UniEncoderTokenRelexGLiNER
            else:
                return UniEncoderSpanRelexGLiNER

        if has_labels_decoder:
            if has_labels_encoder:
                warnings.warn(
                    "labels_encoder and labels_decoder are both set. "
                    "Using decoder model (labels_encoder will be ignored).",
                    stacklevel=2,
                )
            if is_token_level:
                return UniEncoderTokenDecoderGLiNER
            return UniEncoderSpanDecoderGLiNER

        if has_labels_encoder:
            if is_token_level:
                return BiEncoderTokenGLiNER
            else:
                return BiEncoderSpanGLiNER

        return UniEncoderTokenGLiNER if is_token_level else UniEncoderSpanGLiNER

    @staticmethod
    def _config_from_dict(config_dict: dict) -> BaseGLiNERConfig:
        """Build the architecture-specific config encoded in a saved dictionary."""
        config_dict = config_dict.copy()
        model_type = config_dict.pop("model_type", None)
        if model_type == "gliner_streaming_span":
            return StreamingSpanConfig(**config_dict)
        return GLiNERConfig(**config_dict)

    @classmethod
    # Keep positional compatibility for downstream callers of this public loading API.
    def from_pretrained(  # noqa: PLR0917, RUF100
        cls,
        model_id: str,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        proxies: dict | None = None,
        resume_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        map_location: str = "cpu",
        strict: bool = False,
        load_tokenizer: bool | None = None,
        resize_token_embeddings: bool | None = True,
        compile_torch_model: bool | None = False,
        quantize: str | None = None,
        dtype: str | torch.dtype | None = None,
        low_cpu_mem_usage: bool = False,
        variant: str | None = None,
        load_onnx_model: bool | None = False,
        onnx_model_file: str | None = "model.onnx",
        # Config overrides
        max_length: int | None = None,
        max_width: int | None = None,
        post_fusion_schema: str | None = None,
        _attn_implementation: str | None = None,
        runtime: str | None = None,
        runtime_model_file: str | None = None,
        runtime_options: dict | None = None,
        **model_kwargs,
    ):
        """Load a pretrained GLiNER model with automatic type detection.

        This method loads the configuration, determines the appropriate GLiNER variant,
        and delegates to that variant's from_pretrained method.

        Args:
            model_id: Model identifier or local path.
            revision: Model revision.
            cache_dir: Cache directory.
            force_download: Force redownload.
            proxies: Proxy configuration.
            resume_download: Resume interrupted downloads.
            local_files_only: Only use local files.
            token: HF token for private repos.
            map_location: Device to map model to.
            strict: Enforce strict state_dict loading.
            load_tokenizer: Whether to load tokenizer.
            resize_token_embeddings: Whether to resize embeddings.
            compile_torch_model: Whether to compile with torch.compile.
            quantize: ``"int8"`` (int8 dynamic quantization: torchao on GPU, FBGEMM
                on CPU) or ``"fp8"`` (FP8 encoder, see :meth:`quantize`). For
                precision-only changes (fp16/bf16), use ``dtype=``. ``None`` to disable.
            dtype: Target floating-point dtype for the loaded weights (e.g.
                ``torch.bfloat16``, ``"bf16"``, ``"fp16"``). When set, weights
                are cast during the state-dict read so the fp32 copy is never
                fully materialized; prefer this over ``quantize`` for plain
                precision changes.
            low_cpu_mem_usage: If True, build the model under
                ``torch.device("meta")`` and use ``load_state_dict(assign=True)``,
                skipping the random-init compute and the fp32 shell allocation.
                See the base-class docstring for the full contract.
            variant: ``"fp16"`` / ``"bf16"`` to prefer
                ``model.{variant}.safetensors`` over the default fp32 file.
                Best-effort with graceful fallback: if the publisher uploaded
                the variant, only that file is fetched; if not, warns and
                falls back to fp32 + cast on read. See the base-class
                ``from_pretrained`` docstring for the full contract.
                ``None`` (default) preserves prior behavior.
            load_onnx_model: Whether to load ONNX model instead of PyTorch.
            onnx_model_file: Path to ONNX model file.
            max_length: Override max_length in config.
            max_width: Override max_width in config.
            post_fusion_schema: Override post_fusion_schema in config.
            _attn_implementation: Override attention implementation.
            runtime: Inference runtime: ``"torch"``, ``"onnxruntime"``, or
                ``"openvino"``.
            runtime_model_file: Runtime artifact relative to the model directory.
            runtime_options: Backend-specific session or compilation options.
            **model_kwargs: Additional model initialization arguments.

        Returns:
            Appropriate GLiNER model instance.

        Examples:
            >>> model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
            >>> model = GLiNER.from_pretrained("knowledgator/gliner-bi-small-v1.0")
            >>> model = GLiNER.from_pretrained("path/to/local/model", quantize="int8")
            >>> model = GLiNER.from_pretrained("urchade/gliner_small-v2.1", dtype="bf16")
            >>> # If the repo publishes model.bf16.safetensors, download only that:
            >>> model = GLiNER.from_pretrained("org/gliner_bf16-v1", variant="bf16")
        """
        normalized_runtime = BaseGLiNER._normalize_runtime(runtime, load_onnx_model=bool(load_onnx_model))
        BaseGLiNER._validate_runtime_only_options(
            normalized_runtime,
            variant=variant,
            dtype=dtype,
            quantize=quantize,
            compile_torch_model=bool(compile_torch_model),
            low_cpu_mem_usage=low_cpu_mem_usage,
        )

        # Canonicalize variant up front so it can narrow the download. The
        # outer ``GLiNER`` class doesn't inherit from ``BaseGLiNER``; reuse
        # the helpers directly so behavior stays in lockstep.
        normalized_variant = None
        if normalized_runtime == "torch":
            normalized_variant = BaseGLiNER._normalize_variant(variant)

            # dtype-vs-variant consistency check MUST run before the probe.
            # Otherwise, when the variant file is missing on the Hub,
            # ``_resolve_variant`` downgrades to ``None`` and the inner
            # ``from_pretrained``'s consistency check is skipped.
            torch_dtype = BaseGLiNER._parse_dtype(dtype)
            if normalized_variant is not None:
                variant_dtype = BaseGLiNER._VARIANT_TO_DTYPE[normalized_variant]
                if torch_dtype is None:
                    torch_dtype = variant_dtype
                    dtype = variant_dtype
                elif torch_dtype != variant_dtype:
                    raise ValueError(
                        f"variant={normalized_variant!r} requires dtype={variant_dtype}; "
                        f"got dtype={torch_dtype}. Drop dtype= to inherit from variant, "
                        f"or unset variant= to load the default file."
                    )

            # Probe for availability and warn-and-fall-back to None if the
            # variant file isn't published.
            normalized_variant = BaseGLiNER._resolve_variant(
                model_id,
                normalized_variant,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
            )

        model_dir = BaseGLiNER._download_model(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            resume_download=resume_download,
            token=token,
            local_files_only=local_files_only,
            variant=normalized_variant,
        )

        # Load config to determine model type
        config_file = model_dir / "gliner_config.json"
        if not config_file.exists():
            raise FileNotFoundError(f"No config file found in {model_dir}")

        with open(config_file) as f:
            config_dict = json.load(f)

        config = cls._config_from_dict(config_dict)

        # Determine the appropriate class
        gliner_class = cls._get_gliner_class(config)

        logger.info("Loading the following GLiNER type: %s...", gliner_class)
        # Delegate to the specific class's from_pretrained method
        return gliner_class.from_pretrained(
            model_id=model_id,
            model_dir=model_dir,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            resume_download=resume_download,
            local_files_only=local_files_only,
            token=token,
            map_location=map_location,
            strict=strict,
            load_tokenizer=load_tokenizer,
            resize_token_embeddings=resize_token_embeddings,
            compile_torch_model=compile_torch_model,
            quantize=quantize,
            dtype=dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            variant=normalized_variant,
            max_length=max_length,
            max_width=max_width,
            post_fusion_schema=post_fusion_schema,
            _attn_implementation=_attn_implementation,
            load_onnx_model=load_onnx_model,
            onnx_model_file=onnx_model_file,
            runtime=normalized_runtime,
            runtime_model_file=runtime_model_file,
            runtime_options=runtime_options,
            **model_kwargs,
        )

    @classmethod
    def from_config(
        cls,
        config: GLiNERConfig | str | Path | dict,
        cache_dir: str | Path | None = None,
        load_tokenizer: bool = True,
        resize_token_embeddings: bool = True,
        backbone_from_pretrained: bool = True,
        compile_torch_model: bool = False,
        quantize: str | None = None,
        map_location: str = "cpu",
        # Config overrides
        max_length: int | None = None,
        max_width: int | None = None,
        post_fusion_schema: str | None = None,
        _attn_implementation: str | None = None,
        **model_kwargs,
    ):
        """Create a GLiNER model from configuration.

        Args:
            config: Model configuration (GLiNERConfig object, path to config file, or dict).
            cache_dir: Cache directory for downloads.
            load_tokenizer: Whether to load tokenizer.
            resize_token_embeddings: Whether to resize token embeddings.
            backbone_from_pretrained: Whether to load the backbone encoder from pretrained weights.
            compile_torch_model: Whether to compile with torch.compile.
            quantize: ``"int8"`` (int8 dynamic quantization: torchao on GPU, FBGEMM
                on CPU) or ``"fp8"`` (FP8 encoder, see :meth:`quantize`). For
                precision-only changes (fp16/bf16), use ``dtype=``. ``None`` to disable.
            map_location: Device to map model to.
            max_length: Override max_length in config.
            max_width: Override max_width in config.
            post_fusion_schema: Override post_fusion_schema in config.
            _attn_implementation: Override attention implementation.
            **model_kwargs: Additional model initialization arguments.

        Returns:
            Initialized GLiNER model instance.

        Examples:
            >>> config = GLiNERConfig(model_name="microsoft/deberta-v3-small")
            >>> model = GLiNER.from_config(config)
            >>> model = GLiNER.from_config("path/to/gliner_config.json")
        """
        # Load config if needed
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            if config_path.exists():
                with open(config_path) as f:
                    config_dict = json.load(f)
                config_ = cls._config_from_dict(config_dict)
            else:
                raise FileNotFoundError(f"Config file not found: {config}")
        elif isinstance(config, dict):
            config_ = cls._config_from_dict(config)
        elif isinstance(config, BaseGLiNERConfig):
            config_ = config
        else:
            raise TypeError(f"config must be a GLiNERConfig object, path to config file, or dict. Got {type(config)}")

        # Determine the appropriate class
        gliner_class = cls._get_gliner_class(config_)

        # Delegate to that class's load_from_config
        return gliner_class.load_from_config(
            config=config,
            cache_dir=cache_dir,
            load_tokenizer=load_tokenizer,
            resize_token_embeddings=resize_token_embeddings,
            backbone_from_pretrained=backbone_from_pretrained,
            compile_torch_model=compile_torch_model,
            quantize=quantize,
            map_location=map_location,
            max_length=max_length,
            max_width=max_width,
            post_fusion_schema=post_fusion_schema,
            _attn_implementation=_attn_implementation,
            **model_kwargs,
        )

    @property
    def model_map(self) -> dict[str, dict[str, Any]]:
        """Map configuration patterns to their corresponding GLiNER classes.

        Returns:
            Dictionary mapping model types to their classes and descriptions.
        """
        return {
            "gliner_streaming_span": {
                "class": StreamingSpanGLiNER,
                "description": "Streaming span NER with a causal decoder backbone",
                "config": {"model_type": "gliner_streaming_span", "model_name": "required"},
            },
            "gliner_uni_encoder_span": {
                "class": UniEncoderSpanGLiNER,
                "description": "Standard span-based NER with single encoder",
                "config": {
                    "span_mode": "span_level",
                    "labels_encoder": None,
                    "labels_decoder": None,
                    "relations_layer": None,
                },
            },
            "gliner_uni_encoder_token": {
                "class": UniEncoderTokenGLiNER,
                "description": "Token-level NER with single encoder",
                "config": {
                    "span_mode": "token_level",
                    "labels_encoder": None,
                    "labels_decoder": None,
                    "relations_layer": None,
                },
            },
            "gliner_bi_encoder_span": {
                "class": BiEncoderSpanGLiNER,
                "description": "Span-based NER with separate text and label encoders",
                "config": {
                    "span_mode": "span_level",
                    "labels_encoder": "required",
                    "labels_decoder": None,
                    "relations_layer": None,
                },
            },
            "gliner_bi_encoder_token": {
                "class": BiEncoderTokenGLiNER,
                "description": "Token-level NER with separate text and label encoders",
                "config": {
                    "span_mode": "token_level",
                    "labels_encoder": "required",
                    "labels_decoder": None,
                    "relations_layer": None,
                },
            },
            "gliner_uni_encoder_span_decoder": {
                "class": UniEncoderSpanDecoderGLiNER,
                "description": "Span-based NER with label generation decoder",
                "config": {"span_mode": "span_level", "labels_decoder": "required", "relations_layer": None},
            },
            "gliner_uni_encoder_token_decoder": {
                "class": UniEncoderTokenDecoderGLiNER,
                "description": "Token-level NER with label generation decoder",
                "config": {"span_mode": "token_level", "labels_decoder": "required", "relations_layer": None},
            },
            "gliner_uni_encoder_span_relex": {
                "class": UniEncoderSpanRelexGLiNER,
                "description": "Joint entity and relation extraction with single encoder",
                "config": {"span_mode": "span_level", "labels_encoder": None, "relations_layer": "required"},
            },
            "gliner_uni_encoder_token_relex": {
                "class": UniEncoderTokenRelexGLiNER,
                "description": "Joint entity and relation extraction with single encoder, token-level",
                "config": {"span_mode": "token_level", "labels_encoder": None, "relations_layer": "required"},
            },
        }

    def get_model_type(self) -> str:
        """
        Get the type of the current model instance.

        Returns:
            String identifier of the model type
        """
        class_name = self.__class__.__name__

        type_mapping = {
            "UniEncoderSpanGLiNER": "gliner_uni_encoder_span",
            "UniEncoderTokenGLiNER": "gliner_uni_encoder_token",
            "BiEncoderSpanGLiNER": "gliner_bi_encoder_span",
            "BiEncoderTokenGLiNER": "gliner_bi_encoder_token",
            "UniEncoderSpanDecoderGLiNER": "gliner_uni_encoder_span_decoder",
            "UniEncoderTokenDecoderGLiNER": "gliner_uni_encoder_token_decoder",
            "UniEncoderSpanRelexGLiNER": "gliner_uni_encoder_span_relex",
            "UniEncoderTokenRelexGLiNER": "gliner_uni_encoder_token_relex",
            "StreamingSpanGLiNER": "gliner_streaming_span",
        }

        return type_mapping.get(class_name, "unknown")

    def __repr__(self) -> str:
        """String representation of the model."""
        model_type = self.get_model_type()
        model_info = self.model_map.get(model_type, {})
        description = model_info.get("description", "Unknown model type")

        return (
            f"{self.__class__.__name__}(\n"
            f"  type={model_type},\n"
            f"  description='{description}',\n"
            f"  config={self.config.__class__.__name__}\n"
            f")"
        )
