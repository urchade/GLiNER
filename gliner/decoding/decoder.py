import math
from abc import ABC, abstractmethod
from bisect import bisect_left
from typing import Any, Dict, List, Tuple
from functools import partial
from dataclasses import field, dataclass

import torch

from .utils import has_overlapping, has_overlapping_nested
from ..calibration import calibrated_sigmoid, get_logit_calibration
from .._core_loader import greedy_search_spans as _cpp_greedy_search_spans


def _expand_batch_param(value, batch_size: int, name: str) -> list:
    if isinstance(value, (list, tuple)):
        if len(value) != batch_size:
            raise ValueError(f"{name} must have length {batch_size}, got {len(value)}")
        return list(value)
    return [value for _ in range(batch_size)]


def _threshold_compare_tensor(threshold, batch_size: int, device, dims: int):
    if isinstance(threshold, (list, tuple)):
        if len(threshold) != batch_size:
            raise ValueError(f"threshold must have length {batch_size}, got {len(threshold)}")
        shape = [batch_size] + [1] * (dims - 1)
        return torch.tensor(threshold, device=device).view(*shape)
    return threshold


def _ulp(value: float, dtype: torch.dtype) -> float:
    """Spacing between adjacent ``dtype`` values at magnitude ``value`` (subnormal spacing near zero)."""
    finfo = torch.finfo(dtype)
    return finfo.eps * 2.0 ** math.floor(math.log2(max(abs(value), finfo.tiny)))


def _logit_threshold_lower_bound(threshold, batch_size: int, config, dtype: torch.dtype, device, dims: int):
    """Return a raw-logit lower bound below which ``calibrated_sigmoid(x) > threshold`` cannot hold.

    The bound is conservative for ``dtype`` arithmetic: it allows for the threshold and the
    sigmoid output being rounded to ``dtype``, for the two roundings in ``x / T + b``, and for
    the bound itself being rounded to ``dtype`` in the comparison. Returns ``None`` if any
    threshold lies outside ``[0.001, 0.999]`` (where fp16/bf16 sigmoid saturation requires
    evaluating ``calibrated_sigmoid`` directly).
    """
    temperature, bias = get_logit_calibration(config)
    calibrated = temperature != 1.0 or bias != 0.0

    def bound(th: float) -> float:
        # Before rounding to dtype, a score that compares > th is at most ~1.5 dtype ulps below
        # th; 4 ulps (plus fp32 slack for the sigmoid kernel) is a safe probability floor.
        p = th - 4 * _ulp(th, dtype) - 16 * _ulp(th, torch.float32)
        z = math.log(p / (1.0 - p))
        if calibrated:
            # The sigmoid sees round(round(x / T) + b); allow for both roundings.
            mag = 2 * max(abs(z - bias), abs(z))
            z = z - 2 * _ulp(mag, dtype) - 4 * _ulp(mag, torch.float32)
            z = temperature * (z - bias)
        # Step down so rounding the bound to dtype in the comparison cannot move it above z.
        return z - _ulp(2 * abs(z), dtype)

    if isinstance(threshold, (list, tuple)):
        if len(threshold) != batch_size:
            raise ValueError(f"threshold must have length {batch_size}, got {len(threshold)}")
        bounds = []
        for th in threshold:
            if not (0.001 <= th <= 0.999):
                return None
            bounds.append(bound(th))
        shape = [batch_size] + [1] * (dims - 1)
        return torch.tensor(bounds, dtype=dtype, device=device).view(*shape)

    if not (0.001 <= threshold <= 0.999):
        return None
    return bound(threshold)


def _candidate_scores(logits: torch.Tensor, index: tuple, config, threshold: float | None = None) -> List[float]:
    """Return ``calibrated_sigmoid`` scores at ``index``, bit-identical to the full-tensor path.

    On CPU, PyTorch's elementwise kernels round differently in vectorized lanes and in the
    scalar tail, so the sigmoid of a gathered 1-D tensor can differ by 1 ulp from the same
    element of the full tensor. There, gather from the full-tensor result. Other devices
    evaluate each element the same way regardless of shape, so only the candidates are computed.

    If ``threshold`` is a Python scalar, scores that fail ``score > threshold`` are returned as
    ``-1.0``. The comparison is the same tensor op the probability path runs, so the threshold
    is rounded and promoted exactly as it is there.
    """
    if logits.device.type == "cpu":
        scores = calibrated_sigmoid(logits, config)[index]
    else:
        scores = calibrated_sigmoid(logits[index], config)
    if threshold is not None:
        scores = torch.where(scores > threshold, scores, -1.0)
    return scores.tolist()


def _get_valid_classes_mask(num_classes, id_to_classes: Dict[int, str] | List[Dict[int, str]], device) -> torch.Tensor:
    """
    Create a boolean mask indicating valid classes for each batch item.

    Args:
        num_classes (int): Total number of classes (C).
        id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from class IDs to class names.
        device: Device on which to create the tensor.

    Returns:
        torch.Tensor: Boolean tensor of shape (C,) for a shared mapping or
            (B, C) for per-sample mappings, where True indicates a valid class.
    """
    if isinstance(id_to_classes, list):
        # For batch-level decoding, we need to create a mask for each batch item
        valid_classes = torch.tensor(
            [[class_idx + 1 in id_to_class for class_idx in range(num_classes)] for id_to_class in id_to_classes],
            dtype=torch.bool,
            device=device,
        )
    else:
        valid_classes = torch.tensor(
            [class_idx + 1 in id_to_classes for class_idx in range(num_classes)],
            dtype=torch.bool,
            device=device,
        )
    return valid_classes


@dataclass
class Span:
    """Represents a detected entity span with its properties.

    Attributes:
        start: Token-level start position (inclusive)
        end: Token-level end position (inclusive)
        entity_type: The entity type/label
        score: Confidence score for this prediction
        class_probs: Optional dict of top-k class probabilities
        generated_labels: Optional list of generated labels (for generative decoders)
        class_index: Internal zero-based class index in the model output
        span_index: Internal flattened/explicit span index in the model output
        vector: Optional contextual span vector attached after decoding
        label_vector: Optional matched label vector attached after decoding
    """

    start: int
    end: int
    entity_type: str
    score: float
    class_probs: Dict[str, float] | None = None
    generated_labels: List[str] | None = None
    class_index: int | None = field(default=None, compare=False, repr=False)
    span_index: int | None = field(default=None, compare=False, repr=False)
    vector: Any | None = field(default=None, compare=False, repr=False)
    label_vector: Any | None = field(default=None, compare=False, repr=False)


class DecodedRelation(tuple):
    """A decoded relation with internal model indices and optional vectors.

    The tuple payload intentionally remains ``(head_idx, label, tail_idx, score)``
    so existing indexing, iteration, unpacking, equality checks, JSON handling,
    and ``len(relation) == 4`` continue to work.  The additional attributes are
    decoder metadata used to gather the exact model representations after the
    final relation candidates have been selected.
    """

    pair_index: int | None
    class_index: int | None
    vector: Any | None
    label_vector: Any | None
    head_relation_vector: Any | None
    tail_relation_vector: Any | None

    def __new__(
        cls,
        head_idx: int,
        label: str,
        tail_idx: int,
        score: float,
        *,
        pair_index: int | None = None,
        class_index: int | None = None,
        vector: Any | None = None,
        label_vector: Any | None = None,
        head_relation_vector: Any | None = None,
        tail_relation_vector: Any | None = None,
    ) -> "DecodedRelation":
        instance = super().__new__(cls, (head_idx, label, tail_idx, score))
        instance.pair_index = pair_index
        instance.class_index = class_index
        instance.vector = vector
        instance.label_vector = label_vector
        instance.head_relation_vector = head_relation_vector
        instance.tail_relation_vector = tail_relation_vector
        return instance

    def __getnewargs_ex__(self):
        """Preserve tuple payload and metadata when copying or pickling."""
        return (
            (self.head_idx, self.label, self.tail_idx, self.score),
            {
                "pair_index": self.pair_index,
                "class_index": self.class_index,
                "vector": self.vector,
                "label_vector": self.label_vector,
                "head_relation_vector": self.head_relation_vector,
                "tail_relation_vector": self.tail_relation_vector,
            },
        )

    @property
    def head_idx(self) -> int:
        return self[0]

    @property
    def label(self) -> str:
        return self[1]

    @property
    def tail_idx(self) -> int:
        return self[2]

    @property
    def score(self) -> float:
        return self[3]


class BaseDecoder(ABC):
    """
    Abstract base class for all decoders.

    Args:
        config: Configuration object containing decoder parameters.
    """

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def decode(self, *args, **kwargs):
        """
        Decode model output into structured predictions.

        Args:
            *args: Variable positional arguments.
            **kwargs: Variable keyword arguments.

        Returns:
            Decoded predictions in the appropriate format.
        """
        pass

    def _get_id_to_class_for_sample(
        self, id_to_classes: Dict[int, str] | List[Dict[int, str]], sample_idx: int
    ) -> Dict[int, str]:
        """
        Get id_to_classes mapping for a specific sample.

        Args:
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Either a single
                mapping shared across all samples or per-sample mappings.
            sample_idx (int): Index of the sample in the batch.

        Returns:
            Dict[int, str]: Mapping from class IDs to class names for this sample.
        """
        if isinstance(id_to_classes, list):
            return id_to_classes[sample_idx]
        return id_to_classes

    def greedy_search(self, spans: List[Span], flat_ner: bool = True, multi_label: bool = False) -> List[Span]:
        """
        Perform greedy search to remove overlapping spans.

        Sorts spans by confidence score (descending) and keeps only non-overlapping
        spans according to the specified NER mode.

        Args:
            spans (List[Span]): List of Span objects.
            flat_ner (bool): Whether to use flat NER (no nesting allowed) or
                nested NER (allows nesting).
            multi_label (bool): Whether to allow multiple labels for the same
                span position.

        Returns:
            List[Span]: Filtered list of non-overlapping spans, sorted by start position.
        """
        if not spans:
            return []

        if _cpp_greedy_search_spans is not None:
            res = _cpp_greedy_search_spans(spans, flat_ner, multi_label)
            if res is not None:
                return res

        if flat_ner:
            has_ov = partial(has_overlapping, multi_label=multi_label)
        else:
            has_ov = partial(has_overlapping_nested, multi_label=multi_label)

        new_list = []
        selected_tuples = []

        # Sort by probability (descending)
        span_prob = sorted(spans, key=lambda x: -x.score)

        for span in span_prob:
            # Convert to tuple (start, end, entity_type) for overlap checker
            span_tuple = (span.start, span.end, span.entity_type)
            # Flat spans are disjoint, so only the neighbors in start order
            # can overlap. Nested spans can extend past either neighbor.
            if flat_ner:
                pos = bisect_left(selected_tuples, (span.start,))
                candidates = selected_tuples[max(0, pos - 1) : pos + 1]
            else:
                pos = len(selected_tuples)
                candidates = selected_tuples
            if any(has_ov(span_tuple, other) for other in candidates):
                continue
            new_list.append(span)
            selected_tuples.insert(pos, span_tuple)

        # Sort by start position (in-place)
        new_list.sort(key=lambda x: x.start)
        return new_list


class BaseSpanDecoder(BaseDecoder):
    """
    Base class for span-based decoders with common decoding logic.

    Provides shared functionality for finding candidate spans, validating them,
    and decoding batch items.
    """

    def _find_candidate_spans(
        self, probs: torch.Tensor, threshold: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Find all span candidates above threshold.

        Args:
            probs (torch.Tensor): Probability tensor of shape (L, K, C) for one sample,
                where L is sequence length, K is max span width, C is number of classes.
            threshold (float): Confidence threshold for predictions.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple of
                (start_indices, width_indices, class_indices) for spans above threshold.
        """
        return torch.where(probs > threshold)

    def _is_valid_span(self, start: int, width: int, tokens: List[str]) -> bool:
        """
        Check if a span is valid (doesn't exceed sentence length).

        Args:
            start (int): Start position of the span.
            width (int): Span width (0-indexed, so actual span length is width + 1).
            tokens (List[str]): List of tokens for this sample.

        Returns:
            bool: True if span is valid, False otherwise.
        """
        end = start + width + 1
        return end <= len(tokens)

    def _get_top_k_class_probs(
        self, probs_tensor: torch.Tensor, id_to_class: Dict[int, str], k: int = 5
    ) -> Dict[str, float]:
        """
        Extract top-k class probabilities from probability tensor.

        Args:
            probs_tensor (torch.Tensor): Probability tensor of shape (C,) for all classes.
            id_to_class (Dict[int, str]): Mapping from class IDs to class names.
            k (int): Number of top classes to return (default: 5).

        Returns:
            Dict[str, float]: Dictionary mapping class names to probabilities,
                sorted by probability in descending order, containing up to k entries.
        """
        num_classes = probs_tensor.shape[0]
        valid_indices = [class_id - 1 for class_id in sorted(id_to_class) if 1 <= class_id <= num_classes]
        if not valid_indices:
            return {}

        valid_indices_tensor = torch.tensor(valid_indices, dtype=torch.long, device=probs_tensor.device)
        valid_probs = probs_tensor.index_select(0, valid_indices_tensor)
        k = min(k, len(valid_indices))

        # Rank only real classes from this sample's mapping. The model output may
        # include batch-padding slots that must never appear in class_probs.
        top_probs, top_positions = torch.topk(valid_probs, k=k, sorted=True)
        top_indices = valid_indices_tensor[top_positions]

        # Convert to dict, mapping class names to probabilities
        # Note: class indices are 1-indexed (0 is padding), so we add 1
        return {id_to_class[idx + 1]: prob for idx, prob in zip(top_indices.tolist(), top_probs.tolist(), strict=False)}

    @abstractmethod
    def _build_span_tuple(
        self,
        start: int,
        width: int,
        class_idx: int,
        flat_idx: int,
        score: float,
        id_to_class: Dict[int, str],
        span_label_map: Dict[int, List[str]],
        class_probs: Dict[str, float] | None = None,
    ) -> Span:
        """
        Build a Span object with decoder-specific format.

        Args:
            start (int): Start position of the span.
            width (int): Span width (0-indexed).
            class_idx (int): Class index.
            flat_idx (int): Flattened span index (start * K + width).
            score (float): Confidence score for this span.
            id_to_class (Dict[int, str]): Mapping from class IDs to class names.
            span_label_map (Dict[int, List[str]]): Mapping from flat span indices
                to generated labels (empty for non-generative decoders).
            class_probs (Optional[Dict[str, float]]): Optional dict mapping class names
                to their probabilities (top-k classes).

        Returns:
            Span: Span object with all entity properties.
        """
        raise NotImplementedError("Subclasses must implement _build_span_tuple")

    def _decode_batch_item(
        self,
        probs_i: torch.Tensor,
        tokens_i: List[str],
        id_to_class_i: Dict[int, str],
        K: int,
        threshold: float,
        flat_ner: bool,
        multi_label: bool,
        span_label_map: Dict[int, List[str]],
        return_class_probs: bool = False,
        input_spans_i: List[Tuple[int, int]] | None = None,
    ) -> List[tuple]:
        """
        Decode spans for a single batch item.

        Finds all candidate spans above threshold, validates them, builds span tuples,
        and applies greedy search to remove overlaps.

        Args:
            probs_i (torch.Tensor): Probability tensor of shape (L, K, C) for this sample.
            tokens_i (List[str]): List of tokens for this sample.
            id_to_class_i (Dict[int, str]): Class ID to class name mapping for this sample.
            K (int): Maximum span width.
            threshold (float): Confidence threshold for predictions.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            multi_label (bool): Whether to allow multiple labels per span.
            span_label_map (Dict[int, List[str]]): Mapping from flat span indices to
                generated labels (empty dict for non-generative decoders).
            return_class_probs (bool): Whether to include class probabilities in output.
            input_spans_i (Optional[List[Tuple[int, int]]]): If provided, only these
                (word_start, word_end) spans will be considered. Others are masked out.

        Returns:
            List[tuple]: List of decoded span tuples for this sample.
        """
        device = probs_i.device
        # Mask probabilities to only include input spans (for efficiency)
        if input_spans_i is not None:
            L, K_dim, _ = probs_i.shape
            span_filter = torch.zeros(L, K_dim, dtype=torch.bool, device=device)
            for word_start, word_end in input_spans_i:
                width = word_end - word_start
                if 0 <= width < K_dim and 0 <= word_start < L:
                    span_filter[word_start, width] = True
            probs_i = probs_i * span_filter.unsqueeze(-1)

        # Same padding guard as _decode_batch: with per-row label sets this row's scores may span
        # more class slots than its own label set has.
        num_classes = probs_i.shape[-1]
        if any(class_idx + 1 not in id_to_class_i for class_idx in range(num_classes)):
            valid_classes = _get_valid_classes_mask(num_classes, id_to_class_i, device)
            probs_i = probs_i.masked_fill(~valid_classes, float("-inf"))

        span_i = []

        # Find all spans above threshold
        s_idx, k_idx, c_idx = self._find_candidate_spans(probs_i, threshold)

        if s_idx.numel() == 0:
            return span_i

        # Vectorized valid span check: end = start + width + 1 must be <= len(tokens)
        num_tokens = len(tokens_i)
        valid_mask = (s_idx + k_idx + 1) <= num_tokens
        s_idx = s_idx[valid_mask]
        k_idx = k_idx[valid_mask]
        c_idx = c_idx[valid_mask]

        if s_idx.numel() == 0:
            return span_i

        # Extract ALL scores at once (single GPU→CPU transfer instead of N .item() calls)
        scores = probs_i[s_idx, k_idx, c_idx].tolist()

        # Compute flat indices vectorized
        flat_idxs = (s_idx * K + k_idx).tolist()

        # Convert index tensors to Python lists in one batch
        s_list = s_idx.tolist()
        k_list = k_idx.tolist()
        c_list = c_idx.tolist()

        for s, k, c, flat_idx, score in zip(s_list, k_list, c_list, flat_idxs, scores, strict=False):
            # Get class probabilities if requested
            class_probs = None
            if return_class_probs:
                class_probs = self._get_top_k_class_probs(probs_i[s, k, :], id_to_class_i, k=5)

            # Build span tuple (implementation varies by subclass)
            span_tuple = self._build_span_tuple(s, k, c, flat_idx, score, id_to_class_i, span_label_map, class_probs)
            span_i.append(span_tuple)

        # Remove overlapping spans using greedy search
        span_i = self.greedy_search(span_i, flat_ner, multi_label=multi_label)
        return span_i

    def _decode_batch(
        self,
        probs: torch.Tensor,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        K: int,
        threshold: float,
        flat_ner: bool,
        multi_label: bool,
        span_label_maps: List[Dict[int, List[str]]],
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
    ) -> List[List[Span]]:
        """
        Batch-level decoding: single torch.where on the full (B, L, K, C) tensor.

        Instead of looping over batch items and calling _decode_batch_item for each,
        this method performs one set of tensor operations for the entire batch, paying
        the fixed CUDA kernel launch overhead only once regardless of batch size.

        Args:
            probs (torch.Tensor): Probability tensor of shape (B, L, K, C), already sigmoided.
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            K (int): Maximum span width.
            threshold (float): Confidence threshold for span predictions.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            multi_label (bool): Whether to allow multiple labels per span.
            span_label_maps (List[Dict[int, List[str]]]): Per-item mapping from flat span
                indices to generated labels (empty dicts for non-generative decoders).
            return_class_probs (bool): Whether to include class probabilities in output.
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, per-sample
                (word_start, word_end) span filters.

        Returns:
            List[List[Span]]: For each sample in batch, list of Span objects.
        """
        device = probs.device

        B, L, K_dim, C = probs.shape
        thresholds = _expand_batch_param(threshold, B, "threshold")
        flat_ner_values = _expand_batch_param(flat_ner, B, "flat_ner")
        multi_label_values = _expand_batch_param(multi_label, B, "multi_label")

        # Fast path for batch size 1: use the per-item decoder directly.
        # The batch-level 4D torch.where has ~0.2ms fixed overhead on GPU and
        # ~3-4ms on CPU that isn't amortized when there's only one item.
        # The per-item 3D torch.where avoids this overhead entirely.
        if B == 1:
            id_to_class_0 = self._get_id_to_class_for_sample(id_to_classes, 0)
            input_spans_0 = input_spans[0] if input_spans is not None else None
            return [
                self._decode_batch_item(
                    probs_i=probs[0],
                    tokens_i=tokens[0],
                    id_to_class_i=id_to_class_0,
                    K=K,
                    threshold=thresholds[0],
                    flat_ner=flat_ner_values[0],
                    multi_label=multi_label_values[0],
                    span_label_map=span_label_maps[0],
                    return_class_probs=return_class_probs,
                    input_spans_i=input_spans_0,
                )
            ]

        # Apply input_spans mask at batch level (one mask, one multiply)
        if input_spans is not None:
            span_filter = torch.zeros(B, L, K_dim, dtype=torch.bool, device=device)
            for i, spans_i in enumerate(input_spans):
                if spans_i is not None:
                    for word_start, word_end in spans_i:
                        width = word_end - word_start
                        if 0 <= width < K_dim and 0 <= word_start < L:
                            span_filter[i, word_start, width] = True
                else:
                    # No filter for this item — allow all spans
                    span_filter[i] = True
            probs = probs * span_filter.unsqueeze(-1)

        # Pre-resolve id_to_class mappings per batch item
        id_to_class_per_item = [self._get_id_to_class_for_sample(id_to_classes, i) for i in range(B)]

        # With per-row label sets the class dimension is padded to the batch-wide maximum, so a row
        # with fewer labels carries scores in class slots it never asked for. Mask them out — the
        # same guard _decode_explicit_spans already applies — or torch.where returns class indices
        # that are absent from that row's id_to_class and _build_span_tuple raises KeyError.
        num_classes = probs.shape[-1]
        if any(
            any(class_idx + 1 not in mapping for class_idx in range(num_classes)) for mapping in id_to_class_per_item
        ):
            valid_classes = _get_valid_classes_mask(num_classes, id_to_class_per_item, device)
            probs = probs.masked_fill(~valid_classes[:, None, None, :], float("-inf"))

        # ONE torch.nonzero on the full (B, L, K, C) tensor -> single packed (N, 4) tensor
        threshold_tensor = _threshold_compare_tensor(threshold, B, probs.device, probs.dim())
        coords = torch.nonzero(probs > threshold_tensor)

        if coords.size(0) == 0:
            return [[] for _ in range(B)]

        token_lens = [len(t) for t in tokens]
        if coords.size(0) > 512:
            num_tokens = torch.tensor(token_lens, device=probs.device, dtype=torch.long)
            valid = (coords[:, 1] + coords[:, 2] + 1) <= num_tokens[coords[:, 0]]
            coords = coords[valid]
            if coords.size(0) == 0:
                return [[] for _ in range(B)]

        b_idx = coords[:, 0]
        s_idx = coords[:, 1]
        k_idx = coords[:, 2]
        c_idx = coords[:, 3]

        # ONE score extraction + ONE packed index transfer (eliminates H2D num_tokens
        # copy on normal batches, 4x GPU masked indexing, and 4 separate .tolist() syncs).
        scores = probs[b_idx, s_idx, k_idx, c_idx].tolist()
        coord_rows = coords.tolist()

        # Batched top-k class probs (ONE gather + ONE topk for all spans)
        top_probs_list = None
        top_indices_list = None
        if return_class_probs:
            all_prob_vecs = probs[b_idx, s_idx, k_idx, :]  # (N_total, C)
            top_k = min(5, C)
            all_top_probs, all_top_indices = torch.topk(all_prob_vecs, k=top_k, dim=-1)
            top_probs_list = all_top_probs.tolist()
            top_indices_list = all_top_indices.tolist()

        # Group by batch item and build Span objects (pure Python)
        batch_spans: List[List[Span]] = [[] for _ in range(B)]
        for j, ((b, s, k, c), score) in enumerate(zip(coord_rows, scores, strict=False)):
            if s + k + 1 > token_lens[b]:
                continue
            id_to_class_i = id_to_class_per_item[b]

            class_probs = None
            if return_class_probs:
                class_probs = {
                    id_to_class_i[idx + 1]: prob
                    for idx, prob in zip(top_indices_list[j], top_probs_list[j], strict=False)
                    if idx + 1 in id_to_class_i
                }

            flat_idx = s * K + k
            span = self._build_span_tuple(s, k, c, flat_idx, score, id_to_class_i, span_label_maps[b], class_probs)
            batch_spans[b].append(span)

        # Per-item greedy search (inherently sequential, but cheap pure Python)
        return [
            self.greedy_search(spans, flat_ner_values[i], multi_label=multi_label_values[i])
            for i, spans in enumerate(batch_spans)
        ]

    def _decode_batch_logits(
        self,
        logits: torch.Tensor,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        K: int,
        threshold: float,
        flat_ner: bool,
        multi_label: bool,
        span_label_maps: List[Dict[int, List[str]]],
        input_spans: List[List[Tuple[int, int]]] | None = None,
    ) -> List[List[Span]]:
        """Fast logit-threshold decoding: avoids full-tensor sigmoid and minimizes GPU→CPU syncs."""
        B = logits.shape[0]
        thresholds = _expand_batch_param(threshold, B, "threshold")
        flat_ner_values = _expand_batch_param(flat_ner, B, "flat_ner")
        multi_label_values = _expand_batch_param(multi_label, B, "multi_label")

        if B == 1:
            logits_0 = logits[0]
            logit_lb = _logit_threshold_lower_bound(thresholds[0], 1, self.config, logits_0.dtype, logits_0.device, 3)
            coords = torch.nonzero(logits_0 > logit_lb)
            if coords.size(0) == 0:
                return [[]]
            scores = _candidate_scores(
                logits_0, (coords[:, 0], coords[:, 1], coords[:, 2]), self.config, threshold=thresholds[0]
            )
            coord_rows = coords.tolist()

            id_to_class_0 = self._get_id_to_class_for_sample(id_to_classes, 0)
            num_tokens = len(tokens[0])
            allowed_0 = (
                {tuple(span) for span in input_spans[0]}
                if (input_spans is not None and input_spans[0] is not None)
                else None
            )
            span_label_map_0 = span_label_maps[0]

            span_0: List[Span] = []
            for (s, k, c), score in zip(coord_rows, scores, strict=False):
                if score < 0 or s + k + 1 > num_tokens:
                    continue
                if c + 1 not in id_to_class_0:
                    continue
                if allowed_0 is not None and (s, s + k) not in allowed_0:
                    continue
                span_0.append(self._build_span_tuple(s, k, c, s * K + k, score, id_to_class_0, span_label_map_0, None))
            return [self.greedy_search(span_0, flat_ner_values[0], multi_label=multi_label_values[0])]

        logit_lb = _logit_threshold_lower_bound(threshold, B, self.config, logits.dtype, logits.device, 4)
        coords = torch.nonzero(logits > logit_lb)
        if coords.size(0) == 0:
            return [[] for _ in range(B)]

        token_lens = [len(t) for t in tokens]
        # Mixed-length batches can have thousands of padded spans aliased to (0, 0);
        # filter invalid spans on-device when candidate count is large so we never
        # transfer or loop over padded false positives on CPU.
        if coords.size(0) > 512:
            num_tokens = torch.tensor(token_lens, device=logits.device, dtype=torch.long)
            valid = (coords[:, 1] + coords[:, 2] + 1) <= num_tokens[coords[:, 0]]
            coords = coords[valid]
            if coords.size(0) == 0:
                return [[] for _ in range(B)]

        # Mirror the probability path's comparison: a scalar threshold is compared as a Python
        # scalar on-device; a per-item list becomes a default-dtype tensor there, so compare
        # against the same rounded values (scores are exact in Python floats).
        per_item = isinstance(threshold, (list, tuple))
        scores = _candidate_scores(
            logits,
            (coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]),
            self.config,
            threshold=None if per_item else threshold,
        )
        coord_rows = coords.tolist()
        thresholds_cmp = torch.tensor(threshold).tolist() if per_item else None

        id_to_class_per_item = [self._get_id_to_class_for_sample(id_to_classes, i) for i in range(B)]
        allowed_per_item = (
            [{tuple(span) for span in spans_i} if spans_i is not None else None for spans_i in input_spans]
            if input_spans is not None
            else None
        )

        batch_spans: List[List[Span]] = [[] for _ in range(B)]
        for (b, s, k, c), score in zip(coord_rows, scores, strict=False):
            if (score <= thresholds_cmp[b] if per_item else score < 0) or s + k + 1 > token_lens[b]:
                continue
            id_to_class_i = id_to_class_per_item[b]
            if c + 1 not in id_to_class_i:
                continue
            if allowed_per_item is not None:
                allowed_b = allowed_per_item[b]
                if allowed_b is not None and (s, s + k) not in allowed_b:
                    continue
            batch_spans[b].append(
                self._build_span_tuple(s, k, c, s * K + k, score, id_to_class_i, span_label_maps[b], None)
            )

        return [
            self.greedy_search(spans, flat_ner_values[i], multi_label=multi_label_values[i])
            for i, spans in enumerate(batch_spans)
        ]

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        **kwargs,
    ) -> List[List[Span]]:
        """
        Decode model output to extract named entity spans.

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names. Can be a single dict (shared) or list (per-sample).
            model_output (torch.Tensor): Raw logits from the model with shape (B, L, K, C),
                where B is batch size, L is sequence length, K is max span width,
                C is number of classes.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for span predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            return_class_probs (bool): Whether to include class probabilities in output.
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.
            **kwargs: Additional keyword arguments (unused in base class).

        Returns:
            List[List[Span]]: For each sample in batch, list of Span objects.
        """
        B, _, K, _ = model_output.shape  # B, L, K, C
        span_label_maps = [{} for _ in range(B)]

        if not return_class_probs:
            logit_lb = _logit_threshold_lower_bound(
                threshold, B, self.config, model_output.dtype, model_output.device, 4
            )
            if logit_lb is not None:
                return self._decode_batch_logits(
                    logits=model_output,
                    tokens=tokens,
                    id_to_classes=id_to_classes,
                    K=K,
                    threshold=threshold,
                    flat_ner=flat_ner,
                    multi_label=multi_label,
                    span_label_maps=span_label_maps,
                    input_spans=input_spans,
                )

        probs = calibrated_sigmoid(model_output, self.config)

        return self._decode_batch(
            probs=probs,
            tokens=tokens,
            id_to_classes=id_to_classes,
            K=K,
            threshold=threshold,
            flat_ner=flat_ner,
            multi_label=multi_label,
            span_label_maps=span_label_maps,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )


class SpanDecoder(BaseSpanDecoder):
    """
    Simple span decoder without generative labels.

    Returns spans in format: (start, end, entity_type, score)
    """

    def _build_span_tuple(
        self,
        start: int,
        width: int,
        class_idx: int,
        flat_idx: int,
        score: float,
        id_to_class: Dict[int, str],
        span_label_map: Dict[int, List[str]],
        class_probs: Dict[str, float] | None = None,
    ) -> Span:
        """
        Build Span object without generative labels.

        Args:
            start (int): Start position of the span.
            width (int): Span width (0-indexed).
            class_idx (int): Class index.
            flat_idx (int): Flattened span index (unused in this decoder).
            score (float): Confidence score for this span.
            id_to_class (Dict[int, str]): Mapping from class IDs to class names.
            span_label_map (Dict[int, List[str]]): Unused in this decoder.
            class_probs (Optional[Dict[str, float]]): Optional dict mapping class names
                to their probabilities.

        Returns:
            Span: Span object with entity properties.
        """
        ent_type = id_to_class[class_idx + 1]  # +1 because 0 is <pad>
        return Span(
            start=start,
            end=start + width,
            entity_type=ent_type,
            score=score,
            class_probs=class_probs,
            class_index=class_idx,
            span_index=flat_idx,
        )

    def _decode_explicit_spans(
        self,
        id_to_classes,
        model_output,
        span_idx,
        span_mask,
        flat_ner=False,
        threshold=0.5,
        multi_label=False,
        return_class_probs=False,
        input_spans=None,
    ):
        """Decode logits paired with explicit absolute span boundaries."""
        probabilities = calibrated_sigmoid(model_output, self.config)
        if probabilities.dim() == 4:
            probabilities = probabilities.flatten(1, 2)
        span_idx = span_idx.view(span_idx.size(0), -1, 2)
        span_mask = span_mask.view(span_mask.size(0), -1).bool()

        batch_size, _, num_classes = probabilities.shape
        thresholds = _expand_batch_param(threshold, batch_size, "threshold")
        flat_values = _expand_batch_param(flat_ner, batch_size, "flat_ner")
        multi_values = _expand_batch_param(multi_label, batch_size, "multi_label")

        valid_spans = span_mask.clone()
        if input_spans is not None:
            if len(input_spans) != batch_size:
                raise ValueError("input_spans must have one entry per batch item")
            for batch_idx, allowed_spans in enumerate(input_spans):
                if allowed_spans is None:
                    continue
                allowed_mask = torch.zeros_like(valid_spans[batch_idx])
                for start, end in set(allowed_spans):
                    allowed_mask |= (span_idx[batch_idx, :, 0] == start) & (span_idx[batch_idx, :, 1] == end)
                valid_spans[batch_idx] &= allowed_mask

        id_to_class_per_item = [
            self._get_id_to_class_for_sample(id_to_classes, batch_idx) for batch_idx in range(batch_size)
        ]
        valid_classes = torch.tensor(
            [
                [class_idx + 1 in id_to_class for class_idx in range(num_classes)]
                for id_to_class in id_to_class_per_item
            ],
            dtype=torch.bool,
            device=probabilities.device,
        )

        threshold_tensor = torch.as_tensor(
            thresholds,
            dtype=probabilities.dtype,
            device=probabilities.device,
        ).view(batch_size, 1, 1)
        candidate_mask = valid_spans.unsqueeze(-1) & valid_classes.unsqueeze(1) & (probabilities > threshold_tensor)
        batch_indices, span_positions, class_indices = torch.where(candidate_mask)
        if batch_indices.numel() == 0:
            return [[] for _ in range(batch_size)]

        candidate_boundaries = span_idx[batch_indices, span_positions]
        candidate_scores = probabilities[batch_indices, span_positions, class_indices]
        index_rows = (
            torch.column_stack((batch_indices, candidate_boundaries, class_indices, span_positions))
            .detach()
            .cpu()
            .tolist()
        )
        score_rows = candidate_scores.detach().cpu().tolist()

        top_prob_rows = None
        top_index_rows = None
        if return_class_probs:
            candidate_probabilities = probabilities[batch_indices, span_positions]
            candidate_probabilities = candidate_probabilities.masked_fill(
                ~valid_classes[batch_indices],
                float("-inf"),
            )
            top_k = min(5, num_classes)
            top_indices = torch.argsort(
                candidate_probabilities,
                dim=-1,
                descending=True,
                stable=True,
            )[:, :top_k]
            top_probabilities = torch.gather(candidate_probabilities, 1, top_indices)
            top_prob_rows = top_probabilities.detach().cpu().tolist()
            top_index_rows = top_indices.detach().cpu().tolist()

        candidates_by_batch = [[] for _ in range(batch_size)]
        for row_index, ((batch_idx, start, end, class_idx, span_position), score) in enumerate(
            zip(index_rows, score_rows, strict=False)
        ):
            id_to_class = id_to_class_per_item[batch_idx]
            class_probs = None
            if return_class_probs:
                class_probs = {
                    id_to_class[index + 1]: probability
                    for index, probability in zip(
                        top_index_rows[row_index],
                        top_prob_rows[row_index],
                        strict=False,
                    )
                    if index + 1 in id_to_class
                }
            candidates_by_batch[batch_idx].append(
                Span(
                    start=start,
                    end=end,
                    entity_type=id_to_class[class_idx + 1],
                    score=score,
                    class_probs=class_probs,
                    class_index=class_idx,
                    span_index=span_position,
                )
            )

        return [
            self.greedy_search(
                candidates,
                flat_values[batch_idx],
                multi_label=multi_values[batch_idx],
            )
            for batch_idx, candidates in enumerate(candidates_by_batch)
        ]

    def decode(
        self,
        tokens,
        id_to_classes,
        model_output,
        flat_ner=False,
        threshold=0.5,
        multi_label=False,
        return_class_probs=False,
        input_spans=None,
        **kwargs,
    ):
        span_idx = kwargs.get("span_idx")
        span_mask = kwargs.get("span_mask")
        if span_idx is not None and span_mask is not None:
            return self._decode_explicit_spans(
                id_to_classes=id_to_classes,
                model_output=model_output,
                span_idx=span_idx,
                span_mask=span_mask,
                flat_ner=flat_ner,
                threshold=threshold,
                multi_label=multi_label,
                return_class_probs=return_class_probs,
                input_spans=input_spans,
            )
        return super().decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
            **kwargs,
        )


class SpanGenerativeDecoder(BaseSpanDecoder):
    """
    Span decoder with generative label support.

    Supports two decoder modes:
    - 'prompt': Generated labels replace the original class names
    - 'span': Generated labels are added as additional fields to each span

    Returns spans in format: (start, end, entity_type, generated_entity_type, score)
    """

    def _update_id_to_classes_with_generated(
        self, id_to_classes: Dict | List[Dict], gen_labels: List[str], batch_size: int
    ) -> Dict | List[Dict]:
        """
        Update id_to_classes mapping with generated labels for prompt mode.

        In prompt mode, the generated labels replace the original class names in the
        id_to_class mapping. This method maps generated labels back to class IDs.

        Args:
            id_to_classes (Union[Dict, List[Dict]]): Original mapping from class IDs
                to class names.
            gen_labels (List[str]): Generated labels from the decoder, flattened across batch.
            batch_size (int): Number of samples in the batch.

        Returns:
            Union[Dict, List[Dict]]: Updated id_to_classes mapping with generated labels.
        """
        new_id_to_classes = []
        cursor = 0

        for i in range(batch_size):
            original = id_to_classes[i] if isinstance(id_to_classes, list) else id_to_classes
            k = len(original)  # Number of labels for this example

            # Map each class ID to its generated label
            mapping = {idx + 1: gen_labels[cursor + idx] for idx in range(k)}
            new_id_to_classes.append(mapping)
            cursor += k

        return new_id_to_classes

    def _build_span_label_map_for_batch(
        self, sel_idx: torch.LongTensor, gen_labels: List[str], num_gen_sequences: int
    ) -> List[Dict[int, List[str]]]:
        """
        Build mapping from flat span indices to generated labels for span mode.

        In span mode, each valid span gets one or more generated labels. This method
        creates a mapping from flat span index to its corresponding generated label(s).

        Args:
            sel_idx (torch.LongTensor): Tensor of shape (B, M) containing indices of
                selected spans. -1 indicates padding.
            gen_labels (List[str]): All generated labels, flattened across batch.
            num_gen_sequences (int): Number of label sequences generated per span.

        Returns:
            List[Dict[int, List[str]]]: One dict per batch element, mapping
                flat_span_idx -> list of generated labels.
        """
        batch_size = sel_idx.shape[0]
        span_label_maps = [{} for _ in range(batch_size)]
        cursor = 0  # Tracks position in gen_labels

        # Batch CPU transfer to avoid per-element .item() sync
        sel_idx_cpu = sel_idx.tolist()

        for b in range(batch_size):
            # Get flat indices that are valid (not -1)
            flat_indices = [idx for idx in sel_idx_cpu[b] if idx != -1]
            n = len(flat_indices)

            if n > 0:
                # Calculate the range of labels for this batch element
                start_index = cursor * num_gen_sequences
                end_index = start_index + n * num_gen_sequences
                span_labels = gen_labels[start_index:end_index]

                # Group labels: each span gets num_gen_sequences consecutive labels
                labels_b = [span_labels[i * num_gen_sequences : (i + 1) * num_gen_sequences] for i in range(n)]

                # Create mapping from flat_index to labels
                span_label_maps[b] = dict(zip(flat_indices, labels_b, strict=False))
                cursor += n

        return span_label_maps

    def _build_span_tuple(
        self,
        start: int,
        width: int,
        class_idx: int,
        flat_idx: int,
        score: float,
        id_to_class: Dict[int, str],
        span_label_map: Dict[int, List[str]],
        class_probs: Dict[str, float] | None = None,
    ) -> Span:
        """
        Build Span object with generative labels.

        Args:
            start (int): Start position of the span.
            width (int): Span width (0-indexed).
            class_idx (int): Class index.
            flat_idx (int): Flattened span index (start * K + width).
            score (float): Confidence score for this span.
            id_to_class (Dict[int, str]): Mapping from class IDs to class names.
            span_label_map (Dict[int, List[str]]): Mapping from flat span indices
                to generated labels.
            class_probs (Optional[Dict[str, float]]): Optional dict mapping class names
                to their probabilities.

        Returns:
            Span: Span object with entity properties and optional generated labels.
        """
        ent_type = id_to_class[class_idx + 1]  # +1 because 0 is <pad>
        gen_ent_type = span_label_map.get(flat_idx)
        return Span(
            start=start,
            end=start + width,
            entity_type=ent_type,
            score=score,
            class_probs=class_probs,
            generated_labels=gen_ent_type,
            class_index=class_idx,
            span_index=flat_idx,
        )

    def decode_generative(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor,
        gen_labels: List[str],
        sel_idx: torch.LongTensor | None = None,
        num_gen_sequences: int = 1,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
    ) -> List[List[tuple]]:
        """
        Decode model output with generated labels.

        Handles both 'prompt' and 'span' decoder modes:
        - prompt mode: Generated labels replace class names in id_to_classes
        - span mode: Generated labels are added to span tuples via span_label_map

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            model_output (torch.Tensor): Raw logits from the model with shape (B, L, K, C).
            gen_labels (List[str]): Generated labels from the decoder, flattened across batch.
            sel_idx (Optional[torch.LongTensor]): Tensor of shape (B, M) with selected
                span indices. Required for span mode, unused for prompt mode.
            num_gen_sequences (int): Number of label sequences generated per span.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for span predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            return_class_probs (bool): Whether to include class probabilities in output.
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.

        Returns:
            List[List[tuple]]: For each sample, list of span tuples with generated labels.
        """
        B, _, K, _ = model_output.shape  # B, L, K, C
        probs = calibrated_sigmoid(model_output, self.config)

        # Handle prompt mode: update id_to_classes with generated labels
        if self.config.decoder_mode == "prompt":
            id_to_classes = self._update_id_to_classes_with_generated(id_to_classes, gen_labels, B)
            # In prompt mode, span_label_map is empty (labels already in id_to_classes)
            span_label_maps = [{} for _ in range(B)]

        # Handle span mode: build span_label_map from sel_idx and gen_labels
        elif self.config.decoder_mode == "span":
            if sel_idx is not None:
                span_label_maps = self._build_span_label_map_for_batch(sel_idx, gen_labels, num_gen_sequences)
            else:
                span_label_maps = [{} for _ in range(B)]

        else:
            # No decoder mode or unknown mode
            span_label_maps = [{} for _ in range(B)]

        return self._decode_batch(
            probs=probs,
            tokens=tokens,
            id_to_classes=id_to_classes,
            K=K,
            threshold=threshold,
            flat_ner=flat_ner,
            multi_label=multi_label,
            span_label_maps=span_label_maps,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        gen_labels: List[str] | None = None,
        sel_idx: torch.LongTensor | None = None,
        num_gen_sequences: int = 1,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        **kwargs,
    ) -> List[List[tuple]]:
        """
        Decode model output, with optional generative label support.

        If gen_labels are provided and decoder has a labels_decoder, uses generative
        decoding. Otherwise falls back to standard span decoding.

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            model_output (torch.Tensor): Raw logits from the model with shape (B, L, K, C).
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for span predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            gen_labels (Optional[List[str]]): Generated labels from decoder. If provided,
                triggers generative decoding.
            sel_idx (Optional[torch.LongTensor]): Selected span indices for span mode.
            num_gen_sequences (int): Number of label sequences generated per span.
            return_class_probs (bool): Whether to include class probabilities in output.
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            List[List[tuple]]: For each sample, list of span tuples.
        """
        # Use generative decoding if labels_decoder is configured and gen_labels provided
        if self.config.labels_decoder is not None and gen_labels is not None:
            return self.decode_generative(
                tokens=tokens,
                id_to_classes=id_to_classes,
                model_output=model_output,
                gen_labels=gen_labels,
                sel_idx=sel_idx,
                num_gen_sequences=num_gen_sequences,
                flat_ner=flat_ner,
                threshold=threshold,
                multi_label=multi_label,
                return_class_probs=return_class_probs,
                input_spans=input_spans,
            )

        # Fall back to standard decoding without generative labels
        return super().decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            input_spans=input_spans,
        )


def _decode_relations_batch(
    rel_idx: torch.Tensor,
    rel_logits: torch.Tensor,
    rel_mask: torch.Tensor,
    rel_probs_threshold: float | List[float],
    spans: List[List[tuple]],
    rel_id_to_classes: Dict[int, str] | List[Dict[int, str]],
    batch_size: int,
    config: Any = None,
) -> List[List[tuple]]:
    """Vectorized relation decoding shared by Span and Token relex decoders.

    Replaces the triple-nested (batch x relations x classes) loop with a single
    ``torch.where`` call on the full (B, R, C) probability tensor, reducing
    CUDA kernel launches from O(B*R*C) to ~10 regardless of tensor size.

    Args:
        rel_idx: (B, R, 2) head/tail span indices.
        rel_logits: (B, R, C) relation class logits.
        rel_mask: (B, R) boolean mask for valid relations.
        rel_probs_threshold: Minimum sigmoid probability to keep.
        spans: Per-sample span lists used for bounds checking.
        rel_id_to_classes: Class-id -> label mapping (global dict or per-sample list).
        batch_size: Number of samples in the batch.
        config: Optional model config carrying relation calibration (temperature / bias).

    Returns:
        List of relation lists, one per sample.  Each relation is a tuple
        ``(head_idx, relation_label, tail_idx, score)``.
    """
    relations: List[List[tuple]] = [[] for _ in range(batch_size)]

    rel_id_to_class_per_item = [
        rel_id_to_classes[i] if isinstance(rel_id_to_classes, list) else rel_id_to_classes for i in range(batch_size)
    ]

    # 1. Sigmoid — one kernel
    rel_probs = calibrated_sigmoid(rel_logits, config, kind="relation")

    num_classes = rel_probs.shape[-1]
    if any(len(mapping) < num_classes for mapping in rel_id_to_class_per_item):
        valid_classes = _get_valid_classes_mask(num_classes, rel_id_to_class_per_item, rel_probs.device)
        rel_probs = rel_probs.masked_fill(~valid_classes[:, None, :], float("-inf"))

    # 2. Apply relation mask — zeros out padded relations
    rel_probs = rel_probs * rel_mask.unsqueeze(-1)

    # 3. Vectorized index-validity check
    head = rel_idx[..., 0]  # (B, R)
    tail = rel_idx[..., 1]  # (B, R)
    num_spans = torch.tensor([len(s) for s in spans], device=rel_idx.device, dtype=head.dtype)  # (B,)
    valid = (head >= 0) & (tail >= 0) & (head < num_spans[:, None]) & (tail < num_spans[:, None])  # (B, R)
    rel_probs = rel_probs * valid.unsqueeze(-1)

    # 4. Single torch.where on the full (B, R, C) tensor
    threshold_tensor = _threshold_compare_tensor(rel_probs_threshold, batch_size, rel_probs.device, rel_probs.dim())
    b_idx, r_idx, c_idx = torch.where(rel_probs > threshold_tensor)

    if b_idx.numel() == 0:
        return relations

    # 5. Bulk-extract everything to Python in a handful of transfers
    scores = rel_probs[b_idx, r_idx, c_idx].tolist()
    head_list = head[b_idx, r_idx].tolist()
    tail_list = tail[b_idx, r_idx].tolist()
    b_list = b_idx.tolist()
    r_list = r_idx.tolist()
    c_list = c_idx.tolist()

    # 6. Pure-Python grouping — no more GPU access
    for k in range(len(b_list)):
        b = b_list[k]
        c1 = c_list[k] + 1  # class IDs are 1-indexed
        mapping = rel_id_to_class_per_item[b]
        if c1 not in mapping:
            continue
        relations[b].append(
            DecodedRelation(
                int(head_list[k]),
                mapping[c1],
                int(tail_list[k]),
                scores[k],
                pair_index=int(r_list[k]),
                class_index=int(c_list[k]),
            )
        )

    return relations


class SpanRelexDecoder(BaseSpanDecoder):
    """Span decoder with relation extraction support.

    Extends the base span decoder to decode both entity spans and the relations
    between them. Entity spans are extracted first using the parent class logic,
    then relations are decoded by identifying pairs of entities and their
    relationship types based on model predictions.

    The decoder supports:
    - Entity span extraction with confidence thresholding
    - Relation extraction between detected entities
    - Flexible entity and relation label mappings (per-sample or global)
    - Optional flat NER (non-overlapping entities)
    - Multi-label entity classification
    """

    def _build_span_tuple(
        self,
        start: int,
        width: int,
        class_idx: int,
        flat_idx: int,
        score: float,
        id_to_class: Dict[int, str],
        span_label_map: Dict[int, List[str]],
        class_probs: Dict[str, float] | None = None,
    ) -> Span:
        """Build an entity Span object for relation extraction.

        Constructs a Span representing a detected entity with its boundaries,
        type, and confidence score. This format is used for both entity representation
        and as input to relation extraction.

        Args:
            start: Starting token position of the span (inclusive).
            width: Width of the span in tokens (0-indexed, so actual span length is width + 1).
            class_idx: Index of the entity class (0-indexed in the model output).
            flat_idx: Flattened span index in the original span representation.
                Unused in this decoder but required by the parent class interface.
            score: Confidence score for this entity span prediction (typically 0-1).
            id_to_class: Dictionary mapping class indices to entity type names.
                Keys are 1-indexed (0 reserved for padding).
            span_label_map: Mapping from span indices to allowed labels.
                Unused in this decoder but required by the parent class interface.
            class_probs: Optional dict mapping class names to their probabilities.

        Returns:
            Span: Span object with entity properties.
        """
        ent_type = id_to_class[class_idx + 1]  # +1 because 0 is <pad>
        return Span(
            start=start,
            end=start + width,
            entity_type=ent_type,
            score=score,
            class_probs=class_probs,
            class_index=class_idx,
            span_index=flat_idx,
        )

    def _build_entity_span_to_decoded_idx(
        self,
        spans: List[List[tuple]],
        entity_spans: torch.Tensor | None,
        batch_size: int,
    ) -> List[dict | None]:
        """Build mapping from model entity indices to decoded span indices.

        Maps entity positions in the model's internal target_span_rep
        (referenced by pair_idx) to positions in the decoded spans list.
        Uses span boundaries (start, end) for matching.

        Args:
            spans: Decoded entity spans per sample, each as (start, end, type, score).
            entity_spans: Tensor of shape (B, E, 2) with span boundaries for each
                entity in target_span_rep. None if not available.
            batch_size: Number of samples.

        Returns:
            List of dicts mapping model entity index -> decoded span index,
            or None entries if entity_spans is not available.
        """
        if entity_spans is None:
            return [None] * batch_size

        # Batch CPU transfer to avoid per-element .item() sync
        entity_spans_cpu = entity_spans.tolist()

        mappings = []
        for i in range(batch_size):
            # Build reverse lookup: (start, end) -> index in decoded spans
            span_boundary_to_idx = {}
            for idx, span_tuple in enumerate(spans[i]):
                key = (span_tuple.start, span_tuple.end)
                if key not in span_boundary_to_idx:
                    span_boundary_to_idx[key] = idx

            # Map each entity in target_span_rep to decoded span index
            model_to_decoded = {}
            for e, (start, end) in enumerate(entity_spans_cpu[i]):
                key = (start, end)
                if key in span_boundary_to_idx:
                    model_to_decoded[e] = span_boundary_to_idx[key]

            mappings.append(model_to_decoded)
        return mappings

    def _decode_relations(
        self,
        model_output,
        spans: List[List[tuple]],
        rel_idx: torch.Tensor | None,
        rel_logits: torch.Tensor | None,
        rel_mask: torch.Tensor | None,
        rel_id_to_classes: Dict[int, str] | List[Dict[int, str]],
        threshold: float | List[float],
        batch_size: int,
        entity_spans: torch.Tensor | None = None,
    ) -> List[List[tuple]]:
        """Decode relations between detected entity spans.

        Uses entity_spans (model's internal entity boundaries) to correctly map
        pair_idx values (which reference target_span_rep positions) to positions
        in the decoded spans list. This is necessary because greedy search may
        remove or reorder entities during decoding.

        Args:
            model_output: Model output object containing relation predictions.
            spans: List of entity spans for each sample in the batch.
                Each sample contains a list of tuples: (start, end, entity_type, score).
            rel_idx: Tensor of shape (batch_size, num_relations, 2) containing
                indices of head and tail entities for each potential relation.
            rel_logits: Tensor of shape (batch_size, num_relations, num_relation_classes)
                containing logits for relation classifications.
            rel_mask: Optional boolean tensor of shape (batch_size, num_relations)
                indicating which relations are valid (True) vs. padding (False).
            rel_id_to_classes: Mapping from relation class IDs to relation names.
                Class IDs are 1-indexed (0 reserved for "no relation" or padding).
            threshold: Minimum confidence score (after sigmoid) for a relation.
            batch_size: Number of samples in the batch.
            entity_spans: Optional tensor of shape (B, E, 2) with span boundaries
                for entities in target_span_rep. Used to map pair_idx to decoded spans.

        Returns:
            List of relation lists, one per sample. Each relation is a tuple:
            (head_idx, relation_label, tail_idx, score) where head_idx and tail_idx
            are indices into the corresponding sample's decoded spans list.
        """
        if rel_idx is None or rel_logits is None:
            return [[] for _ in range(batch_size)]

        # Get or create relation mask
        if rel_mask is None:
            rel_mask = torch.ones(rel_idx[..., 0].shape, dtype=torch.bool, device=rel_idx.device)

        rel_id_to_class_per_item = [self._get_id_to_class_for_sample(rel_id_to_classes, i) for i in range(batch_size)]

        rel_probs = calibrated_sigmoid(rel_logits, self.config, kind="relation")
        num_classes = rel_probs.shape[-1]
        if any(len(mapping) < num_classes for mapping in rel_id_to_class_per_item):
            valid_classes = _get_valid_classes_mask(num_classes, rel_id_to_class_per_item, rel_probs.device)
            rel_probs = rel_probs.masked_fill(~valid_classes[:, None, :], float("-inf"))

        # Batch CPU transfer to avoid per-element .item() sync
        rel_idx_cpu = rel_idx.tolist()
        rel_mask_cpu = rel_mask.tolist()
        rel_probs_cpu = rel_probs.tolist()

        # Build mapping from model entity indices to decoded span indices
        idx_mappings = self._build_entity_span_to_decoded_idx(spans, entity_spans, batch_size)

        relations = [[] for _ in range(batch_size)]

        # Decode relations for each sample
        thresholds = _expand_batch_param(threshold, batch_size, "relation_threshold")
        for i in range(batch_size):
            rel_id_to_class_i = rel_id_to_class_per_item[i]
            idx_map = idx_mappings[i]
            num_spans_i = len(spans[i])
            threshold_i = thresholds[i]

            # Process each potential relation
            for j in range(len(rel_idx_cpu[i])):
                # Skip if masked out
                if not rel_mask_cpu[i][j]:
                    continue

                model_head_idx = rel_idx_cpu[i][j][0]
                model_tail_idx = rel_idx_cpu[i][j][1]

                # Skip invalid indices
                if model_head_idx < 0 or model_tail_idx < 0:
                    continue

                # Map model entity indices to decoded span indices
                if idx_map is not None:
                    head_idx = idx_map.get(model_head_idx)
                    tail_idx = idx_map.get(model_tail_idx)
                    if head_idx is None or tail_idx is None:
                        continue
                else:
                    # Fallback: use model indices directly (legacy behavior)
                    head_idx = model_head_idx
                    tail_idx = model_tail_idx
                    if head_idx >= num_spans_i or tail_idx >= num_spans_i:
                        continue

                # Check each relation class
                for c, prob in enumerate(rel_probs_cpu[i][j]):
                    # Skip low confidence predictions
                    if prob <= threshold_i:
                        continue

                    # Skip if class ID not in mapping
                    # (c + 1 because 0 may be "no-relation" or padding)
                    if (c + 1) not in rel_id_to_class_i:
                        continue

                    rel_label = rel_id_to_class_i[c + 1]

                    # The tuple payload stays backwards-compatible while the
                    # model-space indices remain available for vector gathering.
                    relations[i].append(
                        DecodedRelation(
                            head_idx,
                            rel_label,
                            tail_idx,
                            prob,
                            pair_index=j,
                            class_index=c,
                        )
                    )

        return relations

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output,
        rel_idx: torch.Tensor | None = None,
        rel_logits: torch.Tensor | None = None,
        rel_mask: torch.Tensor | None = None,
        flat_ner: bool = False,
        threshold: float = 0.5,
        relation_threshold: float = 0.5,
        multi_label: bool = False,
        return_class_probs: bool = False,
        rel_id_to_classes: Dict[int, str] | List[Dict[int, str]] | None = None,
        entity_spans: torch.Tensor | None = None,
        **kwargs,
    ) -> Tuple[List[List[tuple]], List[List[tuple]]]:
        """Decode model output to extract entities and relations.

        Main decoding method that extracts both entity spans and relations from
        model outputs. First decodes entity spans using the parent class logic,
        then decodes relations between the detected entities.

        Args:
            tokens: Tokenized input text for each sample in the batch.
            id_to_classes: Mapping from entity class IDs to entity type names.
            model_output: Model output object containing both entity logits and
                optionally relation predictions.
            rel_idx: Optional tensor of shape (batch_size, num_relations, 2).
            rel_logits: Optional tensor of shape (batch_size, num_relations, num_relation_classes).
            rel_mask: Optional boolean tensor of shape (batch_size, num_relations).
            return_class_probs: Whether to include class probabilities in the decoded spans.
            flat_ner: If True, applies greedy filtering for non-overlapping entities.
            threshold: Minimum confidence score for entity predictions.
            relation_threshold: Minimum confidence score for relation predictions.
            multi_label: If True, allows multiple entity types per span.
            rel_id_to_classes: Optional mapping from relation class IDs to relation names.
            entity_spans: Optional tensor of shape (B, E, 2) with span boundaries
                for entities in target_span_rep. Used for correct index mapping.
            **kwargs: Additional keyword arguments passed to the parent class decode method.

        Returns:
            Tuple of (spans, relations).
        """
        # Decode entity spans using base class logic
        spans = super().decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            return_class_probs=return_class_probs,
            **kwargs,
        )

        # Decode relations if requested
        relations = [[] for _ in range(len(tokens))]  # Default: empty lists

        if rel_id_to_classes is not None:
            relations = self._decode_relations(
                model_output=model_output,
                rel_idx=rel_idx,
                rel_logits=rel_logits,
                rel_mask=rel_mask,
                spans=spans,
                rel_id_to_classes=rel_id_to_classes,
                threshold=relation_threshold,
                batch_size=len(tokens),
                entity_spans=entity_spans,
            )

        return spans, relations


class TokenDecoder(BaseDecoder):
    """
    Token-based decoder for sequence labeling tasks.

    Uses BIO-style tagging with separate start, end, and inside predictions
    to identify entity spans. Can also decode from span-level predictions.
    """

    def _get_indices_above_threshold(self, scores: torch.Tensor, threshold: float) -> List[torch.Tensor]:
        """
        Get indices where scores exceed threshold.

        Args:
            scores (torch.Tensor): Score tensor for one sample.
            threshold (float): Confidence threshold.

        Returns:
            List[torch.Tensor]: List of tensors containing indices above threshold.
        """
        scores = calibrated_sigmoid(scores, self.config)
        return [k.tolist() for k in torch.where(scores > threshold)]

    def _calculate_span_score(
        self,
        start_idx: tuple,
        end_idx: tuple,
        scores_inside_i: torch.Tensor,
        start_i: torch.Tensor,
        end_i: torch.Tensor,
        id_to_classes: Dict[int, str],
        threshold: float,
        input_spans_i: set | None = None,
    ) -> List[tuple]:
        """
        Calculate spans and their scores from start/end/inside predictions.

        Matches start and end positions of the same class, validates inside scores,
        and computes final span scores.

        Args:
            start_idx (tuple): Tuple of (positions, classes) for start predictions.
            end_idx (tuple): Tuple of (positions, classes) for end predictions.
            scores_inside_i (torch.Tensor): Inside scores for this sample.
            start_i (torch.Tensor): Start scores for this sample.
            end_i (torch.Tensor): End scores for this sample.
            id_to_classes (Dict[int, str]): Mapping from class IDs to class names.
            threshold (float): Confidence threshold.
            input_spans_i (Optional[set]): If provided, set of (word_start, word_end)
                tuples to restrict output to.

        Returns:
            List[Span]: List of Span objects.
        """
        # Batch CPU transfer to avoid per-element .item() sync in nested loops
        scores_inside_cpu = scores_inside_i.tolist()
        start_cpu = start_i.tolist()
        end_cpu = end_i.tolist()

        span_i = []
        for st, cls_st in zip(*start_idx, strict=False):
            for ed, cls_ed in zip(*end_idx, strict=False):
                if ed >= st and cls_st == cls_ed:
                    if input_spans_i is not None and (st, ed) not in input_spans_i:
                        continue
                    # Get inside scores for this span (already on CPU)
                    ins = [scores_inside_cpu[pos][cls_st] for pos in range(st, ed + 1)]
                    if any(score < threshold for score in ins):
                        continue
                    # Get the start and end scores for this span
                    start_score = start_cpu[st][cls_st]
                    end_score = end_cpu[ed][cls_ed]
                    # The span score is the minimum value among all scores
                    spn_score = min(*ins, start_score, end_score)
                    span_i.append(
                        Span(
                            start=st,
                            end=ed,
                            entity_type=id_to_classes[cls_st + 1],
                            score=spn_score,
                            class_index=cls_st,
                            # BIO decoding has no corresponding model span slot.
                            span_index=None,
                        )
                    )
        return span_i

    def _decode_from_spans(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        span_logits: torch.Tensor,
        span_idx: torch.Tensor,
        span_mask: torch.Tensor,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
    ) -> List[List[tuple]]:
        """
        Decode from span-level predictions.

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            span_logits (torch.Tensor): Span classification logits with shape (B, S, C),
                where B is batch size, S is max spans, C is number of classes.
            span_idx (torch.Tensor): Span indices with shape (B, S, 2), containing
                [start, end] positions for each span.
            span_mask (torch.Tensor): Boolean mask with shape (B, S) indicating
                valid spans.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            return_class_probs (bool): Whether to include class probabilities (not yet supported
                for TokenDecoder, parameter kept for API consistency).
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.

        Returns:
            List[List[Span]]: For each sample, list of Span objects.
        """
        batch_size = span_logits.size(0)
        thresholds = _expand_batch_param(threshold, batch_size, "threshold")
        flat_ner_values = _expand_batch_param(flat_ner, batch_size, "flat_ner")
        multi_label_values = _expand_batch_param(multi_label, batch_size, "multi_label")
        spans = []

        # Apply sigmoid to get probabilities
        span_probs = calibrated_sigmoid(span_logits, self.config)

        # Batch CPU transfer to avoid per-element .item() sync
        span_idx_cpu = span_idx.tolist()
        span_probs_cpu = span_probs.tolist()
        span_mask_cpu = span_mask.tolist()

        for i in range(batch_size):
            id_to_class_i = self._get_id_to_class_for_sample(id_to_classes, i)
            input_spans_set = set(input_spans[i]) if input_spans is not None else None
            threshold_i = thresholds[i]
            span_scores = []

            # Get valid span positions from pre-converted mask
            valid_positions = [j for j, valid in enumerate(span_mask_cpu[i]) if valid]

            for span_pos in valid_positions:
                span_start = span_idx_cpu[i][span_pos][0]
                span_end = span_idx_cpu[i][span_pos][1]

                # Skip spans not in input_spans
                if input_spans_set is not None and (span_start, span_end) not in input_spans_set:
                    continue

                # Get probabilities for all classes for this span (already on CPU)
                probs = span_probs_cpu[i][span_pos]

                # Find classes above threshold
                for class_idx, prob in enumerate(probs):
                    if prob <= threshold_i:
                        continue
                    class_id = class_idx + 1  # Convert to 1-indexed
                    if class_id in id_to_class_i:
                        entity_type = id_to_class_i[class_id]
                        span_scores.append(
                            Span(
                                start=span_start,
                                end=span_end,
                                entity_type=entity_type,
                                score=prob,
                                class_index=class_idx,
                                span_index=span_pos,
                            )
                        )

            # Apply greedy search to handle overlapping spans if needed
            span_i = self.greedy_search(span_scores, flat_ner_values[i], multi_label_values[i])
            spans.append(span_i)
        return spans

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor | None = None,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        span_logits: torch.Tensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        return_class_probs: bool = False,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        **kwargs,
    ) -> List[List[Span]]:
        """
        Decode predictions to extract spans.

        Supports two decoding modes:
        1. Token-level BIO decoding (default): Uses model_output with start/end/inside predictions
        2. Span-level decoding: Uses span_logits, span_idx, and span_mask

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            model_output (torch.Tensor, optional): Raw logits from the model with shape
                (B, L, C, 3), where the last dimension represents [start, end, inside]
                predictions. Used for token-level decoding.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            span_logits (torch.Tensor, optional): Span classification logits with shape
                (B, S, C). Used for span-level decoding.
            span_idx (torch.Tensor, optional): Span indices with shape (B, S, 2).
                Used for span-level decoding.
            span_mask (torch.Tensor, optional): Boolean mask with shape (B, S).
                Used for span-level decoding.
            return_class_probs (bool): Whether to include class probabilities (not yet supported
                for TokenDecoder, parameter kept for API consistency).
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            List[List[Span]]: For each sample, list of Span objects.

        Raises:
            ValueError: If neither model_output nor span-level inputs are provided,
                or if span-level inputs are incomplete.
        """
        # Check if span-level decoding is requested
        if span_logits is not None and span_idx is not None and span_mask is not None:
            return self._decode_from_spans(
                tokens=tokens,
                id_to_classes=id_to_classes,
                span_logits=span_logits,
                span_idx=span_idx,
                span_mask=span_mask,
                flat_ner=flat_ner,
                threshold=threshold,
                multi_label=multi_label,
                return_class_probs=return_class_probs,
                input_spans=input_spans,
            )

        # Check if token-level decoding is requested
        if model_output is not None:
            batch_size = len(tokens)
            num_classes = model_output.shape[-2]
            id_to_class_per_item = [self._get_id_to_class_for_sample(id_to_classes, i) for i in range(batch_size)]

            # Per-sample label sets share a batch-wide class dimension. Exclude padded
            # class slots before candidate search so they cannot produce unmapped spans.
            if any(len(mapping) < num_classes for mapping in id_to_class_per_item):
                valid_classes = _get_valid_classes_mask(num_classes, id_to_class_per_item, model_output.device)
                model_output = model_output.masked_fill(
                    ~valid_classes[:, None, :, None],
                    float("-inf"),
                )

            model_output = model_output.permute(3, 0, 1, 2)
            scores_start, scores_end, scores_inside = model_output
            thresholds = _expand_batch_param(threshold, batch_size, "threshold")
            flat_ner_values = _expand_batch_param(flat_ner, batch_size, "flat_ner")
            multi_label_values = _expand_batch_param(multi_label, batch_size, "multi_label")
            spans = []

            for i, tokens_i in enumerate(tokens):
                id_to_class_i = id_to_class_per_item[i]
                input_spans_i = set(input_spans[i]) if input_spans is not None else None
                threshold_i = thresholds[i]
                # Batch padding can exceed the threshold, so exclude it before
                # matching boundaries or selecting overlapping spans.
                token_count = len(tokens_i)
                start_i = scores_start[i, :token_count]
                end_i = scores_end[i, :token_count]
                inside_i = scores_inside[i, :token_count]
                start_probs = calibrated_sigmoid(start_i, self.config)
                end_probs = calibrated_sigmoid(end_i, self.config)
                start_idx = [k.tolist() for k in torch.where(start_probs > threshold_i)]
                end_idx = [k.tolist() for k in torch.where(end_probs > threshold_i)]
                if not start_idx[0] or not end_idx[0]:
                    spans.append([])
                    continue
                span_scores = self._calculate_span_score(
                    start_idx,
                    end_idx,
                    calibrated_sigmoid(inside_i, self.config),
                    start_probs,
                    end_probs,
                    id_to_class_i,
                    threshold_i,
                    input_spans_i=input_spans_i,
                )
                span_i = self.greedy_search(span_scores, flat_ner_values[i], multi_label_values[i])
                spans.append(span_i)
            return spans

        # Neither decoding mode has sufficient inputs
        if span_logits is not None or span_idx is not None or span_mask is not None:
            raise ValueError(
                "For span-level decoding, all three parameters must be provided: span_logits, span_idx, and span_mask"
            )

        raise ValueError(
            "Either model_output (for token-level decoding) or "
            "(span_logits, span_idx, span_mask) (for span-level decoding) must be provided"
        )


class TokenRelexDecoder(TokenDecoder):
    """Token-based decoder with relation extraction support.

    Extends the token-based BIO decoder to decode both entity spans and the relations
    between them. Entity spans are extracted first using BIO-style tagging logic,
    then relations are decoded by identifying pairs of entities and their
    relationship types based on model predictions.

    The decoder supports:
    - Entity span extraction via BIO tagging with confidence thresholding
    - Relation extraction between detected entities
    - Flexible entity and relation label mappings (per-sample or global)
    - Optional flat NER (non-overlapping entities)
    - Multi-label entity classification
    """

    def _build_entity_span_to_decoded_idx(
        self,
        spans: List[List[tuple]],
        entity_spans: torch.Tensor | None,
        batch_size: int,
    ) -> List[dict | None]:
        """Build mapping from model entity indices to decoded span indices.

        Uses span boundaries (start, end) to match model entities to decoded spans.

        Args:
            spans: Decoded entity spans per sample, each as (start, end, type, score).
            entity_spans: Tensor of shape (B, E, 2) with span boundaries for each
                entity in target_span_rep. None if not available.
            batch_size: Number of samples.

        Returns:
            List of dicts mapping model entity index -> decoded span index.
        """
        if entity_spans is None:
            return [None] * batch_size

        # Batch CPU transfer to avoid per-element .item() sync
        entity_spans_cpu = entity_spans.tolist()

        mappings = []
        for i in range(batch_size):
            span_boundary_to_idx = {}
            for idx, span_tuple in enumerate(spans[i]):
                key = (span_tuple.start, span_tuple.end)
                if key not in span_boundary_to_idx:
                    span_boundary_to_idx[key] = idx

            model_to_decoded = {}
            for e, (start, end) in enumerate(entity_spans_cpu[i]):
                key = (start, end)
                if key in span_boundary_to_idx:
                    model_to_decoded[e] = span_boundary_to_idx[key]

            mappings.append(model_to_decoded)
        return mappings

    def _decode_relations(
        self,
        spans: List[List[tuple]],
        rel_idx: torch.Tensor | None,
        rel_logits: torch.Tensor | None,
        rel_mask: torch.Tensor | None,
        rel_id_to_classes: Dict[int, str] | List[Dict[int, str]],
        threshold: float | List[float],
        batch_size: int,
        entity_spans: torch.Tensor | None = None,
    ) -> List[List[tuple]]:
        """Decode relations between detected entity spans.

        Uses entity_spans (model's internal entity boundaries) to correctly map
        pair_idx values to positions in the decoded spans list.

        Args:
            spans: List of entity spans for each sample in the batch.
            rel_idx: Tensor of shape (batch_size, num_relations, 2).
            rel_logits: Tensor of shape (batch_size, num_relations, num_relation_classes).
            rel_mask: Optional boolean tensor of shape (batch_size, num_relations).
            rel_id_to_classes: Mapping from relation class IDs to relation names.
            threshold: Minimum confidence score (after sigmoid).
            batch_size: Number of samples in the batch.
            entity_spans: Optional tensor of shape (B, E, 2) with span boundaries
                for entities in target_span_rep.

        Returns:
            List of relation lists, one per sample.
        """
        if rel_idx is None or rel_logits is None:
            return [[] for _ in range(batch_size)]

        # Get or create relation mask
        if rel_mask is None:
            rel_mask = torch.ones(rel_idx[..., 0].shape, dtype=torch.bool, device=rel_idx.device)

        rel_id_to_class_per_item = [self._get_id_to_class_for_sample(rel_id_to_classes, i) for i in range(batch_size)]

        rel_probs = calibrated_sigmoid(rel_logits, self.config, kind="relation")
        num_classes = rel_probs.shape[-1]
        if any(len(mapping) < num_classes for mapping in rel_id_to_class_per_item):
            valid_classes = _get_valid_classes_mask(num_classes, rel_id_to_class_per_item, rel_probs.device)
            rel_probs = rel_probs.masked_fill(~valid_classes[:, None, :], float("-inf"))

        # Batch CPU transfer to avoid per-element .item() sync
        rel_idx_cpu = rel_idx.tolist()
        rel_mask_cpu = rel_mask.tolist()
        rel_probs_cpu = rel_probs.tolist()

        # Build mapping from model entity indices to decoded span indices
        idx_mappings = self._build_entity_span_to_decoded_idx(spans, entity_spans, batch_size)

        relations = [[] for _ in range(batch_size)]

        # Decode relations for each sample
        thresholds = _expand_batch_param(threshold, batch_size, "relation_threshold")
        for i in range(batch_size):
            rel_id_to_class_i = rel_id_to_class_per_item[i]
            idx_map = idx_mappings[i]
            num_spans_i = len(spans[i])
            threshold_i = thresholds[i]

            # Process each potential relation
            for j in range(len(rel_idx_cpu[i])):
                # Skip if masked out
                if not rel_mask_cpu[i][j]:
                    continue

                model_head_idx = rel_idx_cpu[i][j][0]
                model_tail_idx = rel_idx_cpu[i][j][1]

                # Skip invalid indices
                if model_head_idx < 0 or model_tail_idx < 0:
                    continue

                # Map model entity indices to decoded span indices
                if idx_map is not None:
                    head_idx = idx_map.get(model_head_idx)
                    tail_idx = idx_map.get(model_tail_idx)
                    if head_idx is None or tail_idx is None:
                        continue
                else:
                    head_idx = model_head_idx
                    tail_idx = model_tail_idx
                    if head_idx >= num_spans_i or tail_idx >= num_spans_i:
                        continue

                # Check each relation class
                for c, prob in enumerate(rel_probs_cpu[i][j]):
                    # Skip low confidence predictions
                    if prob <= threshold_i:
                        continue

                    # Skip if class ID not in mapping (c + 1 because 0 is padding)
                    if (c + 1) not in rel_id_to_class_i:
                        continue

                    rel_label = rel_id_to_class_i[c + 1]
                    relations[i].append(
                        DecodedRelation(
                            head_idx,
                            rel_label,
                            tail_idx,
                            prob,
                            pair_index=j,
                            class_index=c,
                        )
                    )

        return relations

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor,
        rel_idx: torch.Tensor | None = None,
        rel_logits: torch.Tensor | None = None,
        rel_mask: torch.Tensor | None = None,
        flat_ner: bool = False,
        threshold: float = 0.5,
        relation_threshold: float = 0.5,
        multi_label: bool = False,
        rel_id_to_classes: Dict[int, str] | List[Dict[int, str]] | None = None,
        entity_spans: torch.Tensor | None = None,
        **kwargs,
    ) -> Tuple[List[List[tuple]], List[List[tuple]]]:
        """Decode model output to extract entities and relations.

        Main decoding method that extracts both entity spans and relations from
        model outputs. First decodes entity spans using BIO-style token tagging,
        then decodes relations between the detected entities.

        Args:
            tokens: Tokenized input text for each sample in the batch.
                Each sample is a list of token strings.
            id_to_classes: Mapping from entity class IDs to entity type names.
                Can be either:
                - Dict: Single mapping used for all samples (global entity schema)
                - List[Dict]: Per-sample mappings for different entity schemas
                Class IDs are 1-indexed (0 is reserved for padding).
            model_output: Model output tensor with shape (B, L, C, 3) where the last
                dimension contains [start, end, inside] predictions for BIO tagging.
            rel_idx: Optional tensor of shape (batch_size, num_relations, 2) containing
                head and tail entity indices for each potential relation.
            rel_logits: Optional tensor of shape (batch_size, num_relations, num_relation_classes)
                containing relation classification logits.
            rel_mask: Optional boolean tensor of shape (batch_size, num_relations)
                indicating valid relations. If None, all relations are considered valid.
            flat_ner: If True, applies greedy filtering to ensure non-overlapping
                entity spans. If False, allows overlapping entities. Defaults to False.
            threshold: Minimum confidence score (0-1) for entity predictions
                to be included in the output. Defaults to 0.5.
            relation_threshold: Minimum confidence score (0-1) for relation
                predictions to be included in the output. Defaults to 0.5.
            multi_label: If True, allows multiple entity types per span. If False,
                only the highest-scoring entity type per span is kept. Defaults to False.
            rel_id_to_classes: Optional mapping from relation class IDs to relation names.
                If None, relation decoding is skipped and empty relation lists are returned.
                Can be either a single Dict or List[Dict] for per-sample mappings.
            entity_spans: Optional tensor of pre-computed entity spans to use instead
                of decoding them from model_output.
                Class IDs are 1-indexed.
            **kwargs: Additional keyword arguments passed to the parent class decode method.

        Returns:
            Tuple of (spans, relations) where:
            - spans: List of entity span lists, one per sample. Each entity span is
              a tuple: (start, end, entity_type, score)
            - relations: List of relation lists, one per sample. Each relation is
              a tuple: (head_idx, relation_label, tail_idx, score) where head_idx
              and tail_idx are indices into the corresponding sample's spans list.

        Examples:
            >>> decoder = TokenRelexDecoder(config)
            >>> tokens = [["John", "works", "at", "Microsoft"]]
            >>> id_to_classes = {1: "PERSON", 2: "ORG"}
            >>> rel_id_to_classes = {1: "works_at"}
            >>> spans, relations = decoder.decode(
            ...     tokens=tokens,
            ...     id_to_classes=id_to_classes,
            ...     model_output=output,
            ...     rel_id_to_classes=rel_id_to_classes,
            ...     threshold=0.5,
            ... )
            >>> # spans[0] might be: [(0, 0, "PERSON", 0.9), (3, 3, "ORG", 0.85)]
            >>> # relations[0] might be: [(0, "works_at", 1, 0.8)]
        """
        # Decode entity spans using parent class BIO-style logic
        spans = super().decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            **kwargs,
        )

        # Decode relations if requested
        relations = [[] for _ in range(len(tokens))]

        if rel_id_to_classes is not None:
            relations = self._decode_relations(
                spans=spans,
                rel_idx=rel_idx,
                rel_logits=rel_logits,
                rel_mask=rel_mask,
                rel_id_to_classes=rel_id_to_classes,
                threshold=relation_threshold,
                batch_size=len(tokens),
                entity_spans=entity_spans,
            )

        return spans, relations


class TokenGenerativeDecoder(TokenDecoder, SpanGenerativeDecoder):
    """Token-based decoder with generative label support.

    Extends the token decoder to support generated labels from an encoder-decoder
    architecture. Supports two decoder modes:
    - 'prompt': Generated labels replace the original class names
    - 'span': Generated labels are added as additional fields to each span

    Returns spans in format: (start, end, entity_type, generated_entity_type, score)
    """

    def decode_generative(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor,
        gen_labels: List[str],
        sel_idx: torch.LongTensor | None = None,
        num_gen_sequences: int = 1,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        span_logits: torch.Tensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        input_spans: List[List[Tuple[int, int]]] | None = None,
    ) -> List[List[tuple]]:
        """Decode model output with generated labels.

        Handles both 'prompt' and 'span' decoder modes:
        - prompt mode: Generated labels replace class names in id_to_classes
        - span mode: Generated labels are added to span tuples via span_label_map

        Args:
            tokens (List[List[str]]): Tokenized input text for each sample in the batch.
            id_to_classes (Union[Dict[int, str], List[Dict[int, str]]]): Mapping from
                class IDs to class names.
            model_output (torch.Tensor): Raw logits from the model with shape (B, W, C, 3).
            gen_labels (List[str]): Generated labels from the decoder, flattened across batch.
            sel_idx (Optional[torch.LongTensor]): Tensor of shape (B, M) with selected
                span indices. Required for span mode, unused for prompt mode.
            num_gen_sequences (int): Number of label sequences generated per span.
            flat_ner (bool): Whether to enforce non-overlapping spans.
            threshold (float): Confidence threshold for span predictions.
            multi_label (bool): Whether to allow multiple labels per span.
            span_logits (torch.Tensor, optional): Span classification logits.
            span_idx (torch.Tensor, optional): Span indices.
            span_mask (torch.Tensor, optional): Span mask.
            input_spans (Optional[List[List[Tuple[int, int]]]]): If provided, only these
                (word_start, word_end) spans will be considered for each sample.

        Returns:
            List[List[tuple]]: For each sample, list of span tuples with generated labels.
        """
        B = model_output.size(0)

        # Handle prompt mode: update id_to_classes with generated labels
        if self.config.decoder_mode == "prompt":
            id_to_classes = self._update_id_to_classes_with_generated(id_to_classes, gen_labels, B)
            span_label_maps = [{} for _ in range(B)]

        # Handle span mode: build span_label_map from sel_idx and gen_labels
        elif self.config.decoder_mode == "span":
            if sel_idx is not None:
                span_label_maps = self._build_span_label_map_for_batch(sel_idx, gen_labels, num_gen_sequences)
            else:
                span_label_maps = [{} for _ in range(B)]
        else:
            span_label_maps = [{} for _ in range(B)]

        batch_size = span_logits.size(0)
        thresholds = _expand_batch_param(threshold, batch_size, "threshold")
        flat_ner_values = _expand_batch_param(flat_ner, batch_size, "flat_ner")
        multi_label_values = _expand_batch_param(multi_label, batch_size, "multi_label")
        spans = []

        span_probs = calibrated_sigmoid(span_logits, self.config)

        # Batch CPU transfer to avoid per-element .item() sync
        span_idx_cpu = span_idx.tolist()
        span_probs_cpu = span_probs.tolist()
        span_mask_cpu = span_mask.tolist()

        for i in range(batch_size):
            id_to_class_i = self._get_id_to_class_for_sample(id_to_classes, i)
            span_label_map_i = span_label_maps[i]
            input_spans_set = set(input_spans[i]) if input_spans is not None else None
            threshold_i = thresholds[i]
            span_scores = []

            # Get valid span positions from pre-converted mask
            valid_positions = [j for j, valid in enumerate(span_mask_cpu[i]) if valid]

            for span_pos in valid_positions:
                span_start = span_idx_cpu[i][span_pos][0]
                span_end = span_idx_cpu[i][span_pos][1]

                # Skip spans not in input_spans
                if input_spans_set is not None and (span_start, span_end) not in input_spans_set:
                    continue

                # Get probabilities for all classes for this span (already on CPU)
                probs = span_probs_cpu[i][span_pos]

                # Find classes above threshold
                for class_idx, prob in enumerate(probs):
                    if prob <= threshold_i:
                        continue
                    class_id = class_idx + 1
                    if class_id in id_to_class_i:
                        entity_type = id_to_class_i[class_id]
                        gen_label = span_label_map_i.get(span_pos)
                        span_scores.append(
                            Span(
                                start=span_start,
                                end=span_end,
                                entity_type=entity_type,
                                score=prob,
                                generated_labels=gen_label,
                                class_index=class_idx,
                                span_index=span_pos,
                            )
                        )

            span_i = self.greedy_search(span_scores, flat_ner_values[i], multi_label_values[i])
            spans.append(span_i)

        return spans

    def decode(
        self,
        tokens: List[List[str]],
        id_to_classes: Dict[int, str] | List[Dict[int, str]],
        model_output: torch.Tensor | None = None,
        flat_ner: bool = False,
        threshold: float = 0.5,
        multi_label: bool = False,
        gen_labels: List[str] | None = None,
        sel_idx: torch.LongTensor | None = None,
        num_gen_sequences: int = 1,
        span_logits: torch.Tensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        input_spans: List[List[Tuple[int, int]]] | None = None,
        **kwargs,
    ) -> List[List[tuple]]:
        """Decode model output, with optional generative label support.

        If gen_labels are provided and decoder has a labels_decoder, uses generative
        decoding. Otherwise falls back to standard token decoding.

        Args:
            tokens: Tokenized input text.
            id_to_classes: Class ID to name mapping.
            model_output: Token-level logits (B, W, C, 3).
            flat_ner: Whether to enforce non-overlapping spans.
            threshold: Confidence threshold.
            multi_label: Allow multiple labels per span.
            gen_labels: Generated labels from decoder.
            sel_idx: Selected span indices for span mode.
            num_gen_sequences: Number of sequences per span.
            span_logits: Span classification logits.
            span_idx: Span indices.
            span_mask: Span mask.
            input_spans: If provided, only these (word_start, word_end) spans
                will be considered for each sample.
            **kwargs: Additional arguments.

        Returns:
            List of span tuples, with generated labels if available.
        """
        # Use generative decoding if labels_decoder is configured and gen_labels provided
        if self.config.labels_decoder is not None and gen_labels is not None:
            return self.decode_generative(
                tokens=tokens,
                id_to_classes=id_to_classes,
                model_output=model_output,
                gen_labels=gen_labels,
                sel_idx=sel_idx,
                num_gen_sequences=num_gen_sequences,
                flat_ner=flat_ner,
                threshold=threshold,
                multi_label=multi_label,
                span_logits=span_logits,
                span_idx=span_idx,
                span_mask=span_mask,
                input_spans=input_spans,
            )

        # Fall back to standard decoding without generative labels
        return super().decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            flat_ner=flat_ner,
            threshold=threshold,
            multi_label=multi_label,
            span_logits=span_logits,
            span_idx=span_idx,
            span_mask=span_mask,
            input_spans=input_spans,
        )
