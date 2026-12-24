import random
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Sequence
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from .utils import (
    make_mapping,
    get_negatives,
    pad_2d_tensor,
    prepare_span_idx,
    prepare_word_mask,
    prepare_word_mask_tensor,
)
from .tokenizer import WordsSplitter


def _np_to_long(array: np.ndarray) -> torch.Tensor:
    """Wrap a tokenizer NumPy output as an int64 tensor.

    ``return_tensors="np"`` uses the platform's default int, which is int32 on
    Windows with NumPy 1.x; ``return_tensors="pt"`` always gives int64, and
    downstream consumers (e.g. ONNX graphs) expect that.
    """
    return torch.from_numpy(np.asarray(array, dtype=np.int64))


def _types_with_explicit_negatives(predefined, negatives):
    """Keep a predefined label set, then append explicit negatives once each."""
    return list(dict.fromkeys([*predefined, *negatives]))


class BaseProcessor(ABC):
    """Abstract base class for data processors.

    This class provides the common interface and utilities for all processor
    implementations, handling tokenization, label preparation, and batch collation
    for NER and RE tasks.
    """

    def __init__(self, config, tokenizer, words_splitter):
        """Initialize the base processor.

        Args:
            config: Configuration object containing model and processing parameters.
            tokenizer: Transformer tokenizer for subword tokenization.
            words_splitter: Word-level tokenizer/splitter. If None, creates one
                based on config.words_splitter_type.
        """
        self.config = config
        self.transformer_tokenizer = tokenizer
        if words_splitter is None:
            self.words_splitter = WordsSplitter(splitter_type=config.words_splitter_type)
        else:
            self.words_splitter = words_splitter
        self.ent_token = getattr(config, "ent_token", "[ENT]")
        self.sep_token = getattr(config, "sep_token", "[SEP]")

        # Check if the tokenizer has unk_token and pad_token
        self._check_and_set_special_tokens(self.transformer_tokenizer)

    def _check_and_set_special_tokens(self, tokenizer):
        """Check and set special tokens for the tokenizer.

        Ensures the tokenizer has necessary special tokens (unk_token, pad_token).
        If pad_token is missing, attempts to use eos_token as a fallback.

        Args:
            tokenizer: The tokenizer to check and modify.

        Warnings:
            UserWarning: If unk_token or pad_token is missing.
        """
        if tokenizer.unk_token is None:
            if hasattr(tokenizer, "unk_token_id") and tokenizer.unk_token_id is not None:
                # Tokenizer has unk_token_id but not unk_token
                pass
            else:
                warnings.warn("Tokenizer missing 'unk_token'. This may cause issues.", UserWarning, stacklevel=2)

        if tokenizer.pad_token is None:
            # Try to use eos_token as pad_token (common practice)
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                warnings.warn(
                    "Tokenizer missing 'pad_token'. Consider setting it explicitly.", UserWarning, stacklevel=2
                )

    @staticmethod
    def get_dict(spans: List[Tuple[int, int, str]], classes_to_id: Dict[str, int]) -> Dict[Tuple[int, int], int]:
        """Create a dictionary mapping spans to their class IDs.

        Args:
            spans: List of tuples (start, end, label) representing entity spans.
            classes_to_id: Mapping from class labels to integer IDs.

        Returns:
            Dictionary mapping (start, end) tuples to class IDs.
        """
        dict_tag = defaultdict(int)
        for span in spans:
            if span[2] in classes_to_id:
                dict_tag[(span[0], span[1])] = classes_to_id[span[2]]
        return dict_tag

    @abstractmethod
    def preprocess_example(
        self, tokens: List[str], ner: List[Tuple[int, int, str]], classes_to_id: Dict[str, int]
    ) -> Dict:
        """Preprocess a single example for model input.

        Args:
            tokens: List of token strings.
            ner: List of NER annotations as (start, end, label) tuples.
            classes_to_id: Mapping from class labels to integer IDs.

        Returns:
            Dictionary containing preprocessed example data.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses should implement this method")

    @abstractmethod
    def create_labels(self) -> torch.Tensor:
        """Create label tensors from batch data.

        Returns:
            Tensor containing labels for the batch.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses should implement this method")

    @abstractmethod
    def tokenize_and_prepare_labels(self):
        """Tokenize inputs and prepare labels for a batch.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        pass

    def sort_entities_and_relations(self, ner, relations=None):
        if ner is not None and len(ner) > 0:
            indexed_ner = list(enumerate(ner))
            indexed_ner_sorted = sorted(indexed_ner, key=lambda x: (x[1][0], x[1][1]))

            ner_sorted = [entity for _, entity in indexed_ner_sorted]

            # Create mapping from old entity indices to new sorted indices
            old_to_new_idx = {old_idx: new_idx for new_idx, (old_idx, _) in enumerate(indexed_ner_sorted)}

            # Update relation indices to match new entity ordering
            if relations is not None and len(relations) > 0:
                updated_relations = []
                for head_idx, tail_idx, rel_type in relations:
                    if head_idx in old_to_new_idx and tail_idx in old_to_new_idx:
                        new_head_idx = old_to_new_idx[head_idx]
                        new_tail_idx = old_to_new_idx[tail_idx]
                        updated_relations.append((new_head_idx, new_tail_idx, rel_type))
                relations = sorted(updated_relations, key=lambda x: (x[0], x[1]))

            ner = ner_sorted
        return ner, relations

    def prepare_inputs(
        self,
        texts: Sequence[Sequence[str]],
        entities: Sequence[Sequence[str]] | Dict[int, Sequence[str]] | Sequence[str],
        blank: str | None = None,
        add_entities: bool | None = True,
        **kwargs,
    ) -> Tuple[List[List[str]], List[int]]:
        """Prepare input texts with entity type prompts.

        Prepends entity type special tokens that aggregates entity label information.

        Args:
            texts: Sequences of token strings, one per example.
            entities: Entity types to extract. Can be:
                - List of lists (per-example entity types)
                - Dictionary (shared entity types)
                - List of strings (same types for all examples)
            blank: Optional blank entity token for zero-shot scenarios.
            add_entities: Whether to add entity text string to the prompt.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple containing:
                - List of input text sequences with prepended prompts
                - List of prompt lengths for each example
        """
        input_texts: List[List[str]] = []
        prompt_lengths: List[int] = []

        skip_prompt = getattr(self.config, "precomputed_prompts_mode", False)

        for i, text in enumerate(texts):
            if skip_prompt:
                prompt = [self.sep_token]
                prompt_lengths.append(len(prompt))
                input_texts.append(prompt + list(text))
                continue

            ents = self._select_entities(i, entities, blank)

            ents = self._maybe_remap_entities(ents)
            prompt: List[str] = []
            for ent in ents:
                prompt.append(self.ent_token)
                # Empty strings produce no subtokens and must not count as prompt words.
                if add_entities and str(ent):
                    prompt.append(str(ent))

            prompt += self._extra_prompt_tokens(i, text, ents)

            prompt.append(self.sep_token)
            prompt_lengths.append(len(prompt))
            input_texts.append(prompt + list(text))
        return input_texts, prompt_lengths

    def _select_entities(
        self,
        i: int,
        entities: Sequence[Sequence[str]] | Dict[int, Sequence[str]] | Sequence[str],
        blank: str | None = None,
    ) -> List[str]:
        """Select entities for a specific example.

        Args:
            i: Index of the example.
            entities: Entity specifications (see prepare_inputs).
            blank: Optional blank entity token.

        Returns:
            List of entity type strings for this example.
        """
        if blank is not None:
            return [blank]
        if isinstance(entities, dict):
            return list(entities)
        if entities and isinstance(entities[0], (list, tuple, dict)):  # per-item lists
            return list(entities[i])  # type: ignore[index]
        if entities and isinstance(entities[0], str):  # same for all
            return list(entities)  # type: ignore[list-item]
        return []

    def _maybe_remap_entities(self, ents: Sequence[str]) -> List[str]:
        """Optionally remap entity types.

        Default implementation returns entities as-is. Subclasses can override
        to provide custom entity type remapping.

        Args:
            ents: Sequence of entity type strings.

        Returns:
            List of (potentially remapped) entity type strings.
        """
        return list(ents)

    def _extra_prompt_tokens(self, i: int, text: Sequence[str], ents: Sequence[str]) -> List[str]:
        """Add extra tokens to the prompt.

        Default implementation returns no extra tokens. Subclasses can override
        to add custom prompt tokens.

        Args:
            i: Index of the example.
            text: The text sequence.
            ents: The entity types for this example.

        Returns:
            List of extra prompt tokens (default: empty list).
        """
        return []

    def prepare_word_mask(self, texts, tokenized_inputs, skip_first_words=None, token_level=False):
        """Prepare word-level masks for tokenized inputs.

        Creates masks that map subword tokens back to their original words.

        Args:
            texts: Original text sequences.
            tokenized_inputs: Tokenized inputs from transformer tokenizer.
            skip_first_words: Optional list of word counts to skip per example
                (e.g., prompt words).
            token_level: If True, assign word indices to every subtoken,
                independently of the configured pooling strategy.

        Returns:
            Word mask array.
        """
        subtoken_pooling = getattr(self.config, "subtoken_pooling", "first")
        if not isinstance(subtoken_pooling, str):
            subtoken_pooling = "first"
        return prepare_word_mask(
            texts,
            tokenized_inputs,
            skip_first_words=skip_first_words,
            token_level=token_level,
            subtoken_pooling=subtoken_pooling,
        )

    def prepare_word_mask_tensor(self, texts, tokenized_inputs, skip_first_words=None, token_level=False):
        """Prepare word-level masks directly as a 2D ``torch.int64`` tensor."""
        subtoken_pooling = getattr(self.config, "subtoken_pooling", "first")
        if not isinstance(subtoken_pooling, str):
            subtoken_pooling = "first"
        return prepare_word_mask_tensor(
            texts,
            tokenized_inputs,
            skip_first_words=skip_first_words,
            token_level=token_level,
            subtoken_pooling=subtoken_pooling,
        )

    def tokenize_inputs(self, texts, entities, blank=None, **kwargs):
        """Tokenize input texts with entity prompts.

        Args:
            texts: Sequences of token strings.
            entities: Entity types for extraction.
            blank: Optional blank entity token.
            **kwargs: Additional keyword arguments.

        Returns:
            Dictionary containing tokenized inputs with keys:
                - input_ids: Token IDs
                - attention_mask: Attention mask
                - words_mask: Word-level mask
        """
        input_texts, prompt_lengths = self.prepare_inputs(texts, entities, blank=blank, **kwargs)

        if getattr(self.transformer_tokenizer, "is_fast", False) is True:
            tokenized_inputs = self.transformer_tokenizer(
                input_texts,
                is_split_into_words=True,
                return_tensors="np",
                truncation=True,
                padding="longest",
                return_token_type_ids=False,
            )
            tokenized_inputs["input_ids"] = _np_to_long(tokenized_inputs["input_ids"])
            tokenized_inputs["attention_mask"] = _np_to_long(tokenized_inputs["attention_mask"])
        else:
            tokenized_inputs = self.transformer_tokenizer(
                input_texts,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True,
                padding="longest",
            )
        tokenized_inputs["words_mask"] = self.prepare_word_mask_tensor(texts, tokenized_inputs, prompt_lengths)

        return tokenized_inputs

    def batch_generate_class_mappings(
        self, batch_list: List[Dict], negatives: List[str] | None = None, key: str = "ner", sampled_neg: int = 100
    ) -> Tuple[List[Dict[str, int]], List[Dict[int, str]]]:
        """Generate class mappings for a batch with negative sampling.

        Creates bidirectional mappings between class labels and integer IDs,
        with support for negative type sampling to improve model robustness.

        Args:
            batch_list: List of example dictionaries.
            negatives: Optional pre-sampled negative types. If None, samples
                from batch.
            key: Key to access labels in batch dictionaries (default: 'ner').
            sampled_neg: Number of negative types to sample if negatives is None.

        Returns:
            Tuple containing:
                - List of class-to-ID mappings (one per example)
                - List of ID-to-class mappings (one per example)
        """
        if negatives is None:
            negatives = get_negatives(batch_list, sampled_neg=sampled_neg, key=key)
        class_to_ids = []
        id_to_classes = []
        for b in batch_list:
            max_neg_type_ratio = int(self.config.max_neg_type_ratio)
            neg_type_ratio = random.randint(0, max_neg_type_ratio) if max_neg_type_ratio else 0

            if f"{key}_negatives" in b:  # manually setting negative types
                negs_i = b[f"{key}_negatives"]
            else:  # in-batch negative types
                negs_i = negatives[: len(b[key]) * neg_type_ratio] if neg_type_ratio else []

            if f"{key}_labels" in b:  # labels are predefined
                # ner_labels replaces sampled negatives, but explicit ner_negatives
                # are additional candidates (see the training data format).
                explicit_negatives = b.get(f"{key}_negatives", [])
                types = _types_with_explicit_negatives(b[f"{key}_labels"], explicit_negatives)
            else:
                types = list(set([el[-1] for el in b[key]] + negs_i))
                random.shuffle(types)
                types = types[: int(self.config.max_types)]

            if key == "ner" and not b[key] and not types:
                # Keep one entity marker and an all-negative target for empty examples.
                types = [""]

            class_to_id = {k: v for v, k in enumerate(types, start=1)}
            id_to_class = {k: v for v, k in class_to_id.items()}
            class_to_ids.append(class_to_id)
            id_to_classes.append(id_to_class)

        return class_to_ids, id_to_classes

    def collate_raw_batch(
        self,
        batch_list: List[Dict],
        entity_types: List[str | List[str]] | None = None,
        negatives: List[str] | None = None,
        class_to_ids: Dict[str, int] | List[Dict[str, int]] | None = None,
        id_to_classes: Dict[int, str] | List[Dict[int, str]] | None = None,
        key="ner",
    ) -> Dict:
        """Collate a raw batch with optional dynamic or provided label mappings.

        Args:
            batch_list: List of raw example dictionaries.
            entity_types: Optional predefined entity types. Can be a single list
                for all examples or list of lists for per-example types.
            negatives: Optional list of negative entity types.
            class_to_ids: Optional predefined class-to-ID mapping(s).
            id_to_classes: Optional predefined ID-to-class mapping(s).
            key: Key for accessing labels in batch (default: 'ner').

        Returns:
            Dictionary containing collated batch data ready for model input.
        """
        if getattr(self.config, "precomputed_prompts_mode", False) and class_to_ids is None:
            # In precomputed mode, the label set is fixed by compress_prompt_embeddings
            # and stored on the config. Reuse it for every batch instead of
            # re-deriving per-sample mappings.
            fixed = getattr(self.config, "id_to_classes", None)
            if fixed:
                shared_id_to_classes = dict(fixed)
                shared_class_to_ids = {v: k for k, v in shared_id_to_classes.items()}
                # Downstream code (create_labels, create_batch_dict) indexes
                # these by sample, so replicate the shared mapping per sample.
                class_to_ids = [shared_class_to_ids for _ in batch_list]
                id_to_classes = [shared_id_to_classes for _ in batch_list]
                entity_types = None

        if class_to_ids is None and entity_types is None:
            # Dynamically infer per-example mappings
            class_to_ids, id_to_classes = self.batch_generate_class_mappings(batch_list, negatives)
        elif class_to_ids is None:
            # Build mappings from entity_types
            if entity_types and isinstance(entity_types[0], list):
                # Per-example mappings
                built = [make_mapping(t) for t in entity_types]  # list of (fwd, rev)
                class_to_ids, id_to_classes = list(zip(*built, strict=False))
                class_to_ids, id_to_classes = list(class_to_ids), list(id_to_classes)
            else:
                # Single mapping for all examples
                class_to_ids, id_to_classes = make_mapping(entity_types or [])

        if isinstance(class_to_ids, list):
            batch = [
                self.preprocess_example(b["tokenized_text"], b[key], class_to_ids[i]) for i, b in enumerate(batch_list)
            ]
        else:
            batch = [self.preprocess_example(b["tokenized_text"], b[key], class_to_ids) for b in batch_list]

        return self.create_batch_dict(batch, class_to_ids, id_to_classes)

    def collate_fn(self, batch, prepare_labels=True, *args, **kwargs):
        """Collate function for DataLoader.

        Args:
            batch: Batch of examples from dataset.
            prepare_labels: Whether to prepare labels (default: True).
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing model inputs and labels.
        """
        model_input_batch = self.tokenize_and_prepare_labels(batch, prepare_labels, *args, **kwargs)
        return model_input_batch

    @abstractmethod
    def create_batch_dict(
        self, batch: List[Dict], class_to_ids: List[Dict[str, int]], id_to_classes: List[Dict[int, str]]
    ) -> Dict:
        """Create a batch dictionary from preprocessed examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of class-to-ID mappings.
            id_to_classes: List of ID-to-class mappings.

        Returns:
            Dictionary containing collated batch tensors.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses should implement this method")

    def create_dataloader(self, data, entity_types=None, *args, **kwargs) -> DataLoader:
        """Create a PyTorch DataLoader with the processor's collate function.

        Args:
            data: Dataset to load.
            entity_types: Optional entity types for extraction.
            *args: Additional positional arguments for DataLoader.
            **kwargs: Additional keyword arguments for DataLoader.

        Returns:
            DataLoader instance configured with this processor's collate_fn.
        """
        return DataLoader(data, *args, collate_fn=lambda x: self.collate_fn(x, entity_types), **kwargs)


class UniEncoderSpanProcessor(BaseProcessor):
    """Processor for span-based NER with uni-encoder architecture.

    This processor handles span enumeration and labeling for models that
    predict entity types for all possible spans up to a maximum width.
    """

    def prepare_span_labels(self, ner, classes_to_id, num_tokens, spans_idx):
        if not isinstance(spans_idx, torch.Tensor):
            spans_idx = torch.LongTensor(spans_idx)
        if not ner:
            span_label = torch.where(spans_idx[:, 1] >= num_tokens, -1, 0)
            return span_label, spans_idx

        max_width = self.config.max_width
        if (
            num_tokens > 0
            and max_width > 0
            and spans_idx.ndim == 2
            and spans_idx.shape == (num_tokens * max_width, 2)
            and spans_idx.dtype == torch.long
            and spans_idx.device.type == "cpu"
            and torch.equal(spans_idx, prepare_span_idx(num_tokens, max_width))
        ):
            span_label = torch.zeros(spans_idx.shape[0], dtype=torch.long)
            for span in ner:
                cls_id = classes_to_id.get(span[2])
                if cls_id is not None:
                    s, e = span[0], span[1]
                    if 0 <= s < num_tokens:
                        width = e - s
                        if 0 <= width < max_width:
                            span_label[s * max_width + width] = cls_id
            span_label.masked_fill_(spans_idx[:, 1] >= num_tokens, -1)
            return span_label, spans_idx

        dict_lab = self.get_dict(ner, classes_to_id)
        span_label = torch.LongTensor([dict_lab[(s, e)] for s, e in spans_idx.tolist()])
        valid_span_mask = spans_idx[:, 1] > num_tokens - 1
        span_label = span_label.masked_fill(valid_span_mask, -1)
        return span_label, spans_idx

    def preprocess_example(self, tokens, ner, classes_to_id):
        """Preprocess a single example for span-based prediction.

        Enumerates all possible spans up to max_width and creates labels
        for each span based on NER annotations.

        Args:
            tokens: List of token strings.
            ner: List of NER annotations as (start, end, label) tuples.
            classes_to_id: Mapping from class labels to integer IDs.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - span_idx: Tensor of span indices (start, end)
                - span_label: Tensor of span labels
                - seq_length: Sequence length
                - entities: Original NER annotations

        Warnings:
            UserWarning: If sequence length exceeds max_len (gets truncated).
        """
        max_width = self.config.max_width
        num_tokens = len(tokens)
        if num_tokens == 0:
            tokens = ["[PAD]"]
        max_len = self.config.max_len
        if num_tokens > max_len:
            warnings.warn(f"Sentence of length {num_tokens} has been truncated to {max_len}", stacklevel=2)
            tokens = tokens[:max_len]
        num_tokens = len(tokens)
        spans_idx = prepare_span_idx(num_tokens, max_width)

        span_label, spans_idx = self.prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)

        return {
            "tokens": tokens,
            "span_idx": spans_idx,
            "span_label": span_label,
            "seq_length": num_tokens,
            "entities": ner,
        }

    def create_batch_dict(self, batch, class_to_ids, id_to_classes):
        """Create a batch dictionary from preprocessed span examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of class-to-ID mappings.
            id_to_classes: List of ID-to-class mappings.

        Returns:
            Dictionary containing:
                - seq_length: Sequence lengths
                - span_idx: Padded span indices
                - tokens: Token strings
                - span_mask: Mask for valid spans
                - span_label: Padded span labels
                - entities: Original NER annotations
                - classes_to_id: Class mappings
                - id_to_classes: Reverse class mappings
        """
        tokens = [el["tokens"] for el in batch]
        entities = [el["entities"] for el in batch]
        span_idx = pad_sequence([b["span_idx"] for b in batch], batch_first=True, padding_value=0)
        span_label = pad_sequence([el["span_label"] for el in batch], batch_first=True, padding_value=-1)
        seq_length = torch.LongTensor([el["seq_length"] for el in batch]).unsqueeze(-1)
        span_mask = span_label != -1

        return {
            "seq_length": seq_length,
            "span_idx": span_idx,
            "tokens": tokens,
            "span_mask": span_mask,
            "span_label": span_label,
            "entities": entities,
            "classes_to_id": class_to_ids,
            "id_to_classes": id_to_classes,
        }

    def create_labels(self, batch):
        """Create one-hot encoded labels for spans.

        Creates multi-label one-hot vectors for each span, allowing spans
        to have multiple entity types.

        Args:
            batch: Batch dictionary containing tokens, entities, and class mappings.

        Returns:
            Tensor of shape (batch_size, max_spans, num_classes) containing
            one-hot encoded labels.
        """
        labels_batch = []
        max_width = self.config.max_width
        for i in range(len(batch["tokens"])):
            tokens = batch["tokens"][i]
            classes_to_id = batch["classes_to_id"][i]
            ner = batch["entities"][i]
            num_classes = len(classes_to_id)
            num_tokens = len(tokens)
            spans_idx = prepare_span_idx(num_tokens, max_width)
            labels_one_hot = torch.zeros(len(spans_idx), num_classes + 1, dtype=torch.float)
            end_token_idx = num_tokens - 1
            for span in ner:
                start, end, label = span[0], span[1], span[2]
                if label in classes_to_id and 0 <= start <= end <= end_token_idx:
                    width = end - start
                    if width < max_width:
                        idx = start * max_width + width
                        labels_one_hot[idx, classes_to_id[label]] = 1.0
            valid_span_mask = spans_idx[:, 1] > end_token_idx
            labels_one_hot[valid_span_mask, :] = 0.0
            labels_one_hot = labels_one_hot[:, 1:]
            labels_batch.append(labels_one_hot)
        labels_batch = pad_2d_tensor(labels_batch) if len(labels_batch) > 1 else labels_batch[0].unsqueeze(0)
        return labels_batch

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare span labels for a batch.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs and optionally labels.
        """
        tokenized_input = self.tokenize_inputs(batch["tokens"], batch["classes_to_id"])
        if prepare_labels:
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels

        return tokenized_input


class StreamingSpanProcessor(UniEncoderSpanProcessor):
    """Span processor for a causal-decoder text backbone.

    Labels are terminated by a marker rather than introduced by one.  This is
    important for causal backbones: the hidden state at ``<<LABEL>>`` can then
    attend to all subtokens of the label that precedes it.
    """

    def __init__(self, config, tokenizer, words_splitter):
        super().__init__(config, tokenizer, words_splitter)
        self.label_token = getattr(config, "label_token", "<<LABEL>>")

    def prepare_inputs(
        self,
        texts: Sequence[Sequence[str]],
        entities: Sequence[Sequence[str]] | Dict[int, Sequence[str]] | Sequence[str],
        blank: str | None = None,
        add_entities: bool | None = True,
        include_prompt: bool | Sequence[bool] = True,
        **kwargs,
    ) -> Tuple[List[List[str]], List[int]]:
        """Build ``label<<LABEL>>...<<SEP>>text`` token sequences."""
        del kwargs
        include_flags = [include_prompt] * len(texts) if isinstance(include_prompt, bool) else list(include_prompt)
        if len(include_flags) != len(texts):
            raise ValueError("include_prompt must match the number of texts")

        input_texts: List[List[str]] = []
        prompt_lengths: List[int] = []
        for i, text in enumerate(texts):
            prompt: List[str] = []
            if include_flags[i]:
                ents = self._maybe_remap_entities(self._select_entities(i, entities, blank))
                for ent in ents:
                    if add_entities and str(ent):
                        prompt.append(str(ent))
                    prompt.append(self.label_token)
                prompt.append(self.sep_token)

            prompt_lengths.append(len(prompt))
            input_texts.append(prompt + list(text))
        return input_texts, prompt_lengths

    def tokenize_inputs(
        self,
        texts,
        entities,
        blank=None,
        include_prompt=True,
        truncation=True,
        **kwargs,
    ):
        """Tokenize without an implicit EOS so cached sessions can be extended."""
        input_texts, prompt_lengths = self.prepare_inputs(
            texts,
            entities,
            blank=blank,
            include_prompt=include_prompt,
            **kwargs,
        )
        tokenized_inputs = self.transformer_tokenizer(
            input_texts,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=truncation,
            padding="longest",
            add_special_tokens=False,
        )
        tokenized_inputs["words_mask"] = self.prepare_word_mask_tensor(texts, tokenized_inputs, prompt_lengths)
        return tokenized_inputs

    def tokenize_and_prepare_labels(
        self,
        batch,
        prepare_labels,
        *args,
        include_prompt=True,
        **kwargs,
    ):
        tokenized_input = self.tokenize_inputs(
            batch["tokens"],
            batch["classes_to_id"],
            include_prompt=include_prompt,
            **kwargs,
        )
        if prepare_labels:
            tokenized_input["labels"] = self.create_labels(batch)
        return tokenized_input


class UniEncoderTokenProcessor(BaseProcessor):
    """Processor for token-based NER with uni-encoder architecture.

    This processor handles token-level classification where each token is
    labeled with BIO-style tags (Begin, Inside, Outside) for each entity type.
    """

    def _generate_negative_spans(self, positive_spans, num_tokens, num_negatives, max_width=None):
        """Generate random negative spans that don't overlap with positive spans.

        Args:
            positive_spans: Set of (start, end) tuples representing positive entity spans.
            num_tokens: Total number of tokens in the sequence.
            num_negatives: Number of negative spans to generate.
            max_width: Maximum width for negative spans. If None, uses config.max_width.

        Returns:
            List of (start, end) tuples representing negative spans.
        """
        if max_width is None:
            max_width = getattr(self.config, "max_width", 10)

        negative_spans = []
        attempts = 0
        max_attempts = num_negatives * 20  # Limit attempts to avoid infinite loops

        while len(negative_spans) < num_negatives and attempts < max_attempts:
            attempts += 1

            # Random start position
            start = random.randint(0, num_tokens - 1)

            # Random width (1 to max_width)
            width = random.randint(1, min(max_width, num_tokens - start))
            end = start + width - 1

            # Check if this span overlaps with any positive span
            span = (start, end)
            if span in positive_spans:
                continue

            # Check for overlap with positive spans
            overlaps = False
            for pos_start, pos_end in positive_spans:
                if not (end < pos_start or start > pos_end):
                    overlaps = True
                    break

            if not overlaps and span not in negative_spans:
                negative_spans.append(span)

        return negative_spans

    def prepare_span_idx(self, ner, classes_to_id, num_tokens):
        if ner is not None and self.config.represent_spans:
            span_idx_list = []
            span_label_list = []
            positive_spans = set()

            # Add positive spans
            for start, end, label in ner:
                if label in classes_to_id and end < num_tokens:
                    span_idx_list.append([start, end])
                    span_label_list.append(classes_to_id[label])
                    positive_spans.add((start, end))

            # Add negative spans
            neg_spans_ratio = self.config.neg_spans_ratio
            neg_spans_count = int(len(span_idx_list) * neg_spans_ratio)

            if neg_spans_count > 0 and num_tokens > 0:
                max_width = getattr(self.config, "max_width", 10)
                negative_spans = self._generate_negative_spans(positive_spans, num_tokens, neg_spans_count, max_width)

                for start, end in negative_spans:
                    span_idx_list.append([start, end])
                    span_label_list.append(0)  # 0 indicates negative/no entity

            if span_idx_list:
                span_idx = torch.LongTensor(span_idx_list)
                span_label = torch.LongTensor(span_label_list)
            else:
                span_idx = torch.zeros(0, 2, dtype=torch.long)
                span_label = torch.zeros(0, dtype=torch.long)
        else:
            span_idx, span_label = None, None
        return span_idx, span_label

    def preprocess_example(self, tokens, ner, classes_to_id):
        """Preprocess a single example for token-based prediction.

        Args:
            tokens: List of token strings.
            ner: List of NER annotations as (start, end, label) tuples.
            classes_to_id: Mapping from class labels to integer IDs.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - seq_length: Sequence length
                - entities: Original NER annotations
                - span_idx: Tensor of entity span indices (if represent_spans=True)
                - span_label: Tensor of entity class IDs (if represent_spans=True)

        Warnings:
            UserWarning: If sequence length exceeds max_len (gets truncated).
        """
        # Ensure there is always a token list, even if it's empty
        if len(tokens) == 0:
            tokens = ["[PAD]"]

        # Limit the length of tokens based on configuration maximum length
        max_len = self.config.max_len
        if len(tokens) > max_len:
            warnings.warn(f"Sentence of length {len(tokens)} has been truncated to {max_len}", stacklevel=2)
            tokens = tokens[:max_len]

        num_tokens = len(tokens)

        span_idx, span_label = self.prepare_span_idx(ner, classes_to_id, num_tokens)

        example = {
            "tokens": tokens,
            "seq_length": len(tokens),
            "entities": ner,
            "span_idx": span_idx,
            "span_label": span_label,
        }
        return example

    def create_batch_dict(self, batch, class_to_ids, id_to_classes):
        """Create a batch dictionary from preprocessed token examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of class-to-ID mappings.
            id_to_classes: List of ID-to-class mappings.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - seq_length: Sequence lengths
                - entities: Original NER annotations
                - span_idx: Padded span indices (if available)
                - span_label: Padded span labels (if available)
                - span_mask: Mask for valid spans (if available)
                - classes_to_id: Class mappings
                - id_to_classes: Reverse class mappings
        """
        # Extract relevant data from batch for batch processing
        tokens = [el["tokens"] for el in batch]
        seq_length = torch.LongTensor([el["seq_length"] for el in batch]).unsqueeze(-1)
        entities = [el["entities"] for el in batch]

        # Assemble the base batch dictionary
        batch_dict = {
            "tokens": tokens,
            "seq_length": seq_length,
            "entities": entities,
            "classes_to_id": class_to_ids,
            "id_to_classes": id_to_classes,
        }

        # Handle span representations if present
        if batch[0]["span_idx"] is not None:
            span_idx_list = [el["span_idx"] for el in batch]
            span_label_list = [el["span_label"] for el in batch]

            batch_size = len(span_idx_list)
            span_counts = [s.size(0) if s.numel() > 0 else 0 for s in span_idx_list]
            max_spans = max(*span_counts, 1)  # Ensure at least 1

            # Create span mask indicating valid spans
            span_mask = torch.zeros(batch_size, max_spans, dtype=torch.bool)
            for i, count in enumerate(span_counts):
                if count > 0:
                    span_mask[i, :count] = True

            # Pad span tensors
            span_idx = pad_2d_tensor(span_idx_list, padding_value=0)
            span_label = pad_sequence(span_label_list, batch_first=True, padding_value=-1)

            batch_dict["span_idx"] = span_idx
            batch_dict["span_label"] = span_label
            batch_dict["span_mask"] = span_mask

        return batch_dict

    def create_labels(self, batch):
        """Create token-level labels with begin/inside/end markers.

        Creates labels indicating which tokens are at the start, end, or inside
        of entity spans for each entity type.

        Args:
            batch: List[Any] batch of data

        Returns:
            Tensor of shape (batch_size, seq_len, num_classes, 3) where the last
            dimension contains [start_marker, end_marker, inside_marker].
        """
        batch_size = len(batch["tokens"])
        seq_len = int(batch["seq_length"].max())
        num_classes = max([len(cid) for cid in batch["classes_to_id"]])

        word_labels = torch.zeros(batch_size, seq_len, num_classes, 3, dtype=torch.float)

        for i, sentence_entities in enumerate(batch["entities"]):
            for st, ed, sp_label in sentence_entities:
                if sp_label not in batch["classes_to_id"][i]:
                    continue
                lbl = batch["classes_to_id"][i][sp_label]
                class_idx = lbl - 1  # Convert to 0-indexed

                # skip entities that point beyond sequence length
                if st >= seq_len or ed >= seq_len:
                    continue

                word_labels[i, st, class_idx, 0] = 1  # start token
                word_labels[i, ed, class_idx, 1] = 1  # end token
                word_labels[i, st : ed + 1, class_idx, 2] = 1  # inside tokens (inclusive)

        return word_labels

    def create_span_labels(self, batch):
        """Create one-hot encoded labels for spans with negative sampling.

        Creates one-hot encoded labels for entity spans, converting 1-indexed class IDs
        to 0-indexed format. Labels with class ID 0 (negative spans) or -1 (invalid spans)
        are represented as all zeros in the one-hot encoding.

        Args:
            batch: Batch dictionary containing span_label, span_mask, and classes_to_id.

        Returns:
            Tensor of shape (batch_size, max_spans, num_classes) containing one-hot
            encoded labels where:
                - Positive spans: one-hot vector at position (class_id - 1)
                - Negative/invalid spans: all zeros
        """
        batch_size = len(batch["tokens"])
        span_label = batch["span_label"]  # (batch_size, max_spans)
        span_mask = batch["span_mask"]  # (batch_size, max_spans)

        # Get maximum number of classes across all examples
        if isinstance(batch["classes_to_id"], list):
            num_classes = max([len(cid) for cid in batch["classes_to_id"]])
        else:
            num_classes = len(batch["classes_to_id"])

        max_spans = span_label.size(1)

        # Initialize one-hot labels (batch_size, max_spans, num_classes)
        labels_one_hot = torch.zeros(batch_size, max_spans, num_classes, dtype=torch.float)

        # Batch CPU transfer to avoid per-element .item() sync
        span_label_cpu = span_label.tolist()
        span_mask_cpu = span_mask.tolist()

        for i in range(batch_size):
            for j in range(max_spans):
                if span_mask_cpu[i][j]:  # Valid span
                    class_id = span_label_cpu[i][j]

                    if class_id > 0:
                        # Convert from 1-indexed to 0-indexed
                        class_idx = class_id - 1
                        if class_idx < num_classes:
                            labels_one_hot[i, j, class_idx] = 1.0

        return labels_one_hot

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare token-level labels for a batch.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs and optionally labels.
        """
        tokenized_input = self.tokenize_inputs(batch["tokens"], batch["classes_to_id"])
        if prepare_labels:
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels

            # Add span-level one-hot labels if spans are represented
            if batch.get("span_idx") is not None:
                span_labels = self.create_span_labels(batch)
                tokenized_input["span_labels"] = span_labels
                tokenized_input["span_idx"] = batch["span_idx"]
                tokenized_input["span_mask"] = batch["span_mask"]
        return tokenized_input


class BaseBiEncoderProcessor(BaseProcessor):
    """Base processor for bi-encoder architectures.

    Bi-encoder models use separate encoders for text and entity types.
    """

    def __init__(self, config, tokenizer, words_splitter, labels_tokenizer):
        """Initialize the bi-encoder processor.

        Args:
            config: Configuration object.
            tokenizer: Transformer tokenizer for text encoding.
            words_splitter: Word-level tokenizer/splitter.
            labels_tokenizer: Separate tokenizer for entity type encoding.
        """
        super().__init__(config, tokenizer, words_splitter)
        self.labels_tokenizer = labels_tokenizer

        # Check special tokens for additional tokenizers
        if self.labels_tokenizer:
            self._check_and_set_special_tokens(self.labels_tokenizer)

    def tokenize_inputs(self, texts, entities=None):
        """Tokenize inputs for bi-encoder architecture.

        Separately tokenizes text sequences and entity types using different
        tokenizers.

        Args:
            texts: Sequences of token strings.
            entities: Optional list of entity types to encode.

        Returns:
            Dictionary containing:
                - input_ids: Text token IDs
                - attention_mask: Text attention mask
                - words_mask: Word-level mask
                - labels_input_ids: Entity type token IDs (if entities provided)
                - labels_attention_mask: Entity type attention mask (if entities provided)
        """
        if getattr(self.transformer_tokenizer, "is_fast", False) is True:
            tokenized_inputs = self.transformer_tokenizer(
                texts,
                is_split_into_words=True,
                return_tensors="np",
                truncation=True,
                padding="longest",
                return_token_type_ids=False,
            )
            tokenized_inputs["input_ids"] = _np_to_long(tokenized_inputs["input_ids"])
            tokenized_inputs["attention_mask"] = _np_to_long(tokenized_inputs["attention_mask"])
        else:
            tokenized_inputs = self.transformer_tokenizer(
                texts, is_split_into_words=True, return_tensors="pt", truncation=True, padding="longest"
            )

        if entities is not None:
            if getattr(self.labels_tokenizer, "is_fast", False) is True:
                tokenized_labels = self.labels_tokenizer(
                    entities, return_tensors="np", truncation=True, padding="longest", return_token_type_ids=False
                )
                tokenized_inputs["labels_input_ids"] = _np_to_long(tokenized_labels["input_ids"])
                tokenized_inputs["labels_attention_mask"] = _np_to_long(tokenized_labels["attention_mask"])
            else:
                tokenized_labels = self.labels_tokenizer(
                    entities, return_tensors="pt", truncation=True, padding="longest"
                )
                tokenized_inputs["labels_input_ids"] = tokenized_labels["input_ids"]
                tokenized_inputs["labels_attention_mask"] = tokenized_labels["attention_mask"]

        tokenized_inputs["words_mask"] = self.prepare_word_mask_tensor(texts, tokenized_inputs, skip_first_words=None)
        return tokenized_inputs

    @staticmethod
    def _prepare_entity_batch(classes_to_id):
        """Prepare one shared label-encoder input without losing per-row order.

        A bi-encoder can encode the distinct labels in a batch once.  For
        per-example mappings, the returned gather indices restore those shared
        embeddings to each example's local (1-indexed) class layout.
        """
        if isinstance(classes_to_id, dict):
            entities = [label for label, _ in sorted(classes_to_id.items(), key=lambda item: item[1])]
            return entities, None, None

        entity_rows = [
            [label for label, _ in sorted(mapping.items(), key=lambda item: item[1])] for mapping in classes_to_id
        ]
        if not entity_rows:
            return [], None, None
        if not any(entity_rows):
            # Tokenizers generally reject an empty batch. Encode one internal
            # placeholder, then gather it down to a zero-width class layout.
            empty_indices = torch.empty(len(entity_rows), 0, dtype=torch.long)
            empty_mask = torch.empty(len(entity_rows), 0, dtype=torch.bool)
            return [""], empty_indices, empty_mask
        if all(row == entity_rows[0] for row in entity_rows[1:]):
            return entity_rows[0], None, None

        entities = list(dict.fromkeys(label for row in entity_rows for label in row))

        max_classes = max((max(mapping.values(), default=0) for mapping in classes_to_id), default=0)
        labels_gather_indices = torch.zeros(len(classes_to_id), max_classes, dtype=torch.long)
        prompts_embedding_mask = torch.zeros(len(classes_to_id), max_classes, dtype=torch.bool)

        entity_to_index = {label: index for index, label in enumerate(entities)}
        for batch_index, mapping in enumerate(classes_to_id):
            for label, class_id in mapping.items():
                class_index = class_id - 1
                if class_index < 0:
                    raise ValueError("Bi-encoder class IDs must be positive")
                labels_gather_indices[batch_index, class_index] = entity_to_index[label]
                prompts_embedding_mask[batch_index, class_index] = True

        return entities, labels_gather_indices, prompts_embedding_mask

    def batch_generate_class_mappings(
        self, batch_list: List[Dict], *args
    ) -> Tuple[List[Dict[str, int]], List[Dict[int, str]]]:
        """Generate class mappings for bi-encoder with batch-level type pooling.

        Unlike uni-encoder which generates per-example mappings, bi-encoder
        creates a single shared mapping across the batch for more efficient
        entity type encoding.

        Args:
            batch_list: List of example dictionaries.
            *args: Variable length argument list (unused).

        Returns:
            Tuple containing:
                - List of identical class-to-ID mappings (one per example)
                - List of identical ID-to-class mappings (one per example)
        """
        classes = []
        for b in batch_list:
            if "ner_negatives" in b:  # manually setting negative types
                negs_i = b["ner_negatives"]
            else:  # in-batch negative types
                negs_i = []

            # Documented key is ner_labels. ner_label is accepted for older configs.
            if "ner_labels" in b:
                predefined = b["ner_labels"]
            elif "ner_label" in b:
                predefined = b["ner_label"]
            else:
                predefined = None

            if predefined is not None:
                types = _types_with_explicit_negatives(predefined, negs_i)
            else:
                types = list(set([el[-1] for el in b["ner"]] + negs_i))

            classes.extend(types)
        random.shuffle(classes)
        classes = list(set(classes))[: int(self.config.max_types * len(batch_list))]
        if not classes and batch_list and all(not b["ner"] for b in batch_list):
            # Bi-encoders share candidates, so only an entirely empty pool needs a fallback.
            classes = [""]
        class_to_id = {k: v for v, k in enumerate(classes, start=1)}
        id_to_class = {k: v for v, k in class_to_id.items()}

        class_to_ids = [class_to_id for i in range(len(batch_list))]
        id_to_classes = [id_to_class for i in range(len(batch_list))]

        return class_to_ids, id_to_classes


class BiEncoderSpanProcessor(UniEncoderSpanProcessor, BaseBiEncoderProcessor):
    """Processor for span-based NER with bi-encoder architecture.

    Combines span enumeration from UniEncoderSpanProcessor with the bi-encoder
    approach from BaseBiEncoderProcessor.
    """

    def tokenize_and_prepare_labels(self, batch, prepare_labels, prepare_entities=True, *args, **kwargs):
        """Tokenize inputs and prepare span labels for bi-encoder.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            prepare_entities: Whether to encode entity types separately.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs, entity encodings, and optionally labels.
        """
        labels_gather_indices = None
        prompts_embedding_mask = None
        if prepare_entities:
            entities, labels_gather_indices, prompts_embedding_mask = self._prepare_entity_batch(batch["classes_to_id"])
        else:
            entities = None
        tokenized_input = self.tokenize_inputs(batch["tokens"], entities)
        if labels_gather_indices is not None:
            tokenized_input["labels_gather_indices"] = labels_gather_indices
            tokenized_input["prompts_embedding_mask"] = prompts_embedding_mask
        if prepare_labels:
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels
        return tokenized_input


class BiEncoderTokenProcessor(UniEncoderTokenProcessor, BaseBiEncoderProcessor):
    """Processor for token-based NER with bi-encoder architecture.

    Combines token-level classification from UniEncoderTokenProcessor with the
    dual-encoder approach from BaseBiEncoderProcessor.
    """

    def tokenize_and_prepare_labels(self, batch, prepare_labels, prepare_entities=True, **kwargs):
        """Tokenize inputs and prepare token-level labels for bi-encoder.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            prepare_entities: Whether to encode entity types separately.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs, entity encodings, and optionally labels.
        """
        labels_gather_indices = None
        prompts_embedding_mask = None
        if prepare_entities:
            entities, labels_gather_indices, prompts_embedding_mask = self._prepare_entity_batch(batch["classes_to_id"])
        else:
            entities = None

        tokenized_input = self.tokenize_inputs(batch["tokens"], entities)
        if labels_gather_indices is not None:
            tokenized_input["labels_gather_indices"] = labels_gather_indices
            tokenized_input["prompts_embedding_mask"] = prompts_embedding_mask

        if prepare_labels:
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels

            # Add span-level one-hot labels if spans are represented
            if batch.get("span_idx") is not None:
                span_labels = self.create_span_labels(batch)
                tokenized_input["span_labels"] = span_labels
                tokenized_input["span_idx"] = batch["span_idx"]
                tokenized_input["span_mask"] = batch["span_mask"]
        return tokenized_input


class UniEncoderSpanDecoderProcessor(UniEncoderSpanProcessor):
    """Processor for span-based NER with encoder-decoder architecture.

    Extends span-based processing with a decoder that generates entity type
    labels autoregressively, enabling more flexible prediction strategies.
    """

    def __init__(self, config, tokenizer, words_splitter, decoder_tokenizer):
        """Initialize the encoder-decoder processor.

        Args:
            config: Configuration object.
            tokenizer: Transformer tokenizer for encoding.
            words_splitter: Word-level tokenizer/splitter.
            decoder_tokenizer: Separate tokenizer for decoder (label generation).
        """
        super().__init__(config, tokenizer, words_splitter)
        self.decoder_tokenizer = decoder_tokenizer

        # Check special tokens for additional tokenizers
        if self.decoder_tokenizer:
            self._check_and_set_special_tokens(self.decoder_tokenizer)

    def tokenize_inputs(self, texts, entities, blank=None):
        """Tokenize inputs for encoder-decoder architecture.

        Prepares both encoder and decoder inputs, with optional decoder context
        based on configuration.

        Args:
            texts: Sequences of token strings.
            entities: Entity types for extraction.
            blank: Optional blank entity token for zero-shot scenarios.

        Returns:
            Dictionary containing encoder and decoder tokenized inputs.
        """
        add_entities = True
        if self.config.decoder_mode == "prompt":
            add_entities = False

        input_texts, prompt_lengths = self.prepare_inputs(texts, entities, blank=blank, add_entities=add_entities)

        tokenized_inputs = self.transformer_tokenizer(
            input_texts,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            padding="longest",
        )
        tokenized_inputs["words_mask"] = self.prepare_word_mask_tensor(
            texts, tokenized_inputs, skip_first_words=prompt_lengths
        )

        # Add decoder inputs if decoder tokenizer is available and mode is 'span'
        if self.config.decoder_mode == "span":
            decoder_input_texts = [[f" {t}" if i else t for i, t in enumerate(tokens)] for tokens in input_texts]
            decoder_tokenized_inputs = self.decoder_tokenizer(
                decoder_input_texts,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True,
                padding="longest",
            )
            tokenized_inputs["decoder_input_ids"] = decoder_tokenized_inputs["input_ids"]
            tokenized_inputs["decoder_attention_mask"] = decoder_tokenized_inputs["attention_mask"]

            if self.config.full_decoder_context:
                tokenized_inputs["decoder_words_mask"] = self.prepare_word_mask_tensor(
                    texts, decoder_tokenized_inputs, skip_first_words=prompt_lengths, token_level=True
                )

        return tokenized_inputs

    def prepare_decoder_labels(self, decoder_label_strings):
        if not decoder_label_strings:
            decoder_label_strings = ["other"]

        decoder_tokenized_input = self.decoder_tokenizer(
            decoder_label_strings, return_tensors="pt", truncation=True, padding="longest", add_special_tokens=True
        )
        decoder_input_ids = decoder_tokenized_input["input_ids"]
        decoder_attention_mask = decoder_tokenized_input["attention_mask"]
        decoder_labels = decoder_input_ids.clone()
        decoder_labels.masked_fill(~decoder_attention_mask.bool(), -100)
        decoder_tokenized_input["labels"] = decoder_labels
        return decoder_tokenized_input

    def create_labels(self, batch, blank=None):
        """Create labels for both span classification and decoder generation.

        Args:
            batch: Batch dictionary containing tokens, entities, and class mappings.
            blank: Optional blank entity token for zero-shot scenarios.

        Returns:
            Tuple containing:
                - Span classification labels (one-hot encoded)
                - Decoder generation labels (tokenized entity types) or None
        """
        labels_batch = []
        decoder_label_strings = []

        for i in range(len(batch["tokens"])):
            tokens = batch["tokens"][i]
            classes_to_id = batch["classes_to_id"][i]
            ner = batch["entities"][i]
            num_classes = len(classes_to_id)

            spans_idx = prepare_span_idx(len(tokens), self.config.max_width)
            span_to_index = {(s, e): idx for idx, (s, e) in enumerate(spans_idx.tolist())}

            if blank is not None:
                num_classes = 1

            labels_one_hot = torch.zeros(len(spans_idx), num_classes + 1, dtype=torch.float)
            end_token_idx = len(tokens) - 1
            used_spans = set()
            span_labels_dict = {}

            for start, end, label in ner:
                span = (start, end)
                if label in classes_to_id and span in span_to_index:
                    idx = span_to_index[span]
                    if self.config.decoder_mode == "span":
                        class_id = classes_to_id[label] if blank is None else 1
                    else:
                        class_id = classes_to_id[label]

                    if labels_one_hot[idx, class_id] == 0 and idx not in used_spans:
                        used_spans.add(idx)
                        if end <= end_token_idx:
                            labels_one_hot[idx, class_id] = 1.0
                            span_labels_dict[idx] = label

            valid_span_mask = spans_idx[:, 1] > end_token_idx
            labels_one_hot[valid_span_mask, :] = 0.0
            labels_one_hot = labels_one_hot[:, 1:]
            labels_batch.append(labels_one_hot)

            if self.config.decoder_mode == "span":
                # Collect decoder label strings in order
                sorted_idxs = sorted(span_labels_dict.keys())
                for idx in sorted_idxs:
                    decoder_label_strings.append(span_labels_dict[idx])
            elif self.config.decoder_mode == "prompt":
                decoder_label_strings.extend(list(classes_to_id))

        labels_batch = pad_2d_tensor(labels_batch) if len(labels_batch) > 1 else labels_batch[0].unsqueeze(0)

        decoder_tokenized_input = self.prepare_decoder_labels(decoder_label_strings)
        return labels_batch, decoder_tokenized_input

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare labels for encoder-decoder training.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing encoder inputs, decoder inputs, and labels.
        """
        blank = None
        if random.uniform(0, 1) < self.config.blank_entity_prob and prepare_labels:
            blank = "entity"

        tokenized_input = self.tokenize_inputs(batch["tokens"], batch["classes_to_id"], blank)

        if prepare_labels:
            labels, decoder_tokenized_input = self.create_labels(batch, blank=blank)
            tokenized_input["labels"] = labels

            if decoder_tokenized_input is not None:
                tokenized_input["decoder_labels_ids"] = decoder_tokenized_input["input_ids"]
                tokenized_input["decoder_labels_mask"] = decoder_tokenized_input["attention_mask"]
                tokenized_input["decoder_labels"] = decoder_tokenized_input["labels"]

        return tokenized_input


class UniEncoderTokenDecoderProcessor(UniEncoderSpanDecoderProcessor, UniEncoderTokenProcessor):
    """Processor for token-based NER with encoder-decoder architecture.

    This processor combines token-level BIO-style classification with a decoder
    that generates entity type labels autoregressively, enabling more flexible
    prediction strategies for token-level NER tasks.

    Inherits from:
        - UniEncoderSpanDecoderProcessor: Encoder-decoder architecture and decoder utilities
        - UniEncoderTokenProcessor: Token-level BIO tagging for entities
    """

    def __init__(self, config, tokenizer, words_splitter, decoder_tokenizer):
        """Initialize the token-level encoder-decoder processor.

        Args:
            config: Configuration object.
            tokenizer: Transformer tokenizer for encoding.
            words_splitter: Word-level tokenizer/splitter.
            decoder_tokenizer: Separate tokenizer for decoder (label generation).
        """
        # Initialize BaseProcessor through UniEncoderSpanDecoderProcessor's chain
        super().__init__(config, tokenizer, words_splitter, decoder_tokenizer)

    def preprocess_example(self, tokens, ner, classes_to_id):
        """Preprocess a single example for token-level encoder-decoder prediction.

        Uses token-level preprocessing from UniEncoderTokenProcessor while
        preparing for decoder-based label generation.

        Args:
            tokens: List of token strings.
            ner: List of NER annotations as (start, end, label) tuples.
            classes_to_id: Mapping from class labels to integer IDs.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - seq_length: Sequence length
                - entities: Original NER annotations
                - span_idx: Tensor of entity span indices (if represent_spans=True)
                - span_label: Tensor of entity class IDs (if represent_spans=True)

        Warnings:
            UserWarning: If sequence length exceeds max_len (gets truncated).
        """
        # Use token processor's preprocessing
        return UniEncoderTokenProcessor.preprocess_example(self, tokens, ner, classes_to_id)

    def create_batch_dict(self, batch, class_to_ids, id_to_classes):
        """Create a batch dictionary from preprocessed token examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of class-to-ID mappings.
            id_to_classes: List of ID-to-class mappings.

        Returns:
            Dictionary containing all batch data for token-level encoder-decoder
            processing.
        """
        # Use token processor's batch dict creation
        return UniEncoderTokenProcessor.create_batch_dict(self, batch, class_to_ids, id_to_classes)

    def create_labels(self, batch, blank=None):
        """Create labels for both token classification and decoder generation.

        Creates both token-level BIO labels and decoder generation labels for
        entity types.

        Args:
            batch: Batch dictionary containing tokens, entities, and class mappings.
            blank: Optional blank entity token for zero-shot scenarios.

        Returns:
            Tuple containing:
                - Token-level labels (BIO-style, shape: [batch_size, seq_len, num_classes, 3])
                - Decoder generation labels (tokenized entity types) or None
        """
        # Create token-level labels
        token_labels = UniEncoderTokenProcessor.create_labels(self, batch)

        # Create decoder labels
        decoder_label_strings = []

        for i in range(len(batch["tokens"])):
            tokens = batch["tokens"][i]
            classes_to_id = batch["classes_to_id"][i]
            ner = batch["entities"][i]

            num_tokens = len(tokens)
            if self.config.decoder_mode == "span":
                # Collect entity labels in order of appearance
                sorted_entities = sorted(ner, key=lambda x: (x[0], x[1])) if ner else []
                # start, end, label = entity
                for _, end, label in sorted_entities:
                    if label in classes_to_id and end < num_tokens:
                        decoder_label_strings.append(label)
            elif self.config.decoder_mode == "prompt":
                # Use all entity types as decoder labels
                decoder_label_strings.extend(list(classes_to_id))

        decoder_tokenized_input = self.prepare_decoder_labels(decoder_label_strings)

        return token_labels, decoder_tokenized_input

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare labels for token-level encoder-decoder training.

        Combines token-level input processing with decoder inputs and prepares
        both token-level BIO labels and decoder generation labels.

        Args:
            batch: Batch dictionary with tokens and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing encoder inputs, decoder inputs, token-level labels,
            and decoder labels.
        """
        blank = None
        if random.uniform(0, 1) < self.config.blank_entity_prob and prepare_labels:
            blank = "entity"

        # Use span decoder's tokenize_inputs for encoder-decoder tokenization
        tokenized_input = UniEncoderSpanDecoderProcessor.tokenize_inputs(
            self, batch["tokens"], batch["classes_to_id"], blank
        )

        if prepare_labels:
            # Create both token-level and decoder labels
            token_labels, decoder_tokenized_input = self.create_labels(batch, blank=blank)
            tokenized_input["labels"] = token_labels

            # Add span-level one-hot labels if spans are represented
            if batch.get("span_idx") is not None:
                span_labels = self.create_span_labels(batch)
                tokenized_input["span_labels"] = span_labels
                tokenized_input["span_idx"] = batch["span_idx"]
                tokenized_input["span_mask"] = batch["span_mask"]

            # Add decoder labels
            if decoder_tokenized_input is not None:
                tokenized_input["decoder_labels_ids"] = decoder_tokenized_input["input_ids"]
                tokenized_input["decoder_labels_mask"] = decoder_tokenized_input["attention_mask"]
                tokenized_input["decoder_labels"] = decoder_tokenized_input["labels"]

        return tokenized_input


class RelationExtractionSpanProcessor(UniEncoderSpanProcessor):
    """Processor for joint entity and relation extraction.

    Extends span-based NER processing to additionally handle relation extraction
    between entity pairs, supporting end-to-end joint training.
    """

    def __init__(self, config, tokenizer, words_splitter):
        """Initialize the relation extraction processor.

        Args:
            config: Configuration object.
            tokenizer: Transformer tokenizer.
            words_splitter: Word-level tokenizer/splitter.
        """
        super().__init__(config, tokenizer, words_splitter)
        self.rel_token = config.rel_token

    def augment_example(self, example, ner_negatives=None, other_keyword="other"):
        """Apply data augmentation by randomly dropping entity/relation types.

        For each example (triggered by augment_data_prob):
        - Sample a per-type drop probability from augment_ent_drop_prob range
          and drop each entity type with that probability.
        - Sample a per-type drop probability from augment_rel_drop_prob range
          and drop each relation type with that probability.
        - With augment_add_other_prob, entities whose type is dropped get their
          type replaced with "other" so they still participate in relation
          extraction. If "other" is not added and the entity has no active
          (non-dropped) relations, it is dropped entirely.
        - Relations with dropped types are removed; relation indices are remapped
          after entity removal.

        Args:
            example: Dictionary with 'ner' and 'relations' keys.
            ner_negatives: Pool of negative entity types (unused, kept for API compat).
            other_keyword: Replacement type label for dropped entity types.

        Returns:
            A (possibly modified) copy of the example with '_dropped_ent_types'
            and '_dropped_rel_types' metadata keys.
        """
        ner = example.get("ner", [])
        relations = example.get("relations", [])

        if not ner:
            return example

        ent_drop_prob = random.uniform(*self.config.augment_ent_drop_prob)
        rel_drop_prob = random.uniform(*self.config.augment_rel_drop_prob)
        add_other = random.random() < self.config.augment_add_other_prob

        all_ent_types = {e[-1] for e in ner}
        all_rel_types = {r[-1] for r in relations} if relations else set()

        # "other" is exempt from dropping since it's our replacement label
        dropped_ent_types = {t for t in all_ent_types if t != other_keyword and random.random() < ent_drop_prob}
        dropped_rel_types = {t for t in all_rel_types if random.random() < rel_drop_prob}

        if not dropped_ent_types and not dropped_rel_types:
            return example

        # Determine which entities participate in non-dropped relations
        entity_has_active_rel = set()
        if relations:
            for head_idx, tail_idx, rel_type in relations:
                if rel_type not in dropped_rel_types:
                    entity_has_active_rel.add(head_idx)
                    entity_has_active_rel.add(tail_idx)

        # Process entities: replace with "other", keep, or drop
        new_ner = []
        old_to_new_idx = {}

        for i, ent in enumerate(ner):
            ent_type = ent[-1]

            if ent_type in dropped_ent_types and i not in entity_has_active_rel:
                # Entity type dropped and no active relations → drop entity
                continue
            if ent_type in dropped_ent_types and not add_other:
                # Entity type dropped and "other" not enabled → drop entity
                continue

            old_to_new_idx[i] = len(new_ner)
            if ent_type in dropped_ent_types and add_other:
                # Replace dropped type with "other"
                new_ner.append([*ent[:-1], other_keyword])
            else:
                new_ner.append(ent)

        # Update relations: drop relations with dropped types, remap entity indices
        new_relations = []
        for head_idx, tail_idx, rel_type in relations:
            if rel_type in dropped_rel_types:
                continue
            if head_idx in old_to_new_idx and tail_idx in old_to_new_idx:
                new_relations.append([old_to_new_idx[head_idx], old_to_new_idx[tail_idx], rel_type])

        result = dict(example)
        result["ner"] = new_ner
        result["relations"] = new_relations
        result["_dropped_ent_types"] = dropped_ent_types
        result["_dropped_rel_types"] = dropped_rel_types

        return result

    def batch_generate_class_mappings(
        self,
        batch_list: List[Dict],
        ner_negatives: List[str] | None = None,
        rel_negatives: List[str] | None = None,
        sampled_neg: int = 100,
    ) -> Tuple[List[Dict[str, int]], List[Dict[int, str]], List[Dict[str, int]], List[Dict[int, str]]]:
        """Generate class mappings for both entities and relations.

        Creates separate mappings for entity types and relation types with
        support for negative sampling for both.

        Args:
            batch_list: List of example dictionaries.
            ner_negatives: Optional pre-sampled negative entity types.
            rel_negatives: Optional pre-sampled negative relation types.
            sampled_neg: Number of negative types to sample if negatives not provided.

        Returns:
            Tuple containing:
                - List of entity class-to-ID mappings
                - List of entity ID-to-class mappings
                - List of relation class-to-ID mappings
                - List of relation ID-to-class mappings
        """
        if ner_negatives is None:
            ner_negatives = get_negatives(batch_list, sampled_neg=sampled_neg, key="ner")
        if rel_negatives is None:
            rel_negatives = get_negatives(batch_list, sampled_neg=sampled_neg, key="relations")

        class_to_ids = []
        id_to_classes = []
        rel_class_to_ids = []
        rel_id_to_classes = []

        for b in batch_list:
            max_neg_type_ratio = int(self.config.max_neg_type_ratio)
            neg_type_ratio = random.randint(0, max_neg_type_ratio) if max_neg_type_ratio else 0

            # Augmentation metadata (set by augment_example). The annotations of a dropped type are
            # gone, so prompting it, also as a negative, would train the model to reject it.
            dropped_ent_types = b.get("_dropped_ent_types", set())
            dropped_rel_types = b.get("_dropped_rel_types", set())

            # Process NER types
            if "ner_negatives" in b:
                negs_i = b["ner_negatives"]
            else:
                candidates = [t for t in ner_negatives if t not in dropped_ent_types]
                negs_i = candidates[: len(b["ner"]) * neg_type_ratio] if neg_type_ratio else []

            if "ner_labels" in b:
                explicit_negatives = b.get("ner_negatives", [])
                types = _types_with_explicit_negatives(b["ner_labels"], explicit_negatives)
                types = [t for t in types if t not in dropped_ent_types]
            else:
                # Exclude dropped entity types ("other" replacements are already in ner)
                ent_types = [el[-1] for el in b["ner"] if el[-1] not in dropped_ent_types]
                types = list(set(ent_types + negs_i))
                random.shuffle(types)
                types = types[: int(self.config.max_types)]

            if not types:
                # Supply an unnamed NER candidate without inventing relation types.
                types = [""]

            class_to_id = {k: v for v, k in enumerate(types, start=1)}
            id_to_class = {k: v for v, k in class_to_id.items()}
            class_to_ids.append(class_to_id)
            id_to_classes.append(id_to_class)

            # Process relation types
            if "rel_negatives" in b:
                rel_negs_i = b["rel_negatives"]
            else:
                rel_candidates = [t for t in rel_negatives if t not in dropped_rel_types]
                rel_negs_i = rel_candidates[: len(b.get("relations", [])) * neg_type_ratio] if neg_type_ratio else []

            if "rel_labels" in b:
                explicit_rel_negatives = b.get("rel_negatives", [])
                rel_types = _types_with_explicit_negatives(b["rel_labels"], explicit_rel_negatives)
                rel_types = [t for t in rel_types if t not in dropped_rel_types]
            else:
                # Exclude dropped relation types
                active_rel_types = [el[-1] for el in b.get("relations", []) if el[-1] not in dropped_rel_types]
                rel_types = list(set(active_rel_types + rel_negs_i))
                random.shuffle(rel_types)
                rel_types = rel_types[: int(self.config.max_types)]

            rel_class_to_id = {k: v for v, k in enumerate(rel_types, start=1)}
            rel_id_to_class = {k: v for v, k in rel_class_to_id.items()}
            rel_class_to_ids.append(rel_class_to_id)
            rel_id_to_classes.append(rel_id_to_class)

        return class_to_ids, id_to_classes, rel_class_to_ids, rel_id_to_classes

    def collate_raw_batch(
        self,
        batch_list: List[Dict],
        entity_types: List[str | List[str]] | None = None,
        relation_types: List[str | List[str]] | None = None,
        ner_negatives: List[str] | None = None,
        rel_negatives: List[str] | None = None,
        class_to_ids: Dict[str, int] | List[Dict[str, int]] | None = None,
        id_to_classes: Dict[int, str] | List[Dict[int, str]] | None = None,
        rel_class_to_ids: Dict[str, int] | List[Dict[str, int]] | None = None,
        rel_id_to_classes: Dict[int, str] | List[Dict[int, str]] | None = None,
        key="ner",
    ) -> Dict:
        """Collate a raw batch with entity and relation label mappings.

        Args:
            batch_list: List of raw example dictionaries.
            entity_types: Optional predefined entity types.
            relation_types: Optional predefined relation types.
            ner_negatives: Optional negative entity types.
            rel_negatives: Optional negative relation types.
            class_to_ids: Optional entity class-to-ID mapping(s).
            id_to_classes: Optional entity ID-to-class mapping(s).
            rel_class_to_ids: Optional relation class-to-ID mapping(s).
            rel_id_to_classes: Optional relation ID-to-class mapping(s).
            key: Key for accessing labels in batch (default: 'ner').

        Returns:
            Dictionary containing collated batch data for joint entity and
            relation extraction.
        """
        # Apply data augmentation if enabled (only during dynamic mapping generation)
        augment_prob = getattr(self.config, "augment_data_prob", 0.0)
        if augment_prob > 0.0 and class_to_ids is None and entity_types is None:
            if ner_negatives is None:
                ner_negatives = get_negatives(batch_list, sampled_neg=100, key="ner")
            batch_list = [
                self.augment_example(b, ner_negatives) if random.random() < augment_prob else b for b in batch_list
            ]
        if class_to_ids is None and entity_types is None:
            # Dynamically infer per-example mappings
            class_to_ids, id_to_classes, rel_class_to_ids, rel_id_to_classes = self.batch_generate_class_mappings(
                batch_list, ner_negatives, rel_negatives
            )
        elif class_to_ids is None:
            # Build mappings from entity_types
            if entity_types and isinstance(entity_types[0], list):
                built = [make_mapping(t) for t in entity_types]
                class_to_ids, id_to_classes = list(zip(*built, strict=False))
                class_to_ids, id_to_classes = list(class_to_ids), list(id_to_classes)
            else:
                class_to_ids, id_to_classes = make_mapping(entity_types or [])

            # Build relation mappings
            if relation_types and isinstance(relation_types[0], list):
                built = [make_mapping(t) for t in relation_types]
                rel_class_to_ids, rel_id_to_classes = list(zip(*built, strict=False))
                rel_class_to_ids, rel_id_to_classes = list(rel_class_to_ids), list(rel_id_to_classes)
            else:
                rel_class_to_ids, rel_id_to_classes = make_mapping(relation_types or [])

        batch = []
        for i, example in enumerate(batch_list):
            class_to_id_i = class_to_ids[i] if isinstance(class_to_ids, list) else class_to_ids
            rel_class_to_id_i = rel_class_to_ids[i] if isinstance(rel_class_to_ids, list) else rel_class_to_ids
            batch.append(
                self.preprocess_example(
                    example["tokenized_text"],
                    example[key],
                    class_to_id_i,
                    example.get("relations", []),
                    rel_class_to_id_i,
                )
            )

        return self.create_batch_dict(batch, class_to_ids, id_to_classes, rel_class_to_ids, rel_id_to_classes)

    def preprocess_example(self, tokens, ner, classes_to_id, relations, rel_classes_to_id):
        """Preprocess a single example for joint entity and relation extraction.

        Processes both entity spans and relation triplets, ensuring consistent
        indexing when entities are reordered.

        Args:
            tokens: List of token strings.
            ner: List of entity annotations as (start, end, label) tuples.
            classes_to_id: Mapping from entity class labels to integer IDs.
            relations: List of relation annotations as (head_idx, tail_idx, rel_type) tuples.
            rel_classes_to_id: Mapping from relation class labels to integer IDs.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - span_idx: Tensor of span indices
                - span_label: Tensor of entity labels for each span
                - seq_length: Sequence length
                - entities: Original entity annotations
                - relations: Original relation annotations
                - rel_idx: Tensor of relation head/tail indices
                - rel_label: Tensor of relation type labels

        Warnings:
            UserWarning: If sequence length exceeds max_len (gets truncated).
        """
        max_width = self.config.max_width

        if len(tokens) == 0:
            tokens = ["[PAD]"]
        max_len = self.config.max_len
        if len(tokens) > max_len:
            warnings.warn(f"Sentence of length {len(tokens)} has been truncated to {max_len}", stacklevel=2)
            tokens = tokens[:max_len]

        num_tokens = len(tokens)
        spans_idx = prepare_span_idx(num_tokens, max_width)

        ner, relations = self.sort_entities_and_relations(ner, relations)

        # Process entity labels
        span_label, spans_idx = self.prepare_span_labels(ner, classes_to_id, num_tokens, spans_idx)

        # Create entity index mapping (from original entity list to span indices)
        # and compact indices (0, 1, 2, ...) matching target_span_rep ordering
        entity_to_span_idx = {}
        entity_to_compact_idx = {}
        compact_idx = 0
        if ner is not None:
            for ent_idx, span in enumerate(ner):  # (start, end, label, ...)
                start, end = span[0], span[1]
                if 0 <= start <= end < num_tokens and (end - start) < max_width:
                    entity_to_span_idx[ent_idx] = start * max_width + (end - start)
                    entity_to_compact_idx[ent_idx] = compact_idx
                    compact_idx += 1

        # Process relations
        rel_idx_list = []
        rel_label_list = []

        if relations is not None:
            for rel in relations:
                head_idx, tail_idx, rel_type = rel

                # Use compact indices so rel_idx aligns with target_span_rep positions
                if (
                    head_idx in entity_to_compact_idx
                    and tail_idx in entity_to_compact_idx
                    and rel_type in rel_classes_to_id
                ):
                    rel_idx_list.append([entity_to_compact_idx[head_idx], entity_to_compact_idx[tail_idx]])
                    rel_label_list.append(rel_classes_to_id[rel_type])

        # Convert to tensors
        if rel_idx_list:
            rel_idx = torch.LongTensor(rel_idx_list)
            rel_label = torch.LongTensor(rel_label_list)
        else:
            rel_idx = torch.zeros(0, 2, dtype=torch.long)
            rel_label = torch.zeros(0, dtype=torch.long)

        return {
            "tokens": tokens,
            "span_idx": spans_idx,
            "span_label": span_label,
            "seq_length": num_tokens,
            "entities": ner,
            "relations": relations,
            "rel_idx": rel_idx,
            "rel_label": rel_label,
        }

    def create_batch_dict(self, batch, class_to_ids, id_to_classes, rel_class_to_ids, rel_id_to_classes):
        """Create a batch dictionary from preprocessed relation extraction examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of entity class-to-ID mappings.
            id_to_classes: List of entity ID-to-class mappings.
            rel_class_to_ids: List of relation class-to-ID mappings.
            rel_id_to_classes: List of relation ID-to-class mappings.

        Returns:
            Dictionary containing all batch data for joint entity and relation
            extraction, including entity spans, relation pairs, and their labels.
        """
        tokens = [el["tokens"] for el in batch]
        entities = [el["entities"] for el in batch]
        relations = [el["relations"] for el in batch]

        span_idx = pad_sequence([b["span_idx"] for b in batch], batch_first=True, padding_value=0)
        span_label = pad_sequence([el["span_label"] for el in batch], batch_first=True, padding_value=-1)
        rel_idx = pad_sequence([el["rel_idx"] for el in batch], batch_first=True, padding_value=0)
        rel_label = pad_sequence([el["rel_label"] for el in batch], batch_first=True, padding_value=0)

        seq_length = torch.LongTensor([el["seq_length"] for el in batch]).unsqueeze(-1)
        span_mask = span_label != -1

        return {
            "seq_length": seq_length,
            "span_idx": span_idx,
            "tokens": tokens,
            "span_mask": span_mask,
            "span_label": span_label,
            "entities": entities,
            "relations": relations,
            "rel_idx": rel_idx,
            "rel_label": rel_label,
            "classes_to_id": class_to_ids,
            "id_to_classes": id_to_classes,
            "rel_class_to_ids": rel_class_to_ids,
            "rel_id_to_classes": rel_id_to_classes,
        }

    def create_relation_labels(
        self, batch, add_reversed_negatives=True, add_random_negatives=True, negative_ratio=(1.0, 10.0)
    ):
        """Create relation labels with negative pair sampling.

        Overrides the span-based version to work with token-level entity representations.
        Uses entities_id count instead of span_label for entity counting.

        When relations_layer is "none", generates labels for ALL entity pair
        combinations (no adjacency matrix), matching the order produced by
        build_all_entity_pairs. Otherwise, uses adjacency-based pair sampling.

        Args:
            batch: Batch dictionary containing entities and relations.
            add_reversed_negatives: If True, add reversed direction pairs as negatives.
            add_random_negatives: If True, add random entity pairs as negatives.
            negative_ratio: Ratio of negative to positive pairs. Can be a float for a fixed ratio
                or a (min, max) tuple to sample a random ratio per example.

        Returns:
            Tuple containing:
                - adj_matrix: Adjacency matrix (shape: [B, max_entities, max_entities]).
                    None when relations_layer is "none".
                - rel_matrix: Multi-hot relation labels (shape: [B, max_pairs, num_relation_classes])
        """
        B = len(batch["tokens"])
        span_mask = batch["span_mask"]

        # For span-based models, span_mask covers all candidate spans (L*max_width),
        # but rel_idx uses compact entity indices (0..num_annotated-1), so we must
        # count annotated entities instead. For token-level models, span_mask is already
        # sized by entity count, so the original formula works.
        if "span_label" in batch and batch["span_label"] is not None:
            batch_ents = (batch["span_label"] > 0).sum(-1)
        else:
            batch_ents = span_mask.long().sum(-1)

        # Batch CPU transfer to avoid per-element .item() sync
        batch_ents_cpu = batch_ents.tolist()
        max_En = max(*batch_ents_cpu, 1)

        rel_class_to_ids = batch["rel_class_to_ids"]
        if isinstance(rel_class_to_ids, list):
            C = max((len(r) for r in rel_class_to_ids), default=0)
        else:
            C = len(rel_class_to_ids) if rel_class_to_ids else 0

        single_step = getattr(self.config, "relations_layer", None) == "none"

        if C == 0:
            if single_step:
                return None, torch.zeros(B, 1, 1, dtype=torch.float)
            return torch.zeros(B, max_En, max_En, dtype=torch.float), torch.zeros(B, 1, 1, dtype=torch.float)

        if single_step:
            return self._create_single_step_relation_labels(batch, batch_ents_cpu, C)

        adj_matrix = torch.zeros(B, max_En, max_En, dtype=torch.float)

        all_pairs_info = []
        max_total_pairs = 0

        for i in range(B):
            N = batch_ents_cpu[i]
            rel_idx_i = batch["rel_idx"][i].tolist()
            rel_label_i = batch["rel_label"][i].tolist()

            pair_to_relations = {}
            positive_pairs = set()

            # Collect positive pairs
            for k in range(len(rel_label_i)):
                if rel_label_i[k] > 0:
                    e1 = rel_idx_i[k][0]
                    e2 = rel_idx_i[k][1]

                    if e1 < N and e2 < N:
                        pair_key = (e1, e2)
                        positive_pairs.add(pair_key)
                        if pair_key not in pair_to_relations:
                            pair_to_relations[pair_key] = []
                        pair_to_relations[pair_key].append(rel_label_i[k])

            # Generate negative pairs
            negative_pairs = set()
            num_positives = len(positive_pairs)
            if isinstance(negative_ratio, (tuple, list)):
                ratio = random.uniform(negative_ratio[0], negative_ratio[1])
            else:
                ratio = negative_ratio
            target_negatives = max(1, int(num_positives * ratio))

            if add_reversed_negatives:
                for e1, e2 in positive_pairs:
                    reversed_pair = (e2, e1)
                    if reversed_pair not in positive_pairs:
                        negative_pairs.add(reversed_pair)

            if add_random_negatives and N > 1 and len(negative_pairs) < target_negatives:
                attempts = 0
                max_attempts = target_negatives * 10

                while len(negative_pairs) < target_negatives and attempts < max_attempts:
                    attempts += 1
                    e1 = random.randint(0, N - 1)
                    e2 = random.randint(0, N - 1)

                    if e1 == e2:
                        continue

                    pair = (e1, e2)
                    if pair in positive_pairs or pair in negative_pairs:
                        continue

                    negative_pairs.add(pair)

            all_pairs = sorted(list(positive_pairs) + list(negative_pairs))
            pair_info = [(pair, pair in positive_pairs, pair_to_relations.get(pair, [])) for pair in all_pairs]

            all_pairs_info.append(pair_info)
            max_total_pairs = max(max_total_pairs, len(all_pairs))

        max_total_pairs = max(max_total_pairs, 1)

        rel_matrix = torch.zeros(B, max_total_pairs, C, dtype=torch.float)

        for i in range(B):
            N = batch_ents_cpu[i]
            pair_info = all_pairs_info[i]
            adj = torch.zeros(max(N, 1), max(N, 1))

            for pair_idx, (pair, is_positive, relations) in enumerate(pair_info):
                e1, e2 = pair
                adj[e1, e2] = 1.0

                if is_positive:
                    for class_id in relations:
                        rel_matrix[i, pair_idx, class_id - 1] = 1.0

            adj_matrix[i, :N, :N] = adj[:N, :N]

        return adj_matrix, rel_matrix

    def _create_single_step_relation_labels(self, batch, batch_ents_cpu, C):
        """Create relation labels for single-step mode (all entity pair combinations).

        Generates labels for ALL directed pairs (i, j) where i != j among entities,
        matching the order produced by build_all_entity_pairs.

        Args:
            batch: Batch dictionary containing entities and relations.
            batch_ents_cpu: List of entity counts per example (already on CPU).
            C: Number of relation classes.

        Returns:
            Tuple of (None, rel_matrix) where rel_matrix has shape
            (B, max_pairs, C) with max_pairs = max(N_i * (N_i - 1)).
        """
        B = len(batch["tokens"])

        # Build pair-to-index mapping and collect labels
        max_total_pairs = 0
        all_pair_maps = []

        for i in range(B):
            N = batch_ents_cpu[i]
            # All (e1, e2) pairs where e1 != e2, ordered as build_all_entity_pairs produces:
            # (0,1), (0,2), ..., (1,0), (1,2), ..., i.e., sorted by (e1, e2)
            pair_to_idx = {}
            idx = 0
            for e1 in range(N):
                for e2 in range(N):
                    if e1 != e2:
                        pair_to_idx[(e1, e2)] = idx
                        idx += 1
            all_pair_maps.append(pair_to_idx)
            max_total_pairs = max(max_total_pairs, idx)

        max_total_pairs = max(max_total_pairs, 1)
        rel_matrix = torch.zeros(B, max_total_pairs, C, dtype=torch.float)

        for i in range(B):
            N = batch_ents_cpu[i]
            rel_idx_i = batch["rel_idx"][i].tolist()
            rel_label_i = batch["rel_label"][i].tolist()
            pair_to_idx = all_pair_maps[i]

            for k in range(len(rel_label_i)):
                if rel_label_i[k] > 0:
                    e1 = rel_idx_i[k][0]
                    e2 = rel_idx_i[k][1]
                    pair_key = (e1, e2)
                    if pair_key in pair_to_idx:
                        rel_matrix[i, pair_to_idx[pair_key], rel_label_i[k] - 1] = 1.0

        return None, rel_matrix

    def prepare_inputs(
        self,
        texts: Sequence[Sequence[str]],
        entities: Sequence[Sequence[str]] | Dict[int, Sequence[str]] | Sequence[str],
        blank: str | None = None,
        relations: Sequence[Sequence[str]] | Dict[int, Sequence[str]] | Sequence[str] | None = None,
        **kwargs,
    ) -> Tuple[List[List[str]], List[int]]:
        """Prepare input texts with entity and relation type prompts.

        Extends the base prepare_inputs to include relation type tokens in the prompt.

        Args:
            texts: Sequences of token strings, one per example.
            entities: Entity types to extract.
            blank: Optional blank entity token for zero-shot scenarios.
            relations: Relation types to extract (optional).
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple containing:
                - List of input text sequences with prepended prompts
                - List of prompt lengths for each example
        """
        input_texts: List[List[str]] = []
        prompt_lengths: List[int] = []

        skip_prompt = getattr(self.config, "precomputed_prompts_mode", False)

        for i, text in enumerate(texts):
            if skip_prompt:
                prompt = [self.sep_token]
                prompt_lengths.append(len(prompt))
                input_texts.append(prompt + list(text))
                continue

            ents = self._select_entities(i, entities, blank)
            ents = self._maybe_remap_entities(ents)

            rels = self._select_entities(i, relations, blank) if relations else []
            rels = self._maybe_remap_entities(rels)

            prompt: List[str] = []
            for ent in ents:
                prompt.append(self.ent_token)
                if str(ent):
                    prompt.append(str(ent))
            prompt.append(self.sep_token)

            for rel in rels:
                prompt += [self.rel_token, str(rel)]
            prompt.append(self.sep_token)

            prompt_lengths.append(len(prompt))
            input_texts.append(prompt + list(text))

        return input_texts, prompt_lengths

    def tokenize_inputs(self, texts, entities, blank=None, relations=None, **kwargs):
        """Tokenize input texts with entity and relation prompts.

        Args:
            texts: Sequences of token strings.
            entities: Entity types for extraction.
            blank: Optional blank entity token.
            relations: Optional relation types for extraction.
            **kwargs: Additional keyword arguments.

        Returns:
            Dictionary containing tokenized inputs with word masks.
        """
        input_texts, prompt_lengths = self.prepare_inputs(texts, entities, blank=blank, relations=relations, **kwargs)

        tokenized_inputs = self.transformer_tokenizer(
            input_texts,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            padding="longest",
        )
        tokenized_inputs["words_mask"] = self.prepare_word_mask_tensor(texts, tokenized_inputs, prompt_lengths)

        return tokenized_inputs

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare labels for joint entity-relation extraction.

        Args:
            batch: Batch dictionary with tokens, entities, relations, and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs, entity labels, relation adjacency
            matrix, and relation labels.
        """
        tokenized_input = self.tokenize_inputs(
            batch["tokens"], batch["classes_to_id"], blank=None, relations=batch["rel_class_to_ids"]
        )

        if prepare_labels:
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels

            adj_matrix, rel_matrix = self.create_relation_labels(batch)
            tokenized_input["adj_matrix"] = adj_matrix
            tokenized_input["rel_matrix"] = rel_matrix

        return tokenized_input


class RelationExtractionTokenProcessor(UniEncoderTokenProcessor, RelationExtractionSpanProcessor):
    """Processor for joint entity and relation extraction using token-level NER.

    Extends token-based NER processing to additionally handle relation extraction
    between entity pairs, supporting end-to-end joint training with BIO-style
    entity tagging.

    Inherits from:
        - UniEncoderTokenProcessor: Token-level BIO tagging for entities
        - RelationExtractionSpanProcessor: Relation extraction utilities
    """

    def __init__(self, config, tokenizer, words_splitter):
        """Initialize the relation extraction token processor.

        Args:
            config: Configuration object.
            tokenizer: Transformer tokenizer.
            words_splitter: Word-level tokenizer/splitter.
        """
        UniEncoderTokenProcessor.__init__(self, config, tokenizer, words_splitter)
        self.rel_token = config.rel_token

    def preprocess_example(self, tokens, ner, classes_to_id, relations=None, rel_classes_to_id=None):
        """Preprocess a single example for joint entity and relation extraction.

        Processes both entity annotations (for token-level BIO tagging) and
        relation triplets, ensuring consistent indexing when entities are reordered.

        Args:
            tokens: List of token strings.
            ner: List of entity annotations as (start, end, label) tuples.
            classes_to_id: Mapping from entity class labels to integer IDs.
            relations: List of relation annotations as (head_idx, tail_idx, rel_type) tuples.
            rel_classes_to_id: Mapping from relation class labels to integer IDs.

        Returns:
            Dictionary containing:
                - tokens: Token strings
                - seq_length: Sequence length
                - entities: Original entity annotations
                - entities_id: Entity annotations with class IDs
                - relations: Original relation annotations
                - rel_idx: Tensor of relation head/tail entity indices
                - rel_label: Tensor of relation type labels

        Warnings:
            UserWarning: If sequence length exceeds max_len (gets truncated).
        """
        # Handle empty token list
        if len(tokens) == 0:
            tokens = ["[PAD]"]

        # Truncate if necessary
        max_len = self.config.max_len
        if len(tokens) > max_len:
            warnings.warn(f"Sentence of length {len(tokens)} has been truncated to {max_len}", stacklevel=2)
            tokens = tokens[:max_len]

        num_tokens = len(tokens)

        ner, relations = self.sort_entities_and_relations(ner, relations)

        # Create entity index mapping (from sorted entity list index to entities_id index)
        entity_idx_mapping = {}
        valid_entity_idx = 0

        if ner is not None:
            span_idx_list = []
            for ent_idx, (start, end, label) in enumerate(ner):
                if label in classes_to_id and end < num_tokens:
                    span_idx_list.append([start, end])
                    entity_idx_mapping[ent_idx] = valid_entity_idx
                    valid_entity_idx += 1
            if span_idx_list:
                span_idx = torch.LongTensor(span_idx_list)
            else:
                span_idx = torch.zeros(0, 2, dtype=torch.long)
        else:
            span_idx = None
        # Process relations
        rel_idx_list = []
        rel_label_list = []

        if relations is not None and rel_classes_to_id is not None:
            for rel in relations:
                head_idx, tail_idx, rel_type = rel

                # Check if both entities are valid and relation type is known
                if head_idx in entity_idx_mapping and tail_idx in entity_idx_mapping and rel_type in rel_classes_to_id:
                    mapped_head = entity_idx_mapping[head_idx]
                    mapped_tail = entity_idx_mapping[tail_idx]
                    rel_idx_list.append([mapped_head, mapped_tail])
                    rel_label_list.append(rel_classes_to_id[rel_type])

        # Convert to tensors
        if rel_idx_list:
            rel_idx = torch.LongTensor(rel_idx_list)
            rel_label = torch.LongTensor(rel_label_list)
        else:
            rel_idx = torch.zeros(0, 2, dtype=torch.long)
            rel_label = torch.zeros(0, dtype=torch.long)

        return {
            "tokens": tokens,
            "seq_length": num_tokens,
            "entities": ner,
            "span_idx": span_idx,
            "relations": relations,
            "rel_idx": rel_idx,
            "rel_label": rel_label,
        }

    def create_batch_dict(self, batch, class_to_ids, id_to_classes, rel_class_to_ids=None, rel_id_to_classes=None):
        """Create a batch dictionary from preprocessed relation extraction examples.

        Args:
            batch: List of preprocessed example dictionaries.
            class_to_ids: List of entity class-to-ID mappings.
            id_to_classes: List of entity ID-to-class mappings.
            rel_class_to_ids: List of relation class-to-ID mappings.
            rel_id_to_classes: List of relation ID-to-class mappings.

        Returns:
            Dictionary containing all batch data for joint entity and relation
            extraction with token-level entity labels.
        """
        tokens = [el["tokens"] for el in batch]
        seq_length = torch.LongTensor([el["seq_length"] for el in batch]).unsqueeze(-1)
        entities = [el["entities"] for el in batch]
        relations = [el["relations"] for el in batch]

        if batch[0]["span_idx"] is not None:
            span_idx_list = [el["span_idx"] for el in batch]

            batch_size = len(span_idx_list)
            span_counts = [s.size(0) if s.numel() > 0 else 0 for s in span_idx_list]
            max_spans = max(*span_counts, 1)  # Ensure at least 1

            span_mask = torch.zeros(batch_size, max_spans, dtype=torch.bool)
            for i, count in enumerate(span_counts):
                if count > 0:
                    span_mask[i, :count] = True

            span_idx = pad_2d_tensor(span_idx_list, padding_value=0)
        else:
            span_idx, span_mask = None, None

        rel_idx = pad_sequence([el["rel_idx"] for el in batch], batch_first=True, padding_value=0)
        rel_label = pad_sequence([el["rel_label"] for el in batch], batch_first=True, padding_value=0)

        return {
            "tokens": tokens,
            "seq_length": seq_length,
            "entities": entities,
            "span_idx": span_idx,
            "span_mask": span_mask,
            "relations": relations,
            "rel_idx": rel_idx,
            "rel_label": rel_label,
            "classes_to_id": class_to_ids,
            "id_to_classes": id_to_classes,
            "rel_class_to_ids": rel_class_to_ids,
            "rel_id_to_classes": rel_id_to_classes,
        }

    def tokenize_and_prepare_labels(self, batch, prepare_labels, *args, **kwargs):
        """Tokenize inputs and prepare labels for joint entity-relation extraction.

        Args:
            batch: Batch dictionary with tokens, entities, relations, and class mappings.
            prepare_labels: Whether to prepare labels.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Dictionary containing tokenized inputs, token-level entity labels,
            relation adjacency matrix, and relation labels.
        """
        # Use relation-aware tokenize_inputs from RelationExtractionSpanProcessor
        tokenized_input = self.tokenize_inputs(
            batch["tokens"], batch["classes_to_id"], blank=None, relations=batch["rel_class_to_ids"]
        )

        if prepare_labels:
            # Create token-level BIO labels (from UniEncoderTokenProcessor)
            labels = self.create_labels(batch)
            tokenized_input["labels"] = labels

            # Create relation labels (overridden method)
            adj_matrix, rel_matrix = self.create_relation_labels(batch)
            tokenized_input["adj_matrix"] = adj_matrix
            tokenized_input["rel_matrix"] = rel_matrix

        return tokenized_input
