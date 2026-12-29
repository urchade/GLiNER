"""Base model classes for GLiNER neural network architectures.

This module provides abstract base classes and concrete implementations for various
encoder-decoder architectures used in named entity recognition (NER) and relation
extraction tasks.

Classes:
    BaseModel: Abstract base class for all models.
    BaseUniEncoderModel: Base class for uni-encoder architectures.
    UniEncoderSpanModel: Span-based NER model with uni-encoder.
    UniEncoderTokenModel: Token-based NER model with uni-encoder.
    BaseBiEncoderModel: Base class for bi-encoder architectures.
    BiEncoderSpanModel: Span-based NER model with bi-encoder.
    BiEncoderTokenModel: Token-based NER model with bi-encoder.
    UniEncoderSpanDecoderModel: Span model with decoder for label generation.
    UniEncoderSpanRelexModel: Span model with relation extraction capabilities.
"""

import warnings
from abc import ABC, abstractmethod
from typing import Any, Tuple
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .utils import (
    build_entity_pairs,
    build_all_entity_pairs,
    extract_prompt_features,
    extract_word_embeddings,
    extract_spans_from_tokens,
    extract_prompt_features_and_word_embeddings,
)
from .layers import CrossFuser, LstmSeq2SeqEncoder, StreamingSpanLabelsEncoder, create_projection_layer
from .decoder import Decoder
from .encoder import Encoder, BiEncoder
from .outputs import (
    GLiNERBaseOutput,
    GLiNERRelexOutput,
    GLiNERDecoderOutput,
    GLiNERStreamingSpanOutput,
    GLiNERRepresentationOutput,
)
from .scorers import Scorer
from .span_rep import SpanRepLayer, is_standard_span_grid
from ..calibration import calibrated_sigmoid, apply_logit_calibration
from .loss_functions import (
    CE_LOSS_TYPES,
    span_dice_loss,
    cross_entropy_loss,
    focal_loss_with_logits,
    calibrated_ce_with_logits,
)
from .multitask.triples_layers import TriplesScoreLayer
from .multitask.relations_layers import RelationsRepLayer

# Keyword arguments a model forward passes on to the text encoder. ``adapter_ids`` and
# ``weight_indices`` select per-row adapters when the encoder is wrapped by PolyLoRA.
ENCODER_KWARGS = (
    "packing_config",
    "pair_attention_mask",
    "token_lengths",
    "word_lengths",
    "max_num_classes",
    "adapter_ids",
    "weight_indices",
)


class BaseModel(ABC, nn.Module):
    """Abstract base class for all GLiNER models.

    This class defines the common interface and shared functionality for all model
    architectures. It includes methods for padding/truncating sequences and computing
    losses with various masking strategies.

    Attributes:
        data_processor: Data processor for handling input preprocessing.
        config: Model configuration object.
        from_pretrained (bool): Whether model was loaded from pretrained weights.
        cache_dir (Optional[Path]): Directory for caching pretrained models.
    """

    data_processor = None

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the base model.

        Args:
            config: Configuration object containing model hyperparameters.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory path for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__()
        self.config = config
        self.from_pretrained = from_pretrained
        self.cache_dir = cache_dir
        # Precomputed prompt storage. Populated via compress_prompt_embeddings.
        self.register_parameter("precomputed_prompts", None)
        self.register_parameter("precomputed_rel_prompts", None)
        self._precomputed_labels: list = []
        self._precomputed_rel_labels: list = []

    def set_precomputed_prompts(self, labels: list, embeddings: torch.Tensor, rel: bool = False) -> None:
        """Store averaged prompt embeddings keyed by label name.

        Args:
            labels: Ordered list of label names (length N).
            embeddings: Tensor of shape (N, D) with one embedding per label.
            rel: If True, store as relation prompts, otherwise entity prompts.
        """
        param_name = "precomputed_rel_prompts" if rel else "precomputed_prompts"
        labels_attr = "_precomputed_rel_labels" if rel else "_precomputed_labels"
        param = nn.Parameter(embeddings.detach().clone(), requires_grad=False)
        # Replace existing parameter safely.
        if param_name in self._parameters:
            del self._parameters[param_name]
        self.register_parameter(param_name, param)
        setattr(self, labels_attr, list(labels))

    def lookup_precomputed_prompts(
        self,
        batch_size: int,
        device: torch.device,
        rel: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return precomputed prompts as (B, L, D) with an all-ones (B, L) mask.

        The stored (L, D) matrix is built once by ``compress_prompt_embeddings``
        in a canonical label order; inference just expands it to the batch size.
        """
        param_name = "precomputed_rel_prompts" if rel else "precomputed_prompts"
        stored: torch.Tensor | None = getattr(self, param_name)
        if stored is None:
            raise RuntimeError(
                f"Precomputed prompts not initialised (attr={param_name}). Call compress_prompt_embeddings first."
            )
        stored_dev = stored.to(device) if stored.device != device else stored
        L = stored_dev.size(0)
        out = stored_dev.unsqueeze(0).expand(batch_size, -1, -1)
        mask = torch.ones(batch_size, L, dtype=torch.long, device=device)
        return out, mask

    @abstractmethod
    def get_representations(self) -> GLiNERRepresentationOutput:
        """Get intermediate representations from the model.

        Returns:
            Structured intermediate model representations.
        """
        pass

    @staticmethod
    def _fit_length(embedding: torch.Tensor, mask: torch.Tensor, target_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make embedding and mask exactly target_len along dimension 1.

        Pads with zeros if current length is less than target, truncates if greater.

        Args:
            embedding: Tensor of shape (B, L, D) containing embeddings.
            mask: Tensor of shape (B, L) containing attention mask.
            target_len: Desired sequence length.

        Returns:
            Tuple containing:
                - embedding: Resized embedding tensor of shape (B, target_len, D).
                - mask: Resized mask tensor of shape (B, target_len).
        """
        L = embedding.shape[1]

        if target_len == L:
            return embedding, mask

        if target_len > L:
            pad_len = target_len - L
            embedding = F.pad(embedding, (0, 0, 0, pad_len))
            mask = F.pad(mask, (0, pad_len))
        else:
            embedding = embedding[:, :target_len]
            mask = mask[:, :target_len]

        return embedding, mask

    @staticmethod
    def _get_num_attention_heads(token_rep_layer: nn.Module) -> int:
        """Read the attention-head count from encoder or decoder wrappers."""
        if hasattr(token_rep_layer, "bert_layer"):
            model_config = token_rep_layer.bert_layer.model.config
        elif hasattr(token_rep_layer, "decoder_layer"):
            model_config = token_rep_layer.decoder_layer.model.config
        else:
            raise TypeError("Unsupported token representation layer")
        return model_config.num_attention_heads

    @abstractmethod
    def forward(self, x: Any) -> Any:
        """Forward pass through the model.

        Args:
            x: Input data.

        Returns:
            Model outputs.
        """
        pass

    def _loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        negatives: float = 1.0,
        masking: str = "none",
        normalize_prob: bool = True,
        loss_type: str = "focal",
        dice_gamma: float = 1.0,
    ) -> torch.Tensor:
        """Compute loss with optional negative sampling and masking.

        This method computes focal loss and applies negative sampling to balance
        positive and negative examples in the training data.

        Args:
            logits: Predicted logits from the model.
            labels: Ground truth labels.
            alpha: Weight factor for balanced focal loss. If -1, no balancing.
            gamma: Focusing parameter for focal loss.
            prob_margin: Margin to subtract from probabilities.
            label_smoothing: Label smoothing factor.
            negatives: Probability of sampling negative examples.
            masking: Masking strategy, one of "none", "global", "label", or "span".
            normalize_prob: Whether to normalize probabilities in loss computation.
            loss_type: One of "focal" (default) or "dice"; "bce" is focal with alpha=-1, gamma=0.
            dice_gamma: Focusing exponent used by span_dice_loss when loss_type="dice".

        Returns:
            Loss tensor of same shape as labels.
        """
        if loss_type == "dice":
            all_losses = span_dice_loss(logits, targets=labels, gamma=dice_gamma, reduction="none")
        else:
            # "focal" (default) and "bce" (alpha=-1, gamma=0) both go through focal_loss_with_logits
            all_losses = focal_loss_with_logits(
                logits,
                labels,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                normalize_prob=normalize_prob,
            )

        # Create a mask of the same shape as labels:
        # For elements where labels==0, sample a Bernoulli random variable that is 1 with probability `negatives`
        # For elements where labels==1, set the mask to 1 (i.e. do not change these losses)
        if masking == "global":
            mask_neg = torch.where(labels == 0, (torch.rand_like(labels) < negatives).float(), torch.ones_like(labels))
        elif masking == "label":
            neg_proposals = (labels.sum(dim=1) == 0).unsqueeze(1).expand_as(labels)
            mask_neg = torch.where(
                neg_proposals,
                (torch.rand_like(neg_proposals.float()) < negatives).float(),
                torch.ones_like(neg_proposals.float()),
            )
        elif masking == "span":
            neg_proposals = (labels.sum(dim=2) == 0).unsqueeze(2).expand_as(labels)
            mask_neg = torch.where(
                neg_proposals,
                (torch.rand_like(neg_proposals.float()) < negatives).float(),
                torch.ones_like(neg_proposals.float()),
            )
        else:
            mask_neg = 1.0

        # Apply the mask: for negative examples, some losses will be zeroed out based on the sampling
        all_losses = all_losses * mask_neg

        return all_losses

    def _ce_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        class_mask: torch.Tensor | None = None,
        row_mask: torch.Tensor | None = None,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        loss_type: str = "ce_calibrated",
        ce_calib_weight: float = 0.5,
        pos_weight: torch.Tensor | None = None,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Reduce the calibrated cross-entropy loss over rows (spans, tokens or pairs).

        Classes must be on the last dimension. Unlike the elementwise losses,
        padded classes are excluded *inside* the softmax, so they are passed in
        as ``class_mask`` instead of being multiplied in afterwards.

        Args:
            logits: Logits of shape (B, ..., C).
            labels: Labels of shape (B, ..., C).
            class_mask: Mask broadcastable to ``logits`` marking valid classes.
            row_mask: Mask broadcastable to ``logits.shape[:-1]`` marking valid rows.
            reduction: 'sum' or 'mean' (mean over valid rows).
            negatives: Keep probability for negatives under ``masking``.
            masking: Negative sampling strategy: 'none', 'global', 'label' or 'span'.
            loss_type: 'ce' (no calibration term) or 'ce_calibrated'.
            ce_calib_weight: Weight of the BCE calibration term for 'ce_calibrated'.
            pos_weight: Optional weights broadcastable to ``logits`` for positive terms.
            alpha: Focal-loss alpha; ignored (warns if set).
            gamma: Focal-loss gamma; ignored (warns if set).
            prob_margin: Probability margin; ignored (warns if set).
            label_smoothing: Label smoothing; ignored (warns if set).
            **kwargs: Unused.

        Returns:
            Scalar loss tensor.
        """
        if gamma > 0 or alpha >= 0 or prob_margin > 0 or label_smoothing > 0:
            warnings.warn(
                f"loss_type='{loss_type}' ignores focal alpha/gamma, prob_margin and label_smoothing.",
                stacklevel=2,
            )

        valid = torch.ones_like(logits, dtype=torch.bool)
        if class_mask is not None:
            valid = valid & class_mask.bool()
        if row_mask is not None:
            valid = valid & row_mask.bool().unsqueeze(-1)

        if negatives < 1.0 and masking in ("global", "label", "span"):
            is_pos = labels > 0.5
            if masking == "global":
                drop = ~is_pos & (torch.rand_like(logits, dtype=torch.float) >= negatives)
            elif masking == "label":
                # Classes with no positive anywhere in the sample.
                neg_cls = ~is_pos.flatten(1, -2).any(dim=1)  # (B, C)
                neg_cls = neg_cls.view(neg_cls.size(0), *([1] * (logits.dim() - 2)), neg_cls.size(-1))
                drop = neg_cls.expand_as(is_pos) & (torch.rand_like(neg_cls, dtype=torch.float) >= negatives)
            else:
                # Rows (spans) with no positive class.
                neg_row = ~is_pos.any(dim=-1, keepdim=True)
                drop = neg_row & (torch.rand_like(neg_row, dtype=torch.float) >= negatives)
            valid = valid & ~drop

        calib_weight = ce_calib_weight if loss_type == "ce_calibrated" else 0.0
        row_losses = calibrated_ce_with_logits(
            logits, labels, valid_mask=valid, calib_weight=calib_weight, pos_weight=pos_weight
        )

        if row_mask is not None:
            row_losses = row_losses * row_mask.float()

        if reduction == "mean":
            num_valid = row_mask.float().sum() if row_mask is not None else torch.tensor(row_losses.numel())
            return row_losses.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=logits.device)
        if reduction != "sum":
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
        return row_losses.sum()

    def _token_ce_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        word_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Calibrated CE for token-level scores (B, W, C, 3) or span scores (B, N, C).

        For token-level scores each (word, start/end/inside) position is a row
        and the softmax runs over entity classes.
        """
        if scores.dim() == 4:
            scores = scores.permute(0, 1, 3, 2)  # (B, W, 3, C)
            labels = labels.permute(0, 1, 3, 2)
            class_mask = prompts_embedding_mask[:, None, None, :]
            row_mask = word_mask[:, :, None].expand(scores.shape[:-1])
        else:
            class_mask = prompts_embedding_mask[:, None, :]
            row_mask = word_mask
        return self._ce_loss(scores, labels, class_mask=class_mask, row_mask=row_mask, **kwargs)

    @abstractmethod
    def loss(self, x: Any) -> torch.Tensor:
        """Compute the total loss for the model.

        Args:
            x: Input data and labels.

        Returns:
            Scalar loss tensor.
        """
        pass


class BaseUniEncoderModel(BaseModel):
    """Base class for uni-encoder model architectures.

    Uni-encoder models use a single encoder for both text and entity labels,
    embedding them in the same semantic space.

    Attributes:
        token_rep_layer (Encoder): Token-level representation encoder.
        rnn (Optional[LstmSeq2SeqEncoder]): Optional LSTM layer for sequence modeling.
        cross_fuser (Optional[CrossFuser]): Optional cross-attention fusion layer.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the uni-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.token_rep_layer = self._init_token_rep_layer(
            config, from_pretrained, cache_dir=cache_dir, local_files_only=local_files_only
        )

        if self.config.num_rnn_layers > 0:
            self.rnn = LstmSeq2SeqEncoder(config, num_layers=self.config.num_rnn_layers)

        if config.post_fusion_schema:
            self.cross_fuser = CrossFuser(
                self.config.hidden_size,
                self.config.hidden_size,
                num_heads=self._get_num_attention_heads(self.token_rep_layer),
                num_layers=self.config.num_post_fusion_layers,
                dropout=config.dropout,
                schema=config.post_fusion_schema,
            )

    def _init_token_rep_layer(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> nn.Module:
        """Initialize the token representation layer.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        return Encoder(config, from_pretrained, cache_dir=cache_dir, local_files_only=local_files_only)

    def _extract_prompt_features_and_word_embeddings(
        self,
        token_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text_lengths: torch.Tensor,
        words_mask: torch.Tensor,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract entity label prompts and word embeddings from token embeddings.

        Args:
            token_embeds: Token-level embeddings of shape (B, L, D).
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            text_lengths: Length of each text sequence in batch.
            words_mask: Mask indicating word boundaries.
            **kwargs: ``max_text_length``, ``prompts_mask`` and ``max_num_classes`` for
                extract_prompt_features_and_word_embeddings.

        Returns:
            Tuple containing:
                - prompts_embedding: Entity label embeddings of shape (B, C, D).
                - prompts_embedding_mask: Mask for prompts of shape (B, C).
                - words_embedding: Word-level embeddings of shape (B, W, D).
                - mask: Mask for words of shape (B, W).
        """
        prompts_embedding, prompts_embedding_mask, words_embedding, mask = extract_prompt_features_and_word_embeddings(
            self.config.class_token_index,
            token_embeds,
            input_ids,
            attention_mask,
            text_lengths,
            words_mask,
            self.config.embed_ent_token,
            subtoken_pooling=getattr(self.config, "subtoken_pooling", "first"),
            **kwargs,
        )
        return prompts_embedding, prompts_embedding_mask, words_embedding, mask

    def get_representations(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        words_mask: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> GLiNERRepresentationOutput:
        """Get entity label and word representations from input.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            text_lengths: Length of each text in batch.
            words_mask: Word boundary mask.
            **kwargs: Additional arguments for the encoder.

        Returns:
            Structured prompt and word representations.
        """
        word_lengths = kwargs.pop("word_lengths", None)
        shape_kwargs = {key: kwargs.pop(key, None) for key in ("max_text_length", "prompts_mask", "max_num_classes")}
        shape_kwargs = {key: value for key, value in shape_kwargs.items() if value is not None}
        if "max_text_length" not in shape_kwargs and isinstance(word_lengths, (list, tuple)) and word_lengths:
            shape_kwargs["max_text_length"] = max(word_lengths)
        token_embeds = self.token_rep_layer(input_ids, attention_mask, **kwargs)

        use_precomputed = (
            getattr(self.config, "precomputed_prompts_mode", False)
            and getattr(self, "precomputed_prompts", None) is not None
        )
        if use_precomputed:
            batch_size, _, embed_dim = token_embeds.shape
            max_text_length = shape_kwargs.get("max_text_length")
            if max_text_length is None:
                max_text_length = text_lengths.max()
            words_embedding, mask = extract_word_embeddings(
                token_embeds,
                words_mask,
                attention_mask,
                batch_size,
                max_text_length,
                embed_dim,
                text_lengths,
                getattr(self.config, "subtoken_pooling", "first"),
            )
            prompts_embedding, prompts_embedding_mask = self.lookup_precomputed_prompts(
                batch_size, device=token_embeds.device, rel=False
            )
        else:
            prompts_embedding, prompts_embedding_mask, words_embedding, mask = (
                self._extract_prompt_features_and_word_embeddings(
                    token_embeds, input_ids, attention_mask, text_lengths, words_mask, **shape_kwargs
                )
            )

        if hasattr(self, "rnn"):
            words_embedding = self.rnn(words_embedding, mask, lengths=word_lengths)

        return GLiNERRepresentationOutput(
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
        )


class UniEncoderSpanModel(BaseUniEncoderModel):
    """Span-based NER model using uni-encoder architecture.

    This model identifies entity spans by scoring all possible spans against
    entity type embeddings.

    Attributes:
        span_rep_layer (SpanRepLayer): Layer for computing span representations.
        prompt_rep_layer (nn.Module): Projection layer for entity label embeddings.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the span-based uni-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.span_rep_layer = SpanRepLayer(
            span_mode=config.span_mode,
            hidden_size=config.hidden_size,
            max_width=config.max_width,
            dropout=config.dropout,
            context_encoder_config=getattr(config, "span_encoder_config", None),
        )

        self.prompt_rep_layer = create_projection_layer(config.hidden_size, config.dropout)

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        span_idx: torch.LongTensor | None = None,
        span_mask: torch.LongTensor | None = None,
        labels: torch.FloatTensor | None = None,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> GLiNERBaseOutput:
        """Forward pass through the span-based model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            words_embedding: Pre-computed word embeddings of shape (B, W, D).
            mask: Mask for words of shape (B, W).
            prompts_embedding: Pre-computed entity label embeddings of shape (B, C, D).
            prompts_embedding_mask: Mask for prompts of shape (B, C).
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            span_idx: Span indices of shape (B, L*K, 2).
            span_mask: Mask for valid spans of shape (B, L, K).
            labels: Ground truth labels of shape (B, L, K, C).
            return_embeddings: Whether to include span representations in the output.
            **kwargs: Additional arguments.

        Returns:
            GLiNERBaseOutput containing logits, loss, and intermediate representations.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}
        target_W = span_idx.size(1) // self.config.max_width

        representations = self.get_representations(
            input_ids,
            attention_mask,
            text_lengths,
            words_mask,
            max_text_length=target_W,
            prompts_mask=kwargs.get("prompts_mask"),
            **encoder_kwargs,
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

        span_idx = span_idx * span_mask.unsqueeze(-1)

        target_C = prompts_embedding.size(1)
        if labels is not None:
            target_C = max(target_C, labels.size(-1))

        prompts_embedding, prompts_embedding_mask = self._fit_length(
            prompts_embedding, prompts_embedding_mask, target_C
        )

        prompts_embedding = self.prompt_rep_layer(prompts_embedding)

        use_standard_grid = kwargs.pop("is_standard_span_grid", None)
        if not return_embeddings and self.span_rep_layer.can_score_directly(
            prompts_embedding, words_embedding, span_idx
        ):
            if use_standard_grid is None:
                use_standard_grid = is_standard_span_grid(span_idx, span_mask, self.config.max_width, seq_len=target_W)
            span_rep = None
            scores = self.span_rep_layer.score_spans(
                words_embedding,
                span_idx,
                prompts_embedding,
                span_mask=span_mask,
                is_standard_grid=bool(use_standard_grid),
            )
        else:
            span_rep = self.span_rep_layer(words_embedding, span_idx)
            scores = torch.einsum("BLKD,BCD->BLKC", span_rep, prompts_embedding)

        loss = None
        if labels is not None:
            loss = self.loss(scores, labels, prompts_embedding_mask, span_mask, **kwargs)

        output = GLiNERBaseOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
            span_embeddings=span_rep if return_embeddings else None,
        )
        return output

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        span_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        loss_type: str = "focal",
        use_span_width_weight: bool = False,
        dice_gamma: float = 1.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute span classification loss.

        Args:
            scores: Predicted scores of shape (B, L, K, C).
            labels: Ground truth labels of shape (B, L, K, C).
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            span_mask: Mask for valid spans of shape (B, L, K).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            loss_type: Loss function — 'focal' (default), 'bce', 'dice', 'ce' or 'ce_calibrated'.
            use_span_width_weight: If True, scale positive-span losses by
                w(k) = 1 + log(k+1) where k is the 1-indexed span width.
                Zero inference overhead; applied before final reduction.
            dice_gamma: Self-adjustment exponent for Dice loss. Ignored for focal/bce.
            **kwargs: Additional arguments.

        Returns:
            Scalar loss tensor.
        """
        batch_size = scores.shape[0]
        num_classes = prompts_embedding_mask.shape[-1]

        BS, _L, K, CL = scores.shape

        # Span-width-aware positive weighting: w(k) = 1 + log(k+1), k in [1..K].
        # Applied before flattening so the K axis is still accessible.
        if use_span_width_weight:
            k_idx = torch.arange(1, K + 1, dtype=scores.dtype, device=scores.device)
            width_weight = 1.0 + torch.log(k_idx)  # (K,)
            # Broadcast to (B, L, K, C); boost positives only, leave negatives at 1.0
            w = width_weight.view(1, 1, K, 1)
            # Labels come from the collator as (B, L*K, C); view them as (B, L, K, C).
            label_clamped = labels.view(BS, _L, K, CL).clamp(min=0.0)
            # weight tensor: 1 everywhere, boosted by w where label=1
            pos_boost = 1.0 + (w - 1.0) * label_clamped  # (B, L, K, C)
        else:
            pos_boost = None

        scores = scores.view(BS, -1, CL)
        labels = labels.view(BS, -1, CL)

        if loss_type in CE_LOSS_TYPES:
            return self._ce_loss(
                scores,
                labels,
                class_mask=prompts_embedding_mask.unsqueeze(1),
                row_mask=span_mask.view(BS, -1),
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                loss_type=loss_type,
                pos_weight=None if pos_boost is None else pos_boost.view(BS, -1, CL),
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                **kwargs,
            )

        all_losses = self._loss(
            scores,
            labels,
            alpha,
            gamma,
            prob_margin,
            label_smoothing,
            negatives=negatives,
            masking=masking,
            loss_type=loss_type,
            dice_gamma=dice_gamma,
        )

        if pos_boost is not None:
            all_losses = all_losses * pos_boost.view(BS, -1, CL)

        masked_loss = all_losses.view(batch_size, -1, num_classes) * prompts_embedding_mask.unsqueeze(1)
        all_losses = masked_loss.view(-1, num_classes)

        span_mask = span_mask.view(-1, 1)

        all_losses = all_losses * span_mask.float()

        if reduction == "mean":
            num_valid = span_mask.float().sum()
            loss = all_losses.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=scores.device)
        elif reduction == "sum":
            loss = all_losses.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = all_losses.sum()

        return loss


class StreamingSpanModel(UniEncoderSpanModel):
    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the streaming span model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        if self.token_rep_layer.decoder_hidden_size != config.hidden_size:
            self.token_projection = nn.Linear(self.token_rep_layer.decoder_hidden_size, config.hidden_size)
        self.labels_encoder = StreamingSpanLabelsEncoder(config)
        self.span_rep_layer = SpanRepLayer(
            span_mode=config.span_mode,
            hidden_size=config.hidden_size,
            max_width=config.max_width,
            dropout=config.dropout,
            context_encoder_config=getattr(config, "span_encoder_config", None),
        )

    def _init_token_rep_layer(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> Decoder:
        """Initialize the token representation layer for the streaming span model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        return Decoder(
            config, from_pretrained, cache_dir=cache_dir, use_causal_lm=False, local_files_only=local_files_only
        )

    @staticmethod
    def _merge_cached_words(
        past_word_embeddings: torch.Tensor,
        past_word_mask: torch.Tensor,
        current_word_embeddings: torch.Tensor,
        current_word_mask: torch.Tensor,
        past_word_length: int | torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append each row's valid words into reusable capacity-backed storage.

        ``past_word_length`` may be a scalar for the legacy batch-size-one path
        or a vector for cached streaming batches.  When omitted, valid cached
        words are compacted according to ``past_word_mask`` before appending.
        """
        if past_word_embeddings.dim() != 3 or current_word_embeddings.dim() != 3:
            raise ValueError("Word embeddings must have shape (batch, words, hidden)")
        if past_word_mask.shape != past_word_embeddings.shape[:2]:
            raise ValueError("past_word_mask must match past_word_embeddings")
        if current_word_mask.shape != current_word_embeddings.shape[:2]:
            raise ValueError("current_word_mask must match current_word_embeddings")
        if past_word_embeddings.size(0) != current_word_embeddings.size(0):
            raise ValueError("Cached and current word batches must have the same size")

        batch_size = past_word_embeddings.size(0)
        inferred_lengths = past_word_length is None
        if inferred_lengths:
            past_lengths = past_word_mask.long().sum(dim=1)
        elif isinstance(past_word_length, torch.Tensor):
            past_lengths = past_word_length.to(device=past_word_mask.device, dtype=torch.long).reshape(-1)
        else:
            past_lengths = torch.full(
                (batch_size,),
                int(past_word_length),
                dtype=torch.long,
                device=past_word_mask.device,
            )
        if past_lengths.numel() == 1 and batch_size != 1:
            past_lengths = past_lengths.expand(batch_size)
        if past_lengths.numel() != batch_size:
            raise ValueError("past_word_length must contain one value per batch row")

        current_lengths = current_word_mask.long().sum(dim=1)
        required_lengths = past_lengths + current_lengths
        required = int(required_lengths.max().item()) if batch_size else 0
        capacity = past_word_embeddings.size(1)

        if inferred_lengths:
            # Backward-compatible direct model calls return a compact tensor
            # sized for the padded current word width. Capacity reservation is
            # enabled only when callers supply authoritative cached lengths.
            new_capacity = max(
                required,
                int(past_lengths.max().item()) + current_word_embeddings.size(1),
            )
            merged_embeddings = past_word_embeddings.new_empty(
                past_word_embeddings.size(0),
                new_capacity,
                past_word_embeddings.size(2),
            )
            merged_mask = torch.zeros(
                past_word_mask.size(0),
                new_capacity,
                dtype=torch.bool,
                device=past_word_mask.device,
            )
        elif required > capacity:
            new_capacity = max(required, max(1, capacity) * 2)
            merged_embeddings = past_word_embeddings.new_empty(
                past_word_embeddings.size(0),
                new_capacity,
                past_word_embeddings.size(2),
            )
            merged_mask = torch.zeros(
                past_word_mask.size(0),
                new_capacity,
                dtype=torch.bool,
                device=past_word_mask.device,
            )
            if capacity:
                merged_embeddings[:, :capacity].copy_(past_word_embeddings)
                merged_mask[:, :capacity] = past_word_mask.bool()
        else:
            merged_embeddings = past_word_embeddings
            merged_mask = past_word_mask

        # Older callers may supply a padded cache without authoritative lengths.
        # Compact it once; explicit-length streaming paths preserve the prefix
        # invariant and avoid copying historical words on every append.
        if inferred_lengths:
            past_valid = past_word_mask.bool()
            past_rank = past_valid.long().cumsum(dim=1) - 1
            past_rows = torch.arange(batch_size, device=past_word_mask.device).unsqueeze(1).expand_as(past_valid)
            valid_values = past_word_embeddings[past_valid].clone()
            valid_rows = past_rows[past_valid]
            valid_columns = past_rank[past_valid]
            merged_mask.zero_()
            if valid_values.numel():
                merged_embeddings[valid_rows, valid_columns] = valid_values
                merged_mask[valid_rows, valid_columns] = True

        current_valid = current_word_mask.bool()
        current_rank = current_valid.long().cumsum(dim=1) - 1
        destinations = past_lengths.unsqueeze(1) + current_rank
        current_rows = torch.arange(batch_size, device=current_word_mask.device).unsqueeze(1).expand_as(current_valid)
        if current_valid.any():
            valid_rows = current_rows[current_valid]
            valid_columns = destinations[current_valid]
            merged_embeddings[valid_rows, valid_columns] = current_word_embeddings[current_valid]
            merged_mask[valid_rows, valid_columns] = True
        return merged_embeddings, merged_mask

    def get_representations(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        label_attention_mask: torch.LongTensor | None = None,
        past_key_values: Any | None = None,
        past_word_embeddings: torch.FloatTensor | None = None,
        past_word_mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        words_mask: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> GLiNERRepresentationOutput:
        """Get entity label and word representations from input.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Decoder attention mask. With cached keys this may include
                both cached and current positions.
            label_attention_mask: Mask for the current ``input_ids`` only. If omitted,
                it is derived from the trailing part of ``attention_mask``.
            past_key_values: Past key values for attention layers.
            past_word_embeddings: Unprocessed word representations cached from prior calls.
            past_word_mask: Valid-position mask for ``past_word_embeddings``.
            prompts_embedding: Optional precomputed prompt representations.
            prompts_embedding_mask: Mask for ``prompts_embedding``.
            text_lengths: Length of each text in batch.
            words_mask: Word boundary mask.
            **kwargs: Additional arguments for the encoder.

        Returns:
            Structured prompt, word, and cache representations.
        """
        word_lengths = kwargs.pop("word_lengths", None)
        kwargs.pop("max_num_classes", None)
        past_word_length = kwargs.pop("past_word_length", None)
        label_attention_mask = kwargs.pop("label_mask", label_attention_mask)
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask are required")

        current_seq_length = input_ids.size(1)
        if label_attention_mask is None:
            if attention_mask.size(1) < current_seq_length:
                raise ValueError("attention_mask cannot be shorter than input_ids")
            label_attention_mask = attention_mask[:, -current_seq_length:]
        elif label_attention_mask.shape != input_ids.shape:
            raise ValueError("label_attention_mask must have the same shape as input_ids")

        decoder_kwargs = dict(kwargs)
        decoder_kwargs.setdefault("use_cache", True)
        if past_key_values is not None:
            decoder_kwargs["past_key_values"] = past_key_values
        token_embeds, past_key_values = self.token_rep_layer(
            input_ids,
            attention_mask=attention_mask,
            **decoder_kwargs,
        )
        if hasattr(self, "token_projection"):
            # A pretrained causal backbone may honor its source config's BF16
            # dtype while newly initialized GLiNER projections remain FP32.
            # Cross the module boundary in the receiving layer's dtype.
            token_embeds = token_embeds.to(dtype=self.token_projection.weight.dtype)
            token_embeds = self.token_projection(token_embeds)

        labels_encoder_dtype = next(self.labels_encoder.parameters()).dtype
        if token_embeds.dtype != labels_encoder_dtype:
            token_embeds = token_embeds.to(dtype=labels_encoder_dtype)

        batch_size, _, embed_dim = token_embeds.shape
        max_text_length = text_lengths.max()
        current_words_embedding, current_word_mask = extract_word_embeddings(
            token_embeds,
            words_mask,
            label_attention_mask,
            batch_size,
            max_text_length,
            embed_dim,
            text_lengths,
            getattr(self.config, "subtoken_pooling", "first"),
        )

        use_precomputed = (
            getattr(self.config, "precomputed_prompts_mode", False)
            and getattr(self, "precomputed_prompts", None) is not None
        )
        if use_precomputed:
            prompts_embedding, prompts_embedding_mask = self.lookup_precomputed_prompts(
                batch_size, device=token_embeds.device, rel=False
            )
        elif prompts_embedding is not None:
            if prompts_embedding_mask is None:
                raise ValueError("prompts_embedding_mask is required with prompts_embedding")
        else:
            prompts_embedding, prompts_embedding_mask = self.labels_encoder(
                token_embeds,
                input_ids,
                label_attention_mask,
            )

        if past_word_embeddings is not None:
            if past_word_mask is None:
                raise ValueError("past_word_mask is required with past_word_embeddings")
            if past_word_length is None:
                past_lengths = past_word_mask.long().sum(dim=1)
            elif isinstance(past_word_length, torch.Tensor):
                past_lengths = past_word_length.to(device=current_word_mask.device, dtype=torch.long).reshape(-1)
                if past_lengths.numel() == 1 and batch_size != 1:
                    past_lengths = past_lengths.expand(batch_size)
            else:
                past_lengths = torch.full(
                    (batch_size,),
                    int(past_word_length),
                    dtype=torch.long,
                    device=current_word_mask.device,
                )
            cached_words_embedding, cached_word_mask = self._merge_cached_words(
                past_word_embeddings,
                past_word_mask,
                current_words_embedding,
                current_word_mask,
                past_word_length,
            )
            active_word_lengths = past_lengths + current_word_mask.long().sum(dim=1)
            active_word_length = int(active_word_lengths.max().item())
        else:
            cached_words_embedding = current_words_embedding
            cached_word_mask = current_word_mask
            active_word_length = current_words_embedding.size(1)

        active = slice(0, active_word_length)
        active_words_embedding = cached_words_embedding[:, active]
        active_word_mask = cached_word_mask[:, active]
        words_embedding = active_words_embedding
        if hasattr(self, "rnn"):
            rnn_lengths = word_lengths if past_word_embeddings is None else None
            words_embedding = self.rnn(words_embedding, active_word_mask, lengths=rnn_lengths)

        return GLiNERRepresentationOutput(
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=active_word_mask,
            past_key_values=past_key_values,
            past_word_embeddings=cached_words_embedding,
            past_word_mask=cached_word_mask,
        )

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        label_attention_mask: torch.LongTensor | None = None,
        label_mask: torch.LongTensor | None = None,
        past_key_values: Any | None = None,
        past_word_embeddings: torch.FloatTensor | None = None,
        past_word_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        span_idx: torch.LongTensor | None = None,
        span_mask: torch.LongTensor | None = None,
        labels: torch.FloatTensor | None = None,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> GLiNERStreamingSpanOutput:
        """Forward pass through the span-based model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            label_attention_mask: Mask for current input positions when the decoder
                attention mask also contains cached positions.
            label_mask: Alias for ``label_attention_mask`` used by cache batching helpers.
            past_key_values: Optional reusable decoder KV cache.
            past_word_embeddings: Optional reusable unprocessed word representations.
            past_word_mask: Valid-position mask for cached word representations.
            words_embedding: Backward-compatible alias for ``past_word_embeddings``.
            mask: Backward-compatible alias for ``past_word_mask``.
            prompts_embedding: Pre-computed entity label embeddings of shape (B, C, D).
            prompts_embedding_mask: Mask for prompts of shape (B, C).
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            span_idx: Span indices of shape (B, L*K, 2).
            span_mask: Mask for valid spans of shape (B, L, K).
            labels: Ground truth labels of shape (B, L, K, C).
            return_embeddings: Whether to include span representations in the output.
            **kwargs: Additional arguments.

        Returns:
            Cache-aware streaming span output.
        """
        compact_cached_words = kwargs.get("past_word_length") is not None
        representation_kwargs = {
            key: kwargs[key]
            for key in (
                "position_ids",
                "cache_position",
                "use_cache",
                "word_lengths",
                "past_word_length",
            )
            if key in kwargs
        }

        if past_word_embeddings is None:
            past_word_embeddings = words_embedding
        if past_word_mask is None:
            past_word_mask = mask
        if label_attention_mask is None:
            label_attention_mask = label_mask

        representations = self.get_representations(
            input_ids=input_ids,
            attention_mask=attention_mask,
            label_attention_mask=label_attention_mask,
            past_key_values=past_key_values,
            past_word_embeddings=past_word_embeddings,
            past_word_mask=past_word_mask,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            text_lengths=text_lengths,
            words_mask=words_mask,
            **representation_kwargs,
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        if span_idx is None or span_mask is None:
            raise ValueError("span_idx and span_mask are required")

        batch_size = words_embedding.size(0)
        flat_span_idx = span_idx.view(batch_size, -1, 2)
        flat_span_mask = span_mask.view(batch_size, -1).bool()
        safe_span_idx = flat_span_idx * flat_span_mask.unsqueeze(-1).long()

        span_rep, contextualized_words = self.span_rep_layer(
            words_embedding,
            safe_span_idx,
            word_mask=mask,
            return_words=True,
            compact_words=compact_cached_words,
        )

        cached_prompts_embedding = prompts_embedding
        cached_prompts_mask = prompts_embedding_mask
        target_C = cached_prompts_embedding.size(1)
        if labels is not None:
            target_C = max(target_C, labels.size(-1))

        cached_prompts_embedding, prompts_embedding_mask = self._fit_length(
            cached_prompts_embedding, cached_prompts_mask, target_C
        )

        prompts_embedding = self.prompt_rep_layer(cached_prompts_embedding)
        scores = torch.einsum("BLKD,BCD->BLKC", span_rep, prompts_embedding)

        loss = None
        if labels is not None:
            loss = self.loss(
                scores,
                labels,
                prompts_embedding_mask,
                flat_span_mask,
                **kwargs,
            )

        output = GLiNERStreamingSpanOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=contextualized_words,
            mask=mask,
            span_idx=flat_span_idx,
            span_mask=flat_span_mask,
            span_embeddings=span_rep if return_embeddings else None,
            past_key_values=representations.past_key_values,
            past_word_embeddings=representations.past_word_embeddings,
            past_word_mask=representations.past_word_mask,
            cached_prompts_embedding=cached_prompts_embedding,
            cached_prompts_mask=prompts_embedding_mask,
        )
        return output


class UniEncoderTokenModel(BaseUniEncoderModel):
    """Token-based NER model using uni-encoder architecture.

    This model classifies each word independently as entity type or non-entity.

    Attributes:
        scorer (Scorer): Scoring layer for computing token-label compatibility.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the token-based uni-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.scorer = Scorer(config.hidden_size, config.dropout)

        if getattr(config, "represent_spans", False):
            self.span_rep_layer = SpanRepLayer(
                span_mode=config.span_mode,
                hidden_size=config.hidden_size,
                max_width=getattr(config, "max_width", 12),
                dropout=config.dropout,
                context_encoder_config=getattr(config, "span_encoder_config", None),
            )

    def get_span_representations(
        self, scores, span_idx, span_mask, words_embedding, labels, threshold, words_mask=None, prompts_mask=None
    ):
        if span_idx is None:
            span_idx, span_mask = extract_spans_from_tokens(
                apply_logit_calibration(scores, self.config),
                labels,
                threshold,
                word_mask=words_mask,
                class_mask=prompts_mask,
            )
            span_idx = span_idx * span_mask.unsqueeze(-1).long()

        if getattr(self.config, "represent_spans", False):
            span_rep = self.span_rep_layer(words_embedding, span_idx)
        else:
            span_rep = words_embedding[span_idx[:, :, 0]] + words_embedding[span_idx[:, :, 1]]

            # span_rep = torch.zeros(B, S, D, device=words_embedding.device, dtype=words_embedding.dtype)
            # for b in range(B):
            #     for s in range(S):
            #         if span_mask[b, s]:
            #             start, end = span_idx[b, s]
            #             span_rep[b, s] = words_embedding[b, start:end+1].mean(dim=0)

        return span_rep, span_idx, span_mask

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        labels: torch.FloatTensor | None = None,
        threshold: float | None = 0.5,
        **kwargs: Any,
    ) -> GLiNERBaseOutput:
        """Forward pass through the token-based model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            words_embedding: Pre-computed word embeddings of shape (B, W, D).
            mask: Mask for valid words of shape (B, W).
            span_idx: Tensor containing span start/end indices of shape (B, S, 2),
                where S is the number of spans.
            span_mask: Boolean or integer mask indicating valid spans of shape (B, S).
            span_labels: Ground truth span labels of shape (B, S, C).
            prompts_embedding: Pre-computed entity label embeddings of shape (B, C, D).
            prompts_embedding_mask: Mask for prompts/entities of shape (B, C).
            words_mask: Word boundary mask mapping tokens to words.
            text_lengths: Length of each text sequence before padding, shape (B,).
            labels: Ground truth token-level labels of shape (B, W, C).
            threshold: Confidence threshold used for span selection.
            **kwargs: Additional arguments passed to the encoder or loss functions
                (e.g., ``packing_config``, ``pair_attention_mask``).

        Returns:
            GLiNERBaseOutput containing logits, loss, embeddings, and span-level outputs.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}

        representations = self.get_representations(
            input_ids, attention_mask, text_lengths, words_mask, **encoder_kwargs
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        if labels is not None:
            target_W = labels.shape[1]
            words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

            target_C = prompts_embedding.size(1)
            if labels is not None:
                target_C = max(target_C, labels.size(-2))

            prompts_embedding, prompts_embedding_mask = self._fit_length(
                prompts_embedding, prompts_embedding_mask, target_C
            )

        # Shape: (batch_size, seq_len, num_classes, 3), 3 - start, end, inside
        scores = self.scorer(words_embedding, prompts_embedding, token_mask=mask, label_mask=prompts_embedding_mask)

        if getattr(self.config, "represent_spans", False):
            span_rep, span_idx, span_mask = self.get_span_representations(
                scores,
                span_idx,
                span_mask,
                words_embedding,
                labels,
                threshold,
                words_mask=mask,
                prompts_mask=prompts_embedding_mask,
            )
            span_logits = torch.einsum("BND,BCD->BNC", span_rep, prompts_embedding)
        else:
            span_logits, span_idx, span_mask = None, None, None
        loss = None
        if labels is not None:
            loss = self.loss(scores, labels, prompts_embedding_mask, mask, **kwargs)

            if span_labels is not None:
                span_loss = self.loss(span_logits, span_labels, prompts_embedding_mask, span_mask, **kwargs)
                loss = self.config.token_loss_coef * loss + self.config.span_loss_coef * span_loss

        output = GLiNERBaseOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
            span_idx=span_idx,
            span_logits=span_logits,
            span_mask=span_mask,
        )
        return output

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        word_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute token- or span-level classification loss.

        Args:
            scores: Predicted scores. Shape is (B, W, C, 3) for token-level
                classification (start, end, inside) or (B, N, C) for span-level
                classification, where B is batch size, W is number of words,
                N is number of spans, and C is number of entity types.
            labels: Ground truth labels matching ``scores`` shape.
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            word_mask: Mask for valid tokens or spans of shape (B, W) for
                token-level loss or (B, N) for span-level loss.
            alpha: Alpha parameter for focal loss. If negative, focal weighting
                is disabled.
            gamma: Gamma parameter for focal loss.
            prob_margin: Margin applied to predicted probabilities.
            label_smoothing: Amount of label smoothing applied to targets.
            reduction: Reduction method applied to the final loss. One of
                ``"none"``, ``"mean"``, or ``"sum"``.
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            **kwargs: Additional unused keyword arguments for API compatibility.

        Returns:
            A scalar tensor representing the aggregated loss value.
        """
        if kwargs.get("loss_type") in CE_LOSS_TYPES:
            return self._token_ce_loss(
                scores,
                labels,
                prompts_embedding_mask,
                word_mask,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                **kwargs,
            )

        all_losses = self._loss(
            scores, labels, alpha, gamma, prob_margin, label_smoothing, negatives=negatives, masking=masking
        )

        # Base mask: (B, W/N, C)
        mask = word_mask.unsqueeze(-1) * prompts_embedding_mask.unsqueeze(1)

        # Only add extra dimension for 4D token-level scores (B, W, C, 3)
        if all_losses.dim() == 4:
            mask = mask.unsqueeze(-1)

        all_losses = all_losses * mask

        if reduction == "mean":
            num_valid = mask.float().sum()
            loss = all_losses.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=scores.device)
        elif reduction == "sum":
            loss = all_losses.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = all_losses.sum()
        return loss


class BaseBiEncoderModel(BaseModel):
    """Base class for bi-encoder model architectures.

    Bi-encoder models use separate encoders for text and entity labels,
    allowing independent encoding before fusion.

    Attributes:
        token_rep_layer (BiEncoder): Bi-encoder for text and labels.
        rnn (Optional[LstmSeq2SeqEncoder]): Optional LSTM layer.
        cross_fuser (Optional[CrossFuser]): Optional cross-attention fusion layer.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the bi-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.token_rep_layer = BiEncoder(
            config, from_pretrained, cache_dir=cache_dir, local_files_only=local_files_only
        )

        if self.config.num_rnn_layers:
            self.rnn = LstmSeq2SeqEncoder(config, num_layers=self.config.num_rnn_layers)

        if config.post_fusion_schema:
            self.cross_fuser = CrossFuser(
                self.config.hidden_size,
                self.config.hidden_size,
                num_heads=self._get_num_attention_heads(self.token_rep_layer),
                num_layers=self.config.num_post_fusion_layers,
                dropout=config.dropout,
                schema=config.post_fusion_schema,
            )

    def features_enhancement(
        self,
        text_embeds: torch.Tensor,
        labels_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        labels_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Enhance features using cross-attention fusion.

        Args:
            text_embeds: Text embeddings of shape (B, W, D).
            labels_embeds: Label embeddings of shape (B, C, D).
            text_mask: Mask for text of shape (B, W).
            labels_mask: Mask for labels of shape (B, C).

        Returns:
            Tuple containing:
                - Enhanced text embeddings of shape (B, W, D).
                - Enhanced label embeddings of shape (B, C, D).
        """
        labels_embeds, text_embeds = self.cross_fuser(labels_embeds, text_embeds, labels_mask, text_mask)
        return text_embeds, labels_embeds

    def get_representations(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        labels_embeds: torch.FloatTensor | None = None,
        labels_input_ids: torch.FloatTensor | None = None,
        labels_attention_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        words_mask: torch.LongTensor | None = None,
        labels_gather_indices: torch.LongTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> GLiNERRepresentationOutput:
        """Get entity label and word representations using bi-encoder.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            labels_embeds: Pre-computed label embeddings of shape (C, D).
            labels_input_ids: Label token IDs for encoding.
            labels_attention_mask: Attention mask for labels.
            text_lengths: Length of each text in batch.
            words_mask: Word boundary mask.
            labels_gather_indices: Per-row indices into the shared label embeddings.
            prompts_embedding_mask: Mask for valid labels in each row.
            **kwargs: Additional arguments for the encoder.

        Returns:
            Structured label and word representations.
        """
        word_lengths = kwargs.pop("word_lengths", None)
        kwargs.pop("max_num_classes", None)

        if labels_embeds is not None:
            token_embeds = self.token_rep_layer.encode_text(input_ids, attention_mask, **kwargs)
        else:
            token_embeds, labels_embeds = self.token_rep_layer(
                input_ids, attention_mask, labels_input_ids, labels_attention_mask, **kwargs
            )

        batch_size, _, embed_dim = token_embeds.shape  # batch size, seq length, embed dim
        max_text_length = (
            max(word_lengths) if isinstance(word_lengths, (list, tuple)) and word_lengths else text_lengths.max()
        )

        words_embedding, mask = extract_word_embeddings(
            token_embeds,
            words_mask,
            attention_mask,
            batch_size,
            max_text_length,
            embed_dim,
            text_lengths,
            getattr(self.config, "subtoken_pooling", "first"),
        )

        if labels_gather_indices is not None:
            if labels_embeds.dim() != 2:
                raise ValueError("labels_gather_indices requires 2D shared label embeddings")
            if labels_gather_indices.dim() != 2:
                raise ValueError("labels_gather_indices must have shape (B, C)")
            if labels_gather_indices.shape[0] != batch_size:
                raise ValueError("labels_gather_indices must have one row per input text")

            labels_gather_indices = labels_gather_indices.to(device=labels_embeds.device, dtype=torch.long)
            labels_embeds = labels_embeds[labels_gather_indices]
        elif labels_embeds.dim() == 2:
            labels_embeds = labels_embeds.unsqueeze(0).expand(batch_size, -1, -1)
        elif labels_embeds.dim() == 3:
            if labels_embeds.shape[0] != batch_size:
                raise ValueError("Batched label embeddings must have one row per input text")
        else:
            raise ValueError("labels_embeds must have shape (C, D) or (B, C, D)")

        if prompts_embedding_mask is None:
            labels_mask = torch.ones(labels_embeds.shape[:-1], dtype=attention_mask.dtype, device=labels_embeds.device)
        else:
            if prompts_embedding_mask.shape != labels_embeds.shape[:-1]:
                raise ValueError("prompts_embedding_mask must match the batched label layout")
            labels_mask = prompts_embedding_mask.to(device=labels_embeds.device, dtype=attention_mask.dtype)

        labels_embeds = labels_embeds.to(words_embedding.dtype)
        labels_embeds = labels_embeds * labels_mask.unsqueeze(-1).to(labels_embeds.dtype)

        if hasattr(self, "cross_fuser"):
            words_embedding, labels_embeds = self.features_enhancement(
                words_embedding, labels_embeds, text_mask=mask, labels_mask=labels_mask
            )
            labels_embeds = labels_embeds * labels_mask.unsqueeze(-1).to(labels_embeds.dtype)

        return GLiNERRepresentationOutput(
            prompts_embedding=labels_embeds,
            prompts_embedding_mask=labels_mask,
            words_embedding=words_embedding,
            mask=mask,
        )


class BiEncoderSpanModel(BaseBiEncoderModel):
    """Span-based NER model using bi-encoder architecture.

    Attributes:
        span_rep_layer (SpanRepLayer): Layer for computing span representations.
        prompt_rep_layer (nn.Module): Projection layer for entity label embeddings.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the span-based bi-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.span_rep_layer = SpanRepLayer(
            span_mode=config.span_mode,
            hidden_size=config.hidden_size,
            max_width=config.max_width,
            dropout=config.dropout,
            context_encoder_config=getattr(config, "span_encoder_config", None),
        )

        self.prompt_rep_layer = create_projection_layer(config.hidden_size, config.dropout)

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        labels_embeds: torch.FloatTensor | None = None,
        labels_input_ids: torch.FloatTensor | None = None,
        labels_attention_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        span_idx: torch.LongTensor | None = None,
        span_mask: torch.LongTensor | None = None,
        labels: torch.FloatTensor | None = None,
        labels_gather_indices: torch.LongTensor | None = None,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> GLiNERBaseOutput:
        """Forward pass through the bi-encoder span model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            labels_embeds: Pre-computed label embeddings of shape (C, D).
            labels_input_ids: Label token IDs for encoding.
            labels_attention_mask: Attention mask for labels.
            words_embedding: Pre-computed word embeddings.
            mask: Mask for words.
            prompts_embedding: Pre-computed entity label embeddings.
            prompts_embedding_mask: Mask for prompts.
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            span_idx: Span indices of shape (B, L*K, 2).
            span_mask: Mask for valid spans of shape (B, L, K).
            labels: Ground truth labels of shape (B, L, K, C).
            labels_gather_indices: Per-row indices into the shared label embeddings.
            return_embeddings: Whether to include span representations in the output.
            **kwargs: Additional arguments.

        Returns:
            GLiNERBaseOutput containing logits, loss, and intermediate representations.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}

        representations = self.get_representations(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels_embeds=labels_embeds,
            labels_input_ids=labels_input_ids,
            labels_attention_mask=labels_attention_mask,
            text_lengths=text_lengths,
            words_mask=words_mask,
            labels_gather_indices=labels_gather_indices,
            prompts_embedding_mask=prompts_embedding_mask,
            **encoder_kwargs,
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        target_W = span_idx.size(1) // self.config.max_width
        words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

        span_idx = span_idx * span_mask.unsqueeze(-1)

        target_C = prompts_embedding.size(1)
        if labels is not None:
            target_C = max(target_C, labels.size(-1))

        prompts_embedding, prompts_embedding_mask = self._fit_length(
            prompts_embedding, prompts_embedding_mask, target_C
        )

        prompts_embedding = self.prompt_rep_layer(prompts_embedding)

        use_standard_grid = kwargs.pop("is_standard_span_grid", None)
        if not return_embeddings and self.span_rep_layer.can_score_directly(
            prompts_embedding, words_embedding, span_idx
        ):
            if use_standard_grid is None:
                use_standard_grid = is_standard_span_grid(span_idx, span_mask, self.config.max_width, seq_len=target_W)
            span_rep = None
            scores = self.span_rep_layer.score_spans(
                words_embedding,
                span_idx,
                prompts_embedding,
                span_mask=span_mask,
                is_standard_grid=bool(use_standard_grid),
            )
        else:
            span_rep = self.span_rep_layer(words_embedding, span_idx)
            scores = torch.einsum("BLKD,BCD->BLKC", span_rep, prompts_embedding)

        loss = None
        if labels is not None:
            loss = self.loss(scores, labels, prompts_embedding_mask, span_mask, **kwargs)

        output = GLiNERBaseOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
            span_embeddings=span_rep if return_embeddings else None,
        )
        return output

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        mask_label: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        loss_type: str = "focal",
        dice_gamma: float = 1.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute span classification loss for bi-encoder.

        Args:
            scores: Predicted scores of shape (B, L, K, C).
            labels: Ground truth labels of shape (B, L, K, C).
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            mask_label: Mask for valid spans of shape (B, L, K).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            loss_type: 'focal' (default), 'bce', 'dice', 'ce' or 'ce_calibrated'.
            dice_gamma: Self-adjustment exponent for Dice loss.
            **kwargs: Additional arguments (e.g. ``ce_calib_weight``).

        Returns:
            Scalar loss tensor.
        """
        batch_size = scores.shape[0]
        num_classes = prompts_embedding_mask.shape[-1]

        # Reshape scores and labels to match the expected shape
        BS, _, _, CL = scores.shape

        scores = scores.view(BS, -1, CL)
        labels = labels.view(BS, -1, CL)

        if loss_type in CE_LOSS_TYPES:
            return self._ce_loss(
                scores,
                labels,
                class_mask=prompts_embedding_mask.unsqueeze(1),
                row_mask=mask_label.view(BS, -1),
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                loss_type=loss_type,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                **kwargs,
            )

        all_losses = self._loss(
            scores,
            labels,
            alpha,
            gamma,
            prob_margin,
            label_smoothing=label_smoothing,
            negatives=negatives,
            masking=masking,
            loss_type=loss_type,
            dice_gamma=dice_gamma,
        )

        masked_loss = all_losses.view(batch_size, -1, num_classes) * prompts_embedding_mask.unsqueeze(1)
        all_losses = masked_loss.view(-1, num_classes)

        mask_label = mask_label.view(-1, 1)

        all_losses = all_losses * mask_label.float()

        if reduction == "mean":
            num_valid = mask_label.float().sum()
            loss = all_losses.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=scores.device)
        elif reduction == "sum":
            loss = all_losses.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = all_losses.sum()

        return loss


class BiEncoderTokenModel(BaseBiEncoderModel, UniEncoderTokenModel):
    """Token-based NER model using bi-encoder architecture.

    Attributes:
        scorer (Scorer): Scoring layer for computing token-label compatibility.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the token-based bi-encoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.scorer = Scorer(config.hidden_size, config.dropout)

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        labels_embeds: torch.FloatTensor | None = None,
        labels_input_ids: torch.FloatTensor | None = None,
        labels_attention_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        labels: torch.FloatTensor | None = None,
        threshold: float | None = 0.5,
        labels_gather_indices: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> GLiNERBaseOutput:
        """Forward pass through the bi-encoder token model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            labels_embeds: Pre-computed label embeddings of shape (C, D).
            labels_input_ids: Label token IDs for encoding.
            labels_attention_mask: Attention mask for labels.
            words_embedding: Pre-computed word embeddings.
            mask: Mask for words.
            span_idx: Tensor containing span start/end indices of shape (B, S, 2),
                where S is the number of spans.
            span_mask: Boolean or integer mask indicating valid spans of shape (B, S).
            span_labels: Ground truth span labels of shape (B, S, C).
            prompts_embedding: Pre-computed entity label embeddings.
            prompts_embedding_mask: Mask for prompts.
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            labels: Ground truth labels of shape (B, W, C).
            threshold: float value for filtering spans.
            labels_gather_indices: Per-row indices into the shared label embeddings.
            **kwargs: Additional arguments.

        Returns:
            GLiNERBaseOutput containing logits, loss, and intermediate representations.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}

        representations = self.get_representations(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels_embeds=labels_embeds,
            labels_input_ids=labels_input_ids,
            labels_attention_mask=labels_attention_mask,
            text_lengths=text_lengths,
            words_mask=words_mask,
            labels_gather_indices=labels_gather_indices,
            prompts_embedding_mask=prompts_embedding_mask,
            **encoder_kwargs,
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        if labels is not None:
            target_W = labels.shape[1]
            words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

            target_C = prompts_embedding.size(1)
            if labels is not None:
                target_C = max(target_C, labels.size(-2))

            prompts_embedding, prompts_embedding_mask = self._fit_length(
                prompts_embedding, prompts_embedding_mask, target_C
            )

        scores = self.scorer(words_embedding, prompts_embedding, token_mask=mask, label_mask=prompts_embedding_mask)

        if getattr(self.config, "represent_spans", False):
            span_rep, span_idx, span_mask = self.get_span_representations(
                scores,
                span_idx,
                span_mask,
                words_embedding,
                labels,
                threshold,
                words_mask=mask,
                prompts_mask=prompts_embedding_mask,
            )
            span_logits = torch.einsum("BND,BCD->BNC", span_rep, prompts_embedding)
        else:
            span_logits, span_idx, span_mask = None, None, None

        loss = None
        if labels is not None:
            loss = self.loss(scores, labels, prompts_embedding_mask, mask, **kwargs)

            if span_labels is not None:
                span_loss = self.loss(span_logits, span_labels, prompts_embedding_mask, span_mask, **kwargs)
                loss = self.config.token_loss_coef * loss + self.config.span_loss_coef * span_loss

        output = GLiNERBaseOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
            span_idx=span_idx,
            span_logits=span_logits,
            span_mask=span_mask,
        )
        return output


class UniEncoderSpanDecoderModel(UniEncoderSpanModel):
    """Span-based model with decoder for generating entity type labels.

    This model extends the span-based approach by adding a decoder that can
    generate entity type labels as sequences, enabling more flexible entity typing.

    Attributes:
        decoder (Decoder): Decoder module for label generation.
        _enc2dec_proj (Optional[nn.Module]): Projection layer if encoder and decoder
            dimensions differ.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the span-decoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.decoder = self._init_decoder(config, from_pretrained, cache_dir, local_files_only=local_files_only)

    def _init_decoder(self, config, from_pretrained, cache_dir, local_files_only=False) -> Decoder:
        decoder = Decoder(config, from_pretrained, cache_dir=cache_dir, local_files_only=local_files_only)
        if self.config.hidden_size != decoder.decoder_hidden_size:
            self._enc2dec_proj = create_projection_layer(
                self.config.hidden_size,
                self.config.dropout,
                decoder.decoder_hidden_size,
            )
        return decoder

    def select_decoder_embedding(
        self,
        representations: torch.FloatTensor,
        rep_mask: torch.LongTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select and pack valid representations for decoder input.

        Keeps only representations where mask == 1 and optionally projects them
        to the decoder hidden size.

        Args:
            representations: Tensor of shape (B, N, D) containing embeddings.
            rep_mask: Tensor of shape (B, N) where 1 indicates valid position.

        Returns:
            Tuple containing:
                - target_rep: FloatTensor of shape (B, M, D) with kept representations.
                - target_mask: LongTensor of shape (B, M) with 1 for valid, 0 for pad.
                - sel_idx: LongTensor of shape (B, M) with original column indices
                  (-1 for padding positions).
        """
        B, _, D = representations.shape
        lengths = rep_mask.sum(dim=-1)

        # ``N`` is every candidate span (words * max_width), and the decoder input is
        # allocated per kept row, so padding to ``N`` costs gigabytes per batch. Trimming
        # to the longest row is worth the one GPU→CPU sync it takes.
        max_len = int(lengths.max().item())

        target_rep = representations.new_zeros(B, max_len, D)
        target_mask = rep_mask.new_zeros(B, max_len)
        sel_idx = rep_mask.new_full((B, max_len), -1)

        keep = rep_mask.bool()
        new_col_idx = (rep_mask.cumsum(dim=1) - 1)[keep]
        batch_idx, old_col_idx = torch.where(keep)

        target_rep[batch_idx, new_col_idx] = representations[batch_idx, old_col_idx]
        target_mask[batch_idx, new_col_idx] = 1
        sel_idx[batch_idx, new_col_idx] = old_col_idx

        return target_rep, target_mask, sel_idx

    def get_raw_decoder_inputs(
        self, representations: torch.Tensor, rep_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract valid span tokens for decoder input.

        Args:
            representations: Span representations of shape (B, S, T, D).
            rep_mask: Mask of shape (B, S, T).

        Returns:
            Tuple containing:
                - span_tokens: Valid span tokens of shape (M, T, D).
                - span_tokens_mask: Mask for span tokens of shape (M, T).
        """
        B, S, T, D = representations.shape
        BN = B * S
        valid_spans = rep_mask.any(-1)
        keep_mask = valid_spans.view(-1)

        if not keep_mask.any():
            empty = representations.new_empty(0, 0, D)
            return empty, representations.new_empty(0, 0, dtype=rep_mask.dtype)

        keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(1)

        span_tokens = representations.view(BN, T, D)[keep_idx]
        span_tokens_mask = rep_mask.view(BN, T)[keep_idx]
        return span_tokens, span_tokens_mask

    def decode_labels(
        self,
        decoder_embedding: torch.FloatTensor | None = None,
        decoder_embedding_mask: torch.LongTensor | None = None,
        decoder_labels_ids: torch.FloatTensor | None = None,
        decoder_labels_mask: torch.LongTensor | None = None,
        decoder_labels: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode labels using the decoder in teacher forcing mode.

        Args:
            decoder_embedding: Span token embeddings of shape (B, N, T, D).
            decoder_embedding_mask: Mask for span tokens of shape (B, N, T).
            decoder_labels_ids: Label token IDs of shape (M, L).
            decoder_labels_mask: Mask for labels of shape (M, L).
            decoder_labels: Ground truth labels for loss computation of shape (M, L).
            **kwargs: Additional arguments.

        Returns:
            Tuple containing:
                - loss: Cross-entropy loss scalar.
                - decoder_outputs: Decoder logits of shape (M, S+L-1, V).
        """
        span_tokens, span_tokens_mask = self.get_raw_decoder_inputs(decoder_embedding, decoder_embedding_mask)

        label_embeds = self.decoder.ids_to_embeds(decoder_labels_ids)

        decoder_inputs = torch.cat([span_tokens, label_embeds[:, :-1, :]], dim=1)

        attn_inputs = torch.cat([span_tokens_mask.to(decoder_labels_mask.dtype), decoder_labels_mask[:, :-1]], dim=1)

        decoder_outputs, _ = self.decoder(inputs_embeds=decoder_inputs, attention_mask=attn_inputs)

        blank_for_spans = torch.full(
            (decoder_labels.size(0), span_tokens.size(1)),
            -100,
            dtype=decoder_labels.dtype,
            device=decoder_labels.device,
        )

        targets = torch.cat([blank_for_spans, decoder_labels], dim=1)

        loss = cross_entropy_loss(decoder_outputs, targets[:, 1:])

        return (loss, decoder_outputs)

    def generate_labels(
        self,
        decoder_embedding: torch.FloatTensor | None = None,
        decoder_embedding_mask: torch.LongTensor | None = None,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        temperature: float = 1.0,
        do_sample: bool = False,
        num_return_sequences: int = 1,
        labels_trie: Any | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Generate entity type labels from decoder embeddings.

        Args:
            decoder_embedding: Span token embeddings of shape (B, N, D).
            decoder_embedding_mask: Mask for span tokens of shape (B, N).
            max_new_tokens: Maximum number of tokens to generate.
            eos_token_id: End-of-sequence token ID.
            pad_token_id: Padding token ID.
            temperature: Sampling temperature.
            do_sample: Whether to use sampling instead of greedy decoding.
            num_return_sequences: Number of sequences to generate per input.
            labels_trie: Optional trie for constrained decoding.
            **kwargs: Additional generation arguments.

        Returns:
            Generated token IDs of shape (M, L), or (0, 0) if no span is selected.
        """
        span_tokens, span_tokens_mask = self.get_raw_decoder_inputs(decoder_embedding, decoder_embedding_mask)
        if span_tokens.size(0) == 0:
            return torch.empty(0, 0, dtype=torch.long, device=span_tokens.device)

        # Spans are left-padded to the longest one, so the decoder needs the mask to
        # ignore the padding.
        results = self.decoder.generate_from_embeds(
            span_tokens,
            attention_mask=span_tokens_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            temperature=temperature,
            do_sample=do_sample,
            num_return_sequences=num_return_sequences,
            labels_trie=labels_trie,
            **kwargs,
        )
        return results

    def select_span_decoder_embedding(
        self,
        prompts_embedding: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        span_rep: torch.Tensor,
        span_scores: torch.Tensor,
        span_mask: torch.Tensor,
        decoder_text_embeds: torch.Tensor | None = None,
        decoder_words_mask: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        threshold: float = 0.5,
        top_k: int | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_labels_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Select span embeddings for decoder input based on predictions or labels.

        This method selects which spans to provide to the decoder, either based on
        ground truth labels (during training) or model predictions (during inference).
        It can operate in two modes:
        1. "prompt" mode: Uses entity type embeddings as decoder input.
        2. "span" mode: Uses contextualized tokens within each span as decoder input.

        Args:
            prompts_embedding: Entity type embeddings of shape (B, C, D).
            prompts_embedding_mask: Mask for prompts of shape (B, C).
            span_rep: Span representations of shape (B, L, K, D).
            span_scores: Span classification scores of shape (B, L, K, C).
            span_mask: Mask for valid spans of shape (B, L, K).
            decoder_text_embeds: Text embeddings for span mode of shape (B, T, D).
            decoder_words_mask: Word position mask of shape (B, T).
            span_labels: Ground truth labels of shape (B, L, K, C).
            threshold: Confidence threshold for selecting spans.
            top_k: Optional limit on number of spans to select.
            decoder_input_ids: Debugging parameter for input IDs.
            decoder_labels_ids: Debugging parameter for label IDs.

        Returns:
            Tuple containing:
                - span_rep_kept: Selected span embeddings for decoder of shape (B, S, T, D)
                  or None if no valid spans.
                - span_msk: Mask for selected spans of shape (B, S, T) or None.
                - span_sel_idx: Original indices of selected spans of shape (B, S) or None.
        """
        if self.config.decoder_mode == "prompt":
            return self.select_decoder_embedding(prompts_embedding, prompts_embedding_mask)[:3]

        B, L, K, D = span_rep.shape
        flat_rep = span_rep.view(B, L * K, D)
        flat_mask = span_mask.view(B, L * K)

        if span_labels is not None:
            flat_prob = span_labels.max(-1).values.view(B, L * K)
            keep = (flat_prob == 1) & flat_mask.bool()
        else:
            flat_prob = calibrated_sigmoid(span_scores, self.config).max(-1).values.view(B, L * K)
            keep = (flat_prob > threshold) & flat_mask.bool()

        if top_k:
            sel_scores = flat_prob.masked_fill(~keep, -1.0)
            top_idx = sel_scores.topk(k=min(top_k, sel_scores.size(1)), dim=1).indices
            keep.zero_()
            keep.scatter_(1, top_idx, True)

        span_rep_kept, span_msk, span_sel_idx = self.select_decoder_embedding(flat_rep, keep.long())

        if hasattr(self, "_enc2dec_proj"):
            span_rep_kept = self._enc2dec_proj(span_rep_kept)
        span_rep_kept = span_rep_kept.unsqueeze(2)
        span_msk = span_msk.unsqueeze(-1)

        if decoder_text_embeds is None or decoder_words_mask is None:
            return span_rep_kept, span_msk.unsqueeze(-1), span_sel_idx

        if span_rep_kept.numel() == 0:
            return None, None, None

        decoder_text_embeds = decoder_text_embeds.to(dtype=span_rep_kept.dtype)

        S = span_rep_kept.shape[1]
        dec_D = span_rep_kept.shape[-1]
        span_start = span_sel_idx // self.config.max_width + 1
        span_end = span_sel_idx % self.config.max_width + span_start

        token_in_span = (decoder_words_mask.unsqueeze(1) >= span_start.unsqueeze(-1)) & (
            decoder_words_mask.unsqueeze(1) <= span_end.unsqueeze(-1)
        )

        # Padding slots have ``sel_idx == -1``, which maps to a bogus word range that can
        # cover every padding token of the text and inflate ``max_tokens``.
        token_in_span = token_in_span & span_msk.bool()

        tokens_per_span = token_in_span.sum(-1)
        max_tokens = int(tokens_per_span.max())

        span_rep_new = span_rep_kept.new_zeros(B, S, max_tokens + 1, dec_D)
        span_rep_mask = torch.zeros(B, S, max_tokens + 1, dtype=torch.bool, device=decoder_text_embeds.device)

        left_offset = (max_tokens + 1 - tokens_per_span).clamp(min=0)
        pos_in_span = (token_in_span.cumsum(-1) - 1).masked_fill(~token_in_span, 0)
        pos_in_span = pos_in_span + left_offset.unsqueeze(-1)

        b_idx, s_idx, tok_idx = torch.where(token_in_span)
        span_rep_new[b_idx, s_idx, pos_in_span[b_idx, s_idx, tok_idx]] = decoder_text_embeds[b_idx, tok_idx]
        span_rep_mask[b_idx, s_idx, pos_in_span[b_idx, s_idx, tok_idx]] = True
        kept_pos = (left_offset - 1).clamp(min=0)

        b_flat = torch.arange(B, device=decoder_text_embeds.device).view(-1, 1).expand(B, S).reshape(-1)
        s_flat = torch.arange(S, device=decoder_text_embeds.device).view(1, -1).expand(B, S).reshape(-1)
        t_flat = kept_pos.reshape(-1)

        span_rep_new[b_flat, s_flat, t_flat] = span_rep_kept.reshape(-1, dec_D)
        span_rep_mask[b_flat, s_flat, t_flat] = True
        span_rep_mask = span_rep_mask & span_msk.bool()
        return span_rep_new, span_rep_mask, span_sel_idx

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        decoder_input_ids: torch.FloatTensor | None = None,
        decoder_attention_mask: torch.LongTensor | None = None,
        decoder_labels_ids: torch.FloatTensor | None = None,
        decoder_labels_mask: torch.LongTensor | None = None,
        decoder_words_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        span_idx: torch.LongTensor | None = None,
        span_mask: torch.LongTensor | None = None,
        labels: torch.FloatTensor | None = None,
        decoder_labels: torch.FloatTensor | None = None,
        threshold: float | None = 0.5,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> GLiNERDecoderOutput:
        """Forward pass through the span-decoder model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            decoder_input_ids: Decoder input IDs for span mode.
            decoder_attention_mask: Decoder attention mask.
            decoder_labels_ids: Label token IDs for decoding of shape (M, L).
            decoder_labels_mask: Mask for decoder labels of shape (M, L).
            decoder_words_mask: Word position mask for span mode.
            words_embedding: Pre-computed word embeddings.
            mask: Mask for words.
            prompts_embedding: Pre-computed entity type embeddings.
            prompts_embedding_mask: Mask for prompts.
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            span_idx: Span indices of shape (B, L*K, 2).
            span_mask: Mask for valid spans of shape (B, L, K).
            labels: Ground truth span labels of shape (B, L, K, C).
            decoder_labels: Ground truth decoder labels of shape (M, L).
            threshold: Confidence threshold for span selection.
            return_embeddings: Whether to include span representations in the output.
            **kwargs: Additional arguments.

        Returns:
            GLiNERDecoderOutput containing logits, losses, and decoder information.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}

        representations = self.get_representations(
            input_ids, attention_mask, text_lengths, words_mask, **encoder_kwargs
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        target_W = span_idx.size(1) // self.config.max_width
        words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

        span_idx = span_idx * span_mask.unsqueeze(-1)

        target_C = prompts_embedding.size(1)
        if labels is not None:
            target_C = max(target_C, labels.size(-1))

        prompts_embedding, prompts_embedding_mask = self._fit_length(
            prompts_embedding, prompts_embedding_mask, target_C
        )

        prompts_embedding = self.prompt_rep_layer(prompts_embedding)

        use_standard_grid = kwargs.pop("is_standard_span_grid", None)
        if (
            not return_embeddings
            and not hasattr(self, "decoder")
            and self.span_rep_layer.can_score_directly(prompts_embedding, words_embedding, span_idx)
        ):
            if use_standard_grid is None:
                use_standard_grid = is_standard_span_grid(span_idx, span_mask, self.config.max_width, seq_len=target_W)
            span_rep = None
            scores = self.span_rep_layer.score_spans(
                words_embedding,
                span_idx,
                prompts_embedding,
                span_mask=span_mask,
                is_standard_grid=bool(use_standard_grid),
            )
        else:
            span_rep = self.span_rep_layer(words_embedding, span_idx)
            scores = torch.einsum("BLKD,BCD->BLKC", span_rep, prompts_embedding)

        decoder_embedding = decoder_mask = decoder_loss = decoder_span_idx = None
        if hasattr(self, "decoder"):
            if self.config.decoder_mode == "span":
                decoder_text_embeds = self.decoder.ids_to_embeds(decoder_input_ids)
            else:
                decoder_text_embeds = None

            decoder_embedding, decoder_mask, decoder_span_idx = self.select_span_decoder_embedding(
                prompts_embedding,
                prompts_embedding_mask,
                span_rep,
                scores,
                span_mask,
                decoder_text_embeds=decoder_text_embeds,
                decoder_words_mask=decoder_words_mask,
                span_labels=labels,
                threshold=threshold,
                decoder_input_ids=decoder_input_ids,
                decoder_labels_ids=decoder_labels_ids,
            )

            if decoder_labels is not None:
                decoder_loss, _ = self.decode_labels(
                    decoder_embedding, decoder_mask, decoder_labels_ids, decoder_labels_mask, decoder_labels
                )

        loss = None
        if labels is not None:
            loss = self.loss(scores, labels, prompts_embedding_mask, span_mask, decoder_loss=decoder_loss, **kwargs)

        output = GLiNERDecoderOutput(
            logits=scores,
            loss=loss,
            decoder_loss=decoder_loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            decoder_embedding=decoder_embedding,
            decoder_embedding_mask=decoder_mask,
            decoder_span_idx=decoder_span_idx,
            words_embedding=words_embedding,
            mask=mask,
            span_embeddings=span_rep if return_embeddings else None,
        )
        return output

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        mask_label: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        decoder_loss: torch.Tensor | None = None,
        loss_type: str = "focal",
        dice_gamma: float = 1.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute combined loss for span classification and decoder.

        Args:
            scores: Predicted span scores of shape (B, L, K, C).
            labels: Ground truth span labels of shape (B, L, K, C).
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            mask_label: Mask for valid spans of shape (B, L, K).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            decoder_loss: Optional decoder loss to combine with span loss.
            loss_type: 'focal' (default), 'bce', 'dice', 'ce' or 'ce_calibrated'.
            dice_gamma: Self-adjustment exponent for Dice loss.
            **kwargs: Additional arguments (e.g. ``ce_calib_weight``).

        Returns:
            Scalar combined loss tensor.
        """
        batch_size = scores.shape[0]
        num_classes = prompts_embedding_mask.shape[-1]

        BS, _, _, CL = scores.shape

        scores = scores.view(BS, -1, CL)
        labels = labels.view(BS, -1, CL)

        if loss_type in CE_LOSS_TYPES:
            loss = self._ce_loss(
                scores,
                labels,
                class_mask=prompts_embedding_mask.unsqueeze(1),
                row_mask=mask_label.view(BS, -1),
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                loss_type=loss_type,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                **kwargs,
            )
            if decoder_loss is not None:
                loss = decoder_loss * self.config.decoder_loss_coef + loss * self.config.span_loss_coef
            return loss

        all_losses = self._loss(
            scores,
            labels,
            alpha,
            gamma,
            prob_margin,
            label_smoothing=label_smoothing,
            negatives=negatives,
            masking=masking,
            loss_type=loss_type,
            dice_gamma=dice_gamma,
        )

        masked_loss = all_losses.view(batch_size, -1, num_classes) * prompts_embedding_mask.unsqueeze(1)
        all_losses = masked_loss.view(-1, num_classes)

        mask_label = mask_label.view(-1, 1)

        all_losses = all_losses * mask_label.float()

        if reduction == "mean":
            num_valid = mask_label.float().sum()
            loss = all_losses.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=scores.device)
        elif reduction == "sum":
            loss = all_losses.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = all_losses.sum()

        if decoder_loss is not None:
            loss = decoder_loss * self.config.decoder_loss_coef + loss * self.config.span_loss_coef

        return loss


class UniEncoderTokenDecoderModel(UniEncoderTokenModel, UniEncoderSpanDecoderModel):
    """Token-based NER model with encoder-decoder architecture.

    This model combines token-level BIO-style classification with a decoder
    that generates entity type labels autoregressively, enabling more flexible
    prediction strategies for token-level NER tasks.

    Inherits from:
        - UniEncoderTokenModel: Token-level BIO tagging for entities
        - UniEncoderSpanDecoderModel: Encoder-decoder architecture and decoder utilities

    Attributes:
        scorer (Scorer): Scoring layer for computing token-label compatibility.
        decoder (Decoder): Decoder module for label generation.
        span_rep_layer (SpanRepLayer): Layer for computing span representations (if represent_spans=True).
        _enc2dec_proj (Optional[nn.Module]): Projection layer if encoder and decoder
            dimensions differ.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the token-level encoder-decoder model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        # Cooperative MRO initializes both the token scorer and decoder.
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)

    def select_token_decoder_embedding(
        self,
        prompts_embedding: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        span_logits: torch.Tensor | None = None,
        span_rep: torch.Tensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        decoder_text_embeds: torch.Tensor | None = None,
        decoder_words_mask: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Select entity embeddings for decoder input based on token predictions or labels.

        This method extracts entity spans from token-level predictions and prepares
        their representations for the decoder. It can operate in two modes:
        1. "prompt" mode: Uses entity type embeddings as decoder input.
        2. "span" mode: Uses contextualized tokens within each detected span as decoder input.

        Args:
            prompts_embedding: Entity type embeddings of shape (B, C, D).
            prompts_embedding_mask: Mask for prompts of shape (B, C).
            words_embedding: Word-level embeddings of shape (B, W, D).
            token_scores: Token classification scores of shape (B, W, C, 3).
            word_mask: Mask for valid words of shape (B, W).
            span_logits: Span-level classification logits of shape (B, S, C),
            span_rep: Span representations (B, S, D).
            span_idx: Pre-computed span indices of shape (B, S, 2).
            span_labels: Ground truth span labels of shape (B, S, C)
            span_mask: Pre-computed span mask of shape (B, S).
            decoder_text_embeds: Text embeddings for span mode of shape (B, T, D).
            decoder_words_mask: Word position mask of shape (B, T).
            labels: Ground truth token-level labels of shape (B, W, C, 3).
            threshold: Confidence threshold for selecting spans.
            top_k: Optional limit on number of spans to select.

        Returns:
            Tuple containing:
                - span_rep_kept: Selected span embeddings for decoder of shape (B, S, T, D)
                  or None if no valid spans.
                - span_msk: Mask for selected spans of shape (B, S, T) or None.
                - span_sel_idx: Original indices of selected spans of shape (B, S) or None.
        """
        if self.config.decoder_mode == "prompt":
            return self.select_decoder_embedding(prompts_embedding, prompts_embedding_mask)[:3]

        span_scores = calibrated_sigmoid(span_logits, self.config)

        # Flatten span representations for selection
        B = span_rep.size(0)

        if span_labels is not None:
            # During training: select spans where any class is positive (label == 1)
            span_prob = span_labels.max(-1).values  # (B, S)
            keep = (span_prob == 1) & span_mask.bool()
        else:
            # During inference: use predicted scores
            span_scores = calibrated_sigmoid(span_logits, self.config).max(-1).values  # (B, S)
            keep = (span_scores > 0.5) & span_mask.bool()

        if top_k:
            sel_scores = span_scores.masked_fill(~keep, -1.0)
            top_idx = sel_scores.topk(k=min(top_k, sel_scores.size(1)), dim=1).indices
            keep.zero_()
            keep.scatter_(1, top_idx, True)

        # Pack valid spans
        span_rep_kept, span_msk, span_sel_idx = self.select_decoder_embedding(span_rep, keep.long())

        if hasattr(self, "_enc2dec_proj"):
            span_rep_kept = self._enc2dec_proj(span_rep_kept)

        span_rep_kept = span_rep_kept.unsqueeze(2)
        span_msk = span_msk.unsqueeze(-1)

        if decoder_text_embeds is None or decoder_words_mask is None:
            return span_rep_kept, span_msk, span_sel_idx

        if span_rep_kept.numel() == 0:
            return None, None, None

        decoder_text_embeds = decoder_text_embeds.to(dtype=span_rep_kept.dtype)

        # Build span representations with context tokens
        S_kept = span_rep_kept.shape[1]
        dec_D = span_rep_kept.shape[-1]

        # Get actual span boundaries from selected indices
        batch_indices = torch.arange(B, device=span_idx.device).unsqueeze(1).expand(B, S_kept)
        selected_spans = span_idx[batch_indices, span_sel_idx]  # (B, S_kept, 2)

        span_start = selected_spans[:, :, 0]  # (B, S_kept)
        span_end = selected_spans[:, :, 1]  # (B, S_kept)

        # Determine which decoder tokens belong to each span
        token_in_span = (decoder_words_mask.unsqueeze(1) >= span_start.unsqueeze(-1)) & (
            decoder_words_mask.unsqueeze(1) <= span_end.unsqueeze(-1)
        )

        # Padding slots have ``sel_idx == -1``, which maps to a bogus word range that can
        # cover every padding token of the text and inflate ``max_tokens``.
        token_in_span = token_in_span & span_msk.bool()

        tokens_per_span = token_in_span.sum(-1)
        max_tokens = int(tokens_per_span.max())

        span_rep_new = span_rep_kept.new_zeros(B, S_kept, max_tokens + 1, dec_D)
        span_rep_mask = torch.zeros(B, S_kept, max_tokens + 1, dtype=torch.bool, device=decoder_text_embeds.device)

        left_offset = (max_tokens + 1 - tokens_per_span).clamp(min=0)
        pos_in_span = (token_in_span.cumsum(-1) - 1).masked_fill(~token_in_span, 0)
        pos_in_span = pos_in_span + left_offset.unsqueeze(-1)

        b_idx, s_idx, tok_idx = torch.where(token_in_span)
        span_rep_new[b_idx, s_idx, pos_in_span[b_idx, s_idx, tok_idx]] = decoder_text_embeds[b_idx, tok_idx]
        span_rep_mask[b_idx, s_idx, pos_in_span[b_idx, s_idx, tok_idx]] = True

        kept_pos = (left_offset - 1).clamp(min=0)

        b_flat = torch.arange(B, device=decoder_text_embeds.device).view(-1, 1).expand(B, S_kept).reshape(-1)
        s_flat = torch.arange(S_kept, device=decoder_text_embeds.device).view(1, -1).expand(B, S_kept).reshape(-1)
        t_flat = kept_pos.reshape(-1)

        span_rep_new[b_flat, s_flat, t_flat] = span_rep_kept.reshape(-1, dec_D)
        span_rep_mask[b_flat, s_flat, t_flat] = True
        span_rep_mask = span_rep_mask & span_msk.bool()

        return span_rep_new, span_rep_mask, span_sel_idx

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        decoder_input_ids: torch.FloatTensor | None = None,
        decoder_attention_mask: torch.LongTensor | None = None,
        decoder_labels_ids: torch.FloatTensor | None = None,
        decoder_labels_mask: torch.LongTensor | None = None,
        decoder_words_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        labels: torch.FloatTensor | None = None,
        decoder_labels: torch.FloatTensor | None = None,
        threshold: float | None = 0.5,
        **kwargs: Any,
    ) -> GLiNERDecoderOutput:
        """Forward pass through the token-level encoder-decoder model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            decoder_input_ids: Decoder input IDs for span mode.
            decoder_attention_mask: Decoder attention mask.
            decoder_labels_ids: Label token IDs for decoding of shape (M, L).
            decoder_labels_mask: Mask for decoder labels of shape (M, L).
            decoder_words_mask: Word position mask for span mode.
            words_embedding: Pre-computed word embeddings.
            mask: Mask for words.
            span_idx: Pre-computed span indices of shape (B, S, 2).
            span_mask: Pre-computed span mask of shape (B, S).
            span_labels: Ground truth span labels of shape (B, S, C).
            prompts_embedding: Pre-computed entity type embeddings.
            prompts_embedding_mask: Mask for prompts.
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            labels: Ground truth token-level labels of shape (B, W, C, 3).
            decoder_labels: Ground truth decoder labels of shape (M, L).
            threshold: Confidence threshold for span selection.
            **kwargs: Additional arguments.

        Returns:
            GLiNERDecoderOutput containing logits, losses, and decoder information.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}

        representations = self.get_representations(
            input_ids, attention_mask, text_lengths, words_mask, **encoder_kwargs
        )
        prompts_embedding = representations.prompts_embedding
        prompts_embedding_mask = representations.prompts_embedding_mask
        words_embedding = representations.words_embedding
        mask = representations.mask

        if labels is not None:
            target_W = labels.shape[1]
            words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

            target_C = prompts_embedding.size(1)
            target_C = max(target_C, labels.size(-2))

            prompts_embedding, prompts_embedding_mask = self._fit_length(
                prompts_embedding, prompts_embedding_mask, target_C
            )

        # Token-level classification: (B, W, C, 3)
        scores = self.scorer(words_embedding, prompts_embedding, token_mask=mask, label_mask=prompts_embedding_mask)

        # Get span representations and logits if represent_spans is enabled
        span_rep, span_idx, span_mask = self.get_span_representations(
            scores,
            span_idx,
            span_mask,
            words_embedding,
            labels,
            threshold,
            words_mask=mask,
            prompts_mask=prompts_embedding_mask,
        )
        span_logits = torch.einsum("BND,BCD->BNC", span_rep, prompts_embedding)

        # Decoder processing
        decoder_embedding = decoder_mask = decoder_loss = decoder_span_idx = None
        if hasattr(self, "decoder"):
            if self.config.decoder_mode == "span":
                decoder_text_embeds = self.decoder.ids_to_embeds(decoder_input_ids)
            else:
                decoder_text_embeds = None

            decoder_embedding, decoder_mask, decoder_span_idx = self.select_token_decoder_embedding(
                prompts_embedding,
                prompts_embedding_mask,
                span_logits=span_logits,
                span_rep=span_rep,
                span_idx=span_idx,
                span_mask=span_mask,
                span_labels=span_labels,
                decoder_text_embeds=decoder_text_embeds,
                decoder_words_mask=decoder_words_mask,
            )

            if decoder_labels is not None:
                decoder_loss, _ = self.decode_labels(
                    decoder_embedding, decoder_mask, decoder_labels_ids, decoder_labels_mask, decoder_labels
                )

        # Compute loss
        loss = None
        if labels is not None:
            loss = self.loss(
                scores,
                labels,
                prompts_embedding_mask,
                mask,
                span_logits=span_logits,
                span_labels=span_labels,
                span_mask=span_mask,
                decoder_loss=decoder_loss,
                **kwargs,
            )

        output = GLiNERDecoderOutput(
            logits=scores,
            loss=loss,
            decoder_loss=decoder_loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            decoder_embedding=decoder_embedding,
            decoder_embedding_mask=decoder_mask,
            decoder_span_idx=decoder_span_idx,
            words_embedding=words_embedding,
            mask=mask,
            span_idx=span_idx,
            span_logits=span_logits,
            span_mask=span_mask,
        )
        return output

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        word_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        span_logits: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        decoder_loss: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute combined loss for token classification, spans, and decoder.

        Args:
            scores: Predicted token scores of shape (B, W, C, 3).
            labels: Ground truth token labels of shape (B, W, C, 3).
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            word_mask: Mask for valid words of shape (B, W).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            span_logits: Optional span logits of shape (B, S, C).
            span_labels: Optional span labels of shape (B, S, C).
            span_mask: Optional span mask of shape (B, S).
            decoder_loss: Optional decoder loss to combine.
            **kwargs: Additional arguments.

        Returns:
            Scalar combined loss tensor.
        """
        # Token-level loss (use parent's loss function)
        token_loss = UniEncoderTokenModel.loss(
            self,
            scores,
            labels,
            prompts_embedding_mask,
            word_mask,
            alpha,
            gamma,
            prob_margin,
            label_smoothing,
            reduction,
            negatives,
            **kwargs,
        )

        # Combine with span loss if available
        if span_logits is not None and span_labels is not None and span_mask is not None:
            span_loss = UniEncoderTokenModel.loss(
                self,
                span_logits,
                span_labels,
                prompts_embedding_mask,
                span_mask,
                alpha,
                gamma,
                prob_margin,
                label_smoothing,
                reduction,
                negatives,
                **kwargs,
            )
            token_loss = self.config.token_loss_coef * token_loss + self.config.span_loss_coef * span_loss

        # Combine with decoder loss if available
        if decoder_loss is not None:
            total_loss = decoder_loss * self.config.decoder_loss_coef + token_loss * getattr(
                self.config, "token_loss_coef", 1.0
            )
            return total_loss

        return token_loss


class UniEncoderSpanRelexModel(UniEncoderSpanModel):
    """Span-based NER model with relation extraction capabilities.

    This model extends span-based NER to also extract relations between
    identified entities, predicting both entity types and relation types
    in a joint model.

    Attributes:
        relations_rep_layer (Optional[RelationsRepLayer]): Layer for computing
            pairwise entity relations (adjacency matrix).
        triples_score_layer (Optional[TriplesScoreLayer]): Layer for scoring
            (head, relation, tail) triples.
        pair_rep_layer (Optional[nn.Module]): Alternative layer for relation
            scoring via concatenation.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the span-based relation extraction model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)

        if config.relations_layer is not None:
            if config.relations_layer != "none":
                self.relations_rep_layer = RelationsRepLayer(
                    in_dim=config.hidden_size, relation_mode=config.relations_layer
                )

            if config.triples_layer is not None:
                self.triples_score_layer = TriplesScoreLayer(config.triples_layer)
            else:
                self.pair_rep_layer = create_projection_layer(
                    config.hidden_size * 2, config.dropout, config.hidden_size
                )

    def select_span_target_embedding(
        self,
        span_rep: torch.FloatTensor,
        span_scores: torch.FloatTensor,
        span_mask: torch.LongTensor,
        span_labels: torch.FloatTensor | None = None,
        threshold: float = 0.5,
        top_k: int | None = None,
        span_idx: torch.LongTensor | None = None,
        class_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Select entity spans for relation extraction.

        Filters spans based on entity classification scores or ground truth labels,
        keeping only high-confidence or positive entity spans for relation modeling.

        Args:
            span_rep: Span representations of shape (B, L, K, D).
            span_scores: Span classification scores of shape (B, L, K, C).
            span_mask: Mask for valid spans of shape (B, L, K).
            span_labels: Optional ground truth labels of shape (B, L, K, C).
            threshold: Confidence threshold for selecting spans.
            top_k: Optional limit on number of spans to select.
            span_idx: Optional span boundary indices of shape (B, L*K, 2).
                If provided, selected boundaries are returned for decoding.
            class_mask: Optional mask of real (non-padding) entity types, shape (B, C).
                Padded types of rows with fewer labels are ignored when selecting spans.

        Returns:
            Tuple containing:
                - target_rep: Selected span representations of shape (B, E, D).
                - target_mask: Mask for selected spans of shape (B, E).
                - target_span_idx: Selected span boundaries of shape (B, E, 2),
                    or None if span_idx was not provided.
        """
        B = span_rep.size(0)
        D = span_rep.size(-1)

        span_rep_flat = span_rep.view(B, -1, D)
        span_mask_flat = span_mask.view(B, -1)

        if span_labels is not None and span_labels.size(-1) > 0:
            span_prob_flat = span_labels.max(dim=-1).values.view(B, -1)
            keep = (span_prob_flat == 1).bool()
        elif span_scores is not None and span_scores.size(-1) > 0:
            span_prob = calibrated_sigmoid(span_scores, self.config)
            if class_mask is not None:
                span_prob = span_prob * class_mask[:, None, None, : span_prob.size(-1)].to(span_prob.dtype)
            span_prob_flat = span_prob.max(dim=-1).values.view(B, -1)
            keep = (span_prob_flat > threshold) & span_mask_flat.bool()
        else:
            keep = torch.zeros_like(span_mask_flat, dtype=torch.bool)

        if top_k is not None and top_k > 0:
            sel_scores = span_prob_flat.masked_fill(~keep, -1.0)
            top_idx = sel_scores.topk(k=min(top_k, sel_scores.size(1)), dim=1).indices
            keep = torch.zeros_like(keep)
            keep.scatter_(1, top_idx, True)

        rep_mask = keep.long()

        target_rep, target_mask = self.select_target_embedding(representations=span_rep_flat, rep_mask=rep_mask)

        # Also select span boundaries using the same mask
        target_span_idx = None
        if span_idx is not None:
            span_idx_float = span_idx.float()
            target_span_idx_float, _ = self.select_target_embedding(representations=span_idx_float, rep_mask=rep_mask)
            target_span_idx = target_span_idx_float.long()

        return target_rep, target_mask, target_span_idx

    def select_target_embedding(
        self, representations: torch.FloatTensor | None = None, rep_mask: torch.LongTensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pack valid representations by removing masked positions.

        Args:
            representations: Tensor of shape (B, N, D).
            rep_mask: Mask of shape (B, N) where 1 indicates valid position.

        Returns:
            Tuple containing:
                - target_rep: Packed representations of shape (B, M, D).
                - target_mask: Packed mask of shape (B, M).
        """
        B, N, D = representations.shape
        lengths = rep_mask.sum(dim=-1)
        max_len = lengths.max().item()

        if max_len != N:
            target_rep = representations.new_zeros(B, max_len, D)
            target_mask = rep_mask.new_zeros(B, max_len)

            new_col_idx = rep_mask.cumsum(dim=1) - 1
            keep = rep_mask.bool()

            batch_idx, old_col_idx = torch.where(keep)
            new_col_idx = new_col_idx[keep]

            target_rep[batch_idx, new_col_idx] = representations[batch_idx, old_col_idx]
            target_mask[batch_idx, new_col_idx] = 1
        else:
            target_rep = representations
            target_mask = rep_mask

        return target_rep, target_mask

    def represent_spans(
        self,
        words_embeddings,
        words_mask,
        prompts_embeddings,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        threshold: float = 0.5,
        return_embeddings: bool = False,
        prompts_mask: torch.Tensor | None = None,
    ):
        span_idx = span_idx * span_mask.unsqueeze(-1).long()
        span_rep = self.span_rep_layer(words_embeddings, span_idx)
        scores = torch.einsum("BLKD,BCD->BLKC", span_rep, prompts_embeddings)

        has_relex = (
            hasattr(self, "relations_rep_layer")
            or hasattr(self, "pair_rep_layer")
            or hasattr(self, "triples_score_layer")
        )
        if has_relex:
            target_span_rep, target_span_mask, entity_spans = self.select_span_target_embedding(
                span_rep, scores, span_mask, labels, threshold, span_idx=span_idx, class_mask=prompts_mask
            )
        else:
            target_span_rep, target_span_mask, entity_spans = None, None, None
        output = (scores, target_span_rep, target_span_mask, entity_spans)
        if return_embeddings:
            return (*output, span_rep)
        return output

    def forward(
        self,
        input_ids: torch.FloatTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        words_embedding: torch.FloatTensor | None = None,
        mask: torch.LongTensor | None = None,
        prompts_embedding: torch.FloatTensor | None = None,
        prompts_embedding_mask: torch.LongTensor | None = None,
        words_mask: torch.LongTensor | None = None,
        text_lengths: torch.Tensor | None = None,
        span_idx: torch.LongTensor | None = None,
        span_mask: torch.LongTensor | None = None,
        labels: torch.FloatTensor | None = None,
        adj_matrix: torch.FloatTensor | None = None,
        rel_matrix: torch.FloatTensor | None = None,
        threshold: float | None = 0.5,
        adjacency_threshold: float | None = 0.5,
        return_embeddings: bool = False,
        **kwargs: Any,
    ) -> GLiNERRelexOutput:
        """Forward pass through the relation extraction model.

        Args:
            input_ids: Input token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            words_embedding: Pre-computed word embeddings.
            mask: Mask for words.
            prompts_embedding: Pre-computed entity type embeddings.
            prompts_embedding_mask: Mask for entity types.
            words_mask: Word boundary mask.
            text_lengths: Length of each text sequence.
            span_idx: Span indices of shape (B, L*K, 2).
            span_mask: Mask for valid spans of shape (B, L, K).
            labels: Ground truth entity labels of shape (B, L, K, C).
            adj_matrix: Ground truth adjacency matrix of shape (B, E, E).
            rel_matrix: Ground truth relation labels of shape (B, N, C_rel).
            threshold: Confidence threshold for entity selection.
            adjacency_threshold: Threshold for relation adjacency.
            return_embeddings: Whether to include entity and relation representations in the output.
            **kwargs: Additional arguments.

        Returns:
            GLiNERRelexOutput containing entity and relation predictions.
        """
        encoder_kwargs = {key: kwargs[key] for key in ENCODER_KWARGS if key in kwargs}
        word_lengths = encoder_kwargs.pop("word_lengths", None)
        max_num_classes = encoder_kwargs.pop("max_num_classes", None)

        token_embeds = self.token_rep_layer(input_ids, attention_mask, **encoder_kwargs)

        max_text_length = max(word_lengths) if isinstance(word_lengths, (list, tuple)) and word_lengths else None

        use_precomputed = (
            getattr(self.config, "precomputed_prompts_mode", False)
            and getattr(self, "precomputed_prompts", None) is not None
        )
        if use_precomputed:
            batch_size_e, _, embed_dim_e = token_embeds.shape
            if max_text_length is None:
                max_text_length = text_lengths.max()
            words_embedding, mask = extract_word_embeddings(
                token_embeds,
                words_mask,
                attention_mask,
                batch_size_e,
                max_text_length,
                embed_dim_e,
                text_lengths,
                getattr(self.config, "subtoken_pooling", "first"),
            )
            prompts_embedding, prompts_embedding_mask = self.lookup_precomputed_prompts(
                batch_size_e, device=token_embeds.device, rel=False
            )
        else:
            prompts_embedding, prompts_embedding_mask, words_embedding, mask = (
                self._extract_prompt_features_and_word_embeddings(
                    token_embeds,
                    input_ids,
                    attention_mask,
                    text_lengths,
                    words_mask,
                    max_text_length=max_text_length,
                    max_num_classes=max_num_classes,
                )
            )

        if hasattr(self, "rnn"):
            words_embedding = self.rnn(words_embedding, mask, lengths=word_lengths)

        if self.config.span_mode == "token_level":
            if labels is not None:
                target_W = labels.shape[1]
                target_C = max(prompts_embedding.size(1), labels.size(-2))
            else:
                target_W = words_embedding.size(1)
                target_C = prompts_embedding.size(1)
        else:
            target_W = span_idx.size(1) // self.config.max_width
            target_C = prompts_embedding.size(1)
            if labels is not None:
                target_C = max(target_C, labels.size(-1))

        words_embedding, mask = self._fit_length(words_embedding, mask, target_W)

        prompts_embedding, prompts_embedding_mask = self._fit_length(
            prompts_embedding, prompts_embedding_mask, target_C
        )

        prompts_embedding = self.prompt_rep_layer(prompts_embedding)
        batch_size, _, embed_dim = prompts_embedding.shape

        span_outputs = self.represent_spans(
            words_embedding,
            mask,
            prompts_embedding,
            span_idx,
            span_mask,
            labels,
            threshold,
            return_embeddings=return_embeddings,
            prompts_mask=prompts_embedding_mask,
        )
        if return_embeddings:
            scores, target_span_rep, target_span_mask, entity_spans, span_embeddings = span_outputs
        else:
            scores, target_span_rep, target_span_mask, entity_spans = span_outputs
            span_embeddings = None

        pair_idx, pair_mask, pair_scores = None, None, None
        rel_prompts_embedding, rel_prompts_embedding_mask = None, None
        relation_embeddings = relation_head_embeddings = relation_tail_embeddings = None
        pred_adj_matrix = None

        has_relex = (
            hasattr(self, "relations_rep_layer")
            or hasattr(self, "pair_rep_layer")
            or hasattr(self, "triples_score_layer")
        )

        if has_relex:
            if hasattr(self, "relations_rep_layer"):
                pred_adj_matrix = self.relations_rep_layer(target_span_rep, target_span_mask)

            if use_precomputed and getattr(self, "precomputed_rel_prompts", None) is not None:
                rel_prompts_embedding, rel_prompts_embedding_mask = self.lookup_precomputed_prompts(
                    batch_size, device=token_embeds.device, rel=True
                )
            else:
                rel_prompts_embedding, rel_prompts_embedding_mask = extract_prompt_features(
                    self.config.rel_token_index,
                    token_embeds,
                    input_ids,
                    attention_mask,
                    batch_size,
                    embed_dim,
                    self.config.embed_rel_token,
                )

            B, _, D = target_span_rep.shape
            C_rel = rel_prompts_embedding.size(1)

            if hasattr(self, "relations_rep_layer"):
                adj_for_selection = adj_matrix if (labels is not None and adj_matrix is not None) else pred_adj_matrix
                pair_idx, pair_mask, head_rep_selected, tail_rep_selected = build_entity_pairs(
                    adj_for_selection, target_span_rep, threshold=adjacency_threshold
                )
            else:
                pair_idx, pair_mask, head_rep_selected, tail_rep_selected = build_all_entity_pairs(
                    target_span_rep, target_span_mask
                )

            N = head_rep_selected.size(1)

            if hasattr(self, "pair_rep_layer"):
                pair_rep = torch.cat((head_rep_selected, tail_rep_selected), dim=-1)
                pair_rep = self.pair_rep_layer(pair_rep)
                pair_scores = torch.einsum("BND,BCD->BNC", pair_rep, rel_prompts_embedding)
                if return_embeddings:
                    relation_embeddings = pair_rep

            elif hasattr(self, "triples_score_layer"):
                h = head_rep_selected.unsqueeze(2).expand(B, N, C_rel, D)
                t = tail_rep_selected.unsqueeze(2).expand(B, N, C_rel, D)
                r = rel_prompts_embedding.unsqueeze(1).expand(B, N, C_rel, D)

                h_flat = h.reshape(B * N * C_rel, D)
                t_flat = t.reshape(B * N * C_rel, D)
                r_flat = r.reshape(B * N * C_rel, D)

                triple_scores_flat = self.triples_score_layer(h_flat, r_flat, t_flat)
                pair_scores = triple_scores_flat.view(B, N, C_rel)
                if return_embeddings:
                    relation_head_embeddings = head_rep_selected
                    relation_tail_embeddings = tail_rep_selected

        loss = None
        if labels is not None:
            num_ner_classes = prompts_embedding_mask.shape[-1]
            if num_ner_classes > 0:
                loss = self.loss(scores, labels, prompts_embedding_mask, span_mask=span_mask, word_mask=mask, **kwargs)

            if has_relex and rel_matrix is not None and C_rel > 0:
                rel_labels_selected = rel_matrix
                # Align rel_labels_selected to N (pairs from build_entity_pairs / build_all_entity_pairs).
                # They should match by construction, but can differ by 1 in edge cases.
                if rel_labels_selected.size(1) != N:
                    if rel_labels_selected.size(1) > N:
                        rel_labels_selected = rel_labels_selected[:, :N, :]
                    else:
                        pad = rel_labels_selected.new_zeros(
                            B, N - rel_labels_selected.size(1), rel_labels_selected.size(2)
                        )
                        rel_labels_selected = torch.cat([rel_labels_selected, pad], dim=1)

                # Align rel_labels_selected to C_rel (relation classes from prompt embeddings).
                # rel_matrix uses C from rel_class_to_ids which can differ from C_rel.
                if rel_labels_selected.size(2) != C_rel:
                    if rel_labels_selected.size(2) > C_rel:
                        rel_labels_selected = rel_labels_selected[:, :, :C_rel]
                    else:
                        pad = rel_labels_selected.new_zeros(
                            B, rel_labels_selected.size(1), C_rel - rel_labels_selected.size(2)
                        )
                        rel_labels_selected = torch.cat([rel_labels_selected, pad], dim=2)

                rel_mask_selected = pair_mask.unsqueeze(-1).expand(B, N, C_rel)
                class_mask = rel_prompts_embedding_mask.unsqueeze(1).expand(B, N, C_rel)

                rel_kwargs = dict(kwargs)
                rel_kwargs["alpha"] = rel_kwargs.pop("rel_alpha", rel_kwargs.get("alpha", -1.0))
                rel_kwargs["gamma"] = rel_kwargs.pop("rel_gamma", rel_kwargs.get("gamma", 0.0))

                rel_loss = self.rel_loss(pair_scores, rel_labels_selected, rel_mask_selected, class_mask, **rel_kwargs)

                span_loss = loss * self.config.span_loss_coef if loss is not None else 0.0

                if hasattr(self, "relations_rep_layer") and adj_matrix is not None:
                    adj_mask = target_span_mask.float().unsqueeze(1) * target_span_mask.float().unsqueeze(2)
                    adj_loss = self.adj_loss(pred_adj_matrix, adj_matrix, adj_mask, **rel_kwargs)

                    loss = (
                        span_loss
                        + adj_loss * self.config.adjacency_loss_coef
                        + rel_loss * self.config.relation_loss_coef
                    )
                else:
                    loss = span_loss + rel_loss * self.config.relation_loss_coef

        # During training, rel_logits/rel_idx/rel_mask/entity_spans can have
        # variable sizes across batch splits (different C_rel or N per GPU),
        # which causes DataParallel gather to fail. Only loss is needed for
        # training, so skip these tensors when labels are provided.
        is_training = labels is not None
        output = GLiNERRelexOutput(
            logits=scores,
            loss=loss,
            prompts_embedding=prompts_embedding,
            prompts_embedding_mask=prompts_embedding_mask,
            words_embedding=words_embedding,
            mask=mask,
            rel_idx=None if is_training else pair_idx,
            rel_logits=None if is_training else pair_scores,
            rel_mask=None if is_training else pair_mask,
            rel_prompts_embedding=rel_prompts_embedding,
            rel_prompts_embedding_mask=rel_prompts_embedding_mask,
            entity_spans=None if is_training else entity_spans,
            span_embeddings=span_embeddings,
            relation_embeddings=None if is_training else relation_embeddings,
            relation_head_embeddings=None if is_training else relation_head_embeddings,
            relation_tail_embeddings=None if is_training else relation_tail_embeddings,
        )
        return output

    def adj_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        adj_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        masking: str = "span",
        negatives: float = 1.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute adjacency matrix loss for entity pair relations.

        Args:
            logits: Predicted adjacency scores of shape (B, E, E).
            labels: Ground truth adjacency of shape (B, E, E).
            adj_mask: Mask for valid entity pairs of shape (B, E, E).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            masking: Masking strategy for negative sampling.
            negatives: Negative sampling probability.
            **kwargs: Additional arguments.

        Returns:
            Scalar adjacency loss tensor.
        """
        B = logits.size(0)

        logits = logits.unsqueeze(-1).view(B, -1, 1)
        labels = labels.unsqueeze(-1).view(B, -1, 1)

        all_losses = self._loss(
            logits,
            labels,
            alpha,
            gamma,
            prob_margin,
            label_smoothing,
            negatives=negatives,
            masking=masking,
            normalize_prob=False,
        )

        masked_loss = all_losses * adj_mask.unsqueeze(-1).view(B, -1, 1)

        if reduction == "mean":
            num_valid = adj_mask.sum()
            loss = masked_loss.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=logits.device)
        elif reduction == "sum":
            loss = masked_loss.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = masked_loss.sum()
        return loss

    def rel_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        pair_mask: torch.Tensor,
        class_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "span",
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute relation classification loss for selected entity pairs.

        Args:
            logits: Predicted relation scores of shape (B, N, C).
            labels: Ground truth relation labels of shape (B, N, C).
            pair_mask: Mask for valid pairs of shape (B, N, C).
            class_mask: Mask for valid relation classes of shape (B, N, C).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            **kwargs: Additional arguments.

        Returns:
            Scalar relation classification loss tensor.
        """
        B, _, C = logits.shape

        if kwargs.get("loss_type") in CE_LOSS_TYPES:
            # Multi-label over relation classes per entity pair; adjacency loss stays BCE.
            return self._ce_loss(
                logits,
                labels,
                class_mask=class_mask.view(B, -1, C),
                row_mask=pair_mask.view(B, -1, C)[..., 0],
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                **kwargs,
            )

        all_losses = self._loss(
            logits, labels, alpha, gamma, prob_margin, label_smoothing, negatives=negatives, masking=masking
        )

        combined_mask = pair_mask * class_mask
        masked_loss = all_losses * combined_mask.view(B, -1, C)

        if reduction == "mean":
            num_valid = combined_mask.sum()
            loss = masked_loss.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=logits.device)
        elif reduction == "sum":
            loss = masked_loss.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = masked_loss.sum()

        return loss


class UniEncoderTokenRelexModel(UniEncoderSpanRelexModel):
    """Token-level NER model with relation extraction capabilities.

    This model extends token-based NER to also extract relations between
    identified entities, predicting both entity types and relation types
    in a joint model.

    Attributes:
        relations_rep_layer (Optional[RelationsRepLayer]): Layer for computing
            pairwise entity relations (adjacency matrix).
        triples_score_layer (Optional[TriplesScoreLayer]): Layer for scoring
            (head, relation, tail) triples.
        pair_rep_layer (Optional[nn.Module]): Alternative layer for relation
            scoring via concatenation.
    """

    def __init__(
        self,
        config: Any,
        from_pretrained: bool = False,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Initialize the span-based relation extraction model.

        Args:
            config: Model configuration object.
            from_pretrained: Whether to load from pretrained weights.
            cache_dir: Directory for caching pretrained models.
            local_files_only: Only load local or cached files.
        """
        super().__init__(config, from_pretrained, cache_dir, local_files_only=local_files_only)
        self.scorer = Scorer(config.hidden_size, config.dropout)

    def loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        prompts_embedding_mask: torch.Tensor,
        word_mask: torch.Tensor,
        alpha: float = -1.0,
        gamma: float = 0.0,
        prob_margin: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "sum",
        negatives: float = 1.0,
        masking: str = "none",
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute token classification loss.

        Args:
            scores: Predicted scores of shape (B, W, C).
            labels: Ground truth labels of shape (B, W, C).
            prompts_embedding_mask: Mask for valid entity types of shape (B, C).
            word_mask: Mask for valid tokens of shape (B, W).
            alpha: Focal loss alpha parameter.
            gamma: Focal loss gamma parameter.
            prob_margin: Margin for probability adjustment.
            label_smoothing: Label smoothing factor.
            reduction: Loss reduction method ('sum' or 'mean').
            negatives: Negative sampling probability.
            masking: Masking strategy for negative sampling.
            **kwargs: Additional arguments.

        Returns:
            Scalar loss tensor.
        """
        if kwargs.get("loss_type") in CE_LOSS_TYPES:
            return self._token_ce_loss(
                scores,
                labels,
                prompts_embedding_mask,
                word_mask,
                alpha=alpha,
                gamma=gamma,
                prob_margin=prob_margin,
                label_smoothing=label_smoothing,
                reduction=reduction,
                negatives=negatives,
                masking=masking,
                **kwargs,
            )

        all_losses = self._loss(
            scores, labels, alpha, gamma, prob_margin, label_smoothing, negatives=negatives, masking=masking
        )

        masked_loss = all_losses * (word_mask.unsqueeze(-1) * prompts_embedding_mask.unsqueeze(1)).unsqueeze(-1)

        if reduction == "mean":
            num_valid = (word_mask.unsqueeze(-1) * prompts_embedding_mask.unsqueeze(1)).sum()
            loss = masked_loss.sum() / num_valid if num_valid > 0 else torch.tensor(0.0, device=scores.device)
        elif reduction == "sum":
            loss = masked_loss.sum()
        else:
            warnings.warn(
                f"Invalid Value for config 'loss_reduction': '{reduction}' \n Supported reduction modes:"
                f" 'none', 'mean', 'sum'. It will be used 'sum' instead.",
                stacklevel=2,
            )
            loss = masked_loss.sum()
        return loss

    def represent_spans(
        self,
        words_embeddings,
        words_mask,
        prompts_embeddings,
        span_idx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        threshold: float = 0.5,
        return_embeddings: bool = False,
        prompts_mask: torch.Tensor | None = None,
    ):
        scores = self.scorer(words_embeddings, prompts_embeddings, token_mask=words_mask, label_mask=prompts_mask)

        if span_idx is None:
            span_idx, span_mask = extract_spans_from_tokens(
                apply_logit_calibration(scores, self.config),
                labels,
                threshold,
                word_mask=words_mask,
                class_mask=prompts_mask,
            )
            span_idx = span_idx * span_mask.unsqueeze(-1).long()
        target_span_rep = self.span_rep_layer(words_embeddings, span_idx)

        # span_idx directly corresponds to target_span_rep positions. Token-level
        # public span embeddings are pooled from words_embeddings by the caller.
        output = (scores, target_span_rep, span_mask, span_idx)
        if return_embeddings:
            return (*output, None)
        return output
