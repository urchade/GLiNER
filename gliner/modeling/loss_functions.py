import torch
import torch.nn.functional as F

# Loss types handled by calibrated_ce_with_logits.
CE_LOSS_TYPES = ("ce", "ce_calibrated")


def span_dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 1.0,
    reduction: str = "none",
    ignore_index: int = -100,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-element self-adjusting Dice loss for span-level NER.

    Adapted from Li et al. (ACL 2020) "Dice Loss for Data-imbalanced NLP Tasks"
    to operate element-wise over the (B, L*K, C) span-prediction tensor.

    Unlike BCE, Dice is directly optimizing a surrogate of the F1 coefficient
    and is immune to O-label domination because false negatives and false positives
    are balanced in the denominator regardless of class prevalence.

    The self-adjusting modulator (1-p)^gamma down-weights easy-to-classify
    negative spans (high confidence, low p), focusing gradient on hard positives.

    Loss per element:
        adjusted_p = (1 - sigmoid(input))^gamma * sigmoid(input)
        DSC_adj    = (2 * adjusted_p * y + eps) / (adjusted_p + y + eps)
        loss       = 1 - DSC_adj

    Args:
        inputs: Predicted logits of arbitrary shape.
        targets: Ground truth binary labels, same shape as inputs.
            Values in {0, 1} or ignore_index.
        gamma: Self-adjustment exponent. Higher values focus more on hard negatives.
            Defaults to 1.0. Set to 0.0 to recover standard soft Dice.
        reduction: 'none', 'mean', or 'sum'. Defaults to 'none'.
        ignore_index: Target values to mask out from the loss. Defaults to -100.
        eps: Numerical stability epsilon. Defaults to 1e-6.

    Returns:
        Loss tensor. Shape depends on reduction.
    """
    valid_mask = targets != ignore_index

    p = torch.sigmoid(inputs)
    y = targets.clamp(min=0.0)

    adjusted_p = (1.0 - p).pow(gamma) * p

    numerator = 2.0 * adjusted_p * y
    denominator = adjusted_p + y

    per_element = 1.0 - (numerator + eps) / (denominator + eps)
    per_element = per_element * valid_mask.float()

    if reduction == "none":
        return per_element
    elif reduction == "mean":
        return per_element.sum() / valid_mask.float().sum().clamp(min=1)
    elif reduction == "sum":
        return per_element.sum()
    else:
        raise ValueError(
            f"Invalid value for argument 'reduction': '{reduction}'. Supported modes: 'none', 'mean', 'sum'"
        )


def focal_loss_with_logits(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2,
    prob_margin: float = 0.0,
    reduction: str = "none",
    label_smoothing: float = 0.0,
    normalize_prob: bool = True,
    ignore_index: int = -100,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute focal loss for binary classification with logits.

    Focal loss is designed to address class imbalance by down-weighting
    easy examples and focusing on hard examples. Originally proposed in
    RetinaNet (https://arxiv.org/abs/1708.02002) for dense object detection.

    The focal loss is defined as:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    where p_t is the model's estimated probability for the correct class.

    Args:
        inputs (torch.Tensor): Predicted logits of arbitrary shape.
            The predictions for each example (not probabilities).
        targets (torch.Tensor): Ground truth binary labels with the same
            shape as inputs. Should contain 0 for negative class and 1
            for positive class.
        alpha (float, optional): Weighting factor in range (0, 1) to balance
            positive vs negative examples. Set to -1 to disable. The weight
            for positive examples is alpha, and for negative examples is
            (1 - alpha). Defaults to 0.25.
        gamma (float, optional): Exponent of the modulating factor (1 - p_t)
            to balance easy vs hard examples. Higher values give more weight
            to hard examples. Set to 0 to disable focal modulation.
            Defaults to 2.
        prob_margin (float, optional): Margin to subtract from predicted
            probabilities for negative examples. Can help with hard negative
            mining. Defaults to 0.
        reduction (str, optional): Specifies the reduction to apply to the
            output. Options are:
            - 'none': No reduction, return loss for each element
            - 'mean': Return the mean loss (normalized by valid elements)
            - 'sum': Return the sum of all losses
            Defaults to 'none'.
        label_smoothing (float, optional): Amount of label smoothing to apply.
            Targets become: target * (1 - label_smoothing) + 0.5 * label_smoothing.
            Value should be in range [0, 1]. Defaults to 0.0 (no smoothing).
        normalize_prob (bool, optional): If True, apply sigmoid to inputs to
            get probabilities. If False, treat inputs as probabilities directly.
            Defaults to True.
        ignore_index (int, optional): Specifies a target value that is ignored
            and does not contribute to the loss gradient. Defaults to -100.
        eps (float, optional): Small epsilon value for numerical stability
            when computing logarithms. Defaults to 1e-6.

    Returns:
        torch.Tensor: Loss tensor. Shape depends on reduction parameter:
            - If reduction='none': same shape as inputs
            - If reduction='mean' or 'sum': scalar tensor

    Raises:
        ValueError: If an invalid reduction mode is specified.

    Example:
        >>> inputs = torch.randn(32, 100)  # logits
        >>> targets = torch.randint(0, 2, (32, 100)).float()
        >>> loss = focal_loss_with_logits(inputs, targets, reduction="mean")
    """
    # Create a mask to ignore specified index
    valid_mask = targets != ignore_index
    targets = targets.masked_fill(~valid_mask, 0)

    # Apply label smoothing if needed
    if label_smoothing != 0:
        with torch.no_grad():
            targets = targets * (1 - label_smoothing) + 0.5 * label_smoothing

    # Apply sigmoid activation to inputs
    if normalize_prob:
        p = torch.sigmoid(inputs)
    else:
        p = inputs

    pm = torch.clamp(p - prob_margin, min=0.0, max=1.0)

    # Compute the binary cross-entropy loss without reduction
    pos_term = -targets * torch.log(p.clamp(min=eps))
    neg_term = -(1.0 - targets) * torch.log((1.0 - pm).clamp(min=eps))
    loss = pos_term + neg_term

    # Apply the valid mask to the loss
    loss = loss * valid_mask

    # Apply focal loss modulation if gamma is greater than 0
    if gamma > 0:
        p_t = p * targets + (1 - pm) * (1 - targets)
        loss = loss * ((1 - p_t.masked_fill(~valid_mask, 0)) ** gamma)

    # Apply alpha weighting if alpha is specified
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    # Apply reduction method
    if reduction == "none":
        return loss
    elif reduction == "mean":
        # Normalize by the number of valid (non-ignored) elements
        return loss.sum() / valid_mask.sum().clamp_min(1)
    elif reduction == "sum":
        return loss.sum()
    else:
        raise ValueError(
            f"Invalid value for argument 'reduction': '{reduction}'. Supported reduction modes: 'none', 'mean', 'sum'"
        )


def cross_entropy_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "sum",
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss for multi-class classification.

    A wrapper around PyTorch's F.cross_entropy that reshapes inputs and
    targets for convenient use in GLiNER models. This function flattens
    batch and sequence dimensions before computing the loss.

    Args:
        inputs (torch.Tensor): Predicted logits of shape [..., num_classes].
            Typically shape [batch_size, seq_len, num_classes] or similar.
            Will be reshaped to [-1, num_classes] internally.
        targets (torch.Tensor): Ground truth class indices with shape [...].
            Should have one fewer dimension than inputs (no class dimension).
            Values should be in range [0, num_classes - 1] or equal to
            ignore_index. Will be reshaped to [-1] internally.
        reduction (str, optional): Specifies the reduction to apply to the
            output. Options are:
            - 'none': No reduction, return loss for each element
            - 'mean': Return the mean loss
            - 'sum': Return the sum of all losses
            Defaults to 'sum'.
        label_smoothing (float, optional): Amount of label smoothing to apply.
            Value should be in range [0, 1]. Defaults to 0.0 (no smoothing).
        ignore_index (int, optional): Specifies a target value that is ignored
            and does not contribute to the loss gradient. Defaults to -100.

    Returns:
        torch.Tensor: Loss tensor. Shape depends on reduction parameter:
            - If reduction='none': shape [batch_size * seq_len] (flattened)
            - If reduction='mean' or 'sum': scalar tensor

    Example:
        >>> inputs = torch.randn(8, 50, 10)  # batch=8, seq_len=50, classes=10
        >>> targets = torch.randint(0, 10, (8, 50))  # class indices
        >>> loss = cross_entropy_loss(inputs, targets, reduction="mean")
    """
    cls_size = inputs.shape[-1]
    inputs = inputs.reshape(-1, cls_size)
    targets = targets.reshape(-1)

    loss = F.cross_entropy(
        inputs, targets, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction=reduction
    )

    return loss


def calibrated_ce_with_logits(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    anchor: float = 0.0,
    calib_weight: float = 0.0,
    pos_weight: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Multi-label cross-entropy against a fixed "no entity" anchor, plus a BCE calibration term.

    Each row (e.g. one span) holds C class logits. A virtual "no entity" logit
    fixed at ``anchor`` is added to the row, and the loss enforces
    positives > anchor > negatives (the adaptive-threshold loss from ATLOP,
    Zhou et al. 2021, with the threshold held constant):

        L_pos   = sum_{p in P} -log(e^{s_p} / (e^{s_p} + e^{a}))   = sum_p softplus(a - s_p)
        L_neg   = logsumexp([a, s_N]) - a
        L_calib = mean_c BCE(s_c, y_c)
        L       = L_pos + L_neg + calib_weight * L_calib

    With ``anchor=0`` the decision rule ``sigmoid(s) > 0.5`` used by GLiNER
    decoders stays valid. ``L_neg`` only pushes down the strongest negatives,
    so the BCE term keeps every per-class sigmoid probability calibrated.

    Args:
        inputs: Logits of shape (..., C).
        targets: Labels of shape (..., C) with values in {0, 1} or ``ignore_index``.
        valid_mask: Optional mask broadcastable to ``inputs``. Entries that are 0
            (padded classes, sampled-out negatives) are excluded from every term.
        anchor: Logit of the virtual "no entity" class. Defaults to 0.0.
        calib_weight: Weight of the per-class BCE term. 0 gives plain CE.
        pos_weight: Optional weights broadcastable to ``inputs``, applied to
            positive terms of ``L_pos``.
        ignore_index: Target value excluded from the loss. Defaults to -100.

    Returns:
        Per-row loss of shape ``inputs.shape[:-1]`` (float32).
    """
    logits = inputs.float()
    valid = targets != ignore_index
    if valid_mask is not None:
        valid = valid & valid_mask.bool()
    y = targets.float().clamp(min=0.0)

    pos = valid & (y > 0.5)
    neg = valid & ~pos

    # L_pos: each positive must beat the anchor.
    pos_terms = F.softplus(anchor - logits) * y
    if pos_weight is not None:
        pos_terms = pos_terms * pos_weight.float()
    l_pos = (pos_terms * pos).sum(-1)

    # L_neg: the anchor must beat all negatives (one softmax per row).
    min_val = torch.finfo(logits.dtype).min
    neg_logits = logits.masked_fill(~neg, min_val)
    anchor_col = torch.full_like(neg_logits[..., :1], anchor)
    l_neg = torch.logsumexp(torch.cat([anchor_col, neg_logits], dim=-1), dim=-1) - anchor

    loss = l_pos + l_neg

    if calib_weight > 0:
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * valid
        loss = loss + calib_weight * bce.sum(-1) / valid.sum(-1).clamp(min=1)

    return loss
