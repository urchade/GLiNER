import os

import torch
from torch import nn

from .scorer_kernels import HAS_AUTOGRAD, triton_supported, scorer_forward_triton, scorer_forward_factored

SCORER_KERNELS = ("auto", "eager", "factored", "triton")


class Scorer(nn.Module):
    """Scorer for computing token-label compatibility scores.

    This scorer is designed for token-level models and computes pairwise
    interactions between token representations and label embeddings. For each
    token-label pair, it produces three scores (typically for start, end, and
    overall compatibility).

    The scoring mechanism uses:
        1. Separate projections for tokens and labels
        2. Bilinear-style interaction between projected representations
        3. An MLP to produce final scores

    Attributes:
        proj_token (nn.Linear): Linear projection for token representations,
            mapping from hidden_size to hidden_size * 2.
        proj_label (nn.Linear): Linear projection for label embeddings,
            mapping from hidden_size to hidden_size * 2.
        out_mlp (nn.Sequential): MLP that produces final scores from
            concatenated features.
        kernel (str): Implementation of the pairwise MLP. ``eager`` builds the
            full pairwise tensors. ``triton`` gives the same scores without
            them, for inference and training (see
            :mod:`gliner.modeling.scorer_kernels`). ``factored`` is the same
            computation in chunked PyTorch, for inference only. ``auto`` picks
            ``triton`` on an NVIDIA GPU that Triton targets when Triton is
            installed; otherwise ``factored`` for inference on other CUDA
            devices and ``eager`` elsewhere. Tracing and ONNX export always
            use ``eager``. The default comes from the ``GLINER_SCORER_KERNEL``
            environment variable, else ``auto``.
        kernel_precision (str): Matmul operands of the Triton kernel for
            float32 inputs: ``ieee`` (exact), ``fp16`` or ``bf16`` (faster,
            about 1e-3 and 1e-2 absolute error on the logits).
    """

    kernel: str = os.environ.get("GLINER_SCORER_KERNEL", "auto")
    kernel_precision: str = "ieee"

    def __init__(self, hidden_size, dropout=0.1):
        """Initialize the Scorer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            dropout (float, optional): Dropout rate for the output MLP.
                Defaults to 0.1.
        """
        super().__init__()
        self.proj_token = nn.Linear(hidden_size, hidden_size * 2)
        self.proj_label = nn.Linear(hidden_size, hidden_size * 2)
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size * 4),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, 3),  # start, end, score
        )

    def forward(self, token_rep, label_rep, token_mask=None, label_mask=None):
        """Compute token-label compatibility scores.

        Args:
            token_rep (torch.Tensor): Token representations of shape
                [batch_size, seq_len, hidden_size].
            label_rep (torch.Tensor): Label embeddings of shape
                [batch_size, num_classes, hidden_size].
            token_mask (torch.Tensor, optional): Marks real tokens, shape
                [batch_size, seq_len].
            label_mask (torch.Tensor, optional): Marks real labels, shape
                [batch_size, num_classes]. The ``factored`` and ``triton``
                kernels skip padded pairs and set their scores to
                ``MASKED_SCORE``; ``eager`` ignores both masks.

        Returns:
            torch.Tensor: Scores of shape [batch_size, seq_len, num_classes, 3],
                where the last dimension contains three scores per token-label
                pair (typically start, end, and overall compatibility scores).
        """
        kernel = self._select_kernel(token_rep)
        if kernel == "triton":
            return scorer_forward_triton(self, token_rep, label_rep, self.kernel_precision, token_mask, label_mask)
        if kernel == "factored":
            return scorer_forward_factored(self, token_rep, label_rep, token_mask=token_mask, label_mask=label_mask)

        batch_size, seq_len, hidden_size = token_rep.shape
        num_classes = label_rep.shape[1]

        # Project and split into two components for bilinear interaction
        # Shape: (batch_size, seq_len, 1, 2, hidden_size)
        token_rep = self.proj_token(token_rep).view(batch_size, seq_len, 1, 2, hidden_size)
        # Shape: (batch_size, 1, num_classes, 2, hidden_size)
        label_rep = self.proj_label(label_rep).view(batch_size, 1, num_classes, 2, hidden_size)

        # Expand and reorganize for pairwise computation
        # Shape: (2, batch_size, seq_len, num_classes, hidden_size)
        token_rep = token_rep.expand(-1, -1, num_classes, -1, -1).permute(3, 0, 1, 2, 4)
        label_rep = label_rep.expand(-1, seq_len, -1, -1, -1).permute(3, 0, 1, 2, 4)

        # Concatenate: [first_token_proj, first_label_proj, element_wise_product]
        # Shape: (batch_size, seq_len, num_classes, hidden_size * 3)
        cat = torch.cat([token_rep[0], label_rep[0], token_rep[1] * label_rep[1]], dim=-1)

        # Compute final scores through MLP
        # Shape: (batch_size, seq_len, num_classes, 3)
        scores = self.out_mlp(cat)

        return scores

    def _select_kernel(self, token_rep):
        """Resolve :attr:`kernel` to the implementation used for this call."""
        if self.kernel not in SCORER_KERNELS:
            raise ValueError(f"Unknown scorer kernel {self.kernel!r}. Expected one of: {', '.join(SCORER_KERNELS)}")
        if (
            self.kernel == "eager"
            or torch.jit.is_tracing()
            or torch.jit.is_scripting()
            or torch.onnx.is_in_onnx_export()
        ):
            return "eager"

        differentiating = torch.is_grad_enabled()
        if self.training or differentiating:
            # Only the Triton op has a backward pass and in-kernel dropout.
            usable = HAS_AUTOGRAD and triton_supported(token_rep) and self.out_mlp[1].p < 1
            if usable and self.kernel in ("auto", "triton"):
                return "triton"
            if self.kernel == "triton":
                raise RuntimeError(
                    "Training through the Triton scorer kernel needs torch >= 2.4, the `triton` package and a "
                    "float32, float16 or bfloat16 tensor on an NVIDIA GPU with compute capability 7.0 or newer."
                )
            return "eager"

        if self.kernel == "factored":
            return "factored"
        if triton_supported(token_rep):
            return "triton"
        if self.kernel == "triton":
            raise RuntimeError(
                "The Triton scorer kernel needs the `triton` package and a float32, float16 or bfloat16 "
                "tensor on an NVIDIA GPU with compute capability 7.0 or newer."
            )
        return "factored" if token_rep.is_cuda else "eager"
