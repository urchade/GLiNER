from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .layers import create_projection_layer
from .context_encoders import IdentityContextEncoder, build_context_encoder


class SpanQuery(nn.Module):
    """Span representation using learned query vectors.

    This layer learns a set of query vectors, one for each span width, and
    projects token representations onto these queries to produce span
    representations.

    Attributes:
        query_seg (nn.Parameter): Learnable query matrix of shape [hidden_size, max_width].
        project (nn.Sequential): MLP projection layer with ReLU activation.
    """

    def __init__(self, hidden_size, max_width, trainable=True):
        """Initialize the SpanQuery layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            trainable (bool, optional): Whether query parameters are trainable.
                Defaults to True.
        """
        super().__init__()

        self.query_seg = nn.Parameter(torch.randn(hidden_size, max_width))

        nn.init.uniform_(self.query_seg, a=-1, b=1)

        if not trainable:
            self.query_seg.requires_grad = False

        self.project = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU())

    def forward(self, h, *args):
        """Compute span representations using query projection.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        # h of shape [B, L, D]
        # query_seg of shape [D, max_width]

        span_rep = torch.einsum("bld, ds->blsd", h, self.query_seg)

        return self.project(span_rep)


class SpanMLP(nn.Module):
    """Span representation using a simple MLP.

    This layer applies a linear transformation to produce multiple span
    representations per position.

    Attributes:
        mlp (nn.Linear): Linear layer that expands hidden_size to
            hidden_size * max_width.
    """

    def __init__(self, hidden_size, max_width):
        """Initialize the SpanMLP layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
        """
        super().__init__()

        self.max_width = max_width
        self.mlp = nn.Linear(hidden_size, hidden_size * max_width)

    def forward(self, h, *args):
        """Compute span representations using MLP projection.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D]
                with ReLU activation applied.
        """
        # h of shape [B, L, D]
        # query_seg of shape [D, max_width]

        B, L, D = h.size()

        span_rep = self.mlp(h)

        span_rep = span_rep.view(B, L, self.max_width, D)

        return span_rep.relu()


class SpanCAT(nn.Module):
    """Span representation using concatenation with learned queries.

    This layer concatenates token representations with learnable query vectors
    and projects them to produce span representations.

    Attributes:
        max_width (int): Maximum span width to represent.
        query_seg (nn.Parameter): Learnable query matrix of shape [128, max_width].
        project (nn.Sequential): MLP projection layer with ReLU activation.
    """

    def __init__(self, hidden_size, max_width):
        """Initialize the SpanCAT layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
        """
        super().__init__()

        self.max_width = max_width

        self.query_seg = nn.Parameter(torch.randn(128, max_width))

        self.project = nn.Sequential(nn.Linear(hidden_size + 128, hidden_size), nn.ReLU())

    def forward(self, h, *args):
        """Compute span representations by concatenating with queries.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        # h of shape [B, L, D]
        # query_seg of shape [D, max_width]

        B, L, D = h.size()

        h = h.view(B, L, 1, D).expand(B, L, self.max_width, D)

        q = self.query_seg.view(1, 1, self.max_width, -1).expand(B, L, self.max_width, -1)

        span_rep = torch.cat([h, q], dim=-1)

        span_rep = self.project(span_rep)

        return span_rep


class SpanConvBlock(nn.Module):
    """A single convolutional block for span representation.

    This block applies either convolution or pooling operations with a specific
    kernel size to capture span information.

    Attributes:
        conv (nn.Module): Convolution or pooling layer.
        span_mode (str): Type of operation ('conv_conv', 'conv_max', 'conv_mean', 'conv_sum').
        pad (int): Padding size for the operation.
    """

    def __init__(self, hidden_size, kernel_size, span_mode="conv_normal"):
        """Initialize the SpanConvBlock.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            kernel_size (int): Size of the convolution/pooling kernel.
            span_mode (str, optional): Type of operation to use. Options are:
                'conv_conv', 'conv_max', 'conv_mean', 'conv_sum'.
                Defaults to 'conv_normal'.
        """
        super().__init__()

        if span_mode == "conv_conv":
            self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size)

            # initialize the weights
            nn.init.kaiming_uniform_(self.conv.weight, nonlinearity="relu")

        elif span_mode == "conv_max":
            self.conv = nn.MaxPool1d(kernel_size=kernel_size, stride=1)
        elif span_mode in {"conv_mean", "conv_sum"}:
            self.conv = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

        self.span_mode = span_mode

        self.pad = kernel_size - 1

    def forward(self, x):
        """Apply the convolutional block.

        Args:
            x (torch.Tensor): Input tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Output tensor of shape [B, L, D].
        """
        x = torch.einsum("bld->bdl", x)

        if self.pad > 0:
            x = F.pad(x, (0, self.pad), "constant", 0)

        x = self.conv(x)

        if self.span_mode == "conv_sum":
            x = x * (self.pad + 1)

        return torch.einsum("bdl->bld", x)


class SpanConv(nn.Module):
    """Span representation using multiple convolutional layers.

    This layer uses convolutions with different kernel sizes to capture
    spans of different widths.

    Attributes:
        convs (nn.ModuleList): List of convolutional blocks with varying kernel sizes.
        project (nn.Sequential): MLP projection layer with ReLU activation.
    """

    def __init__(self, hidden_size, max_width, span_mode):
        """Initialize the SpanConv layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            span_mode (str): Type of convolution operation to use.
        """
        super().__init__()

        kernels = [i + 2 for i in range(max_width - 1)]

        self.convs = nn.ModuleList()

        for kernel in kernels:
            self.convs.append(SpanConvBlock(hidden_size, kernel, span_mode))

        self.project = nn.Sequential(nn.ReLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, x, *args):
        """Compute span representations using multiple convolutions.

        Args:
            x (torch.Tensor): Input tensor of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        span_reps = [x]

        for conv in self.convs:
            h = conv(x)
            span_reps.append(h)

        span_reps = torch.stack(span_reps, dim=-2)

        return self.project(span_reps)


class SpanEndpointsBlock(nn.Module):
    """Extract start and end token representations for spans.

    This block extracts the first and last token of each span.

    Attributes:
        kernel_size (int): The span width (kernel size).
    """

    def __init__(self, kernel_size):
        """Initialize the SpanEndpointsBlock.

        Args:
            kernel_size (int): The span width to extract endpoints for.
        """
        super().__init__()

        self.kernel_size = kernel_size

    def forward(self, x):
        """Extract start and end representations for all spans.

        Args:
            x (torch.Tensor): Input tensor of shape [B, L, D].

        Returns:
            torch.Tensor: Start and end representations of shape [B, L, 2, D].
        """
        B, L, D = x.size()

        starts = torch.arange(L, device=x.device)
        span_idx = torch.stack([starts, starts + self.kernel_size - 1], dim=1)

        x = F.pad(x, (0, 0, 0, self.kernel_size - 1), "constant", 0)

        # endrep
        start_end_rep = torch.index_select(x, dim=1, index=span_idx.view(-1))

        start_end_rep = start_end_rep.view(B, L, 2, D)

        return start_end_rep


class ConvShare(nn.Module):
    """Span representation using shared convolution weights.

    This layer uses a single set of convolution weights shared across
    different span widths.

    Attributes:
        max_width (int): Maximum span width to represent.
        conv_weigth (nn.Parameter): Shared convolution weights of shape
            [hidden_size, hidden_size, max_width].
        project (nn.Sequential): MLP projection layer with ReLU activation.
    """

    def __init__(self, hidden_size, max_width):
        """Initialize the ConvShare layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
        """
        super().__init__()

        self.max_width = max_width

        self.conv_weigth = nn.Parameter(torch.randn(hidden_size, hidden_size, max_width))

        nn.init.kaiming_uniform_(self.conv_weigth, nonlinearity="relu")

        self.project = nn.Sequential(nn.ReLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, x, *args):
        """Compute span representations using shared convolutions.

        Args:
            x (torch.Tensor): Input tensor of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        span_reps = []

        x = torch.einsum("bld->bdl", x)

        for i in range(self.max_width):
            pad = i
            x_i = F.pad(x, (0, pad), "constant", 0)
            conv_w = self.conv_weigth[:, :, : i + 1]
            out_i = F.conv1d(x_i, conv_w)
            span_reps.append(out_i.transpose(-1, -2))

        out = torch.stack(span_reps, dim=-2)

        return self.project(out)


def _is_compiling() -> bool:
    """``torch.compiler.is_compiling()``, or False on torch < 2.3 where it does not exist."""
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return is_compiling() if is_compiling is not None else False


def _is_unhooked(module: nn.Module) -> bool:
    """Return True when skipping ``module.__call__`` is unobservable.

    Hooks and per-instance ``forward`` overrides may capture activations or load the weights on
    demand (accelerate offloading, DeepSpeed ZeRO-3), so the module itself has to be called.
    """
    return not (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or "forward" in module.__dict__
    )


def _chunk_length(total: int, elems_per_item: int, h: torch.Tensor) -> int:
    """Items per chunk that keep the hidden activations bounded.

    Never chunks under ``torch.compile``: the Python loop would specialize the graph on ``total``
    and recompile for every new text length.
    """
    if _is_compiling():
        return total
    # Smaller chunks fit in L3 cache on CPU; larger chunks amortize kernel launches on GPU.
    max_chunk_elems = 32 * 1024 * 1024 if h.is_cuda else 4 * 1024 * 1024
    return max(1, min(total, max_chunk_elems // max(1, elems_per_item)))


def _is_plain_linear(module: nn.Module) -> bool:
    """Return True when ``module`` is an unhooked, unquantized ``nn.Linear`` with dense floating-point weights."""
    return (
        type(module) is nn.Linear
        and _is_unhooked(module)
        and type(module.weight) is nn.Parameter
        and type(module.weight.data) is torch.Tensor
        and module.weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )


def is_standard_span_grid(
    span_idx: torch.Tensor | None,
    span_mask: torch.Tensor | None,
    max_width: int,
    seq_len: int | None = None,
) -> bool:
    """Return True iff a CPU ``span_idx`` matches the standard ``(l, l + k)`` grid on all valid spans.

    Only inspects CPU tensors outside ``torch.compile`` so callers never trigger a GPU-to-CPU
    synchronization or a compilation graph break. Returns ``False`` for non-CPU tensors,
    non-standard shapes, non-binary masks, or any valid span deviating from ``(l, l + k)``
    with ``l + k < L``.
    """
    if (
        _is_compiling()
        or torch.onnx.is_in_onnx_export()
        or torch.jit.is_tracing()
        or max_width <= 0
        or not isinstance(span_idx, torch.Tensor)
        or span_idx.device.type != "cpu"
        or span_idx.dim() != 3
        or span_idx.size(2) != 2
        or span_idx.is_floating_point()
        or span_idx.is_complex()
        or span_idx.dtype == torch.bool
    ):
        return False

    B, total_spans, _ = span_idx.shape
    L = total_spans // max_width if seq_len is None else seq_len
    if B <= 0 or L <= 0 or total_spans != L * max_width:
        return False

    # Use NumPy on CPU to avoid waking up PyTorch OpenMP thread pools for small integer checks.
    grid = span_idx.detach().numpy().reshape(B, L, max_width, 2)
    starts = np.arange(L, dtype=np.int64)[None, :, None]
    offsets = np.arange(max_width, dtype=np.int64)[None, None, :]
    expected_end = starts + offsets
    matches = (grid[..., 0] == starts) & (grid[..., 1] == expected_end) & (expected_end < L)

    if span_mask is not None:
        if (
            not isinstance(span_mask, torch.Tensor)
            or span_mask.device.type != "cpu"
            or span_mask.is_floating_point()
            or span_mask.is_complex()
            or span_mask.shape not in ((B, total_spans), (B, L, max_width))
        ):
            return False
        mask_arr = span_mask.detach().numpy().reshape(B, L, max_width)
        if mask_arr.dtype != np.bool_:
            if not bool(np.all((mask_arr == 0) | (mask_arr == 1))):
                return False
            mask_arr = mask_arr.astype(np.bool_, copy=False)
        matches = matches | ~mask_arr

    return bool(np.all(matches))


def extract_elements(sequence, indices):
    """Extract elements from a sequence using provided indices.

    Args:
        sequence (torch.Tensor): Input sequence of shape [B, L, D].
        indices (torch.Tensor): Indices to extract, shape [B, K].

    Returns:
        torch.Tensor: Extracted elements of shape [B, K, D].
    """
    D = sequence.size(-1)

    # Expand indices to [B, K, D]
    expanded_indices = indices.unsqueeze(2).expand(-1, -1, D)

    # Gather the elements
    extracted_elements = torch.gather(sequence, 1, expanded_indices)

    return extracted_elements


class SpanMarker(nn.Module):
    """Span representation using marker-based approach.

    This layer projects start and end positions separately and combines them
    to form span representations.

    Attributes:
        max_width (int): Maximum span width to represent.
        project_start (nn.Sequential): MLP for projecting start positions.
        project_end (nn.Sequential): MLP for projecting end positions.
        out_project (nn.Linear): Final projection layer.
    """

    def __init__(self, hidden_size, max_width, dropout=0.4):
        """Initialize the SpanMarker layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            dropout (float, optional): Dropout rate. Defaults to 0.4.
        """
        super().__init__()

        self.max_width = max_width

        self.project_start = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size, bias=True),
        )

        self.project_end = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size, bias=True),
        )

        self.out_project = nn.Linear(hidden_size * 2, hidden_size, bias=True)

    def forward(self, h, span_idx):
        """Compute span representations using start and end markers.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            span_idx (torch.Tensor): Span indices of shape [B, *, 2] where
                span_idx[..., 0] are start indices and span_idx[..., 1] are
                end indices.

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        # h of shape [B, L, D]
        # query_seg of shape [D, max_width]

        B, _, D = h.size()

        # project start and end
        start_rep = self.project_start(h)
        end_rep = self.project_end(h)

        num_starts = span_idx.size(1) // self.max_width
        if (
            not self.training
            and not (torch.onnx.is_in_onnx_export() or torch.jit.is_tracing())
            and _is_plain_linear(self.out_project)
        ):
            # W @ [relu(s); relu(e)] + b == (W_s @ relu(s) + b) + W_e @ relu(e)
            # Runs on [B, L, D] instead of [B, L*K, 2D] -> max_width x fewer FLOPs.
            weight = self.out_project.weight
            u_s = F.linear(start_rep.relu(), weight[:, :D], self.out_project.bias)
            u_e = F.linear(end_rep.relu(), weight[:, D:])
            out = extract_elements(u_s, span_idx[:, :, 0]) + extract_elements(u_e, span_idx[:, :, 1])
            return out.view(B, num_starts, self.max_width, D)

        start_span_rep = extract_elements(start_rep, span_idx[:, :, 0])
        end_span_rep = extract_elements(end_rep, span_idx[:, :, 1])

        # concat start and end
        cat = torch.cat([start_span_rep, end_span_rep], dim=-1).relu()

        # project
        cat = self.out_project(cat)

        # reshape
        return cat.view(B, num_starts, self.max_width, D)


class SpanMarkerV0(nn.Module):
    """Marks and projects span endpoints using an MLP.

    A cleaner version of SpanMarker using the create_projection_layer utility.

    Attributes:
        max_width (int): Maximum span width to represent.
        project_start (nn.Module): MLP for projecting start positions.
        project_end (nn.Module): MLP for projecting end positions.
        out_project (nn.Module): Final projection layer.
    """

    def __init__(self, hidden_size: int, max_width: int, dropout: float = 0.4):
        """Initialize the SpanMarkerV0 layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            dropout (float, optional): Dropout rate. Defaults to 0.4.
        """
        super().__init__()
        self.max_width = max_width
        self.project_start = create_projection_layer(hidden_size, dropout)
        self.project_end = create_projection_layer(hidden_size, dropout)

        self.out_project = create_projection_layer(hidden_size * 2, dropout, hidden_size)

    def _can_factor_out_project(self) -> bool:
        """Check whether ``out_project`` is the standard 2-layer ReLU MLP with dense weights."""
        return (
            not self.training
            and not (torch.onnx.is_in_onnx_export() or torch.jit.is_tracing())
            and isinstance(self.out_project, nn.Sequential)
            and len(self.out_project) == 4
            and all(_is_unhooked(module) for module in (self.out_project, *self.out_project))
            and _is_plain_linear(self.out_project[0])
            and isinstance(self.out_project[1], nn.ReLU)
            and isinstance(self.out_project[2], nn.Dropout)
            and _is_plain_linear(self.out_project[3])
        )

    def can_score_directly(self, prompts: torch.Tensor, h: torch.Tensor, span_idx: torch.Tensor) -> bool:
        """Return True when associative factored scoring beats materializing ``[B, L, K, D]``."""
        if not self._can_factor_out_project():
            return False
        _, L, D = h.shape
        num_classes = prompts.shape[1]
        num_starts = span_idx.size(1) // self.max_width
        if not (L > 0 and num_starts > 0 and 0 < num_classes <= D // 2):
            return False
        # Associative scoring folds lin2 (H -> D) into the prompts: C*D*H + S*H*C MACs instead of
        # S*H*D + S*D*C for projecting every span and scoring it. Short texts with many labels
        # (few spans S, large C) are cheaper without folding.
        num_spans = num_starts * self.max_width
        hidden = self.out_project[0].out_features
        return num_classes * hidden * (D + num_spans) < num_spans * D * (hidden + num_classes)

    def score_spans(
        self,
        h: torch.Tensor,
        span_idx: torch.Tensor,
        prompts: torch.Tensor,
        span_mask: torch.Tensor | None = None,
        *,
        is_standard_grid: bool = False,
    ) -> torch.Tensor:
        """Compute ``einsum('BLKD,BCD->BLKC', self(h, span_idx), prompts)`` exactly without materializing spans.

        Exploits two exact algebraic identities:
          1. ``lin1([relu(s); relu(e)]) = lin1_s(relu(s)) + lin1_e(relu(e))`` — computes the
             first projection on ``[B, L, D]`` instead of ``[B, L*K, 2D]`` (``max_width``x fewer FLOPs).
          2. ``(h_mid @ W2^T + b2) @ P^T = h_mid @ (P @ W2)^T + P @ b2`` — folds the second
             projection into the ``C`` prompt vectors instead of every span (up to ``D / (4C)``x fewer FLOPs).

        Chunking along the sequence axis keeps peak activation memory bounded instead of
        allocating the full ``[B, L*K, 4D]`` hidden tensor.
        """
        B, L, D = h.shape
        K = self.max_width
        C = prompts.shape[1]
        num_starts = span_idx.size(1) // K

        lin1 = self.out_project[0]
        lin2 = self.out_project[3]
        H4 = lin1.out_features

        start_rep = self.project_start(h).relu_()
        end_rep = self.project_end(h).relu_()

        u_s = F.linear(start_rep, lin1.weight[:, :D], lin1.bias)  # [B, L, 4D]
        u_e = F.linear(end_rep, lin1.weight[:, D:])  # [B, L, 4D]

        p_w = torch.matmul(prompts, lin2.weight).transpose(1, 2).contiguous()  # [B, 4D, C]
        p_b = torch.matmul(prompts, lin2.bias) if lin2.bias is not None else None  # [B, C]

        if is_standard_grid and num_starts == L:
            max_k = min(K, L)
            u_e_pad = F.pad(u_e, (0, 0, 0, max_k - 1)) if max_k > 1 else u_e
            # Zero-copy sliding window view: [B, L, max_k, 4D]
            u_e_win = u_e_pad.unfold(1, max_k, 1).permute(0, 1, 3, 2)

            l_chunk = _chunk_length(L, B * max_k * H4, h)

            if l_chunk == L and max_k == K:
                h_all = (u_s.unsqueeze(2) + u_e_win).relu_().reshape(B, L * K, H4)
                scores = torch.bmm(h_all, p_w).view(B, L, K, C)
                if p_b is not None:
                    scores = scores + p_b[:, None, None, :]
                score_00 = scores[:, :1, :1, :]
            else:
                h_00 = (u_s[:, :1] + u_e[:, :1]).relu_()
                score_00 = torch.bmm(h_00, p_w).unsqueeze(2)
                if p_b is not None:
                    score_00 = score_00 + p_b[:, None, None, :]
                scores = score_00.expand(B, L, K, C).clone()
                for l0 in range(0, L, l_chunk):
                    l1 = min(l0 + l_chunk, L)
                    h_c = (u_s[:, l0:l1].unsqueeze(2) + u_e_win[:, l0:l1]).relu_().reshape(B, (l1 - l0) * max_k, H4)
                    s_c = torch.bmm(h_c, p_w).view(B, l1 - l0, max_k, C)
                    if p_b is not None:
                        s_c = s_c + p_b[:, None, None, :]
                    scores[:, l0:l1, :max_k, :] = s_c

            if span_mask is not None:
                valid_mask = span_mask.reshape(B, L, K, 1).bool()
                scores = torch.where(valid_mask, scores, score_00)
            return scores

        # General arbitrary-span_idx path (e.g. rolling streaming windows or custom span indices)
        total_spans = span_idx.size(1)
        s_chunk = _chunk_length(total_spans, B * H4, h)
        if s_chunk == total_spans:
            h_all = extract_elements(u_s, span_idx[:, :, 0])
            h_all.add_(extract_elements(u_e, span_idx[:, :, 1])).relu_()
            scores = torch.bmm(h_all, p_w).view(B, num_starts, K, C)
            if p_b is not None:
                scores = scores + p_b[:, None, None, :]
            return scores

        out_dtype = torch.promote_types(p_w.dtype, p_b.dtype) if p_b is not None else p_w.dtype
        out = h.new_empty(B, total_spans, C, dtype=out_dtype)
        for s0 in range(0, total_spans, s_chunk):
            s1 = min(s0 + s_chunk, total_spans)
            h_c = extract_elements(u_s, span_idx[:, s0:s1, 0])
            h_c.add_(extract_elements(u_e, span_idx[:, s0:s1, 1])).relu_()
            s_c = torch.bmm(h_c, p_w)
            if p_b is not None:
                s_c = s_c + p_b.unsqueeze(1)
            out[:, s0:s1, :] = s_c
        return out.view(B, num_starts, K, C)

    def forward(self, h: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
        """Compute span representations using start and end markers.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            span_idx (torch.Tensor): Span indices of shape [B, *, 2].

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        B, _, D = h.size()

        start_rep = self.project_start(h)
        end_rep = self.project_end(h)

        num_starts = span_idx.size(1) // self.max_width
        if self._can_factor_out_project():
            lin1 = self.out_project[0]
            lin2 = self.out_project[3]
            u_s = F.linear(start_rep.relu(), lin1.weight[:, :D], lin1.bias)
            u_e = F.linear(end_rep.relu(), lin1.weight[:, D:])
            total_spans = span_idx.size(1)
            H4 = lin1.out_features
            s_chunk = _chunk_length(total_spans, B * H4, h)
            if s_chunk == total_spans:
                h_mid = extract_elements(u_s, span_idx[:, :, 0])
                h_mid.add_(extract_elements(u_e, span_idx[:, :, 1])).relu_()
                return lin2(h_mid).view(B, num_starts, self.max_width, D)
            out = u_s.new_empty(B, total_spans, D)
            for s0 in range(0, total_spans, s_chunk):
                s1 = min(s0 + s_chunk, total_spans)
                h_c = extract_elements(u_s, span_idx[:, s0:s1, 0])
                h_c.add_(extract_elements(u_e, span_idx[:, s0:s1, 1])).relu_()
                out[:, s0:s1, :] = lin2(h_c)
            return out.view(B, num_starts, self.max_width, D)

        start_span_rep = extract_elements(start_rep, span_idx[:, :, 0])
        end_span_rep = extract_elements(end_rep, span_idx[:, :, 1])

        cat = torch.cat([start_span_rep, end_span_rep], dim=-1).relu()

        return self.out_project(cat).view(B, num_starts, self.max_width, D)


class SpanMarkerV1(nn.Module):
    """Marks span endpoints and augments them with the first-token embedding.

    For each candidate span we build
        [ start_proj ‖ end_proj ‖ first_token_proj ]  →  MLP  → span_rep
    and finally reshape to [B, L, max_width, D].

    Attributes:
        max_width (int): Maximum span width to represent.
        project_start (nn.Module): MLP for projecting start positions.
        project_end (nn.Module): MLP for projecting end positions.
        project_first (nn.Module): MLP for projecting the average token.
        out_project (nn.Module): Final projection layer.
    """

    def __init__(self, hidden_size: int, max_width: int, dropout: float = 0.4):
        """Initialize the SpanMarkerV1 layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            dropout (float, optional): Dropout rate. Defaults to 0.4.
        """
        super().__init__()
        self.max_width = max_width

        # Independent projections for the three ingredients
        self.project_start = create_projection_layer(hidden_size, dropout)
        self.project_end = create_projection_layer(hidden_size, dropout)
        self.project_first = create_projection_layer(hidden_size, dropout)

        # 3 x hidden_size (start + end + first)  →  hidden_size
        self.out_project = create_projection_layer(hidden_size * 3, dropout, hidden_size)

    def forward(self, h: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
        """Compute span representations with average token augmentation.

        For each span, concatenates start marker, end marker, and average
        token embedding, then projects to produce the final representation.

        Args:
            h (torch.Tensor): Token representations, shape [B, L, D].
            span_idx (torch.Tensor): Indices of candidate spans, shape [B, *, 2]
                (* can be L x max_width or any flattened span dimension).

        Returns:
            torch.Tensor: Span representations, shape [B, L, max_width, D].
        """
        B, _, D = h.size()

        # Pre-compute per-token projections
        start_rep = self.project_start(h)  # [B, L, D]
        end_rep = self.project_end(h)  # [B, L, D]

        # Project the first-token embedding once
        average_token_proj = torch.mean(h, dim=1)

        # Gather start/end representations for each span
        start_span_rep = extract_elements(start_rep, span_idx[..., 0])  # [B, S, D]
        end_span_rep = extract_elements(end_rep, span_idx[..., 1])  # [B, S, D]

        # Broadcast first-token embedding to every span
        first_span_rep = average_token_proj.unsqueeze(1).expand_as(start_span_rep)  # [B, S, D]

        # Concatenate and project
        span_feat = torch.cat((start_span_rep, end_span_rep, first_span_rep), dim=-1).relu()  # [B, S, 3D]

        out = self.out_project(span_feat)  # [B, S, D]

        # Reshape back to [B, L, max_width, D] (S = L x max_width)
        num_starts = span_idx.size(1) // self.max_width
        return out.view(B, num_starts, self.max_width, D)


class SpanMarkerV2(nn.Module):
    """Represent spans using their endpoints and the last valid word.

    The final valid word supplies later sequence context to every candidate
    scored in the current run.  Unlike older marker layers, the output size is
    derived from ``span_idx`` and therefore supports rolling candidate windows
    over a longer cached word sequence.
    """

    def __init__(self, hidden_size: int, max_width: int, dropout: float = 0.4):
        super().__init__()
        self.max_width = max_width
        self.project_start = create_projection_layer(hidden_size, dropout)
        self.project_end = create_projection_layer(hidden_size, dropout)
        self.project_context = create_projection_layer(hidden_size, dropout)
        self.out_project = create_projection_layer(hidden_size * 3, dropout, hidden_size)

    def forward(
        self,
        h: torch.Tensor,
        span_idx: torch.Tensor,
        word_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, _, hidden_size = h.shape
        if word_mask is None:
            word_mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        else:
            word_mask = word_mask.bool()

        start_span_rep = extract_elements(self.project_start(h), span_idx[..., 0])
        end_span_rep = extract_elements(self.project_end(h), span_idx[..., 1])

        last_positions = word_mask.long().sum(dim=1).sub(1).clamp_min(0)
        last_context = extract_elements(self.project_context(h), last_positions.unsqueeze(1)).squeeze(1)
        has_words = word_mask.any(dim=1)
        last_context = last_context * has_words.unsqueeze(-1)
        context_span_rep = last_context.unsqueeze(1).expand_as(start_span_rep)

        span_features = torch.cat(
            [start_span_rep, end_span_rep, context_span_rep],
            dim=-1,
        ).relu()
        span_rep = self.out_project(span_features)
        num_starts = span_idx.size(1) // self.max_width
        return span_rep.view(batch_size, num_starts, self.max_width, hidden_size)


class ConvShareV2(nn.Module):
    """Span representation using shared convolution weights (version 2).

    Similar to ConvShare but uses Xavier initialization and no projection layer.

    Attributes:
        max_width (int): Maximum span width to represent.
        conv_weigth (nn.Parameter): Shared convolution weights of shape
            [hidden_size, hidden_size, max_width].
    """

    def __init__(self, hidden_size, max_width):
        """Initialize the ConvShareV2 layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
        """
        super().__init__()

        self.max_width = max_width

        self.conv_weigth = nn.Parameter(torch.randn(hidden_size, hidden_size, max_width))

        nn.init.xavier_normal_(self.conv_weigth)

    def forward(self, x, *args):
        """Compute span representations using shared convolutions.

        Args:
            x (torch.Tensor): Input tensor of shape [B, L, D].
            *args: Additional arguments (unused).

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        span_reps = []

        x = torch.einsum("bld->bdl", x)

        for i in range(self.max_width):
            pad = i
            x_i = F.pad(x, (0, pad), "constant", 0)
            conv_w = self.conv_weigth[:, :, : i + 1]
            out_i = F.conv1d(x_i, conv_w)
            span_reps.append(out_i.transpose(-1, -2))

        out = torch.stack(span_reps, dim=-2)

        return out


class TokenMarker(nn.Module):
    """Marks and projects span endpoints using an MLP.

    A cleaner version of SpanMarker using the create_projection_layer utility.

    Attributes:
        max_width (int): Maximum span width to represent.
        project_start (nn.Module): MLP for projecting start positions.
        project_end (nn.Module): MLP for projecting end positions.
        out_project (nn.Module): Final projection layer.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.4):
        """Initialize the SpanMarkerV0 layer.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            dropout (float, optional): Dropout rate. Defaults to 0.4.
        """
        super().__init__()
        self.project_start = create_projection_layer(hidden_size, dropout)
        self.project_end = create_projection_layer(hidden_size, dropout)

        self.out_project = create_projection_layer(hidden_size * 2, dropout, hidden_size)

    def forward(self, h: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
        """Compute span representations using start and end markers.

        Args:
            h (torch.Tensor): Token representations of shape [B, L, D].
            span_idx (torch.Tensor): Span indices of shape [B, *, 2].

        Returns:
            torch.Tensor: Span representations of shape [B, L, max_width, D].
        """
        start_rep = self.project_start(h)
        end_rep = self.project_end(h)

        start_span_rep = extract_elements(start_rep, span_idx[:, :, 0])
        end_span_rep = extract_elements(end_rep, span_idx[:, :, 1])

        cat = torch.cat([start_span_rep, end_span_rep], dim=-1).relu()

        return self.out_project(cat)


class SpanRepLayer(nn.Module):
    """Factory class for various span representation approaches.

    This class provides a unified interface to instantiate different span
    representation methods based on the specified mode.

    Attributes:
        span_rep_layer (nn.Module): The underlying span representation layer.
    """

    def __init__(
        self,
        hidden_size,
        max_width,
        span_mode,
        context_encoder_config=None,
        **kwargs,
    ):
        """Initialize the SpanRepLayer with the specified mode.

        Args:
            hidden_size (int): Dimension of the hidden representations.
            max_width (int): Maximum span width to represent.
            span_mode (str): Type of span representation to use. Options:
                - 'marker': SpanMarker
                - 'markerV0': SpanMarkerV0
                - 'markerV1': SpanMarkerV1
                - 'markerV2': SpanMarkerV2
                - 'query': SpanQuery
                - 'mlp': SpanMLP
                - 'cat': SpanCAT
                - 'conv_conv': SpanConv with convolution
                - 'conv_max': SpanConv with max pooling
                - 'conv_mean': SpanConv with mean pooling
                - 'conv_sum': SpanConv with sum pooling
                - 'conv_share': ConvShare
            context_encoder_config: Optional DeBERTa-v2, ModernBERT, or RNN
                context-encoder configuration.
            **kwargs: Additional arguments passed to the span representation layer.

        Raises:
            ValueError: If an unknown span_mode is provided.
        """
        super().__init__()

        self.context_encoder = build_context_encoder(
            context_encoder_config,
            input_size=hidden_size,
            output_size=hidden_size,
            dropout=kwargs.get("dropout", 0.0),
        )

        if span_mode == "marker":
            self.span_rep_layer = SpanMarker(hidden_size, max_width, **kwargs)
        elif span_mode == "markerV0":
            self.span_rep_layer = SpanMarkerV0(hidden_size, max_width, **kwargs)
        elif span_mode == "markerV1":
            self.span_rep_layer = SpanMarkerV1(hidden_size, max_width, **kwargs)
        elif span_mode == "markerV2":
            self.span_rep_layer = SpanMarkerV2(hidden_size, max_width, **kwargs)
        elif span_mode == "query":
            self.span_rep_layer = SpanQuery(hidden_size, max_width, trainable=True)
        elif span_mode == "mlp":
            self.span_rep_layer = SpanMLP(hidden_size, max_width)
        elif span_mode == "cat":
            self.span_rep_layer = SpanCAT(hidden_size, max_width)
        elif span_mode == "conv_conv":
            self.span_rep_layer = SpanConv(hidden_size, max_width, span_mode="conv_conv")
        elif span_mode == "conv_max":
            self.span_rep_layer = SpanConv(hidden_size, max_width, span_mode="conv_max")
        elif span_mode == "conv_mean":
            self.span_rep_layer = SpanConv(hidden_size, max_width, span_mode="conv_mean")
        elif span_mode == "conv_sum":
            self.span_rep_layer = SpanConv(hidden_size, max_width, span_mode="conv_sum")
        elif span_mode == "conv_share":
            self.span_rep_layer = ConvShare(hidden_size, max_width)
        elif span_mode == "token_level":
            self.span_rep_layer = TokenMarker(hidden_size, **kwargs)
        else:
            raise ValueError(f"Unknown span mode {span_mode}")

    @property
    def uses_bidirectional_context(self) -> bool:
        """Whether all historical words are re-contextualized on every call."""
        return self.context_encoder.requires_full_recompute

    def supports_direct_scoring(self) -> bool:
        """Return True when this layer's architecture and mode support associative direct scoring."""
        return (
            isinstance(self.context_encoder, IdentityContextEncoder)
            and isinstance(self.span_rep_layer, SpanMarkerV0)
            and _is_unhooked(self)
            and _is_unhooked(self.span_rep_layer)
            and self.span_rep_layer._can_factor_out_project()
        )

    def can_score_directly(self, prompts: torch.Tensor, x: torch.Tensor, span_idx: torch.Tensor) -> bool:
        """Return True when this layer can compute span-label logits directly without materializing spans."""
        return (
            isinstance(self.context_encoder, IdentityContextEncoder)
            and isinstance(self.span_rep_layer, SpanMarkerV0)
            and _is_unhooked(self)
            and _is_unhooked(self.span_rep_layer)
            and self.span_rep_layer.can_score_directly(prompts, x, span_idx)
        )

    def score_spans(
        self,
        x: torch.Tensor,
        span_idx: torch.Tensor,
        prompts: torch.Tensor,
        span_mask: torch.Tensor | None = None,
        *,
        is_standard_grid: bool = False,
    ) -> torch.Tensor:
        """Directly compute span-label compatibility scores via factored associative projection."""
        return self.span_rep_layer.score_spans(
            x, span_idx, prompts, span_mask=span_mask, is_standard_grid=is_standard_grid
        )

    def forward(
        self,
        x,
        span_idx,
        word_mask=None,
        return_words=False,
        compact_words=False,
    ):
        """Forward pass through the selected span representation layer.

        Args:
            x (torch.Tensor): Input tensor, typically of shape [B, L, D].
            span_idx (torch.Tensor): Flattened absolute start/end span indices.
            word_mask (torch.Tensor, optional): Mask for valid word embeddings.
            return_words (bool): Return contextualized words alongside spans.
            compact_words (bool): The supplied words are a valid compact prefix,
                allowing the identity context encoder to return its input view.

        Returns:
            torch.Tensor: Span representations, typically of shape
                [B, L, max_width, D].
        """
        if word_mask is None:
            word_mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if compact_words and isinstance(self.context_encoder, IdentityContextEncoder):
            contextualized = x
        else:
            contextualized = self.context_encoder(x, word_mask)

        if isinstance(self.span_rep_layer, SpanMarkerV2):
            span_rep = self.span_rep_layer(contextualized, span_idx, word_mask)
        else:
            span_rep = self.span_rep_layer(contextualized, span_idx)

        if return_words:
            return span_rep, contextualized
        return span_rep
