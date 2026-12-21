# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2025-2026, the FirePFN authors (modifications).
#
# Re-implementation of the Kumo-Tabular row embedding from NVIDIA structured-data-models
# (https://github.com/NVIDIA/structured-data-models), licensed under the Apache License 2.0.
# Modified by the FirePFN authors: state-dict compatible re-implementation with the efficiency
# changes listed below (shared group projection, chunked/streamed no-grad inference, recompute),
# per-table column counts and split context/query encoding. The pretrained weights it loads are
# licensed separately under OpenMDW-1.1 (see LICENSES/).
"""Kumo-Tabular table encoder, ported from NVIDIA structured-data-models (sdm, Apache-2.0):
sdm/models/kumo/tabular/{row_embedding,cell_embedding,block}.py, sdm/models/tabfm/cell_embedding.py,
sdm/nn/{attention,scaling,set_transformer,rope}.py.

    x (B, R, C) --mean-impute (context rows)--> CellEmbedding --> (B, R, C, D)   one token per column
    + label embedding on the context rows
    for i in 1..K:
        column attention  inducing points <- context rows (LogScale), every row <- inducing points
        row attention     [readout x Kr, C cells] per row (RoPE, GatedLogScale, padded columns masked);
                          the last one is the read-out: only the readout tokens are queries
    -> RMSNorm -> concat readout tokens -> (B, R, Kr * D)

Main components (as in sdm):
  * cell embedding: sin/cos features only (no raw value), F frequencies per position in the
    feature group, one Linear shared by the group's cells, separate frequencies/Linear for
    categorical columns (optional), learned missingness projection (always on);
  * Kumo's transformer block: RMSNorm with separate norms for the query and key/value inputs,
    per-head QK RMSNorm (no affine), fused QKV, 2x GELU MLP, attention-out and MLP-out zero-init;
  * temperatures: LogScale (a_h * log n) for inducing points -> rows, GatedLogScale on the row
    axis (n = readout tokens + valid columns), none for rows -> inducing points;
  * per-table column counts: feature groups wrap around each table's own columns and padded
    columns are masked out of row attention;
  * labels >= max_classes raise instead of being folded onto other classes;
  * regression (Kumo's regressor release): the context-standardized target z enters through a
    bias-free Linear(1, D) (sdm's y_lin) instead of the class embedding.

Efficiency (training is gradient-enabled; everything else takes the no-grad path):
  * the group's cells share one Linear, so the projection runs on the per-group SUM of the sin/cos
    features: (B, R, C, 2F) instead of (B, R, C, G * 2F) -- G times less matmul input -- and the
    cell embedding is recomputed in backward instead of keeping the fp32 (B, R, C, G, F) sin/cos
    tensors alive (checkpoint_cells);
  * the inducing points' query projection runs once on (M, D), not on a (B, C, M, D) expansion;
  * RoPE cos/sin are built once per forward and shared by all row blocks;
  * recompute: tables are independent, so each layer is checkpointed per chunk of tables --
    backward holds one chunk's activations, not the micro-batch's (~4 GB per table and layer at
    2048 rows x 100 columns, D=192: per-block checkpointing over the whole batch does not fit);
  * affine RMSNorms run their weight in the input dtype (fused kernel under autocast);
  * padding columns are trimmed by the caller; masks (which rule out the flash kernel) only appear
    when the tables of a batch differ in width;
  * no-grad path: one preallocated (B, R, Kr + C, D) buffer written in place (no torch.cat per
    block), column summaries computed in column chunks, everything else in row chunks of at most
    ~infer_chunk_elems elements -- both axes are independent there, so results are identical.
"""
from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint

# CUDA attention kernels accept at most 65,535 batch entries per call (sdm/nn/attention.py).
_MAX_SDPA_BATCH = 65_535

# TabTune: upstream imports the fused-kernel helpers below at module import, and each of them
# imports `triton`. They are loaded lazily here, the first time a CUDA tensor reaches them
# (kernels.use_triton also honours TABTUNE_FIREPFN_KERNELS=torch); behaviour on CUDA is unchanged.
import os as _os  # noqa: E402

from .kernels import triton_available as _triton_available, use_triton as _use_triton  # noqa: E402


def _rms_norm(x, normalized_shape, weight=None, eps=None):  # (F.rms_norm; fused when no grad)
    if x.is_cuda and _use_triton(x):
        from .triton_rmsnorm import rms_norm

        return rms_norm(x, normalized_shape, weight, eps)
    return F.rms_norm(x, normalized_shape, weight, eps)


def _fused_rope(x, cos, sin):  # (None if not applicable)
    if x.is_cuda and _use_triton(x):
        from .triton_rope import apply_rope

        return apply_rope(x, cos, sin)
    return None


def _gate_on() -> bool:
    return _triton_available() and _os.environ.get("FIREPFN_FUSED_GATE", "1") != "0"


def _fused_gate(q, sc, g):  # (None if not applicable)
    if q.is_cuda and _use_triton(q):
        from .triton_rope import gated_log_scale

        return gated_log_scale(q, sc, g)
    return None


def _fused_block_tail(block, attn, query, out=None):  # (None if not applicable)
    if attn.is_cuda and _use_triton(attn):
        from .triton_kumo_block import block_tail

        return block_tail(block, attn, query, out)
    return None


class _LazyLean:
    """Stand-in for ``from . import kumo_lean as _lean`` (low-traffic no-grad blocks;
    FIREPFN_LEAN_KUMO=0 disables); every call site also checks ``buf.is_cuda``."""

    @staticmethod
    def enabled() -> bool:
        from .kernels import kernel_mode

        return (_triton_available() and kernel_mode() != "torch"
                and _os.environ.get("FIREPFN_LEAN_KUMO", "1") != "0")

    def __getattr__(self, name):
        from . import kumo_lean

        return getattr(kumo_lean, name)


_lean = _LazyLean()


def _gate_fusable(q: Tensor) -> bool:
    return q.is_cuda and not torch.is_grad_enabled() and _gate_on()


def _no_wd(p: nn.Parameter) -> nn.Parameter:
    p._no_weight_decay = True
    return p


class _RMSNorm(nn.RMSNorm):
    """nn.RMSNorm with its weight cast to the input dtype. Under autocast the residual stream is
    bf16, and an fp32 weight rules out the fused kernel (slower, fp32 intermediates kept for
    backward). Same parameters/state-dict keys as nn.RMSNorm."""

    def forward(self, x: Tensor) -> Tensor:
        w = None if self.weight is None else self.weight.to(x.dtype)
        return _rms_norm(x, self.normalized_shape, w, self.eps)


def _head_norm(norm: nn.RMSNorm, x: Tensor) -> Tensor:
    """The per-head q/k nn.RMSNorm, through the fused no-grad kernel when possible."""
    return _rms_norm(x, norm.normalized_shape, norm.weight, norm.eps)


# ---------------------------------------------------------------------- #
#  Attention pieces
# ---------------------------------------------------------------------- #

class LogScale(nn.Module):
    """q * a_h * log(max(n, 1)) with a_h ~ U[0, 1) per head (sdm.nn.LogScale). q: (..., H, L, d);
    key_len: int, or a tensor broadcastable against q (one length per table)."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.head_scale = _no_wd(nn.Parameter(torch.rand(num_heads)))

    def forward(self, q: Tensor, key_len: Union[int, Tensor]) -> Tensor:
        if isinstance(key_len, Tensor):
            log_n = key_len.float().clamp(min=1.0).log().to(q.dtype)
        else:
            log_n = math.log(max(key_len, 1))
        return q * (self.head_scale.to(q.dtype).view(-1, 1, 1) * log_n)


class GatedLogScale(LogScale):
    """LogScale * (1 + tanh(g(q))), g a per-head MLP with zero-init output (sdm.nn.GatedLogScale)."""

    def __init__(self, head_dim: int, num_heads: int, hidden: int = 64):
        super().__init__(num_heads)
        self.gate = nn.Sequential(nn.Linear(head_dim, hidden), nn.GELU(), nn.Linear(hidden, head_dim))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, q: Tensor, key_len: Union[int, Tensor]) -> Tensor:
        g = self.gate(q)
        if isinstance(key_len, int) and _gate_fusable(q):
            # one fused pass instead of mul / tanh / add / mul, bit-identical (triton_rope.py)
            sc = self.head_scale.to(q.dtype).view(-1, 1, 1) * math.log(max(key_len, 1))
            y = _fused_gate(q, sc, g)
            if y is not None:
                return y
        return super().forward(q, key_len) * (1 + g.tanh())


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """split_half RoPE over positions 0..L-1. x: (..., L, d); cos/sin: (>= L, d/2) fp32.
    Without autograd on CUDA: fused Triton kernel, bit-identical (triton_rope.py)."""
    y = _fused_rope(x, cos, sin)
    if y is not None:
        return y
    L = x.shape[-2]
    cos, sin = cos[:L].to(x.dtype), sin[:L].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _broadcast_shapes(*shapes) -> torch.Size:
    """torch.broadcast_shapes for plain shapes. torch's runs through torch._refs, whose first
    call imports torch.fx.experimental.symbolic_shapes and sympy (~0.1 s of a fresh process)."""
    n = max(len(s) for s in shapes)
    out = [1] * n
    for s in shapes:
        for i, d in enumerate(s, start=n - len(s)):
            if d != 1:
                if out[i] not in (1, d):
                    raise RuntimeError(f"shapes {shapes} are not broadcastable")
                out[i] = d
    return torch.Size(out)


def _sdpa(q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor]) -> Tensor:
    """SDPA over arbitrary, broadcastable batch dims. q: (..., H, Lq, d), k/v: (..., H, Lk, d),
    mask: (..., 1, 1, Lk) bool (True = attend) or None."""
    shapes = [q.shape[:-3], k.shape[:-3]] + ([mask.shape[:-3]] if mask is not None else [])
    batch = _broadcast_shapes(*shapes)
    q = q.expand(batch + q.shape[-3:]).reshape(-1, *q.shape[-3:])
    k = k.expand(batch + k.shape[-3:]).reshape(-1, *k.shape[-3:])
    v = v.expand(batch + v.shape[-3:]).reshape(-1, *v.shape[-3:])
    if mask is not None:
        mask = mask.expand(batch + mask.shape[-3:]).reshape(-1, *mask.shape[-3:])
    n = q.shape[0]
    if n <= _MAX_SDPA_BATCH:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        out = torch.cat([
            F.scaled_dot_product_attention(
                q[i:i + _MAX_SDPA_BATCH], k[i:i + _MAX_SDPA_BATCH], v[i:i + _MAX_SDPA_BATCH],
                attn_mask=None if mask is None else mask[i:i + _MAX_SDPA_BATCH],
            )
            for i in range(0, n, _MAX_SDPA_BATCH)
        ])
    return out.view(batch + out.shape[-3:])


class KumoBlock(nn.Module):
    """sdm's KumoTabularTransformerBlock: x = q + Attn(norm_q(q), norm_kv(kv)); x = x + MLP(x).

    Fused QKV weight; q/k get (RoPE then) a per-head RMSNorm without affine, then the optional
    query scaling; attention-out and the MLP's last Linear start at zero, so every block starts as
    the identity. query may have fewer batch dims than kv (inducing points: (M, D))."""

    def __init__(self, dim: int, num_heads: int, query_scaling: Optional[nn.Module] = None):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.query_norm = _RMSNorm(dim)
        self.kv_norm = _RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_head_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        self.k_head_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        self.query_scaling = query_scaling
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(_RMSNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        for lin in (self.out, self.mlp[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)   # (..., H, L, d)

    def forward(
        self,
        query: Tensor,                                    # (..., Lq, D)
        kv: Tensor,                                       # (..., Lk, D)
        key_len: Union[int, Tensor, None] = None,         # for query_scaling
        key_mask: Optional[Tensor] = None,                # (..., 1, 1, Lk) bool
        rope: Optional[tuple] = None,                     # (cos, sin)
        out: Optional[Tensor] = None,                     # optional destination (may alias query)
    ) -> Tensor:
        D = self.dim
        w_q, w_kv = self.qkv.weight.split([D, 2 * D])
        b_q, b_kv = self.qkv.bias.split([D, 2 * D])
        q = self._heads(F.linear(self.query_norm(query), w_q, b_q))
        k, v = (self._heads(t) for t in F.linear(self.kv_norm(kv), w_kv, b_kv).chunk(2, dim=-1))
        if rope is not None:
            q, k = _apply_rope(q, *rope), _apply_rope(k, *rope)
        q, k = _head_norm(self.q_head_norm, q), _head_norm(self.k_head_norm, k)
        if self.query_scaling is not None:
            q = self.query_scaling(q, key_len)
        # Autocast runs RMSNorm in fp32 while v comes out of the Linear in bf16/fp16.
        attn = _sdpa(q.to(v.dtype), k.to(v.dtype), v, key_mask)
        # No grad on CUDA: out projection + residual + MLP + residual in one Triton pass.
        y = _fused_block_tail(self, attn, query, out)
        if y is not None:
            return y
        x = query + self.out(attn.transpose(-3, -2).flatten(-2))
        y = x + self.mlp(x)
        if out is not None:
            out.copy_(y)
            return out
        return y


class KumoInducedBlock(nn.Module):
    """Column attention (sdm InducedTransformerBlock): M inducing points read the context rows
    (LogScale over the number of context rows), then every row reads the inducing points."""

    def __init__(self, dim: int, num_heads: int, num_inds: int):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.empty(num_inds, dim))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing_block = KumoBlock(dim, num_heads, LogScale(num_heads))
        self.output_block = KumoBlock(dim, num_heads, None)

    def summarize(self, ctx: Tensor) -> Tensor:
        """(..., N_ctx, D) -> (..., M, D)."""
        return self.inducing_block(self.inducing_points.to(ctx.dtype), ctx, key_len=ctx.shape[-2])

    def read(self, x: Tensor, summary: Tensor, out: Optional[Tensor] = None) -> Tensor:
        """(..., R, D), (..., M, D) -> (..., R, D) (written to `out` if given; may alias x)."""
        return self.output_block(x, summary, out=out)


# ---------------------------------------------------------------------- #
#  Cell embedding
# ---------------------------------------------------------------------- #

class KumoCellEmbedding(nn.Module):
    """One token per column c from its feature group (c, c+1, c+3, ..., c + 2^(G-1) - 1), wrapped
    around the table's own column count:

        token = sum_g (W_t(g) [sin(x_g f_{t,g}), cos(x_g f_{t,g})] + b_t(g)) + W_nan m

    t(g) = numerical/categorical type of the g-th cell, f_{t,g} in R^F learned per type and group
    position (N(0, 1) init, no 2*pi, as in sdm), W_t one Linear per type shared by all group
    positions, m the group's missingness indicators. Because W_t is shared, the projection is
    applied to the per-type SUM of the group's sin/cos features.
    """

    def __init__(self, dim: int, group_size: int = 3, num_frequencies: int = 32, categorical: bool = False):
        super().__init__()
        self.group_size = group_size
        self.num_freq = _no_wd(nn.Parameter(torch.randn(group_size, num_frequencies)))
        self.num_lin = nn.Linear(2 * num_frequencies, dim)
        # Only built when a categorical mask will actually be passed: parameters that never get a
        # gradient break DDP without find_unused_parameters.
        self.categorical = categorical
        if categorical:
            self.cat_freq = _no_wd(nn.Parameter(torch.randn(group_size, num_frequencies)))
            self.cat_lin = nn.Linear(2 * num_frequencies, dim)
        self.nan_lin = nn.Linear(group_size, dim, bias=False)

    def group_index(self, C: int, num_columns: Optional[Tensor], device) -> Tensor:
        """(C, G), or (B, C, G) wrapping around each table's num_columns."""
        idx = torch.arange(C, device=device)[:, None] + (2 ** torch.arange(self.group_size, device=device) - 1)
        if num_columns is None:
            return idx % C
        return idx % num_columns.clamp(min=1)[:, None, None]

    @staticmethod
    def _gather(t: Tensor, idx: Tensor) -> Tensor:
        """t: (B, R, C) or (B, C); idx (C, G) or (B, C, G) -> (B, R, C, G) or (B, C, G)."""
        if idx.dim() == 2:
            return t[..., idx]
        if t.dim() == 2:
            return t.gather(-1, idx.flatten(1)).view_as(idx)
        B, R, _ = t.shape
        return t.gather(-1, idx.flatten(1)[:, None, :].expand(B, R, -1)).unflatten(-1, idx.shape[1:])

    @staticmethod
    def _fourier_sum(xg: Tensor, freq: Tensor, weight: Optional[Tensor] = None) -> Tensor:
        """sum_g [sin(x_g f_g), cos(x_g f_g)] (* weight_g): (B, R, C, G) -> (B, R, C, 2F), fp32."""
        z = xg.float().unsqueeze(-1) * freq.float()                         # (B, R, C, G, F)
        s, c = z.sin(), z.cos()
        if weight is not None:
            s, c = s * weight, c * weight
        return torch.cat([s.sum(-2), c.sum(-2)], dim=-1)

    def forward(
        self,
        x: Tensor,                                   # (B, R, C), finite
        missing: Tensor,                             # (B, R, C) bool
        num_columns: Optional[Tensor] = None,        # (B,)
        categorical_mask: Optional[Tensor] = None,   # (B, C) bool
    ) -> Tensor:                                     # (B, R, C, D)
        idx = self.group_index(x.shape[-1], num_columns, x.device)
        xg = self._gather(x, idx)                                           # (B, R, C, G)
        mg = self._gather(missing, idx)
        dtype = torch.get_autocast_dtype("cuda") if x.is_cuda and torch.is_autocast_enabled("cuda") else x.dtype
        if categorical_mask is None or not self.categorical:
            s = self._fourier_sum(xg, self.num_freq)
            out = F.linear(s.to(dtype), self.num_lin.weight.to(dtype)) + self.group_size * self.num_lin.bias.to(dtype)
        else:
            cg = self._gather(categorical_mask, idx).unsqueeze(1).unsqueeze(-1)   # (B, 1, C, G, 1)
            s_num = self._fourier_sum(xg, self.num_freq, (~cg).to(torch.float32))
            s_cat = self._fourier_sum(xg, self.cat_freq, cg.to(torch.float32))
            n_cat = cg.sum(-2).to(dtype)                                    # (B, 1, C, 1)
            out = (F.linear(s_num.to(dtype), self.num_lin.weight.to(dtype))
                   + F.linear(s_cat.to(dtype), self.cat_lin.weight.to(dtype))
                   + (self.group_size - n_cat) * self.num_lin.bias.to(dtype)
                   + n_cat * self.cat_lin.bias.to(dtype))
        return out + F.linear(mg.to(dtype), self.nan_lin.weight.to(dtype))


# ---------------------------------------------------------------------- #
#  Encoder
# ---------------------------------------------------------------------- #

class KumoTableEncoder(nn.Module):
    """Kumo-Tabular row embedding; returns (B, R, num_readout * dim)."""

    def __init__(
        self,
        dim: int,
        num_blocks: int = 4,
        num_heads: int = 4,
        num_inds: int = 128,
        num_readout: int = 4,
        group_size: int = 3,
        num_frequencies: int = 32,
        max_classes: int = 10,
        categorical: bool = False,
        rope_base: float = 100_000,
        row_gate_hidden: int = 64,
        checkpoint_cells: bool = True,
        recompute: bool = False,
        recompute_min_elems: int = 0,
        recompute_chunk_elems: int = 2**26,
        infer_chunk_elems: int = 2**26,
        regression: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.regression = regression
        self.num_readout = num_readout
        self.max_classes = max_classes
        self.checkpoint_cells = checkpoint_cells
        # Gradient checkpointing for micro-steps whose (B, R, Kr + C, D) token tensor has at least
        # recompute_min_elems elements (decided once per forward). Tables are
        # independent in the encoder, so every layer is checkpointed per chunk of tables with at
        # most ~recompute_chunk_elems token elements: backward then holds one chunk's activations
        # (~50 token-sized tensors per layer) instead of the whole micro-batch's.
        self.recompute = recompute
        self.recompute_min_elems = recompute_min_elems
        self.recompute_chunk_elems = recompute_chunk_elems
        self.infer_chunk_elems = infer_chunk_elems

        self.cell = KumoCellEmbedding(dim, group_size, num_frequencies, categorical)
        # Labels of the context rows: class embedding, or for regression a bias-free Linear(1, D)
        # on the context-standardized target (the only tensor in which Kumo-Tabular's regressor
        # row embedding differs from the classifier's).
        self.y_emb = None if regression else nn.Embedding(max_classes, dim)
        self.y_lin = nn.Linear(1, dim, bias=False) if regression else None
        self.readout_tokens = nn.Parameter(torch.empty(num_readout, dim))
        nn.init.trunc_normal_(self.readout_tokens, std=0.02)

        head_dim = dim // num_heads
        assert head_dim % 2 == 0, "RoPE needs an even head dimension"
        self._rope_head_dim, self._rope_base = head_dim, rope_base
        self.init_nonpersistent_buffers()
        self.col_blocks = nn.ModuleList([KumoInducedBlock(dim, num_heads, num_inds) for _ in range(num_blocks)])
        self.row_blocks = nn.ModuleList([
            KumoBlock(dim, num_heads, GatedLogScale(head_dim, num_heads, row_gate_hidden))
            for _ in range(num_blocks)
        ])
        self.out_norm = _RMSNorm(dim)

    def init_nonpersistent_buffers(self):
        """(Re)compute the buffers that checkpoints do not store (firepfn.loading.load_model
        builds the model on the meta device and calls this after loading the weights)."""
        d = self._rope_head_dim
        self.register_buffer(
            "rope_inv_freq",
            1.0 / (self._rope_base ** (torch.arange(0, d, 2).float() / d)),
            persistent=False,
        )

    # ------------------------------------------------------------------ #
    #  helpers
    # ------------------------------------------------------------------ #

    def _rope(self, length: int):
        f = torch.arange(length, device=self.rope_inv_freq.device, dtype=torch.float32)[:, None] * self.rope_inv_freq
        return f.cos(), f.sin()

    def _row_key_info(self, num_columns: Optional[Tensor], C: int):
        """key_len for GatedLogScale and the padded-column mask; shaped for (B, R, H, L, d)."""
        K = self.num_readout
        if num_columns is None:
            return K + C, None
        n = (K + num_columns.clamp(max=C)).view(-1, 1, 1, 1, 1)
        mask = torch.arange(K + C, device=num_columns.device).view(1, 1, 1, 1, -1) < n
        return n, mask

    def impute(self, x: Tensor, train_size: int, impute_mean: Optional[Tensor] = None):
        """NaN/inf -> column mean over the finite context rows (0 if none), as Kumo's cell embedding.
        Returns (x, missing, impute_mean (B, 1, C))."""
        missing = ~torch.isfinite(x)
        if impute_mean is None:
            ctx, ok = x[:, :train_size], ~missing[:, :train_size]
            impute_mean = torch.where(ok, ctx, 0.0).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1)
        return torch.where(missing, impute_mean, x), missing, impute_mean

    def _label_emb(self, y: Tensor) -> Tensor:
        """(B, R_train) class indices (or z for regression) -> (B, R_train, D)."""
        if self.regression:
            return self.y_lin(y.float().unsqueeze(-1).to(self.y_lin.weight.dtype))
        return self.y_emb(y.long())

    def _check_labels(self, y: Tensor):
        if self.regression:
            return
        if not self.training and y.numel() and int(y.max()) >= self.max_classes:
            raise ValueError(
                f"label {int(y.max())} >= max_classes={self.max_classes}: the Kumo encoder does not fold "
                "classes; reduce the class count first (Kumo uses an ECOC wrapper for this)."
            )

    def _embed(self, x, missing, num_columns, categorical_mask):
        if self.checkpoint_cells and torch.is_grad_enabled():
            return checkpoint(self.cell, x, missing, num_columns, categorical_mask, use_reentrant=False)
        return self.cell(x, missing, num_columns, categorical_mask)


    # ------------------------------------------------------------------ #
    #  forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x: Tensor,                                   # (B, R, C), may contain NaN/inf
        y_train: Tensor,                             # (B, R_train) labels >= 0
        num_columns: Optional[Tensor] = None,        # (B,) valid (leading) columns per table
        categorical_mask: Optional[Tensor] = None,   # (B, C) bool
    ) -> Tensor:                                     # (B, R, Kr * D)
        if not torch.is_grad_enabled():
            return self.encode(x, y_train, num_columns, categorical_mask)[0]
        B, R, C = x.shape
        Rt, K = y_train.shape[1], self.num_readout
        self._check_labels(y_train)
        x, missing, _ = self.impute(x, Rt)
        cells = self._embed(x, missing, num_columns, categorical_mask)    # (B, R, C, D)
        cells = cells + F.pad(self._label_emb(y_train), (0, 0, 0, R - Rt)).unsqueeze(2).to(cells.dtype)
        key_len, key_mask = self._row_key_info(num_columns, C)
        rope = self._rope(K + C)
        readout = self.readout_tokens.to(cells.dtype).expand(B, R, K, self.dim)
        last = len(self.col_blocks) - 1
        if not (self.recompute and B * R * (K + C) * self.dim >= self.recompute_min_elems):
            for i in range(last + 1):
                cells, readout = self._layer(i, cells, readout, Rt, key_len, key_mask, rope)
            return self.out_norm(readout).flatten(-2)

        step = max(1, self.recompute_chunk_elems // (R * (K + C) * self.dim))
        chunks = [slice(b, b + step) for b in range(0, B, step)]
        per_table = lambda t, s: t[s] if isinstance(t, Tensor) and t.shape[0] == B else t   # noqa: E731
        for i in range(last + 1):
            outs = [
                checkpoint(self._layer, i, cells[s], readout[s], Rt, per_table(key_len, s),
                           per_table(key_mask, s), rope, use_reentrant=False)
                for s in chunks
            ]
            readout = torch.cat([o[1] for o in outs])
            cells = None if i == last else torch.cat([o[0] for o in outs])
        return self.out_norm(readout).flatten(-2)

    def _layer(self, i, cells, readout, train_size, key_len, key_mask, rope):
        """Column then row attention of block i -> (cells, readout); the last block only updates
        the readout tokens (cells is returned as None)."""
        K = self.num_readout
        cells = self._col_step(self.col_blocks[i], cells, train_size)
        tokens = torch.cat([readout.to(cells.dtype), cells], dim=2)        # (B, R, K + C, D)
        row = self.row_blocks[i]
        if i < len(self.row_blocks) - 1:
            tokens = row(tokens, tokens, key_len, key_mask, rope)
            readout, cells = tokens.split([K, tokens.shape[2] - K], dim=2)
            return cells, readout
        return None, row(tokens[:, :, :K], tokens, key_len, key_mask, rope)

    @staticmethod
    def _col_step(col: KumoInducedBlock, cells: Tensor, train_size: int) -> Tensor:
        ct = cells.transpose(1, 2)                                          # (B, C, R, D)
        return col.read(ct, col.summarize(ct[:, :, :train_size])).transpose(1, 2)

    # ------------------------------------------------------------------ #
    #  no-grad path / split inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def encode(
        self,
        x: Tensor,
        y_train: Optional[Tensor],
        num_columns: Optional[Tensor] = None,
        categorical_mask: Optional[Tensor] = None,
        cache: Optional[dict] = None,
    ):
        """No-grad forward. Without `cache`, the first y_train.shape[1] rows are the context and the
        returned cache holds what queries need later (impute means, per-block column summaries).
        With `cache` (from a context-only call), every row of x is a query (y_train is ignored).
        Returns (rows (B, R, Kr * D), cache)."""
        B, R, C = x.shape
        K, D = self.num_readout, self.dim
        if cache is None:
            Rt = y_train.shape[1]
            self._check_labels(y_train)
            x, missing, impute_mean = self.impute(x, Rt)
        else:
            Rt = 0
            x, missing, impute_mean = self.impute(x, 0, cache["impute_mean"])
        # Cell embedding in row chunks written straight into the block buffer: each row is embedded
        # independently, and the full-size fp32 Fourier temporaries (B, R, C, G, F) plus a separate
        # (B, R, C, D) cells tensor next to `buf` used to set the peak memory on wide/long tables.
        cell_step = max(1, self.infer_chunk_elems // max(B * C * self.cell.num_freq.numel(), 1))
        buf = None
        for r in range(0, max(R, 1), cell_step):
            cells = self.cell(x[:, r:r + cell_step], missing[:, r:r + cell_step], num_columns,
                              categorical_mask)                             # (B, r_chunk, C, D)
            if buf is None:
                buf = cells.new_empty(B, R, K + C, D)
                buf[:, :, :K] = self.readout_tokens.to(buf.dtype)
            buf[:, r:r + cell_step, K:] = cells
            del cells
        if Rt:
            buf[:, :Rt, K:] += self._label_emb(y_train).unsqueeze(2).to(buf.dtype)
        key_len, key_mask = self._row_key_info(num_columns, C)
        rope = self._rope(K + C)

        summaries = []
        row_step = max(1, self.infer_chunk_elems // max(B * (K + C) * D, 1))
        last = len(self.col_blocks) - 1
        lean = _lean.enabled() and buf.is_cuda and buf.dtype == torch.bfloat16
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            if cache is None:
                ctx = buf[:, :Rt, K:].transpose(1, 2)                       # (B, C, Rt, D)
                col_step = max(1, self.infer_chunk_elems // max(B * Rt * D, 1))
                if lean:
                    summary = torch.cat([_lean.summarize_block(col.inducing_block, col.inducing_points,
                                                               ctx[:, c:c + col_step])
                                         for c in range(0, C, col_step)], dim=1)
                else:
                    summary = torch.cat([col.summarize(ctx[:, c:c + col_step]) for c in range(0, C, col_step)], dim=1)
            else:
                summary = cache["summaries"][i]
            summaries.append(summary)
            lean = _lean.enabled() and buf.is_cuda and buf.dtype == torch.bfloat16
            for r in range(0, R, row_step):
                chunk = buf[:, r:r + row_step]
                if lean:
                    _lean.read_block(col.output_block, chunk[:, :, K:], summary)
                    _lean.row_block(row, chunk, K, i == last, key_len, key_mask, rope)
                    continue
                chunk[:, :, K:] = col.read(chunk[:, :, K:].transpose(1, 2), summary).transpose(1, 2)
                if i < last:
                    row(chunk, chunk, key_len, key_mask, rope, out=chunk)
                else:
                    row(chunk[:, :, :K], chunk, key_len, key_mask, rope, out=chunk[:, :, :K])
        rows = self.out_norm(buf[:, :, :K]).flatten(-2)
        return rows, {"impute_mean": impute_mean, "summaries": summaries}

    # ------------------------------------------------------------------ #
    #  streaming context encoding (very long contexts)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _online_summary(col: "KumoInducedBlock", key_len: int, chunks):
        """col.summarize(all context cells) from an iterator of cell chunks (B, C, n, D), with the
        inducing-point attention accumulated by online softmax (fp32) over the chunks. Mirrors
        KumoBlock.forward(inducing_points, ctx, key_len) with LogScale query scaling; q/k are
        rounded to the value dtype first, as _sdpa does."""
        blk = col.inducing_block
        D = blk.dim
        w_q, w_kv = blk.qkv.weight.split([D, 2 * D])
        b_q, b_kv = blk.qkv.bias.split([D, 2 * D])
        m = l = acc = q = query = None
        scale = blk.head_dim ** -0.5
        for ct in chunks:
            if q is None:
                query = col.inducing_points.to(ct.dtype)
                q = blk._heads(F.linear(blk.query_norm(query), w_q, b_q))          # (H, M, d)
                q = blk.query_scaling(_head_norm(blk.q_head_norm, q), key_len)
            k, v = (blk._heads(t) for t in F.linear(blk.kv_norm(ct), w_kv, b_kv).chunk(2, dim=-1))
            k = _head_norm(blk.k_head_norm, k)                                                 # (B, C, H, n, d)
            qf = q.to(v.dtype).float()
            s = torch.matmul(qf, k.to(v.dtype).float().transpose(-1, -2)) * scale   # (B, C, H, M, n)
            del k
            m_new = s.amax(-1) if m is None else torch.maximum(m, s.amax(-1))
            p = torch.exp(s - m_new.unsqueeze(-1))
            del s
            pv = torch.matmul(p, v.float())
            if m is None:
                l, acc = p.sum(-1), pv
            else:
                corr = torch.exp(m - m_new)
                l = l * corr + p.sum(-1)
                acc = acc * corr.unsqueeze(-1) + pv
            m = m_new
            del p, pv, v
        attn = (acc / l.unsqueeze(-1)).to(query.dtype)                             # (B, C, H, M, d)
        x = query + blk.out(attn.transpose(-3, -2).flatten(-2))
        return x + blk.mlp(x)

    @torch.no_grad()
    def encode_context_stream(self, x, y, write, num_columns=None, pre=None, chunk_elems=2**28,
                              summary_rows=None, generator=None):
        """encode_context() for contexts whose (B, R, K + C, D) token tensor does not fit.

        Rows interact only through the per-block column summaries (inducing points attending over
        all context rows); given summaries 0..i-1, a row's cells entering block i depend on that
        row alone. So summary i is computed in a streaming pass over the context rows that
        re-embeds each row chunk and re-runs blocks 0..i-1 on it (online-softmax accumulation),
        and a final pass runs all blocks per chunk with the finished summaries. Memory: one row
        chunk of tokens; compute: 1 + sum_i i block passes over the summary rows instead of one.

        x: (B, N, C) raw features (may hold NaN/inf); pre(x_chunk) -> float input of the encoder
        (Kumo input norm) or None; y: (B, N) labels; write(s, e, rows) receives the (B, n, Kr * D)
        output of rows [s, e). summary_rows: compute the summaries on that many randomly chosen
        context rows instead of all (approximation; LogScale still uses the full row count).
        Returns the encoder cache (impute means, summaries) for encode_queries()."""
        B, N, C = x.shape
        K, D = self.num_readout, self.dim
        self._check_labels(y)
        pre = pre if pre is not None else (lambda t: t.float())
        step = max(1, chunk_elems // max(B * (K + C) * D, 1))
        # Impute means: finite mean of the (normalized) context column, as impute() computes it.
        tot = cnt = None
        for s in range(0, N, step):
            xc = pre(x[:, s:s + step])
            ok = torch.isfinite(xc)
            ts = torch.where(ok, xc, 0.0).sum(1, keepdim=True, dtype=torch.float64)
            tc = ok.sum(1, keepdim=True)
            tot, cnt = (ts, tc) if tot is None else (tot + ts, cnt + tc)
            del xc, ok
        impute_mean = (tot / cnt.clamp(min=1)).float()                    # (B, 1, C)
        key_len, key_mask = self._row_key_info(num_columns, C)
        rope = self._rope(K + C)
        last = len(self.col_blocks) - 1

        def tokens(rows):
            if isinstance(rows, slice):
                xc, yc = x[:, rows], y[:, rows]
            else:
                xc, yc = x.index_select(1, rows), y.index_select(1, rows)
            xc = pre(xc)
            missing = ~torch.isfinite(xc)
            xc = torch.where(missing, impute_mean, xc)
            cells = self.cell(xc, missing, num_columns, None)             # (B, n, C, D)
            buf = cells.new_empty(B, cells.shape[1], K + C, D)
            buf[:, :, :K] = self.readout_tokens.to(buf.dtype)
            buf[:, :, K:] = cells
            del cells, xc, missing
            buf[:, :, K:] += self._label_emb(yc).unsqueeze(2).to(buf.dtype)
            return buf

        def run_blocks(t, summaries, upto):
            for i in range(upto):
                col, row = self.col_blocks[i], self.row_blocks[i]
                t[:, :, K:] = col.read(t[:, :, K:].transpose(1, 2), summaries[i]).transpose(1, 2)
                if i < last:
                    t.copy_(row(t, t, key_len, key_mask, rope))
                else:
                    t[:, :, :K] = row(t[:, :, :K], t, key_len, key_mask, rope)
            return t

        if summary_rows is not None and summary_rows < N:
            idx = torch.randperm(N, device=x.device, generator=generator)[:summary_rows].sort().values
            sum_chunks = [idx[s:s + step] for s in range(0, len(idx), step)]
        else:
            sum_chunks = [slice(s, min(N, s + step)) for s in range(0, N, step)]
        # online-softmax scores are (B, C, H, M, n) fp32: sub-chunk the rows to bound them
        blk0 = self.col_blocks[0].inducing_block
        M = self.col_blocks[0].inducing_points.shape[0]
        sub = max(1, (chunk_elems // 4) // max(B * C * blk0.num_heads * M, 1))

        from .stream_infer import phase
        summaries = []
        for i in range(last + 1):
            def chunks(i=i):
                for rows in sum_chunks:
                    ct = run_blocks(tokens(rows), summaries, i)[:, :, K:].transpose(1, 2)   # (B, C, n, D)
                    for a in range(0, ct.shape[2], sub):
                        yield ct[:, :, a:a + sub]
                    del ct
            with phase(f"encoder summary pass {i}"):
                summaries.append(self._online_summary(self.col_blocks[i], N, chunks()))
        with phase("encoder final pass"):
            for s in range(0, N, step):
                t = run_blocks(tokens(slice(s, min(N, s + step))), summaries, last + 1)
                write(s, min(N, s + step), self.out_norm(t[:, :, :K]).flatten(-2))
                del t
        return {"impute_mean": impute_mean, "summaries": summaries}

    def encode_context(self, x, y, num_columns=None, categorical_mask=None):
        """Labelled rows only. Returns (rows (B, N, Kr * D), cache)."""
        return self.encode(x, y, num_columns, categorical_mask)

    def encode_queries(self, x, cache, num_columns=None, categorical_mask=None):
        """Unlabelled rows against an encode_context() cache. Returns (B, M, Kr * D)."""
        return self.encode(x, None, num_columns, categorical_mask, cache=cache)[0]


def from_sdm_state_dict(state_dict: dict) -> dict:
    """Renames an sdm Kumo-Tabular RowEmbedding state_dict (`model.row_embedding.state_dict()`,
    or the `row_embedding.` entries of a released nvidia/Kumo-Tabular checkpoint with that prefix
    stripped) to KumoTableEncoder's names. RoPE frequencies are dropped (fixed buffer here)."""
    out = {}
    for name, value in state_dict.items():
        if name.endswith("inv_freq"):
            continue
        if name == "norm.weight":
            name = "out_norm.weight"
        name = (name.replace("readout_token", "readout_tokens")
                    .replace("cell_embedding.", "cell.")
                    .replace(".key_value_norm.", ".kv_norm.")
                    .replace(".attn.qkv_lin.", ".qkv.")
                    .replace(".attn.out_lin.", ".out.")
                    .replace(".attn.sdpa.query_scaling.", ".query_scaling."))
        out[name] = value
    return out
