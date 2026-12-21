# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
#
# The design of this regression head (context-only target normalization, linear label embedding
# and task vector, retrieved [z, z^2] moments, 999-quantile MLP, pinball loss) follows LightPFN 1.5
# (https://github.com/GioOtto/LightPFN, Apache License 2.0); the code is our own.
"""Quantile regression head of FirePFN (model config ``regression_head="quantiles"``).

* Targets are normalized per table with the *context* rows only (float64 mean and population
  std, std floored at 1e-6): z = (y - mu) / sigma. Query targets use the same mu / sigma.
* The context targets enter the model twice as linear embeddings of z: in the Kumo encoder's
  column attention (its regressor label path, ``KumoTableEncoder.y_lin``) and on the context rows
  before the backbone (``RegressionModules.col_label``). A learned task vector is added to every
  context and query row.
* Retrieved moments: an attention from the query rows over the backbone-processed context rows
  with values [z, z^2] (fp32, averaged over heads) gives a local mean mu_hat and spread
  sigma_hat = sqrt(max(m2 - m1^2, 1e-6)) for every query row.
* A small MLP maps [LayerNorm(h_query), mu_hat, sigma_hat] to 999 residuals r; the predicted
  quantiles at tau_k = k / 1000 are sort(mu_hat + sigma_hat * r), in normalized units.
* Loss: mean pinball loss over the 999 levels in normalized units (~ CRPS / (2 sigma_y)).

z is soft-clipped (``soft_clip``) before the label embedding (not in the moments or the loss), so
one extreme context target does not put an out-of-range input into the embedding.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import stream_infer

NUM_QUANTILES = 999
# Soft-clip range of z for the label embedding: identity-like for |z| << 10.
LABEL_CLIP = 10.0


def quantile_levels(device=None, dtype=torch.float32) -> Tensor:
    """tau_k = k / 1000 for k = 1..999."""
    return torch.arange(1, NUM_QUANTILES + 1, device=device, dtype=dtype) / (NUM_QUANTILES + 1)


def soft_clip(z: Tensor, bound: float = LABEL_CLIP) -> Tensor:
    return bound * torch.tanh(z / bound)


def normalize_targets(y: Tensor, split_pos: int, eps: float = 1e-6):
    """Context-only target normalization.

    y: (T, B) targets (rows x tables), the first split_pos rows are the context; finite values only.
    Returns z (T, B) float32, mean (B,) and scale (B,) float64.
    """
    y64 = y.double()
    ctx = y64[:split_pos]
    mean = ctx.mean(0)
    scale = ctx.std(0, correction=0).clamp_min(eps)
    z = (y64 - mean) / scale
    return z.float(), mean, scale


def pinball_loss(quantiles: Tensor, target: Tensor) -> Tensor:
    """Pinball loss averaged over the quantile levels, per query row.

    quantiles: (..., 999), target: (...) in the same (normalized) units -> (...) float32.
    """
    taus = quantile_levels(quantiles.device)
    err = target.float().unsqueeze(-1) - quantiles.float()
    return torch.maximum(taus * err, (taus - 1.0) * err).mean(-1)


class RegressionRetrieval(nn.Module):
    """Attention-weighted first and second moments of the context targets for every query row.

    The query/key path mirrors CrossAttention's (LayerNorms, q/k projections, length-aware
    temperature tau(n) = alpha_h * log n); the values are the fixed [z, z^2] of the context rows.
    """

    def __init__(self, dim: int, n_heads: int = 4, len_temp: bool = False, len_temp_ref_n: int = 1024):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.q_proj.weight._extra_weight_decay = True
        self.k_proj.weight._extra_weight_decay = True
        self.len_temp = len_temp
        if len_temp:
            self.len_temp_alpha = nn.Parameter(torch.full((n_heads,), 1.0 / math.log(len_temp_ref_n)))
            self.len_temp_alpha._no_weight_decay = True

    def forward(self, query: Tensor, context: Tensor, z_ctx: Tensor):
        """query: (B, Nq, D), context: (B, Nc, D) (a tensor or a stream_infer.HostBuffer),
        z_ctx: (B, Nc) normalized context targets. Returns mean, std: (B, Nq, 1) float32."""
        B, Nq, _ = query.shape
        Nc = context.shape[1]
        H, Dh = self.n_heads, self.head_dim
        q = self.q_proj(self.norm_q(query)).view(B, Nq, H, Dh).transpose(1, 2)
        if self.len_temp:
            tau = self.len_temp_alpha * math.log(max(Nc, 2))
            q = q * tau.to(q.dtype).view(1, -1, 1, 1)
        z = z_ctx.float()

        if not self.training and stream_infer.use_streamed_cross_attn(Nc):
            # Very long context: keys built one chunk at a time, values [z, z^2] of that chunk (exact).
            def values(s, e):
                zc = z[:, s:e]
                return torch.stack([zc, zc * zc], -1)[:, None].expand(B, H, e - s, 2)
            # Keys under the caller's autocast (as below); q passed as fp32 so scores, sums and the
            # returned moments stay fp32.
            out = stream_infer.cross_attn_streamed(q.float(), context, self.norm_kv, self.k_proj, None,
                                                   values=values)
        else:
            k = self.k_proj(self.norm_kv(context)).view(B, Nc, H, Dh).transpose(1, 2)
            # Values [z, z^2] zero-padded to the head dim so the fused SDPA kernels apply, in fp32:
            # m2 - m1^2 loses the spread in bf16.
            v = F.pad(torch.stack([z, z * z], -1), (0, Dh - 2))[:, None].expand(B, H, Nc, Dh).contiguous()
            with torch.autocast(query.device.type, enabled=False):
                q32, k32 = q.float(), k.float()
                if not torch.is_grad_enabled():
                    from .cross_attention import (_SDPA_MAX_CHUNK_ELEMS, _padded_item_elems,
                                                               _sdpa_key_chunked)
                    if _padded_item_elems(q32, k32, v) > _SDPA_MAX_CHUNK_ELEMS:
                        out = _sdpa_key_chunked(q32, k32, v)
                    else:
                        out = F.scaled_dot_product_attention(q32, k32, v)
                else:
                    out = F.scaled_dot_product_attention(q32, k32, v)
        out = out[..., :2].float().mean(1)                                 # (B, Nq, 2)
        mean = out[..., :1]
        std = (out[..., 1:2] - mean.square()).clamp_min(1e-6).sqrt()
        return mean, std


    def forward_cached(self, query: Tensor, Kr: Tensor, z_ctx: Tensor):
        """forward() against retrieval keys projected once (stream_infer.build_kv_cache):
        query (B, Nq, D), Kr (B, H, Nc, d) bf16, z_ctx (B, Nc). Returns mean, std (B, Nq, 1)."""
        B, Nq, _ = query.shape
        Nc = Kr.shape[2]
        q = self.q_proj(self.norm_q(query)).view(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.len_temp:
            tau = self.len_temp_alpha * math.log(max(Nc, 2))
            q = q * tau.to(q.dtype).view(1, -1, 1, 1)
        out = stream_infer.attend_cached_moments(q, Kr, z_ctx).mean(1)     # (B, Nq, 2)
        mean = out[..., :1]
        std = (out[..., 1:2] - mean.square()).clamp_min(1e-6).sqrt()
        return mean, std


class QuantileHead(nn.Module):
    """[LayerNorm(h), mu_hat, sigma_hat] -> 999 residuals -> sort(mu_hat + sigma_hat * r)."""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim + 2, hidden)
        self.fc2 = nn.Linear(hidden, NUM_QUANTILES)
        with torch.no_grad():
            # Start at N(mu_hat, sigma_hat^2): bias = Phi^-1(tau), small output weights.
            self.fc2.weight.mul_(0.1)
            self.fc2.bias.copy_(torch.special.ndtri(quantile_levels(dtype=torch.float64)).float())

    def forward(self, h: Tensor, mean: Tensor, std: Tensor) -> Tensor:
        """h: (B, Nq, D); mean, std: (B, Nq, 1). Returns sorted quantiles (B, Nq, 999), fp32."""
        with torch.autocast(h.device.type, enabled=False):
            x = torch.cat([self.norm(h.float()), mean, std], -1)
            r = self.fc2(F.gelu(self.fc1(x)))
            return (mean + std * r).sort(-1).values


class RegressionModules(nn.Module):
    """Context label embedding, task vector, moment retrieval and quantile MLP."""

    def __init__(self, ninp: int, n_heads: int, len_temp: bool, hidden: int = 256):
        super().__init__()
        self.col_label = nn.Linear(1, ninp)
        self.task = nn.Parameter(torch.zeros(ninp))
        self.task._no_weight_decay = True
        self.retrieval = RegressionRetrieval(ninp, n_heads, len_temp=len_temp)
        self.head = QuantileHead(ninp, hidden)

    def label(self, z: Tensor) -> Tensor:
        """z (...) -> (..., ninp) label embedding of the soft-clipped targets."""
        return self.col_label(soft_clip(z).unsqueeze(-1).to(self.col_label.weight.dtype))

    def decode(self, query_aligned: Tensor, context_hidden: Tensor, conditioned: Tensor, z_ctx: Tensor) -> Tensor:
        """query_aligned / conditioned: (B, Q, D), context_hidden: (B, N, D), z_ctx: (B, N) ->
        (Q, B, 999) sorted quantiles of z."""
        mean, std = self.retrieval(query_aligned, context_hidden, z_ctx)
        return self.head(conditioned, mean, std).permute(1, 0, 2)
