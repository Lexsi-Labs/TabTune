# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Query -> context cross-attention with a length-aware temperature."""
import math

import torch
from torch import nn, Tensor

from . import stream_infer
from .int32_safe import LayerNorm as _Int32SafeLayerNorm  # TabTune: scoped int32-safe LayerNorm

# Fused SDPA kernels index with int32: one flattened (batch, head) item above 2**31 elements
# (as the kernels pad it) overflows. Beyond that, attention runs key-chunked (exact).
_SDPA_MAX_CHUNK_ELEMS = 2**31 - 1


def _padded_item_elems(q: Tensor, k: Tensor, v: Tensor) -> int:
    """Elements of one flattened-batch item as the fused SDPA kernels pad it."""
    padded_len = -(-max(q.shape[-2], k.shape[-2]) // 256) * 256
    padded_hd = -(-max(q.shape[-1], v.shape[-1]) // 64) * 64
    return q.shape[-3] * padded_len * padded_hd


def _sdpa_key_chunked(q: Tensor, k: Tensor, v: Tensor, max_score_elems: int = 2**28) -> Tensor:
    """softmax(q k^T / sqrt(d)) v for inputs too large for one fused SDPA call (no mask/dropout).

    Exact attention over query and key chunks with an online (running max / sum) softmax in fp32,
    so no tensor ever exceeds int32 indexing. q: (b, h, Lq, d); k, v: (b, h, Lk, d).
    """
    b, h, Lq, d = q.shape
    Lk = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    cq = max(1, min(Lq, max_score_elems // max(b * h * 1024, 1)))
    ck = max(1, max_score_elems // max(b * h * cq, 1))
    out = torch.empty(b, h, Lq, v.shape[-1], device=q.device, dtype=q.dtype)
    for qs in range(0, Lq, cq):
        qc = q[:, :, qs:qs + cq].float() * scale
        m = torch.full(qc.shape[:-1], float("-inf"), device=q.device)
        l = torch.zeros(qc.shape[:-1], device=q.device)
        acc = torch.zeros(*qc.shape[:-1], v.shape[-1], device=q.device)
        for ks in range(0, Lk, ck):
            s = torch.matmul(qc, k[:, :, ks:ks + ck].float().transpose(-2, -1))   # (b, h, cq, ck)
            m_new = torch.maximum(m, s.amax(dim=-1))
            p = torch.exp(s - m_new.unsqueeze(-1))
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(dim=-1)
            acc = acc * corr.unsqueeze(-1) + torch.matmul(p, v[:, :, ks:ks + ck].float())
            m = m_new
            del s, p
        out[:, :, qs:qs + cq] = (acc / l.unsqueeze(-1)).to(q.dtype)
    return out


class CrossAttention(nn.Module):
    """Each query row independently attends over the context rows.

    Pre-norm on query and context; the residual uses the unnormalised query. With ``len_temp``
    the queries are scaled by tau(n) = alpha_h * log(n), n = number of context rows (learned
    alpha_h per head, initialised so that tau = 1 at n = len_temp_ref_n), so the softmax does not
    flatten out as the context grows.
    """

    def __init__(self, dim: int, n_heads: int = 4, len_temp: bool = False, len_temp_ref_n: int = 1024):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.len_temp = len_temp
        if len_temp:
            self.len_temp_alpha = nn.Parameter(torch.full((n_heads,), 1.0 / math.log(len_temp_ref_n)))
            self.len_temp_alpha._no_weight_decay = True

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        # Optimizer group with extra weight decay (training: cross_attn_wd) -- unchecked growth of
        # these weights saturates the softmax / inflates the residual stream over long runs.
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            lin.weight._extra_weight_decay = True

        self.norm_q = _Int32SafeLayerNorm(dim)
        self.norm_kv = _Int32SafeLayerNorm(dim)

    def _len_temp_tau(self, n_ctx: int) -> Tensor:
        return self.len_temp_alpha * math.log(max(n_ctx, 2))

    def forward_cached(self, query: Tensor, K: Tensor, V: Tensor) -> Tensor:
        """forward() against keys/values projected once (stream_infer.build_kv_inplace):
        query (B, Nq, D), K/V (B, H, Nc, d) -> (B, Nq, D). Inference only."""
        residual = query
        query = self.norm_q(query)
        B, Nq, D = query.shape
        Q = self.q_proj(query).view(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.len_temp:
            Q = Q * self._len_temp_tau(K.shape[2]).to(Q.dtype).view(1, -1, 1, 1)
        out = stream_infer.attend_cached_kv(Q, K, V)
        return residual + self.out_proj(out.transpose(1, 2).contiguous().view(B, Nq, D))

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        """query (B, Nq, D), context (B, Nc, D) -> (B, Nq, D)."""
        residual = query
        query = self.norm_q(query)
        B, Nq, D = query.shape
        Nc = context.shape[1]

        if not self.training and stream_infer.use_streamed_cross_attn(Nc):
            # Very long context: norm_kv + K/V projections one key chunk at a time (exact).
            Q = self.q_proj(query).view(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
            if self.len_temp:
                Q = Q * self._len_temp_tau(Nc).to(Q.dtype).view(1, -1, 1, 1)
            out = stream_infer.cross_attn_streamed(Q, context, self.norm_kv, self.k_proj, self.v_proj)
            return residual + self.out_proj(out.transpose(1, 2).contiguous().view(B, Nq, D))

        context = self.norm_kv(context)
        Q = self.q_proj(query).view(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(context).view(B, Nc, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(context).view(B, Nc, self.n_heads, self.head_dim).transpose(1, 2)
        if self.len_temp:
            Q = Q * self._len_temp_tau(Nc).to(Q.dtype).view(1, -1, 1, 1)

        if not self.training:
            # Fused SDPA (same math: softmax(Q K^T / sqrt(head_dim)) V) instead of materialising
            # the (B, heads, Nq, Nc) attention matrix.
            if not torch.is_grad_enabled() and _padded_item_elems(Q, K, V) > _SDPA_MAX_CHUNK_ELEMS:
                out = _sdpa_key_chunked(Q, K, V)
            else:
                out = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
        elif Q.shape[0] * Q.shape[1] * Q.shape[2] * K.shape[2] > 2**28:
            # Long-context training: fused SDPA instead of the materialised matrix.
            out = torch.nn.functional.scaled_dot_product_attention(Q, K.to(Q.dtype), V.to(Q.dtype))
        else:
            attn = torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
            out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, Nq, D)
        return residual + self.out_proj(out)
