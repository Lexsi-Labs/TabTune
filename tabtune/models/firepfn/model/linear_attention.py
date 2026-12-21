# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Non-causal gated linear attention over the row axis (backbone mixer "attn")."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stream_infer import infer_segment_rows, use_segmented_inference


class _RMSNorm(nn.Module):
    """Plain RMSNorm over the last axis (fp32 math, output in the input dtype)."""

    def __init__(self, dim, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class RowLinearAttentionBranch(nn.Module):
    """ELU+1 kernel linear attention over the (exchangeable) rows, with

    * a sigmoid gate on V (g_proj) and a content-dependent decay gate on K (decay_proj): each
      row's contribution to the shared context matrix S = K^T V is down-weighted by a learned
      factor in (0, 1);
    * stabilize_norm: Q and K are L2-normalised along head_dim after the feature map, so only
      their direction (not q_proj/k_proj's weight norm) enters S and the normaliser Z;
    * a floor on Z = Q . sum(K): eps_z_rel * median(Z) of the call (or the fixed eps_z);
    * a per-head RMSNorm on the output before o_proj.

    No prenorm / residual inside: HydraBlock supplies both.
    """

    def __init__(self, d_model, n_heads=8, stabilize_norm=False, eps_z=1e-6, eps_z_rel=None,
                 device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.stabilize_norm = stabilize_norm
        self.eps_z = eps_z
        self.eps_z_rel = eps_z_rel

        self.q_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.g_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.o_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        # Optimizer groups (training): q/k get the linattn_qk_wd weight decay (their norm acts as
        # an inverse temperature of the ELU+1 feature map), v the extra cross-attention decay.
        self.q_proj.weight._qk_weight_decay = True
        self.k_proj.weight._qk_weight_decay = True
        self.v_proj.weight._extra_weight_decay = True
        self.decay_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.out_norm = _RMSNorm(self.head_dim, eps=1e-5, **factory_kwargs)
        # Norm of S from the last training forward (with gradient), for the s_norm penalty loss.
        self._last_s_norm = None

    @staticmethod
    def _phi(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def _qkvg(self, x, need_q=True, need_kv=True):
        """Per-row feature maps of forward() for rows x: (B, n, D) -> tensors (B, H, n, Hd)."""
        B, n, _ = x.shape
        H, Hd = self.n_heads, self.head_dim
        Q = K = V = None
        if need_q:
            Q = self._phi(self.q_proj(x).view(B, n, H, Hd).transpose(1, 2))
            if self.stabilize_norm:
                Q = Q / Q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if need_kv:
            K = self._phi(self.k_proj(x).view(B, n, H, Hd).transpose(1, 2))
            V = self.v_proj(x).view(B, n, H, Hd).transpose(1, 2)
            if self.stabilize_norm:
                K = K / K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            V = torch.sigmoid(self.g_proj(x).view(B, n, H, Hd).transpose(1, 2)) * V
            K = K * torch.sigmoid(self.decay_proj(x).view(B, n, H, Hd).transpose(1, 2))
        return Q, K, V

    @torch.no_grad()
    def _forward_segmented(self, x, seg):
        """forward(x) without gradients, over row chunks of `seg` rows.

        The only cross-row quantities are S = K^T V, K_sum and (with eps_z_rel) the median of
        Z_raw over all rows, so: pass 1 accumulates S and K_sum (fp32, cast to the dtype the
        unsegmented matmul/sum would return); pass 2 computes Z_raw for the floor's median; pass 3
        produces the outputs chunk by chunk. Same result as forward() up to float rounding.
        """
        B, L, D = x.shape
        S = K_sum = None
        dt = None
        for s in range(0, L, seg):
            _, K, V = self._qkvg(x[:, s:s + seg], need_q=False)
            dS = torch.matmul(K.float().transpose(-2, -1), V.float())
            dK = K.float().sum(dim=2, keepdim=True)
            S = dS if S is None else S + dS
            K_sum = dK if K_sum is None else K_sum + dK
            dt = torch.matmul(K[..., :1, :].transpose(-2, -1), V[..., :1, :]).dtype
            kdt = K.dtype
            del K, V, dS, dK
        S, K_sum = S.to(dt), K_sum.to(kdt)
        if self.eps_z_rel is not None:
            z_all = torch.cat([(self._qkvg(x[:, s:s + seg], need_kv=False)[0] * K_sum).sum(-1, keepdim=True)
                               for s in range(0, L, seg)], dim=2)
            if B > 1:   # one floor per table (see forward)
                z_floor = self.eps_z_rel * z_all.float().flatten(1).median(dim=1).values.view(B, 1, 1, 1)
            else:
                z_floor = self.eps_z_rel * z_all.float().median()
            del z_all
        else:
            z_floor = self.eps_z
        out = None
        for s in range(0, L, seg):
            Q = self._qkvg(x[:, s:s + seg], need_kv=False)[0]
            Z = (Q * K_sum).sum(dim=-1, keepdim=True).clamp(min=z_floor)
            O = torch.matmul(Q, S) / Z
            O = self.out_norm(O)
            n = O.shape[2]
            o = self.o_proj(O.transpose(1, 2).contiguous().view(B, n, D))
            if out is None:
                out = torch.empty(B, L, o.shape[-1], device=x.device, dtype=o.dtype)
            out[:, s:s + n] = o
            del Q, Z, O, o
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) -> (B, L, D)"""
        B, L, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        if use_segmented_inference(L):
            return self._forward_segmented(x, infer_segment_rows())

        Q = self._phi(self.q_proj(x).view(B, L, H, Hd).transpose(1, 2))  # (B, H, L, Hd)
        K = self._phi(self.k_proj(x).view(B, L, H, Hd).transpose(1, 2))
        V = self.v_proj(x).view(B, L, H, Hd).transpose(1, 2)
        if self.stabilize_norm:
            Q = Q / Q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            K = K / K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        V = torch.sigmoid(self.g_proj(x).view(B, L, H, Hd).transpose(1, 2)) * V
        K = K * torch.sigmoid(self.decay_proj(x).view(B, L, H, Hd).transpose(1, 2))

        S = torch.matmul(K.transpose(-2, -1), V)               # (B, H, Hd, Hd)
        O = torch.matmul(Q, S)                                  # (B, H, L,  Hd)
        K_sum = K.sum(dim=2, keepdim=True)                      # (B, H, 1,  Hd)
        Z_raw = (Q * K_sum).sum(dim=-1, keepdim=True)
        if self.eps_z_rel is not None:
            # Median (detached) of this call's Z. Inference on several tables at once (batched
            # ensemble members): one floor per table, so each equals running it alone.
            if not self.training and B > 1:
                z_floor = self.eps_z_rel * Z_raw.detach().float().flatten(1).median(dim=1).values.view(B, 1, 1, 1)
            else:
                z_floor = self.eps_z_rel * Z_raw.detach().float().median()
        else:
            z_floor = self.eps_z
        O = O / Z_raw.clamp(min=z_floor)
        if self.training:
            self._last_s_norm = S.norm()

        O = self.out_norm(O)
        O = O.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(O)
