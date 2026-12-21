# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Low-traffic no-grad path for the Kumo encoder's row and column-read blocks (experimental).

The frozen encoder is memory-bound at D=256: one encode moves ~540x its token buffer through HBM,
mostly as full-size intermediates between small kernels. This path keeps every GEMM in cuBLAS and
cuts the intermediates:

  * the affine weights of query_norm/kv_norm/mlp-norm are folded into the following Linear, so a
    self-attention block normalizes once and runs one QKV GEMM;
  * q and k are prepared in one pass each (RoPE, per-head RMSNorm, GatedLogScale incl. its small
    per-head MLP), written straight in the layout SDPA reads;
  * out-projection residual + MLP norm in one pass; the MLP's last Linear adds its bias through a
    constant hidden unit (gelu(8) == 8 exactly) and the residual through the GEMM's beta=1,
    writing the block output in place.

Not bit-identical to the eager path (fewer roundings; the folded weights round differently; the
MLP GELU runs in the cuBLASLt epilogue, i.e. tanh-approximate instead of erf). Encoder output is as
close to an fp32 run as the eager path's; TabArena-Lite classification unchanged (mean AUC -0.0001),
fit+predict 0.82-0.90x. Default on; FIREPFN_LEAN_KUMO=0 restores the eager path,
FIREPFN_LEAN_GELU_EPI=0 keeps the lean path with the exact erf GELU.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    triton = None

_HID_PAD = 8          # extra hidden units of the MLP's first Linear (one carries the bias of the last)
_CONST = 8.0          # gelu(8) == 8 in fp32/bf16 for erf and tanh GELU


def enabled() -> bool:
    return triton is not None and os.environ.get("FIREPFN_LEAN_KUMO", "1") != "0"


def _gelu_epilogue() -> bool:
    return os.environ.get("FIREPFN_LEAN_GELU_EPI", "1") != "0"


if triton is not None:
    @triton.jit
    def _qk_prep_kernel(X, Y, CS, SN, SC, W1, B1, W2, B2,
                        M, N1, N2, ia, i1, i2, oa, o1, o2, oh, A_PER_T, NH, eps,
                        HALF: tl.constexpr, HID: tl.constexpr, HAS_ROPE: tl.constexpr,
                        MODE: tl.constexpr, BLOCK_M: tl.constexpr):
        """One head of one block of tokens: [RoPE] -> RMSNorm over the head dim -> [scale].
        Token t = (a * N1 + n1) * N2 + n2 reads X[a*ia + n1*i1 + n2*i2 + h*2*HALF + j] and writes
        Y[a*oa + n1*o1 + n2*o2 + h*oh + j]; the RoPE position is n2. MODE 0: no scaling,
        1: LogScale (q * sc), 2: GatedLogScale (q * sc * (1 + tanh(W2 gelu(W1 q + b1) + b2)))."""
        pid = tl.program_id(0)
        h = tl.program_id(1)
        t = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        rmask = t < M
        n2 = t % N2
        tmp = t // N2
        n1 = tmp % N1
        a = tmp // N1
        cols = tl.arange(0, HALF)
        src = a * ia + n1 * i1 + n2 * i2 + h * (2 * HALF)
        p = X + src[:, None] + cols[None, :]
        m2 = rmask[:, None]
        x1 = tl.load(p, mask=m2, other=0.0).to(tl.float32)
        x2 = tl.load(p + HALF, mask=m2, other=0.0).to(tl.float32)
        if HAS_ROPE:
            tab = n2[:, None] * HALF + cols[None, :]
            c = tl.load(CS + tab, mask=m2, other=0.0)
            s = tl.load(SN + tab, mask=m2, other=0.0)
            r1 = x1 * c - x2 * s
            r2 = x2 * c + x1 * s
            x1 = r1
            x2 = r2
        r = tl.rsqrt((tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF) + eps)
        x1 = x1 * r[:, None]
        x2 = x2 * r[:, None]
        if MODE >= 1:
            sc = tl.load(SC + (a // A_PER_T) * NH + h, mask=rmask, other=0.0)
            if MODE == 2:
                q1 = x1.to(tl.bfloat16)
                q2 = x2.to(tl.bfloat16)
                hc = tl.arange(0, HID)
                w1a = tl.load(W1 + hc[None, :] * (2 * HALF) + cols[:, None])           # (HALF, HID)
                w1b = tl.load(W1 + hc[None, :] * (2 * HALF) + HALF + cols[:, None])
                g = tl.dot(q1, w1a) + tl.dot(q2, w1b) + tl.load(B1 + hc)[None, :]
                g = 0.5 * g * (1.0 + libdevice.erf(g * 0.7071067811865476))
                gb = g.to(tl.bfloat16)
                w2a = tl.load(W2 + cols[None, :] * HID + hc[:, None])                  # (HID, HALF)
                w2b = tl.load(W2 + (cols[None, :] + HALF) * HID + hc[:, None])
                g1 = tl.dot(gb, w2a) + tl.load(B2 + cols)[None, :]
                g2 = tl.dot(gb, w2b) + tl.load(B2 + HALF + cols)[None, :]
                x1 = x1 * sc[:, None] * (1.0 + libdevice.tanh(g1))
                x2 = x2 * sc[:, None] * (1.0 + libdevice.tanh(g2))
            else:
                x1 = x1 * sc[:, None]
                x2 = x2 * sc[:, None]
        dst = a * oa + n1 * o1 + n2 * o2 + h * oh
        q = Y + dst[:, None] + cols[None, :]
        tl.store(q, x1.to(Y.dtype.element_ty), mask=m2)
        tl.store(q + HALF, x2.to(Y.dtype.element_ty), mask=m2)

    @triton.jit
    def _add_norm_kernel(Q, P, X, XN, M, S1, S2, qs0, qs1, qs2, xs0, xs1, xs2, eps,
                         D: tl.constexpr, BLOCK_M: tl.constexpr):
        """X = Q + P (rounded to X's dtype), XN = X / rms(X); Q/X strided (3 lead dims), P/XN
        contiguous rows. X may alias Q."""
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        rmask = rows < M
        i2 = rows % S2
        t = rows // S2
        i1 = t % S1
        i0 = t // S1
        cols = tl.arange(0, D)
        m2 = rmask[:, None]
        q = tl.load(Q + (i0 * qs0 + i1 * qs1 + i2 * qs2)[:, None] + cols[None, :], mask=m2, other=0.0)
        p = tl.load(P + rows[:, None] * D + cols[None, :], mask=m2, other=0.0)
        x = (q.to(tl.float32) + p.to(tl.float32)).to(X.dtype.element_ty)
        tl.store(X + (i0 * xs0 + i1 * xs1 + i2 * xs2)[:, None] + cols[None, :], x, mask=m2)
        xf = x.to(tl.float32)
        r = tl.rsqrt(tl.sum(xf * xf, axis=1) / D + eps)
        tl.store(XN + rows[:, None] * D + cols[None, :], (xf * r[:, None]).to(XN.dtype.element_ty), mask=m2)


# ---------------------------------------------------------------------- #
#  folded weights
# ---------------------------------------------------------------------- #

_CACHE: dict = {}


def _eps(norm) -> float:
    return norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps


@torch.no_grad()
def _weights(block, dtype):
    key = (id(block), dtype)
    w = _CACHE.get(key)
    if w is not None and w["_ver"] == block.qkv.weight._version:
        return w
    D = block.dim
    W, b = block.qkv.weight.float(), block.qkv.bias.float()
    wq = block.query_norm.weight.float() if block.query_norm.weight is not None else torch.ones(D, device=W.device)
    wkv = block.kv_norm.weight.float() if block.kv_norm.weight is not None else torch.ones(D, device=W.device)
    Wq, Wkv = W[:D] * wq, W[D:] * wkv
    mlp_norm, l1, l2 = block.mlp[0], block.mlp[1], block.mlp[3]
    wm = mlp_norm.weight.float() if mlp_norm.weight is not None else torch.ones(D, device=W.device)
    Hd = l1.out_features
    W1 = torch.zeros(Hd + _HID_PAD, D, device=W.device)
    W1[:Hd] = l1.weight.float() * wm
    b1 = torch.zeros(Hd + _HID_PAD, device=W.device)
    b1[:Hd] = l1.bias.float()
    b1[Hd] = _CONST
    W2 = torch.zeros(D, Hd + _HID_PAD, device=W.device)
    W2[:, :Hd] = l2.weight.float()
    W2[:, Hd] = l2.bias.float() / _CONST
    w = {
        "_ver": block.qkv.weight._version,
        "Wq": Wq.to(dtype), "bq": b[:D].to(dtype),
        "Wkv": Wkv.to(dtype), "bkv": b[D:].to(dtype),
        "Wqkv": torch.cat([Wq, Wkv]).to(dtype), "bqkv": b.to(dtype),
        "eps_q": _eps(block.query_norm), "eps_kv": _eps(block.kv_norm), "eps_m": _eps(mlp_norm),
        "Wo": block.out.weight.to(dtype), "bo": block.out.bias.to(dtype),
        "W1": W1.to(dtype), "b1": b1.to(dtype), "W2": W2.to(dtype),
    }
    qs = block.query_scaling
    if qs is not None:
        w["head_scale"] = qs.head_scale.float()
        if hasattr(qs, "gate"):
            g1, g2 = qs.gate[0], qs.gate[2]
            w["gate"] = (g1.weight.to(torch.bfloat16).contiguous(), g1.bias.float().contiguous(),
                         g2.weight.to(torch.bfloat16).contiguous(), g2.bias.float().contiguous())
    _CACHE[key] = w
    return w


# ---------------------------------------------------------------------- #
#  pieces
# ---------------------------------------------------------------------- #

def _norm(x, eps):
    from .triton_rmsnorm import rms_norm
    return rms_norm(x, (x.shape[-1],), None, eps)


def _prep(src, src_strides, M, N1, N2, out, out_strides, H, d, rope=None, mode=0, w=None,
          sc=None, a_per_t=1 << 62):
    """Launch _qk_prep_kernel. src: base tensor (pointer at the head-0 column of token 0)."""
    ia, i1, i2 = src_strides
    oa, o1, o2, oh = out_strides
    dummy = out
    cs, sn = (rope[0].contiguous(), rope[1].contiguous()) if rope is not None else (dummy, dummy)
    if mode == 2:
        W1, B1, W2, B2 = w["gate"]
    else:
        W1 = B1 = W2 = B2 = dummy
    hid = W1.shape[0] if mode == 2 else 16
    BLOCK_M = 64
    _qk_prep_kernel[(triton.cdiv(M, BLOCK_M), H)](
        src, out, cs, sn, sc if sc is not None else dummy, W1, B1, W2, B2,
        M, N1, N2, ia, i1, i2, oa, o1, o2, oh, a_per_t, H, 1e-6,
        HALF=d // 2, HID=hid, HAS_ROPE=rope is not None, MODE=mode, BLOCK_M=BLOCK_M,
        num_warps=4)


def _scale_table(w, key_len, n_tables, device):
    hs = w["head_scale"]
    if isinstance(key_len, torch.Tensor):
        n = key_len.reshape(-1).float().clamp(min=1.0).log()
        return (n[:, None] * hs[None, :]).contiguous()
    return (hs * math.log(max(int(key_len), 1)))[None, :].contiguous()


def _lead3(t):
    """(sizes, strides) of the leading dims of t padded/merged to exactly 3."""
    s, st = list(t.shape[:-1]), list(t.stride()[:-1])
    while len(s) < 3:
        s.insert(0, 1)
        st.insert(0, 0)
    while len(s) > 3:                 # merge the first two (caller guarantees mergeable)
        assert st[0] == s[1] * st[1]
        s[0:2] = [s[0] * s[1]]
        st[0:2] = [st[1]]
    return s, st


def _tail(block, w, attn2, query, out):
    """out = x + MLP(x), x = query + attn2 @ Wo^T + bo. attn2: (N, D) contiguous rows in the
    token order of query (a strided (A, B, C, D) view); out: same shape as query (may alias)."""
    D = block.dim
    N = attn2.shape[0]
    p = F.linear(attn2, w["Wo"], w["bo"])
    try:
        x2 = out.view(-1, D)                   # in place when out is 2-D addressable
        x = out
    except RuntimeError:
        x2 = None
    if x2 is None or x2.stride(0) < D:
        x = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        x2 = x.view(-1, D)
    xn = torch.empty(N, D, device=query.device, dtype=query.dtype)
    (S0, S1, S2), qs = _lead3(query)
    _, xs = _lead3(x)
    BLOCK_M = 16
    _add_norm_kernel[(triton.cdiv(N, BLOCK_M),)](query, p, x, xn, N, S1, S2, *qs, *xs, w["eps_m"],
                                                D=D, BLOCK_M=BLOCK_M, num_warps=4)
    del p
    if _gelu_epilogue():
        h = torch._addmm_activation(w["b1"], xn, w["W1"].t(), use_gelu=True)
    else:
        h = F.linear(xn, w["W1"], w["b1"])
        torch.ops.aten.gelu_(h)
    del xn
    x2.addmm_(h, w["W2"].t())
    if x is not out:
        out.copy_(x)
    return out


# ---------------------------------------------------------------------- #
#  roles
# ---------------------------------------------------------------------- #

def row_block(block, chunk, K, last, key_len, key_mask, rope):
    """Row self-attention over chunk (B, r, T, D) (a view of the encoder buffer), in place.
    last: only the K readout tokens are queries/updated."""
    from .kumo import _sdpa
    w = _weights(block, chunk.dtype)
    B, r, T, D = chunk.shape
    H, d = block.num_heads, block.head_dim
    xn = _norm(chunk, w["eps_q"]).view(B, r, T, D)        # eps_q == eps_kv (both default)
    Lq = K if last else T
    qkv = F.linear(xn, w["Wqkv"], w["bqkv"])               # (B, r, T, 3D) contiguous
    del xn
    A = B * r
    q = torch.empty(B, r, H, Lq, d, device=chunk.device, dtype=chunk.dtype)
    k = torch.empty(B, r, H, T, d, device=chunk.device, dtype=chunk.dtype)
    mode = 2 if "gate" in w else (1 if "head_scale" in w else 0)
    sc = _scale_table(w, key_len, B, chunk.device) if mode else None
    a_per_t = r if (mode and isinstance(key_len, torch.Tensor)) else 1 << 62
    _prep(qkv, (T * 3 * D, 0, 3 * D), A * Lq, 1, Lq, q, (H * Lq * d, 0, d, Lq * d), H, d,
          rope=rope, mode=mode, w=w, sc=sc, a_per_t=a_per_t)
    _prep(qkv[..., D:], (T * 3 * D, 0, 3 * D), A * T, 1, T, k, (H * T * d, 0, d, T * d), H, d,
          rope=rope)
    v = qkv[..., 2 * D:].unflatten(-1, (H, d)).transpose(-3, -2)
    attn = _sdpa(q, k, v, key_mask)                        # (B, r, H, Lq, d)
    del q, k, v, qkv
    attn2 = attn.transpose(-3, -2).reshape(-1, D)
    query = chunk[:, :, :K] if last else chunk
    return _tail(block, w, attn2, query, query)


def read_block(block, cells, summary):
    """Cells (B, r, C, D) (natural buffer order, a view) read their column's summary
    (B, C, M, D); in place."""
    from .kumo import _sdpa
    w = _weights(block, cells.dtype)
    B, r, C, D = cells.shape
    M = summary.shape[-2]
    H, d = block.num_heads, block.head_dim
    xn = _norm(cells, w["eps_q"]).view(B, r, C, D)
    qp = F.linear(xn, w["Wq"], w["bq"])                    # (B, r, C, D)
    del xn
    q = torch.empty(B, C, H, r, d, device=cells.device, dtype=cells.dtype)
    # token (b, ri, c) -> q[b, c, h, ri]
    _prep(qp, (r * C * D, C * D, D), B * r * C, r, C, q, (C * H * r * d, d, H * r * d, r * d), H, d)
    del qp
    sn = _norm(summary.to(cells.dtype), w["eps_kv"]).view(*summary.shape[:-1], D)
    kv = F.linear(sn, w["Wkv"], w["bkv"])                  # (B, C, M, 2D)
    k = torch.empty(B, C, H, M, d, device=cells.device, dtype=cells.dtype)
    _prep(kv, (M * 2 * D, 0, 2 * D), B * C * M, 1, M, k, (H * M * d, 0, d, M * d), H, d)
    v = kv[..., D:].unflatten(-1, (H, d)).transpose(-3, -2)
    attn = _sdpa(q, k, v, None)                            # (B, C, H, r, d); tokens (b, c, ri)
    del q, k, v, kv
    attn2 = attn.transpose(-3, -2).reshape(-1, D)
    query = cells.transpose(1, 2)                          # (B, C, r, D) in attn's token order
    return _tail(block, w, attn2, query, query)


def summarize_block(block, inducing, ctx):
    """Column summary: the inducing points (M, D) read the context cells ctx (B, c, Rt, D) (a
    strided view of the encoder buffer), LogScale over Rt -> (B, c, M, D)."""
    from .kumo import _sdpa
    dt = ctx.dtype
    w = _weights(block, dt)
    B, c, Rt, D = ctx.shape
    M = inducing.shape[0]
    H, d = block.num_heads, block.head_dim
    ind = inducing.to(dt)
    qp = F.linear(_norm(ind, w["eps_q"]), w["Wq"], w["bq"])           # (M, D)
    q = torch.empty(H, M, d, device=ctx.device, dtype=dt)
    _prep(qp, (0, 0, D), M, 1, M, q, (0, 0, d, M * d), H, d, mode=1, w=w,
          sc=_scale_table(w, Rt, 1, ctx.device))
    kn = _norm(ctx, w["eps_kv"]).view(B, c, Rt, D)                    # contiguous, (b, c, rt) order
    kv = F.linear(kn, w["Wkv"], w["bkv"])                             # (B, c, Rt, 2D)
    del kn
    k = torch.empty(B, c, H, Rt, d, device=ctx.device, dtype=dt)
    _prep(kv, (Rt * 2 * D, 0, 2 * D), B * c * Rt, 1, Rt, k, (H * Rt * d, 0, d, Rt * d), H, d)
    v = kv[..., D:].unflatten(-1, (H, d)).transpose(-3, -2)
    attn = _sdpa(q, k, v, None)                                       # (B, c, H, M, d)
    del k, v, kv
    attn2 = attn.transpose(-3, -2).reshape(-1, D)
    out = torch.empty(B, c, M, D, device=ctx.device, dtype=dt)
    return _tail(block, w, attn2, ind.expand(B, c, M, D), out)
