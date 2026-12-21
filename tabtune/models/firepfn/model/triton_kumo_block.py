# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Fused tail of a Kumo block for no-grad inference: everything after the attention.

KumoBlock computes, after SDPA,
    x = query + out(attn)                          # out projection + residual
    y = x + W2 gelu(W1 rmsnorm(x) + b1) + b2       # MLP + residual
which in eager mode is ~10 passes over (rows, D) or (rows, 2D) tensors (linear, bias, residual add,
norm, linear, gelu, linear, residual add, plus the attention-output transpose copy). The encoder is
memory-bound there: on wide tables these stages are ~40% of its GPU time at 85-340 TFLOP/s.

This kernel does all of it per block of BM rows in one pass: it reads the attention output (any
strides, heads gathered on the fly) and the residual, keeps x / the hidden activations on-chip
(D = 256, hidden 512 for Kumo-Tabular large), and writes y once -- optionally in place over the
residual (KumoTableEncoder.encode writes block outputs back into its token buffer).

Rounding follows eager bf16 autocast: every op's result is rounded to bf16 where PyTorch rounds it
(linear+bias, residual add, rmsnorm, linear+bias, gelu, linear+bias, residual add); only the fp32
accumulation order inside the matmuls differs from cuBLAS. Disable with FIREPFN_FUSED_KUMO_BLOCK=0.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    triton = None


if triton is not None:
    @triton.autotune(
        configs=[
            triton.Config({"BM": bm, "BH": bh}, num_warps=w, num_stages=s)
            for bm in (32, 64, 128) for bh in (64, 128) for w in (4, 8) for s in (1, 2)
            if not (bm == 128 and w == 4)
        ],
        key=["D", "HID", "HD"],
        restore_value=["Y"],   # Y may alias the residual Q (in-place block outputs)
    )
    @triton.jit
    def _block_tail_kernel(
        ATTN, Q, Y, WO, BO, NW, W1, B1, W2, B2,
        M, A1, L, eps,
        sa_b, sa_h, sa_l, sa_d,          # attention output viewed as (A0*A1, H, L, HD)
        sq0, sq1, sq2,                   # residual (A0, A1, L, D), last stride 1
        sy0, sy1, sy2,                   # output   (A0, A1, L, D), last stride 1
        D: tl.constexpr, HID: tl.constexpr, HD: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = r < M
        r = tl.where(rmask, r, 0)
        i0 = r // (A1 * L)
        rem = r - i0 * (A1 * L)
        i1 = rem // L
        li = rem - i1 * L
        b = i0 * A1 + i1
        cols = tl.arange(0, D)

        # x = query + (attn @ Wo^T + bo): K loop over heads (BK = HD)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        dk = tl.arange(0, HD)
        for h in range(0, D // HD):
            a = tl.load(ATTN + b[:, None] * sa_b + h * sa_h + li[:, None] * sa_l + dk[None, :] * sa_d,
                        mask=rmask[:, None], other=0.0)
            # Wo is (D_out, D_in) row-major: Wo^T[k, n] = Wo[n, k] at n * D + k
            w = tl.load(WO + cols[None, :] * D + (h * HD + dk)[:, None])
            acc = tl.dot(a, w, acc)
        bo = tl.load(BO + cols).to(tl.float32)
        lin = (acc + bo[None, :]).to(tl.bfloat16)
        q = tl.load(Q + (i0 * sq0 + i1 * sq1 + li * sq2)[:, None] + cols[None, :],
                    mask=rmask[:, None], other=0.0)
        x = (q.to(tl.float32) + lin.to(tl.float32)).to(tl.bfloat16)

        # rmsnorm(x) * w  (fp32 math, one rounding; as triton_rmsnorm / ATen with bf16 weight)
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / D + eps)
        nw = tl.load(NW + cols).to(tl.float32)
        xn = (xf * rstd[:, None] * nw[None, :]).to(tl.bfloat16)

        # MLP over hidden chunks: out += gelu(xn @ W1[j]^T + b1[j]) @ W2[:, j]^T
        out = tl.zeros((BM, D), dtype=tl.float32)
        hj = tl.arange(0, BH)
        for j in range(0, HID, BH):
            # W1 (HID, D): W1^T[k, j] at j * D + k
            w1 = tl.load(W1 + (j + hj)[None, :] * D + cols[:, None])
            hb = tl.dot(xn, w1) + tl.load(B1 + j + hj).to(tl.float32)[None, :]
            hb = hb.to(tl.bfloat16).to(tl.float32)
            g = (0.5 * hb * (1.0 + libdevice.erf(hb * 0.7071067811865476))).to(tl.bfloat16)
            # W2 (D, HID): W2^T[j, n] at n * HID + j
            w2 = tl.load(W2 + cols[None, :] * HID + (j + hj)[:, None])
            out = tl.dot(g, w2, out)
        b2 = tl.load(B2 + cols).to(tl.float32)
        mlp = (out + b2[None, :]).to(tl.bfloat16)
        y = (xf + mlp.to(tl.float32)).to(tl.bfloat16)
        tl.store(Y + (i0 * sy0 + i1 * sy1 + li * sy2)[:, None] + cols[None, :], y, mask=rmask[:, None])


def enabled() -> bool:
    return triton is not None and os.environ.get("FIREPFN_FUSED_KUMO_BLOCK", "1") != "0"


def _weights(block, dtype):
    """bf16 copies of the block's tail weights (autocast casts them on every call)."""
    key = (dtype, block.out.weight.device, block.out.weight._version)
    cached = getattr(block, "_fused_tail_w", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    norm, lin1, _, lin2 = block.mlp
    ws = tuple(t.detach().to(dtype).contiguous() for t in (
        block.out.weight, block.out.bias, norm.weight, lin1.weight, lin1.bias, lin2.weight, lin2.bias))
    block._fused_tail_w = (key, ws)
    return ws


def _as_3_lead(t: torch.Tensor, lead):
    """View t (lead..., L, D) as (A0, A1, L, D) and return (A0, A1, strides) or None."""
    if len(lead) == 1:
        return 1, lead[0], (0, t.stride(0), t.stride(1))
    if len(lead) == 2:
        return lead[0], lead[1], (t.stride(0), t.stride(1), t.stride(2))
    return None


def block_tail(block, attn: torch.Tensor, query: torch.Tensor, out: torch.Tensor | None = None):
    """Fused `x = query + block.out(attn^T); return x + block.mlp(x)`, or None if not applicable.

    attn: (lead..., H, L, HD) from kumo._sdpa; query: (lead..., L, D), same lead dims (no
    broadcasting), last dim contiguous. out: optional (lead..., L, D) destination (may alias query)."""
    if not (enabled() and attn.is_cuda and attn.dtype == torch.bfloat16 and query.dtype == torch.bfloat16
            and not torch.is_grad_enabled()):
        return None
    *lead, H, L, HD = attn.shape
    D = block.dim
    norm, lin1, act, lin2 = block.mlp
    HID = lin1.out_features
    if (tuple(query.shape) != (*lead, L, D) or query.stride(-1) != 1 or H * HD != D
            or D & (D - 1) or HID & (HID - 1) or HD & (HD - 1) or HD < 16 or len(lead) not in (1, 2)
            or getattr(act, "approximate", "none") != "none"):
        return None
    if out is None:
        out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    elif tuple(out.shape) != tuple(query.shape) or out.stride(-1) != 1 or out.dtype != query.dtype:
        return None
    a4 = attn.reshape(-1, H, L, HD)
    qv, ov = _as_3_lead(query, lead), _as_3_lead(out, lead)
    A0, A1, sq = qv
    _, _, so = ov
    M = A0 * A1 * L
    if M == 0:
        return out
    wo, bo, nw, w1, b1, w2, b2 = _weights(block, query.dtype)
    eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
    grid = lambda meta: (triton.cdiv(M, meta["BM"]),)  # noqa: E731
    _block_tail_kernel[grid](
        a4, query, out, wo, bo, nw, w1, b1, w2, b2,
        M, A1, L, float(eps),
        a4.stride(0), a4.stride(1), a4.stride(2), a4.stride(3),
        *sq, *so,
        D=D, HID=HID, HD=HD,
    )
    return out
