# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Fused split-half RoPE forward for no-grad inference.

kumo._apply_rope in eager mode costs ~8 full passes over q/k (4 muls, sub, add, cat, on strided
half-tensors): about a fifth of the encoder's GPU time on wide tables. This kernel
reads x once (any strides, last dim contiguous) and writes the rotated tensor contiguously.

Bit-identical to the eager code: PyTorch computes each bf16/fp16 elementwise op in fp32 and rounds
to the tensor dtype after every op, so the kernel rounds after each mul and after the sub/add too:
    a = rnd(rnd(x1 * c) - rnd(x2 * s)),  b = rnd(rnd(x2 * c) + rnd(x1 * s))
with c, s = cos/sin already cast to x's dtype (as eager). Disable with FIREPFN_FUSED_ROPE=0.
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

_MAX_LEAD = 3


if triton is not None:
    @triton.jit
    def _rope_kernel(X, C, S, Y, M, L, S1, S2,
                     st0, st1, st2, stL, HALF: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        rmask = rows < M
        l = rows % L
        t = rows // L
        i2 = t % S2
        t = t // S2
        i1 = t % S1
        i0 = t // S1
        base = i0 * st0 + i1 * st1 + i2 * st2 + l * stL
        cols = tl.arange(0, BLOCK_H)
        cmask = cols < HALF
        mask = rmask[:, None] & cmask[None, :]
        p1 = X + base[:, None] + cols[None, :]
        x1 = tl.load(p1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(p1 + HALF, mask=mask, other=0.0).to(tl.float32)
        tab = l[:, None] * HALF + cols[None, :]
        c = tl.load(C + tab, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(S + tab, mask=mask, other=0.0).to(tl.float32)
        dt = Y.dtype.element_ty
        # mul_rn / sub_rn / add_rn: IEEE ops the compiler may not contract into FMAs (eager rounds
        # every op); explicit round-to-nearest-even downcasts, as c10's float -> bf16/fp16.
        t1 = libdevice.mul_rn(x1, c).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        t2 = libdevice.mul_rn(x2, s).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        t3 = libdevice.mul_rn(x2, c).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        t4 = libdevice.mul_rn(x1, s).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        out = rows[:, None] * (2 * HALF) + cols[None, :]
        tl.store(Y + out, libdevice.sub_rn(t1, t2).to(dt, fp_downcast_rounding="rtne"), mask=mask)
        tl.store(Y + out + HALF, libdevice.add_rn(t3, t4).to(dt, fp_downcast_rounding="rtne"), mask=mask)


def enabled() -> bool:
    return triton is not None and os.environ.get("FIREPFN_FUSED_ROPE", "1") != "0"


def _lead_dims(shape, strides, max_dims):
    """Coalesce leading dims (sizes, strides) where possible; None if more than max_dims remain."""
    dims = [(s, st) for s, st in zip(shape, strides) if s != 1]
    out = []
    for s, st in dims:
        if out and out[-1][1] == s * st:          # previous dim steps exactly over this one
            out[-1] = (out[-1][0] * s, st)
        else:
            out.append((s, st))
    if len(out) > max_dims:
        return None
    while len(out) < max_dims:
        out.insert(0, (1, 0))
    return out


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x (..., L, d) with cos/sin (>= L, d/2) fp32 tables -> rotated x, or None if the fused kernel
    does not apply (caller falls back to eager)."""
    if (not enabled() or not x.is_cuda or torch.is_grad_enabled() or x.dim() < 2
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or x.stride(-1) != 1 or x.shape[-1] % 2 or x.numel() == 0):
        return None
    L, d = x.shape[-2], x.shape[-1]
    lead = _lead_dims(x.shape[:-2], x.stride()[:-2], _MAX_LEAD)
    if lead is None:
        return None
    c = cos[:L].to(x.dtype).contiguous()
    s = sin[:L].to(x.dtype).contiguous()
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    M = x.numel() // d
    half = d // 2
    BLOCK_H = triton.next_power_of_2(half)
    BLOCK_M = max(1, 4096 // BLOCK_H)
    (_, st0), (S1, st1), (S2, st2) = lead
    _rope_kernel[(triton.cdiv(M, BLOCK_M),)](x, c, s, y, M, L, S1, S2, st0, st1, st2, x.stride(-2),
                                             HALF=half, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
    return y


# ---------------------------------------------------------------------- #
#  GatedLogScale elementwise tail
# ---------------------------------------------------------------------- #
# Eager: out = (q * sc) * (1 + tanh(g)) with sc = head_scale.to(q.dtype).view(H, 1, 1) * log(n):
# 4 full passes (mul, tanh, add, mul), each rounded to q's dtype. Fused: one pass, same per-op
# rounding (libdevice tanh = CUDA tanhf, *_rn ops, rtne downcasts). Disable: FIREPFN_FUSED_GATE=0.

if triton is not None:
    @triton.jit
    def _gate_kernel(Q, G, SC, Y, N, LD, H, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        head = (offs // LD) % H
        q = tl.load(Q + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SC + head, mask=mask, other=0.0).to(tl.float32)
        dt = Y.dtype.element_ty
        a = libdevice.mul_rn(q, sc).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        t = libdevice.tanh(g).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        u = libdevice.add_rn(t, 1.0).to(dt, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(Y + offs, libdevice.mul_rn(a, u).to(dt, fp_downcast_rounding="rtne"), mask=mask)


def gate_enabled() -> bool:
    return triton is not None and os.environ.get("FIREPFN_FUSED_GATE", "1") != "0"


def gated_log_scale(q: torch.Tensor, sc: torch.Tensor, g: torch.Tensor):
    """q (..., H, L, d), sc (H, 1, 1) in q's dtype, g = gate(q) like q -> (q * sc) * (1 + tanh(g)),
    or None if the fused kernel does not apply."""
    if (not gate_enabled() or not q.is_cuda or torch.is_grad_enabled() or q.dim() < 3
            or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or g.dtype != q.dtype or g.shape != q.shape or sc.dtype != q.dtype
            or not (q.is_contiguous() and g.is_contiguous()) or sc.numel() != q.shape[-3]
            or q.numel() == 0):
        return None
    H, L, d = q.shape[-3], q.shape[-2], q.shape[-1]
    y = torch.empty_like(q)
    N = q.numel()
    BLOCK = 1024
    _gate_kernel[(triton.cdiv(N, BLOCK),)](q, g, sc.contiguous().view(-1), y, N, L * d, H, BLOCK=BLOCK)
    return y
