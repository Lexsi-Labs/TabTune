# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0 AND MIT
# TabTune addition (not part of upstream FirePFN).
"""Pure-PyTorch reference implementations of the fused Triton kernels FirePFN uses.

Upstream FirePFN runs its ``ssm`` (Hydra2 / Mamba-3 SISO) and ``deltanet`` (Gated DeltaNet)
mixers only through Triton kernels vendored from mamba-ssm 2.3.2.post1 and
flash-linear-attention 0.6.1, so the released checkpoint cannot run without a CUDA GPU.
The functions below compute the same quantities with plain (differentiable) torch ops, so the
model also runs -- slowly -- on CPU, and can be fine-tuned there with autograd.

Each function mirrors the *math* of one kernel entry point, including the dtype casts the
kernel wrappers apply (e.g. Mamba-3's bf16 Q/K/V/Trap inputs and bf16 output), but not the
kernels' internal block-wise rounding, so results agree with the fused kernels up to bf16
rounding noise. They were validated against the vendored kernels (run under the Triton
interpreter) and against naive token-by-token recurrences; see
``tabtune/models/firepfn/PROVENANCE.md``.

* :func:`mamba3_siso_ref`       <- ``mamba_ssm.ops.triton.mamba3.mamba3_siso_combined``
* :func:`rms_norm_ref`          <- ``mamba_ssm.ops.triton.layernorm_gated.rms_norm_ref``
  (copied verbatim, Apache-2.0, Copyright (c) 2024, Tri Dao)
* :func:`rms_norm_gated_ref`    <- ``fla.modules.norm.fused_norm_gate.rms_norm_gated``
* :func:`causal_conv1d_ref`     <- ``fla.modules.causal_conv1d.ops.causal_conv1d``
* :func:`gated_delta_rule_ref`  <- ``fla.ops.gated_delta_rule.{chunk,fused_recurrent}``
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

__all__ = [
    "causal_conv1d_ref",
    "gated_delta_rule_ref",
    "l2norm_ref",
    "mamba3_siso_ref",
    "rms_norm_gated_ref",
    "rms_norm_ref",
]


# --------------------------------------------------------------------------------------------- #
#  Mamba-3 SISO scan
# --------------------------------------------------------------------------------------------- #
def _rotate_pairs(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate adjacent pairs (x[2i], x[2i+1]) of the last dim by the given angles.

    ``cos``/``sin`` cover the first ``n_rot`` pairs; the remaining pairs are left unrotated
    (the kernel masks angles beyond ``headdim_angles`` to 0).
    """
    n_rot = cos.shape[-1]
    xp = x.unflatten(-1, (-1, 2))
    x0, x1 = xp[..., 0], xp[..., 1]
    if n_rot < x0.shape[-1]:
        pad = x0.shape[-1] - n_rot
        cos = F.pad(cos, (0, pad), value=1.0)
        sin = F.pad(sin, (0, pad), value=0.0)
    r0 = x0 * cos - x1 * sin
    r1 = x0 * sin + x1 * cos
    return torch.stack([r0, r1], dim=-1).flatten(-2)


def mamba3_siso_ref(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    ADT: Tensor,
    DT: Tensor,
    Trap: Tensor,
    Q_bias: Tensor,
    K_bias: Tensor,
    Angles: Tensor | None,
    D: Tensor | None = None,
    Z: Tensor | None = None,
    Input_States: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    chunk_size: int = 64,
    return_final_states: bool = False,
    cu_seqlens: Tensor | None = None,
):
    """Same signature and outputs as ``mamba3_siso_combined`` (batched mode only).

    Shapes: Q/K ``(b, L, g, N)``, V ``(b, L, h, P)``, ADT/DT/Trap ``(b, h, L)``,
    Q_bias/K_bias ``(h, N)``, Angles ``(b, L, h, A)`` or None (no rotation).
    Output ``(b, L, h, P)`` in bf16, like the kernel.

    Per head (k_s, q_t include the biases, rotation by the cumulated angles):
        gamma_t = DT_t * sigmoid(Trap_t)
        scale_t = gamma_t + DT_{t+1} * (1 - sigmoid(Trap_{t+1}))      (0 past the end)
        y_t = sum_{s<t} exp(cumA_t - cumA_s) (q_t . k_s) scale_s v_s
              + (D + (q_t . k_t) gamma_t) v_t
    computed chunk-wise (chunk_size) with an inter-chunk state ``S`` of shape (P, N).
    """
    if cu_seqlens is not None:
        raise NotImplementedError("mamba3_siso_ref: variable-length (cu_seqlens) mode is not supported")
    b, L, g, N = Q.shape
    h, P = V.shape[2], V.shape[3]
    if h % g:
        raise ValueError(f"nheads ({h}) must be divisible by nheads_qk ({g})")
    rep = h // g
    dev = Q.device
    f32 = torch.float32

    # Kernel wrapper casts (mamba3_siso_combined): Q/K/V/Trap/Angles/Z -> bf16, ADT/DT fp32.
    Qf = Q.to(torch.bfloat16).to(f32)
    Kf = K.to(torch.bfloat16).to(f32)
    Vb = V.to(torch.bfloat16)
    Vf = Vb.to(f32)
    trap = torch.sigmoid(Trap.to(torch.bfloat16).to(f32))            # (b, h, L)
    DTf = DT.to(f32)
    ADTf = ADT.to(f32)

    if rep > 1:
        Qf = Qf.repeat_interleave(rep, dim=2)
        Kf = Kf.repeat_interleave(rep, dim=2)
    q = Qf + Q_bias.to(f32)[None, None]                                 # (b, L, h, N)
    k = Kf + K_bias.to(f32)[None, None]

    gamma = DTf * trap                                                  # (b, h, L)
    shifted = torch.zeros_like(gamma)
    shifted[..., :-1] = DTf[..., 1:] * (1.0 - trap[..., 1:])
    scale = gamma + shifted
    qk_dot = (q * k).sum(-1).transpose(1, 2) * gamma                    # (b, h, L)

    if Input_States is not None:
        in_angle, in_ssm, in_k, in_v = Input_States
    else:
        in_angle = in_ssm = in_k = in_v = None

    final_angle = None
    if Angles is not None:
        ang = torch.tanh(Angles.to(torch.bfloat16).to(f32)) * math.pi   # (b, L, h, A)
        vals = ang * DTf.transpose(1, 2).unsqueeze(-1)
        cs = torch.cumsum(vals, dim=1)
        if in_angle is not None:
            cs = cs + in_angle.to(f32)[:, None]
        two_pi = 2 * math.pi
        cs = cs - two_pi * torch.floor(cs / two_pi)
        cs = cs.to(torch.bfloat16).to(f32)                              # stored as Angles.dtype
        if return_final_states:
            final_angle = cs[:, -1].to(torch.bfloat16)
        cos, sin = torch.cos(cs), torch.sin(cs)
        k = _rotate_pairs(k, cos, sin)
        q = _rotate_pairs(q, cos, sin)
    elif return_final_states:
        final_angle = torch.zeros(b, h, 2, device=dev, dtype=torch.bfloat16)

    final_k = k[:, -1].clone() if return_final_states else None         # rotated, unscaled, fp32
    k_s = (k * scale.transpose(1, 2).unsqueeze(-1)).to(torch.bfloat16).to(f32)
    q_s = q.to(torch.bfloat16).to(f32)

    # Pad to a multiple of the chunk size (padding: zero decay/inputs, sliced off afterwards).
    C = int(chunk_size)
    nC = max(1, math.ceil(L / C))
    pad = nC * C - L
    if pad:
        q_s = F.pad(q_s, (0, 0, 0, 0, 0, pad))
        k_s = F.pad(k_s, (0, 0, 0, 0, 0, pad))
        Vp = F.pad(Vf, (0, 0, 0, 0, 0, pad))
        ADTp = F.pad(ADTf, (0, pad))
        qkp = F.pad(qk_dot, (0, pad))
    else:
        Vp, ADTp, qkp = Vf, ADTf, qk_dot

    qc = rearrange(q_s, "b (c l) h n -> b h c l n", l=C)
    kc = rearrange(k_s, "b (c l) h n -> b h c l n", l=C)
    vc = rearrange(Vp, "b (c l) h p -> b h c l p", l=C)
    da = rearrange(ADTp, "b h (c l) -> b h c l", l=C)
    da_cs = torch.cumsum(da, dim=-1)                                    # chunk-local
    da_last = da_cs[..., -1]                                            # (b, h, c)

    # Intra-chunk (strictly causal) part.
    seg = da_cs.unsqueeze(-1) - da_cs.unsqueeze(-2)                      # (b, h, c, l, s)
    causal = torch.ones(C, C, dtype=torch.bool, device=dev).tril(-1)
    decay = torch.exp(torch.where(causal, seg, torch.full_like(seg, -float("inf"))))
    s_blk = torch.einsum("bhcln,bhcsn->bhcls", qc, kc) * decay
    y = torch.einsum("bhcls,bhcsp->bhclp", s_blk, vc)

    # Diagonal: (D + qk_dot) v.
    diag = rearrange(qkp, "b h (c l) -> b h c l", l=C)
    if D is not None:
        diag = diag + D.to(f32)[None, :, None, None]
    y = y + diag.unsqueeze(-1) * vc

    # Inter-chunk state passing. S: (b, h, P, N).
    if in_ssm is not None:
        S = in_ssm.to(f32).clone()
        dt0 = DTf[..., 0]
        S = S + in_v.to(f32).unsqueeze(-1) * in_k.to(f32).unsqueeze(-2) * (dt0 * (1.0 - trap[..., 0]))[..., None, None]
    else:
        S = torch.zeros(b, h, P, N, device=dev, dtype=f32)
    w_in = torch.exp(da_last.unsqueeze(-1) - da_cs)                     # (b, h, c, l)
    inter = []
    for c in range(nC):
        inter.append(torch.einsum("bhln,bhpn->bhlp", qc[:, :, c], S) * torch.exp(da_cs[:, :, c]).unsqueeze(-1))
        S = S * torch.exp(da_last[:, :, c])[..., None, None] + torch.einsum(
            "bhlp,bhln->bhpn", vc[:, :, c] * w_in[:, :, c].unsqueeze(-1), kc[:, :, c]
        )
    y = y + torch.stack(inter, dim=2)

    y = rearrange(y, "b h c l p -> b (c l) h p")[:, :L]
    if Z is not None:
        y = y * F.silu(Z.to(torch.bfloat16).to(f32))
    out = y.to(torch.bfloat16)
    if return_final_states:
        return out, final_angle, S, final_k, Vb[:, -1]
    return out


# --------------------------------------------------------------------------------------------- #
#  Norms
# --------------------------------------------------------------------------------------------- #
def rms_norm_ref(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, upcast=True):
    """Verbatim copy of ``mamba_ssm.ops.triton.layernorm_gated.rms_norm_ref`` (Apache-2.0,
    Copyright (c) 2024, Tri Dao): the reference the Triton ``rmsnorm_fn`` is tested against."""
    dtype = x.dtype
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = rearrange(x_group * rstd, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out *= F.silu(z)
    return out.to(dtype)


def rms_norm_gated_ref(
    x: Tensor,
    g: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    activation: str = "swish",
    residual: Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    eps: float = 1e-6,
):
    """``fla`` ``rms_norm_gated``: ``rmsnorm(x [+ residual]) * weight (+ bias) * act(g)``."""
    dtype = x.dtype
    xf = x.float()
    if residual is not None:
        xf = xf + residual.float()
    res_out = xf.to(torch.float32 if residual_in_fp32 else dtype) if prenorm else None
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    gf = g.float()
    if activation in ("swish", "silu"):
        y = y * F.silu(gf)
    elif activation == "sigmoid":
        y = y * torch.sigmoid(gf)
    else:
        raise ValueError(f"Unsupported activation: {activation}")
    y = y.to(dtype)
    return (y, res_out) if prenorm else y


def l2norm_ref(x: Tensor, eps: float = 1e-6) -> Tensor:
    """``fla`` ``l2norm_fwd``: ``x / sqrt(sum(x^2) + eps)`` over the last dim, in fp32."""
    xf = x.float()
    return xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps)


# --------------------------------------------------------------------------------------------- #
#  Short causal depthwise convolution
# --------------------------------------------------------------------------------------------- #
def causal_conv1d_ref(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    activation: str | None = None,
    cu_seqlens: Tensor | None = None,
    **_unused,
):
    """``fla`` ``causal_conv1d`` (batched mode): x ``(B, T, D)``, weight ``(D, W)``, cache
    ``(B, D, W)`` holding the previous W inputs (oldest first). Returns ``(y, final_state)``."""
    if cu_seqlens is not None:
        raise NotImplementedError("causal_conv1d_ref: variable-length (cu_seqlens) mode is not supported")
    B, T, Dm = x.shape
    W = weight.shape[-1]
    xt = x.transpose(1, 2)                                              # (B, D, T)
    if initial_state is not None:
        hist = initial_state[..., -(W - 1):] if W > 1 else initial_state[..., :0]
        xp = torch.cat([hist.to(xt.dtype), xt], dim=-1)
    else:
        xp = F.pad(xt, (W - 1, 0))
    y = F.conv1d(xp, weight.unsqueeze(1).to(xt.dtype), bias=None if bias is None else bias.to(xt.dtype), groups=Dm)
    y = y.transpose(1, 2)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    elif activation is not None:
        raise ValueError(f"Unsupported activation: {activation}")
    if residual is not None:
        y = y + residual
    final = None
    if output_final_state:
        full = torch.cat([initial_state.to(xt.dtype) if initial_state is not None
                          else xt.new_zeros(B, Dm, W), xt], dim=-1)
        final = full[..., -W:].contiguous()
    return y, final


# --------------------------------------------------------------------------------------------- #
#  Gated delta rule
# --------------------------------------------------------------------------------------------- #
def gated_delta_rule_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: float | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: Tensor | None = None,
    dt_bias: Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: Tensor | None = None,
    chunk_size: int = 64,
    **_unused,
):
    """``fla`` ``chunk_gated_delta_rule`` / ``fused_recurrent_gated_delta_rule`` (batched mode).

    q/k ``(B, T, H, K)``, v ``(B, T, HV, V)``, g/beta ``(B, T, HV)``. Recurrence per head:
        S_t = exp(g_t) S_{t-1};  S_t += k_t beta_t (v_t - S_t^T k_t)^T;  o_t = S_t^T (scale q_t)
    evaluated chunk-wise in the WY / UT-transform form (like fla's ``naive_chunk`` reference),
    with a triangular solve instead of the row-by-row inverse. States are ``(B, HV, K, V)``,
    or ``(B, HV, V, K)`` with ``state_v_first``. Returns ``(o, final_state)``, o in q.dtype.
    """
    if cu_seqlens is not None:
        raise NotImplementedError("gated_delta_rule_ref: variable-length (cu_seqlens) mode is not supported")
    dtype = q.dtype
    B, T, H, Kd = q.shape
    HV, Vd = v.shape[2], v.shape[3]
    if HV % H:
        raise ValueError(f"num_v_heads ({HV}) must be divisible by num_heads ({H})")
    if scale is None:
        scale = Kd ** -0.5
    f32 = torch.float32
    if use_qk_l2norm_in_kernel:
        q, k = l2norm_ref(q), l2norm_ref(k)
    q, k, v = q.to(f32), k.to(f32), v.to(f32)
    if HV > H:
        q = q.repeat_interleave(HV // H, dim=2)
        k = k.repeat_interleave(HV // H, dim=2)
    g = g.to(f32)
    if use_gate_in_kernel:
        if dt_bias is not None:
            g = g + dt_bias.to(f32)
        g = -torch.exp(A_log.to(f32)) * F.softplus(g)
    beta = beta.to(f32)
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta) * (2.0 if allow_neg_eigval else 1.0)

    C = int(chunk_size)
    nC = max(1, math.ceil(T / C))
    pad = nC * C - T
    if pad:  # padded tokens: beta = 0, g = 0 -> no state update, no decay
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))

    qc = rearrange(q, "b (c l) h d -> b h c l d", l=C) * scale
    kc = rearrange(k, "b (c l) h d -> b h c l d", l=C)
    vc = rearrange(v, "b (c l) h d -> b h c l d", l=C)
    gc = torch.cumsum(rearrange(g, "b (c l) h -> b h c l", l=C), dim=-1)
    bc = rearrange(beta, "b (c l) h -> b h c l", l=C)

    dev = q.device
    strict = torch.ones(C, C, dtype=torch.bool, device=dev).tril(-1)
    incl = torch.ones(C, C, dtype=torch.bool, device=dev).tril(0)
    seg = gc.unsqueeze(-1) - gc.unsqueeze(-2)                           # (b, h, c, l, s)
    dec_strict = torch.exp(torch.where(strict, seg, torch.full_like(seg, -float("inf"))))
    dec_incl = torch.exp(torch.where(incl, seg, torch.full_like(seg, -float("inf"))))

    k_beta = kc * bc.unsqueeze(-1)
    v_beta = vc * bc.unsqueeze(-1)
    A = torch.einsum("bhcld,bhcsd->bhcls", k_beta, kc) * dec_strict      # strictly lower
    eye = torch.eye(C, device=dev, dtype=f32)
    Tm = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)
    u = Tm @ v_beta                                                     # (b, h, c, l, V)
    w = Tm @ (k_beta * torch.exp(gc).unsqueeze(-1))                     # (b, h, c, l, K)
    attn = torch.einsum("bhcld,bhcsd->bhcls", qc, kc) * dec_incl

    if initial_state is not None:
        S = initial_state.to(f32)
        if state_v_first:
            S = S.transpose(-1, -2)
        S = S.clone()
    else:
        S = torch.zeros(B, HV, Kd, Vd, device=dev, dtype=f32)
    outs = []
    g_last = gc[..., -1]                                                # (b, h, c)
    for c in range(nC):
        v_new = u[:, :, c] - w[:, :, c] @ S
        o_inter = (qc[:, :, c] * torch.exp(gc[:, :, c]).unsqueeze(-1)) @ S
        outs.append(o_inter + attn[:, :, c] @ v_new)
        k_dec = kc[:, :, c] * torch.exp(g_last[:, :, c].unsqueeze(-1) - gc[:, :, c]).unsqueeze(-1)
        S = S * torch.exp(g_last[:, :, c])[..., None, None] + k_dec.transpose(-1, -2) @ v_new
    o = rearrange(torch.stack(outs, dim=2), "b h c l d -> b (c l) h d")[:, :T]
    final = None
    if output_final_state:
        final = S.transpose(-1, -2).contiguous() if state_v_first else S
    return o.to(dtype), final
