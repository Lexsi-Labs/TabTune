# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2024, Sukjun Hwang, Aakash Lahoti, Ratish Puduppully, Tri Dao, Albert Gu.
# Copyright (c) 2025-2026, the FirePFN authors (modifications).
#
# Hydra2: bidirectional SSM block built on the Mamba-3 SISO scan kernel.
# Derived from Hydra (https://github.com/goombalab/hydra, hydra.py, MIT License), which builds on
# Mamba-2 (https://github.com/state-spaces/mamba, Apache License 2.0). Modified by the FirePFN
# authors: Mamba-3 upgrades below, separate dt/A/trap projections, int32-safe gated norm, and
# memory-bounded segmented inference for very long contexts.
#
# Upgrades from Mamba-3:
#   1. Data-dependent A  - A is no longer a fixed per-head scalar; instead a
#      `dd_A` term is projected from the input, making A input-dependent.
#   2. Trapezoid gate    - a `trap` term (sigmoid-gated) improves the numerical
#      stability of the discretised integration step.
#   3. RoPE angles       - rotary positional embeddings (controlled by
#      `rope_fraction`) are woven directly into the SSM scan (FirePFN uses
#      rope_fraction=0: rows are an exchangeable set).
#
# The bidirectionality is kept through the same batch-doubling trick as Hydra:
# both the forward sequence and a time-reversed copy are stacked on the batch
# dimension and processed in a single kernel call, then summed.

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat

# Vendored from mamba-ssm (firepfn/_vendor, see tools/vendor_kernels.py).
# TabTune: through the kernel dispatcher (Triton on CUDA, imported lazily; pure torch otherwise).
from .kernels import RMSNormGated

_INT32_MAX = 2**31 - 1


def _gated_norm_int32_safe(norm, y, z):
    """norm(y, z), split into row chunks when one call would overflow int32 offsets.

    mamba_ssm's gated-RMSNorm Triton kernels (fwd and bwd) address rows as ``row * stride_row``
    in int32. ``z`` is a strided view into the input projection, so its row stride is
    d_in_proj, not d_inner; with ~1M context rows ``rows * stride`` passes 2**31 and the kernel
    reads out of bounds (CUDA illegal memory access at ~1M context rows).
    Each chunk is a separate autograd call, so the backward kernel stays in range too. Below the
    limit this is exactly one call, as before.
    """
    N = y.shape[-1]
    y2, z2 = y.reshape(-1, N), z.reshape(-1, N)
    stride = max(y2.stride(0), z2.stride(0), N)
    rows = (_INT32_MAX - stride) // stride       # row * stride + col must stay < 2**31
    if y2.shape[0] <= rows:
        return norm(y, z)
    out = torch.cat([norm(y2[i:i + rows], z2[i:i + rows]) for i in range(0, y2.shape[0], rows)])
    return out.view(*y.shape[:-1], out.shape[-1])


# torch.nn.LayerNorm is wrong beyond 2**32 elements; every model that builds Hydra2 blocks also
# runs those norms over the context.
# TabTune: upstream calls int32_safe.patch() here, which monkeypatches torch.nn.LayerNorm.forward
# process-wide. The vendored backbone / cross-attention use int32_safe.LayerNorm (an nn.LayerNorm
# subclass with the same chunked forward) instead, so the fix stays scoped to FirePFN modules.
from .stream_infer import infer_segment_rows, use_segmented_inference

# Mamba-3 SISO scan kernel (vendored from mamba-ssm 2.3.2.post1), via the kernel dispatcher.
from .kernels import mamba3_siso_combined

# rope_fraction=0 at inference: skip Mamba-3's angle cumsum and Q/K rotation, which are an exact
# identity for zero angles (FIREPFN_SKIP_ZERO_ROPE=0 restores the zero-angle path).
SKIP_ZERO_ROPE = os.environ.get("FIREPFN_SKIP_ZERO_ROPE", "1") != "0"


class Hydra2(nn.Module):
    """
    Bidirectional Mamba-3 SISO block.

    Key differences from Hydra (Mamba-2):
      - `A_log` removed: A is now data-dependent (projected as `dd_A`).
      - `trap` (trapezoid gate) added for stable integration.
      - RoPE angles injected into the SSM scan via `rope_fraction`.
      - `B_bias` / `C_bias` learned normalization biases for the K/Q paths.
      - Uses `mamba3_siso_combined` instead of `mamba_chunk_scan_combined`.

    Everything else — the conv1d, the batch-doubling for bidirectionality,
    the causal roll, the data-dependent D skip, and the RMSNormGated output
    gate — is unchanged from Hydra.
    """

    def __init__(
        self,
        d_model,
        d_state=64,
        d_conv=7,
        conv_init=None,
        expand=2,
        headdim=64,
        ngroups=1,
        rope_fraction=0.5,      # fraction of d_state used for RoPE angles
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        A_floor=1e-4,           # minimum |A| enforced after data-dependent A
        # Runtime clamp on softplus(dd_dt + dt_bias). Previously (0.0, 50.0) — 500x
        # past dt_max=0.1's own init range, so dt was effectively unclamped in
        # practice. At eval sequence lengths far beyond training (bptt 2048-4096),
        # a handful of positions would push dt (and ADT = A*DT) into that unused
        # headroom, overflowing the SSM scan to inf/nan by mid-network depth.
        # Tightening this to actually match the init range keeps ADT bounded
        # regardless of sequence length. Empirically: eliminates the inf/nan at
        # 32k-100k context, at the cost of some accuracy on the lengths the model
        # was trained on (its dt_bias/dd_dt weights were fit assuming headroom up
        # to 50) — expected to recover with continued training under this clamp.
        dt_limit=(0.0, 1.0),
        learnable_init_states=False,  # NOTE: not yet wired to Mamba-3 state tuple
        activation="swish",
        bias=False,
        conv_bias=True,
        chunk_size=64,          # Mamba-3 default (vs 256 in Mamba-2)
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.headdim = headdim
        self.ngroups = ngroups
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        self.rope_fraction = rope_fraction
        self.A_floor = A_floor
        self.dt_limit = dt_limit
        self.activation = activation
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx

        # Number of RoPE angle scalars per position.
        # Must be even (sin/cos pairs); derived from d_state * rope_fraction.
        _num_raw = int(self.d_state * rope_fraction)
        self.num_rope_angles = _num_raw - (_num_raw % 2)

        # ------------------------------------------------------------------ #
        #  Input projection
        #
        #  in_proj output layout:  [z | xBC | angles]
        #
        #  xBC  = x + B_fw + C_fw + B_bw + C_bw
        #       = d_inner + 4 * ngroups * d_state   (same layout as Hydra)
        #
        #  angles (num_rope_angles) are shared; the backward pass receives the
        #  time-reversed angle sequence.
        #
        #  dd_dt, dd_A, trap get their OWN separate Linear layers (dt_proj,
        #  A_proj, trap_proj below) rather than sharing rows of in_proj.
        #  Reason: under Muon, a 2-D weight matrix is orthogonalized as one
        #  coupled unit across all its output rows. dd_A's gradient is weak
        #  (it saturates against the A_floor clamp often) next to dd_dt's
        #  strong, always-active one; sharing a matrix let Muon's whitening
        #  suppress the dd_A rows almost to zero over training, collapsing
        #  Hydra2's "data-dependent A" into a near-constant value and pushing
        #  all input-dependent gating onto dt alone — which is what let dt
        #  drift toward its (previously unused) clamp ceiling at long
        #  sequences. Each gets its own matrix, and (like B_bias/C_bias
        #  below) is marked _no_weight_decay so it's optimized by AdamW
        #  rather than Muon at all — these are low-dimensional control
        #  signals, not the kind of large matrix Muon is meant for.
        # ------------------------------------------------------------------ #
        d_in_proj = (
            self.d_inner                         # z  – output gate
            + self.d_inner                       # x  – values (goes through conv)
            + 4 * self.ngroups * self.d_state    # B_fw, C_fw, B_bw, C_bw
            + self.num_rope_angles               # angles (shared)
        )
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)

        d_gate = 2 * self.nheads  # fw + bw
        self.dt_proj = nn.Linear(self.d_model, d_gate, bias=bias, **factory_kwargs)
        self.A_proj = nn.Linear(self.d_model, d_gate, bias=bias, **factory_kwargs)
        self.trap_proj = nn.Linear(self.d_model, d_gate, bias=bias, **factory_kwargs)
        for proj in (self.dt_proj, self.A_proj, self.trap_proj):
            proj.weight._no_weight_decay = True
            if proj.bias is not None:
                proj.bias._no_weight_decay = True

        # Conv1d operates on x + both B/C directions (same as Hydra).
        conv_dim = self.d_inner + 2 * (2 * self.ngroups * self.d_state)
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv // 2,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        self.act = nn.SiLU()

        # dt bias — shared between fw and bw (directional variation comes
        # from the separate dd_dt_fw / dd_dt_bw projections).
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # NOTE: A_log is removed.  A is now fully data-dependent via dd_A.

        # D skip + data-dependent scale (unchanged from Hydra).
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True
        self.fc_D = nn.Linear(self.d_inner, self.nheads, bias=False, **factory_kwargs)

        # Learned biases for B (K) and C (Q) — Mamba-3 addition.
        # Shape: (ngroups, d_state) — one bias vector per SSM group.
        # _no_weight_decay keeps these in the AdamW group even though they are
        # 2-D: Muon's unit-magnitude orthogonalized updates would drive them
        # away from zero at a fixed rate (≈ muon_lr per step) regardless of
        # gradient magnitude, destabilising the SSM state transitions.
        self.B_bias = nn.Parameter(torch.zeros(self.ngroups, self.d_state, **factory_kwargs))
        self.B_bias._no_weight_decay = True
        self.C_bias = nn.Parameter(torch.zeros(self.ngroups, self.d_state, **factory_kwargs))
        self.C_bias._no_weight_decay = True

        # Gated output normalisation (unchanged from Hydra).
        assert RMSNormGated is not None, "mamba_ssm RMSNormGated is not available"
        self.norm = RMSNormGated(
            self.d_inner, eps=1e-5, norm_before_gate=True, **factory_kwargs
        )

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)


    # ---------------------------------------------------------------------- #
    #  Forward
    # ---------------------------------------------------------------------- #

    def forward(self, u, seq_idx=None):
        """
        u: (B, L, D)
        Returns: same shape as u.
        """
        batch, seqlen, dim = u.shape
        if seq_idx is None and use_segmented_inference(seqlen):
            return self._forward_segmented(u, infer_segment_rows())

        z_xBC_angles = self.in_proj(u)   # (B, L, d_in_proj)

        # ------------------------------------------------------------------ #
        # 1. Split projection output; dd_dt/dd_A/trap come from their own
        #    dedicated projections (see __init__ comment) rather than a
        #    shared in_proj slice.
        # ------------------------------------------------------------------ #
        z, xBC, angles = torch.split(
            z_xBC_angles,
            [
                self.d_inner,
                self.d_inner + 2 * (2 * self.ngroups * self.d_state),  # xBC
                self.num_rope_angles,
            ],
            dim=-1,
        )
        dd_dt = self.dt_proj(u)
        dd_A = self.A_proj(u)
        trap = self.trap_proj(u)

        # ------------------------------------------------------------------ #
        # 2. Depthwise conv on x + B/C (same as Hydra)
        # ------------------------------------------------------------------ #
        xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2))

        # ------------------------------------------------------------------ #
        # 3. Split xBC → values (x) and SSM inputs (B, C per direction)
        # ------------------------------------------------------------------ #
        x, BC = torch.split(
            xBC,
            [self.d_inner, 2 * (2 * self.ngroups * self.d_state)],
            dim=-1,
        )
        x_og = x  # save for D skip connection

        # ------------------------------------------------------------------ #
        # 4. Batch-double: stack [forward | flipped-backward] on the batch dim
        # ------------------------------------------------------------------ #
        # Values: same sequence, time-flipped for bw.
        x = torch.cat([x, torch.flip(x, dims=(1,))], dim=0)          # (2B, L, d_inner)

        # B/C: first half of BC is fw, second half is bw (time-flipped).
        BC_fw = BC[:, :,  :2 * self.ngroups * self.d_state]
        BC_bw = torch.flip(BC[:, :, 2 * self.ngroups * self.d_state:], dims=(1,))
        BC = torch.cat([BC_fw, BC_bw], dim=0)                         # (2B, L, 2*ngroups*d_state)
        B, C = torch.split(
            BC,
            [self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        # dd_dt: first nheads = fw, last nheads = bw (time-flipped).
        dd_dt = torch.cat(
            [dd_dt[:, :, :self.nheads],
             torch.flip(dd_dt[:, :, self.nheads:], dims=(1,))],
            dim=0,
        )  # (2B, L, nheads)

        # dd_A: same pattern.
        dd_A = torch.cat(
            [dd_A[:, :, :self.nheads],
             torch.flip(dd_A[:, :, self.nheads:], dims=(1,))],
            dim=0,
        )  # (2B, L, nheads)

        # trap: same pattern.
        trap = torch.cat(
            [trap[:, :, :self.nheads],
             torch.flip(trap[:, :, self.nheads:], dims=(1,))],
            dim=0,
        )  # (2B, L, nheads)

        # Angles: fw uses original positions 0..L-1,
        #         bw uses flipped positions L-1..0 so RoPE is consistent with
        #         the reversed sequence direction.
        angles = torch.cat([angles, torch.flip(angles, dims=(1,))], dim=0)  # (2B, L, num_rope_angles)

        # ------------------------------------------------------------------ #
        # 5. Compute DT, ADT (A*DT), and Trap
        #    Kernel expects shape (batch, nheads, seqlen) — note the transpose.
        # ------------------------------------------------------------------ #
        # DT: same as Mamba-2 (softplus of projected + bias).
        # mamba3_siso_combined (unlike Mamba-2's mamba_chunk_scan_combined) has no
        # built-in dt_limit clamp, so we apply it here on the caller side.
        DT  = F.softplus(dd_dt + self.dt_bias).to(torch.float32)      # (2B, L, nheads)
        DT  = DT.clamp(min=self.dt_limit[0], max=self.dt_limit[1])

        # A: data-dependent, always negative, magnitude >= A_floor. Was
        # `.clamp(max=-self.A_floor)`, applied (per Python precedence, tighter than unary
        # `-`) to softplus(dd_A) itself -- a value that's always >= 0 and therefore always
        # greater than the negative bound -A_floor, so that clamp fired unconditionally and
        # collapsed _A to a constant +A_floor, completely ignoring dd_A and with the wrong
        # sign. `.clamp(min=self.A_floor)` enforces the intended magnitude floor on the
        # (still-positive, still data-dependent) softplus output before negation.
        _A  = -F.softplus(dd_A.to(torch.float32)).clamp(min=self.A_floor)  # (2B, L, nheads)
        ADT = _A * DT                                                   # (2B, L, nheads)

        # Transpose to (2B, nheads, L) for the kernel.
        DT   = DT.transpose(1, 2)
        ADT  = ADT.transpose(1, 2)
        Trap = trap.transpose(1, 2).to(torch.float32)

        # ------------------------------------------------------------------ #
        # 6. Reshape tensors to mamba3_siso_combined signature
        # ------------------------------------------------------------------ #
        # V = x:   (2B, L, nheads, headdim)
        V = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)

        # Q = C, K = B:   (2B, L, ngroups, d_state)
        Q = rearrange(C, "b l (g n) -> b l g n", g=self.ngroups)
        K = rearrange(B, "b l (g n) -> b l g n", g=self.ngroups)

        # Angles: expand the shared angle vector across all heads.
        # (2B, L, num_rope_angles) → (2B, L, nheads, num_rope_angles)
        # mamba3_siso_combined requires at least 1 rope dimension (BLOCK_D > 0).
        # When rope_fraction=0.0, pass dummy zero angles — zero rotation rate is
        # an identity transform, so the SSM behaves as if no RoPE is applied.
        if self.num_rope_angles == 0 and SKIP_ZERO_ROPE and not torch.is_grad_enabled():
            Angles = None  # forward-only: the kernel skips the (identity) rotation
        elif self.num_rope_angles == 0:
            Angles = torch.zeros(
                angles.shape[0], angles.shape[1], self.nheads, 2,
                device=angles.device, dtype=torch.float32,
            )
        else:
            Angles = angles.unsqueeze(2).expand(-1, -1, self.nheads, -1).to(torch.float32)

        # ------------------------------------------------------------------ #
        # 7. Mamba-3 SISO scan
        #    Z=None: gate is applied manually below via RMSNormGated so both
        #            the fw and bw outputs share the same gate after summing.
        #    D=None: skip connection handled manually via fc_D below.
        # ------------------------------------------------------------------ #
        y = mamba3_siso_combined(
            Q=Q,
            K=K,
            V=V,
            ADT=ADT,
            DT=DT,
            Trap=Trap,
            Q_bias=self.C_bias.repeat_interleave(self.nheads // self.ngroups, dim=0),  # (nheads, d_state)
            K_bias=self.B_bias.repeat_interleave(self.nheads // self.ngroups, dim=0),  # (nheads, d_state)
            Angles=Angles,
            D=None,                  # skip handled below
            Z=None,                  # gate handled below via RMSNormGated
            chunk_size=self.chunk_size,
            Input_States=None,
            return_final_states=False,
        )  # (2B, L, nheads, headdim)

        # ------------------------------------------------------------------ #
        # 8. Causal shift + recombine (identical to Hydra)
        # ------------------------------------------------------------------ #
        y = rearrange(y, "b l h p -> b l (h p)")   # (2B, L, d_inner)

        # Shift by 1 so position i only attends to 0..i-1 via the recurrence.
        y = torch.roll(y, shifts=1, dims=1)
        y[:, 0, :] = 0.0

        y_fw = y[:batch]
        y_bw = torch.flip(y[batch:], dims=(1,))

        # Data-dependent D skip (unchanged from Hydra).
        D_scale = F.linear(x_og, self.fc_D.weight, bias=self.D)    # (B, L, nheads)
        skip    = x_og * repeat(D_scale, "b l h -> b l (h p)", p=self.headdim)

        y = y_fw + y_bw + skip   # (B, L, d_inner)

        # ------------------------------------------------------------------ #
        # 9. Gated norm + output projection (unchanged from Hydra)
        # ------------------------------------------------------------------ #
        y   = _gated_norm_int32_safe(self.norm, y, z)
        out = self.out_proj(y)
        return out

    # ---------------------------------------------------------------------- #
    #  Memory-bounded inference over very long sequences
    # ---------------------------------------------------------------------- #

    def _segment_inputs(self, u, s, e):
        """Per-position quantities for rows [s, e) of u, computed from rows [s-p, e+p) so the
        symmetric depthwise conv (kernel d_conv, padding p = d_conv // 2) sees its real
        neighbours across segment boundaries (zero padding only at the true sequence ends)."""
        L = u.shape[1]
        p = self.d_conv // 2
        hs, he = max(0, s - p), min(L, e + p)
        z_xBC_angles = self.in_proj(u[:, hs:he])
        z, xBC, angles = torch.split(
            z_xBC_angles,
            [self.d_inner, self.d_inner + 2 * (2 * self.ngroups * self.d_state), self.num_rope_angles],
            dim=-1,
        )
        xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2))
        a, b = s - hs, s - hs + (e - s)
        z, xBC, angles = z[:, a:b], xBC[:, a:b], angles[:, a:b]
        x, BC = torch.split(xBC, [self.d_inner, 2 * (2 * self.ngroups * self.d_state)], dim=-1)
        us = u[:, s:e]
        return dict(z=z, x=x, BC=BC, angles=angles,
                    dd_dt=self.dt_proj(us), dd_A=self.A_proj(us), trap=self.trap_proj(us))

    def _scan_direction(self, inp, direction, state):
        """One direction of the bidirectional scan over one segment (time-reversed for 'bw'),
        continuing from `state` (None at the sequence start). Mirrors forward() steps 3-7 for
        one half of the doubled batch. Returns (y in scan order, final state)."""
        g = 2 * self.ngroups * self.d_state
        h = self.nheads
        if direction == "fw":
            BC, sl = inp["BC"][..., :g], slice(None, h)
        else:
            BC, sl = inp["BC"][..., g:], slice(h, None)
        x, angles = inp["x"], inp["angles"]
        dd_dt, dd_A, trap = inp["dd_dt"][..., sl], inp["dd_A"][..., sl], inp["trap"][..., sl]
        if direction == "bw":
            x, BC, angles, dd_dt, dd_A, trap = (torch.flip(t, dims=(1,)) for t in (x, BC, angles, dd_dt, dd_A, trap))
        B, C = torch.split(BC, [self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        DT = F.softplus(dd_dt + self.dt_bias).to(torch.float32)
        DT = DT.clamp(min=self.dt_limit[0], max=self.dt_limit[1])
        _A = -F.softplus(dd_A.to(torch.float32)).clamp(min=self.A_floor)
        ADT = (_A * DT).transpose(1, 2)
        DT = DT.transpose(1, 2)
        Trap = trap.transpose(1, 2).to(torch.float32)
        V = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        Q = rearrange(C, "b l (g n) -> b l g n", g=self.ngroups)
        K = rearrange(B, "b l (g n) -> b l g n", g=self.ngroups)
        if self.num_rope_angles == 0 and SKIP_ZERO_ROPE and not torch.is_grad_enabled():
            Angles = None  # forward-only: the kernel skips the (identity) rotation
        elif self.num_rope_angles == 0:
            Angles = torch.zeros(angles.shape[0], angles.shape[1], self.nheads, 2,
                                 device=angles.device, dtype=torch.float32)
        else:
            Angles = angles.unsqueeze(2).expand(-1, -1, self.nheads, -1).to(torch.float32)
        y, *final = mamba3_siso_combined(
            Q=Q, K=K, V=V, ADT=ADT, DT=DT, Trap=Trap,
            Q_bias=self.C_bias.repeat_interleave(self.nheads // self.ngroups, dim=0),
            K_bias=self.B_bias.repeat_interleave(self.nheads // self.ngroups, dim=0),
            Angles=Angles, D=None, Z=None, chunk_size=self.chunk_size,
            Input_States=state, return_final_states=True,
        )
        return rearrange(y, "b l h p -> b l (h p)"), tuple(final)

    @torch.no_grad()
    def _forward_segmented(self, u, seg):
        """forward(u) without gradients, in sequence segments of `seg` rows.

        Same result as forward() up to float rounding, but the large per-position
        intermediates (projections, both scan directions, gate, norm) exist for one segment at a
        time. With the post-scan roll, the unsegmented output at position i is
            norm(fw[i-1] + bw[i+1] + skip[i], z[i]) @ out_proj
        where fw/bw are the forward / backward scan outputs at original positions (zero outside
        the sequence). Pass 1 runs the forward scan over segments in order, carrying the Mamba-3
        state (angle, SSM, K, V), and writes fw[i-1] into a (B, L, d_inner) buffer. Pass 2 runs
        the backward scan over segments in reverse order, adds bw[i+1], and -- since every
        position of the current segment is then complete -- applies skip, gated norm and
        out_proj for that segment.
        """
        Bsz, L, _ = u.shape
        ysum = out = None
        state = None
        for s in range(0, L, seg):
            e = min(L, s + seg)
            inp = self._segment_inputs(u, s, e)
            yf, state = self._scan_direction(inp, "fw", state)
            if ysum is None:
                ysum = torch.zeros(Bsz, L, self.d_inner, device=u.device, dtype=yf.dtype)
            hi = min(e + 1, L)
            ysum[:, s + 1:hi] = yf[:, :hi - (s + 1)]
            del inp, yf
        state = None
        starts = list(range(0, L, seg))
        for s in reversed(starts):
            e = min(L, s + seg)
            inp = self._segment_inputs(u, s, e)
            yb, state = self._scan_direction(inp, "bw", state)
            yb = torch.flip(yb, dims=(1,))                     # back to original order: bw[s:e]
            lo = max(s - 1, 0)
            ysum[:, lo:e - 1] += yb[:, lo - s + 1:]
            x_og = inp["x"]
            D_scale = F.linear(x_og, self.fc_D.weight, bias=self.D)
            skip = x_og * repeat(D_scale, "b l h -> b l (h p)", p=self.headdim)
            y = ysum[:, s:e] + skip
            y = _gated_norm_int32_safe(self.norm, y, inp["z"])
            o = self.out_proj(y)
            if out is None:
                out = torch.empty(Bsz, L, o.shape[-1], device=u.device, dtype=o.dtype)
            out[:, s:e] = o
            del inp, yb, y, o, skip
        return out
