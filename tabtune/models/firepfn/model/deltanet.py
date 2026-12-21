# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Bidirectional Gated DeltaNet over the row axis (backbone mixer "deltanet").

Wraps fla's GatedDeltaNet (Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule",
arXiv:2412.06464; flash-linear-attention, MIT) with the same batch-doubling + roll-by-one trick
Hydra2 uses: stack [x, flip(x)] on the batch axis, run the causal layer once, roll the output by
one position (zeroing position 0) so each row excludes its own contribution, un-flip the backward
half and sum. Each row's representation is then built from every other row, in both directions.
"""
import os

import torch
import torch.nn as nn
from .._vendor.fla.layers.gated_deltanet import GatedDeltaNet  # vendored fla

from .stream_infer import infer_segment_rows, use_segmented_inference


class _SegmentState:
    """Minimal stand-in for fla's Cache when one GatedDeltaNet layer is run over consecutive
    sequence segments: holds the last segment's recurrent state and short-conv tails (what
    GatedDeltaNet.forward reads via past_key_values[layer_idx] and writes via update())."""

    def __init__(self):
        self.state = None

    def __len__(self):
        return 0 if self.state is None else 2**31

    def __getitem__(self, layer_idx):
        return self.state

    def update(self, recurrent_state=None, conv_state=None, layer_idx=None, offset=None, **kw):
        self.state = {"recurrent_state": recurrent_state, "conv_state": conv_state}


class GatedDeltaNetBranch(nn.Module):
    def __init__(self, d_model, head_dim=64, num_heads=8, expand_v=2.0, layer_idx=None,
                 device=None, dtype=None):
        super().__init__()
        self.gdn = GatedDeltaNet(
            hidden_size=d_model,
            head_dim=head_dim,
            num_heads=num_heads,
            expand_v=expand_v,
            layer_idx=layer_idx,
            mode='chunk',
        )
        self.gdn.to(device=device, dtype=dtype)

    def _gdn_rows_per_segment(self, batch):
        """Most sequence positions one fla call may take before its int32 offsets overflow.

        fla's kernels address tensors as ``(bos*H + i_h) * K`` etc. in int32 (bos = i_b * T), so
        every tensor they touch must stay below 2**31 elements: q/k/v/o and the short-conv
        inputs (key_dim / value_dim per row), the per-chunk states h (H*K*V per 64 rows) and the
        chunk-local A matrices (H*64 per row). Half of 2**31 as margin. FIREPFN_GDN_SEG_ROWS
        overrides it (testing: forces segmentation on small inputs).
        """
        env = os.environ.get("FIREPFN_GDN_SEG_ROWS")
        if env:
            return int(env)
        g = self.gdn
        hv = getattr(g, "num_v_heads", g.num_heads)
        per_row = max(g.key_dim * hv // g.num_heads, g.value_dim,
                      hv * g.head_k_dim * g.head_v_dim // 64, hv * 64)
        return max(1024, (2**30) // (batch * per_row))

    def _gdn_int32_safe(self, x2):
        """self.gdn(x2), run over sequence segments with carried state when it is too long
        (chunked prefill through past_key_values; equals the single call up to float rounding)."""
        seg = self._gdn_rows_per_segment(x2.shape[0])
        L = x2.shape[1]
        if L <= seg:
            o2, _, _ = self.gdn(x2, use_cache=False)
            return o2
        state = _SegmentState()
        layer_idx = self.gdn.layer_idx
        if layer_idx is None:          # the Cache protocol compares len(cache) > layer_idx
            self.gdn.layer_idx = 0
        try:
            outs = [self.gdn(x2[:, i:i + seg], past_key_values=state, use_cache=True)[0]
                    for i in range(0, L, seg)]
        finally:
            self.gdn.layer_idx = layer_idx
        return torch.cat(outs, dim=1)

    @torch.no_grad()
    def _forward_segmented(self, x, seg):
        """forward(x) without gradients, one direction and one segment of `seg` rows at a time.

        With the post-scan roll, the unsegmented output at position i is fw[i-1] + bw[i+1]. The
        forward pass runs over segments in order and the backward pass over flipped segments in
        reverse order, each carrying fla's recurrent and short-conv state, and both add straight
        into the (B, L, D) output.
        """
        B, L, _ = x.shape
        out = None
        layer_idx = self.gdn.layer_idx
        if layer_idx is None:
            self.gdn.layer_idx = 0
        try:
            state = _SegmentState()
            for s in range(0, L, seg):
                e = min(L, s + seg)
                o = self.gdn(x[:, s:e], past_key_values=state, use_cache=True)[0]
                if out is None:
                    out = torch.zeros(B, L, o.shape[-1], device=x.device, dtype=o.dtype)
                hi = min(e + 1, L)
                out[:, s + 1:hi] += o[:, :hi - (s + 1)]
                del o
            state = _SegmentState()
            for s in reversed(range(0, L, seg)):
                e = min(L, s + seg)
                o = self.gdn(torch.flip(x[:, s:e], dims=(1,)), past_key_values=state, use_cache=True)[0]
                o = torch.flip(o, dims=(1,))                   # bw[s:e] in original order
                lo = max(s - 1, 0)
                out[:, lo:e - 1] += o[:, lo - s + 1:]
                del o
        finally:
            self.gdn.layer_idx = layer_idx
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) -> (B, L, D)"""
        B = x.shape[0]
        if use_segmented_inference(x.shape[1]):
            return self._forward_segmented(x, min(infer_segment_rows(), self._gdn_rows_per_segment(B)))
        x2 = torch.cat([x, torch.flip(x, dims=(1,))], dim=0)  # (2B, L, D): [fw | reversed-for-bw]
        o2 = self._gdn_int32_safe(x2)
        o2 = torch.roll(o2, shifts=1, dims=1)
        o2[:, 0, :] = 0.0
        return o2[:B] + torch.flip(o2[B:], dims=(1,))
