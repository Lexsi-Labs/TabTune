# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Row-axis backbone: a stack of pre-norm residual blocks with one sequence mixer each.

The mixer of block i is chosen by ``layer_pattern[i]``:

    "ssm"       Hydra2 -- bidirectional Mamba-3 scan (hydra2.py)
    "attn"      RowLinearAttentionBranch -- non-causal gated linear attention (linear_attention.py)
    "deltanet"  GatedDeltaNetBranch -- bidirectional Gated DeltaNet (deltanet.py)

FirePFN uses ``["ssm", "ssm", "attn", "ssm", "deltanet", "attn"]``. The backbone runs over the
context rows only (queries read them through the cross-attention). Parameter names
(``blocks.{i}.mixer.{kind}.*``, ``blocks.{i}.norm``, ``norm_f``) are those of the released
checkpoints.
"""
import math
from functools import partial

import torch
from torch import nn

from ._mamba_block import HydraBlock, _init_weights
from .int32_safe import LayerNorm as _Int32SafeLayerNorm  # TabTune: scoped int32-safe LayerNorm

MIXER_KINDS = ("ssm", "attn", "deltanet")


class SequentialMixer(nn.Module):
    """Exactly one mixer, stored under the attribute named after its kind."""

    def __init__(self, d_model, kind, layer_idx=None, ssm_cfg=None, attn_n_heads=8, attn_eps_z=1e-4,
                 attn_eps_z_rel=0.05, deltanet_head_dim=64, deltanet_num_heads=8, deltanet_expand_v=2.0,
                 device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.kind = kind
        if kind == "ssm":
            from .hydra2 import Hydra2
            self.ssm = Hydra2(d_model, layer_idx=layer_idx, **(ssm_cfg or {}), **factory_kwargs)
        elif kind == "attn":
            from .linear_attention import RowLinearAttentionBranch
            self.attn = RowLinearAttentionBranch(
                d_model, n_heads=attn_n_heads, stabilize_norm=True,
                eps_z=attn_eps_z, eps_z_rel=attn_eps_z_rel, **factory_kwargs,
            )
        elif kind == "deltanet":
            from .deltanet import GatedDeltaNetBranch
            self.deltanet = GatedDeltaNetBranch(
                d_model, head_dim=deltanet_head_dim, num_heads=deltanet_num_heads,
                expand_v=deltanet_expand_v, layer_idx=layer_idx, **factory_kwargs,
            )
        else:
            raise ValueError(f"Unknown mixer kind {kind!r}; valid: {MIXER_KINDS}")

    def forward(self, x):
        return getattr(self, self.kind)(x)

    def output_projection(self) -> nn.Linear:
        """The Linear whose output is this mixer's residual-stream contribution."""
        if self.kind == "ssm":
            return self.ssm.out_proj
        if self.kind == "attn":
            return self.attn.o_proj
        return self.deltanet.gdn.o_proj


class Backbone(nn.Module):
    def __init__(self, d_model: int, layer_pattern, ssm_config=None, norm_epsilon: float = 1e-5,
                 initializer_cfg=None, attn_n_heads=8, attn_eps_z=1e-4, attn_eps_z_rel=0.05,
                 deltanet_head_dim=64, deltanet_num_heads=8, deltanet_expand_v=2.0,
                 device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        if not layer_pattern or any(k not in MIXER_KINDS for k in layer_pattern):
            raise ValueError(f"layer_pattern must be a non-empty list of {MIXER_KINDS}, got {layer_pattern!r}")
        self.layer_pattern = list(layer_pattern)
        n_layer = len(self.layer_pattern)

        blocks = []
        for i, kind in enumerate(self.layer_pattern):
            mixer = SequentialMixer(
                d_model, kind=kind, layer_idx=i, ssm_cfg=ssm_config,
                attn_n_heads=attn_n_heads, attn_eps_z=attn_eps_z, attn_eps_z_rel=attn_eps_z_rel,
                deltanet_head_dim=deltanet_head_dim, deltanet_num_heads=deltanet_num_heads,
                deltanet_expand_v=deltanet_expand_v, **factory_kwargs,
            )
            block = HydraBlock(d_model, mixer, _Int32SafeLayerNorm(d_model, eps=norm_epsilon, **factory_kwargs))
            block.layer_idx = i
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = _Int32SafeLayerNorm(d_model, eps=norm_epsilon, **factory_kwargs)

        initializer_cfg = initializer_cfg or {}
        self.apply(partial(_init_weights, n_layer=n_layer, **initializer_cfg, n_residuals_per_layer=1))
        # _init_weights' depth rescale only matches parameters named "out_proj.weight" (Hydra2's).
        # Every mixer writes straight into the residual stream, so the linear attention's and
        # Gated DeltaNet's o_proj get the same treatment.
        if initializer_cfg.get("rescale_prenorm_residual", True):
            for block in self.blocks:
                if block.mixer.kind in ("attn", "deltanet"):
                    w = block.mixer.output_projection().weight
                    nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                    with torch.no_grad():
                        w /= math.sqrt(n_layer)

    def forward(self, x):
        hidden_states, residual = x, None
        for block in self.blocks:
            hidden_states, residual = block(hidden_states, residual)
        residual = (hidden_states + residual) if residual is not None else hidden_states
        return self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
