# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2023-2025, Tri Dao, Albert Gu.
# Copyright (c) 2025-2026, the FirePFN authors (modifications).
#
# Adapted from Mamba (https://github.com/state-spaces/mamba): mamba_ssm/modules/block.py (Block)
# and mamba_ssm/models/mixer_seq_simple.py (_init_weights), licensed under the Apache License 2.0.
# Modified by the FirePFN authors: reduced to the configuration FirePFN uses (LayerNorm pre-norm,
# no fused add+norm, no MLP, residual kept in the activation dtype).
"""Pre-norm residual block and weight initialisation of the backbone."""
import math
from typing import Optional

import torch
from torch import nn, Tensor


class HydraBlock(nn.Module):
    """``residual = hidden + residual; hidden = mixer(norm(residual))``.

    Returns (hidden, residual); the caller adds the last pair (see Backbone.forward).
    """

    def __init__(self, dim: int, mixer: nn.Module, norm: nn.Module):
        super().__init__()
        self.norm = norm
        self.mixer = mixer

    def forward(self, hidden_states: Tensor, residual: Optional[Tensor] = None):
        residual = (hidden_states + residual) if residual is not None else hidden_states
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        return self.mixer(hidden_states), residual


def _init_weights(module, n_layer, initializer_range=0.02, rescale_prenorm_residual=True,
                  n_residuals_per_layer=1):
    """Zero biases, N(0, 0.02) embeddings, and depth-scaled init of residual output projections."""
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)
