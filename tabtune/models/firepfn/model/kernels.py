# SPDX-License-Identifier: BSD-3-Clause AND MIT AND Apache-2.0
# TabTune addition (not part of upstream FirePFN).
"""Kernel dispatch for FirePFN's fused ops: vendored Triton kernels on CUDA, torch elsewhere.

Upstream imports the vendored mamba-ssm / flash-linear-attention Triton modules at import time
(which imports ``triton`` and requires a CUDA GPU at call time). Here every entry point decides
per call, from the device of its input:

* CUDA tensor and ``triton`` importable -> the vendored Triton kernel (imported lazily, on first
  use), exactly as upstream;
* otherwise -> the pure-torch reference in :mod:`.torch_ref` (slow, differentiable).

``TABTUNE_FIREPFN_KERNELS`` overrides the choice: ``auto`` (default), ``torch`` (always the
reference path, also on CUDA) or ``triton`` (never fall back; raise instead).

The nn.Module classes below keep the parameter names/shapes of the vendored classes they stand
in for (``RMSNormGated`` <- mamba-ssm ``RMSNorm``; ``ShortConvolution``, ``FusedRMSNormGated``,
``RMSNorm`` <- fla), so upstream checkpoints load unchanged with ``strict=True``.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import warnings

import torch
import torch.nn as nn
from torch import Tensor

from . import torch_ref

_ENV = "TABTUNE_FIREPFN_KERNELS"


def kernel_mode() -> str:
    mode = os.environ.get(_ENV, "auto").strip().lower() or "auto"
    if mode not in ("auto", "torch", "triton"):
        raise ValueError(f"{_ENV} must be one of 'auto', 'torch', 'triton'; got {mode!r}")
    return mode


@functools.cache
def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


_warned_no_triton = False


def use_triton(t: Tensor) -> bool:
    """True when the fused Triton kernel should run for an input living on ``t.device``."""
    global _warned_no_triton
    mode = kernel_mode()
    if mode == "torch":
        return False
    if not t.is_cuda:
        if mode == "triton":
            raise RuntimeError(
                f"{_ENV}=triton but the input is on {t.device}: FirePFN's Triton kernels need a CUDA "
                "GPU. Unset the variable (or set it to 'auto'/'torch') to use the slow pure-torch path."
            )
        return False
    if not triton_available():
        if mode == "triton":
            raise RuntimeError(
                "FirePFN's fused SSM/DeltaNet kernels require `triton` (pip install triton). "
                f"Set {_ENV}=torch (or leave it unset) to use the slow pure-torch path instead."
            )
        if not _warned_no_triton:
            warnings.warn(
                "FirePFN: CUDA tensor but `triton` is not installed; using the slow pure-torch "
                "reference kernels.",
                RuntimeWarning,
                stacklevel=3,
            )
            _warned_no_triton = True
        return False
    return True


# --------------------------------------------------------------------------------------------- #
#  Mamba-3 SISO (Hydra2 "ssm" mixer)
# --------------------------------------------------------------------------------------------- #
def mamba3_siso_combined(**kwargs):
    if use_triton(kwargs["Q"]):
        from .._vendor.mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import (
            mamba3_siso_combined as _k,
        )

        return _k(**kwargs)
    return torch_ref.mamba3_siso_ref(**kwargs)


class RMSNormGated(nn.Module):
    """mamba-ssm ``layernorm_gated.RMSNorm`` (same parameters); Triton on CUDA, torch otherwise."""

    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x, z=None):
        if use_triton(x):
            from .._vendor.mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn

            return rmsnorm_fn(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                              norm_before_gate=self.norm_before_gate)
        return torch_ref.rms_norm_ref(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                                      norm_before_gate=self.norm_before_gate)


# --------------------------------------------------------------------------------------------- #
#  Gated DeltaNet ("deltanet" mixer): fla stand-ins
# --------------------------------------------------------------------------------------------- #
def causal_conv1d(x: Tensor, **kwargs):
    if use_triton(x):
        from .._vendor.fla.modules.causal_conv1d.ops import causal_conv1d as _k

        return _k(x=x, **kwargs)
    kwargs.pop("backend", None)
    return torch_ref.causal_conv1d_ref(x=x, **kwargs)


def chunk_gated_delta_rule(**kwargs):
    if use_triton(kwargs["q"]):
        from .._vendor.fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule as _k

        return _k(**kwargs)
    return torch_ref.gated_delta_rule_ref(**kwargs)


def fused_recurrent_gated_delta_rule(**kwargs):
    if use_triton(kwargs["q"]):
        from .._vendor.fla.ops.gated_delta_rule.fused_recurrent import (
            fused_recurrent_gated_delta_rule as _k,
        )

        return _k(**kwargs)
    return torch_ref.gated_delta_rule_ref(**kwargs)


def _vendored_short_conv():
    from .._vendor.fla.modules.causal_conv1d.ops import ShortConvolution as _K

    return _K


class ShortConvolution(nn.Conv1d):
    """fla ``ShortConvolution`` (same parameters/attributes); Triton on CUDA, torch otherwise."""

    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False, activation: str | None = "silu",
                 backend: str | None = "triton", device=None, dtype=None, **kwargs) -> None:
        super().__init__(in_channels=hidden_size, out_channels=hidden_size, kernel_size=kernel_size,
                         padding=kernel_size - 1, groups=hidden_size, bias=bias, device=device, dtype=dtype)
        self.hidden_size = hidden_size
        self.activation = None
        if activation is not None:
            assert activation in ["silu", "swish"], f"Activation `{activation}` not supported yet."
            self.activation = activation
        # Upstream reads FLA_CONV_BACKEND here; only the Triton backend is vendored.
        self.backend = "triton"

    def forward(self, x: Tensor, residual: Tensor | None = None, mask: Tensor | None = None,
                cache: Tensor | None = None, output_final_state: bool = False,
                cu_seqlens: torch.LongTensor | None = None, chunk_indices: torch.LongTensor | None = None,
                **kwargs):
        if use_triton(x):
            return _vendored_short_conv().forward(self, x, residual=residual, mask=mask, cache=cache,
                                                  output_final_state=output_final_state,
                                                  cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, **kwargs)
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        return torch_ref.causal_conv1d_ref(
            x=x, weight=self.weight.squeeze(1), bias=self.bias, residual=residual, initial_state=cache,
            output_final_state=output_final_state, activation=self.activation, cu_seqlens=cu_seqlens,
        )

    def step(self, *args, **kwargs):  # used by the vendored forward for single-token calls
        return _vendored_short_conv().step(self, *args, **kwargs)

    @property
    def state_size(self) -> int:
        return self.hidden_size * self.kernel_size[0]


class FusedRMSNormGated(nn.Module):
    """fla ``FusedRMSNormGated`` (same parameters); Triton on CUDA, torch otherwise."""

    def __init__(self, hidden_size: int, elementwise_affine: bool = True, eps: float = 1e-5,
                 activation: str = "swish", device=None, dtype=None) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.activation = activation
        if self.activation not in ["swish", "silu", "sigmoid"]:
            raise ValueError(f"Unsupported activation: {self.activation}")
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)

    def forward(self, x: Tensor, g: Tensor, residual: Tensor | None = None, prenorm: bool = False,
                residual_in_fp32: bool = False):
        fn = torch_ref.rms_norm_gated_ref
        if use_triton(x):
            from .._vendor.fla.modules.norm.fused_norm_gate import rms_norm_gated as fn
        return fn(x=x, g=g, weight=self.weight, bias=self.bias, activation=self.activation, residual=residual,
                  prenorm=prenorm, residual_in_fp32=residual_in_fp32, eps=self.eps)


class RMSNorm(nn.Module):
    """fla ``RMSNorm`` stand-in (only used by GatedDeltaNet with ``use_gate=False``, which
    FirePFN never builds; fla's Triton layernorm module is not vendored)."""

    def __init__(self, hidden_size: int, elementwise_affine: bool = True, bias: bool = False,
                 eps: float = 1e-5, device=None, dtype=None) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
        if bias:
            self.bias = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor, residual: Tensor | None = None, prenorm: bool = False,
                residual_in_fp32: bool = False):
        xf = x.float() if residual is None else x.float() + residual.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        if self.bias is not None:
            y = y + self.bias.float()
        y = y.to(x.dtype)
        if prenorm:
            return y, xf.to(torch.float32 if residual_in_fp32 else x.dtype)
        return y
