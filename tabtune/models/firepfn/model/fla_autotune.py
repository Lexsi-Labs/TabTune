# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Stop flash-linear-attention (fla) kernels from re-autotuning for every new sequence length.

Several fla Triton kernels used by FirePFN's GatedDeltaNet branch (l2norm, gated layer norm,
short causal convolution, ...) take ``NB = cdiv(T, 2048)`` (or ``cdiv(B*T, 1024)``) as a
``tl.constexpr`` *and* as an autotuning key, although the kernel bodies never read it -- it only
tells the autotuner how big the problem is. Every context size that lands on a new NB therefore
autotunes ~66 kernel variants from scratch: ~27 s on the first fit at that size on a B300,
cached on disk afterwards (FLA_CACHE_RESULTS, Triton cache).

patch() wraps those autotuners so NB is rounded up to the next power of two before dispatch:
at most ~log2(T_max / 2048) + 1 distinct values instead of one per 2048 rows. NB is unused in
the kernel bodies, so results are unchanged; only the config choice is shared within a bucket.

Disable with FIREPFN_FLA_NB_BUCKET=0.
"""
from __future__ import annotations

import importlib
import os

# TabTune: package-relative module path (upstream: "firepfn._vendor.fla.modules.").
_V = __name__.rsplit(".model.", 1)[0] + "._vendor.fla.modules."
_MODULES = (_V + "norm.l2norm", _V + "norm.fused_norm_gate", _V + "norm.layernorm",
            _V + "causal_conv1d.ops")
_patched = False


def _bucket(nb):
    nb = int(nb)
    return 1 if nb <= 1 else 1 << (nb - 1).bit_length()


def _wrap(autotuner):
    if getattr(autotuner, "_firepfn_nb_bucketed", False):
        return False
    orig = autotuner.run

    def run(*args, **kwargs):
        if "NB" in kwargs:
            kwargs["NB"] = _bucket(kwargs["NB"])
        return orig(*args, **kwargs)

    autotuner.run = run
    autotuner._firepfn_nb_bucketed = True
    return True


def patch() -> int:
    """Apply once per process; returns the number of kernels patched."""
    global _patched
    if _patched or os.environ.get("FIREPFN_FLA_NB_BUCKET", "1") == "0":
        return 0
    _patched = True
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return 0
    n = 0
    for name in _MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        for obj in vars(mod).values():
            # @triton.heuristics(...) wraps the Autotuner; follow .fn down the decorator chain.
            seen = 0
            while obj is not None and seen < 4:
                if isinstance(obj, Autotuner) and "NB" in getattr(obj, "keys", ()):
                    n += _wrap(obj)
                    break
                obj = getattr(obj, "fn", None)
                seen += 1
    return n
