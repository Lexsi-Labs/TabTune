# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Autotune every Triton kernel key a fit can reach, before any data is seen.

On a GPU without a shipped table (firepfn/model/kernel_configs), Triton autotunes each kernel the
first time it meets a new key. The keys do not depend on the data, only on shapes and dtypes:

* most kernels have one key for the model (its dimensions and the precision); any forward pass
  reaches it;
* the fla kernels patched in fla_autotune.py are keyed on ``NB``, the number of 65,536-token
  blocks of the context, rounded up to a power of two. They see 16 tokens (heads) per context
  row of one batched context build, and a build never exceeds ``FIREPFN_MEMBER_BATCH_ROWS``
  rows (longer contexts are encoded in segments of ``FIREPFN_INFER_SEG_ROWS``), so NB takes at
  most ~7 values (1, 2, ..., 64 with the defaults), whatever the data set.

``sweep`` covers both: a small fit + predict on synthetic data (constant keys), during which it
records how the NB-keyed modules are called, then one call of each such module per NB bucket on
synthetic tensors of that size. Afterwards no fit with this precision autotunes anything.

When it runs: the first fit of a process on a GPU without a shipped table (``FirePFNClassifier``
and ``FirePFNRegressor`` call ``ensure``; the two networks have different keys and are swept
separately). A warm-up fit (TabArena's dummy fit, ``firepfn.warmup()``) therefore takes the
cost, not the timed fits. With the machine's table (kernel_autotune.user_cache_dir) the result
is kept: the sweep marks the table as covered and later processes only read it.

``FIREPFN_KERNEL_SWEEP``: ``auto`` (default) as above; ``1`` also on GPUs with a shipped table
(fills keys it lacks, e.g. another precision); ``0`` never (autotune on demand, in the fit).
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import torch

_done: set = set()          # (device, precision, estimator kind) swept in this process
_running = False
TOKENS_PER_NB = 2048 * 32   # fused_norm_gate.layer_norm_gated_fwd: NB = cdiv(T, 2048 * 32)


def _mode() -> str:
    v = os.environ.get("FIREPFN_KERNEL_SWEEP", "auto").strip().lower()
    return {"0": "off", "off": "off", "false": "off", "no": "off",
            "1": "on", "on": "on", "true": "on", "yes": "on", "always": "on"}.get(v, "auto")


def max_context_build_rows() -> int:
    """Largest number of context rows (members x rows) one batched context build can have."""
    from ..classifier import _member_batch_rows
    from .stream_infer import infer_segment_rows, stream_ctx_rows
    seg = infer_segment_rows() or stream_ctx_rows() or 262144
    return max(_member_batch_rows(), seg)


def _nb_buckets(max_tokens: int) -> list[int]:
    from .fla_autotune import _bucket
    top = _bucket(-(-max_tokens // TOKENS_PER_NB))
    out, b = [], 1
    while b <= top:
        out.append(b)
        b *= 2
    return out


def _is_regressor(est) -> bool:
    return type(est).__name__ == "FirePFNRegressor"


def _done_key(est, device: str) -> tuple:
    return (str(device), est.precision, "regressor" if _is_regressor(est) else "classifier")


def signature(precision: str, regressor: bool = False) -> str:
    from . import kernel_autotune as ka
    extra = {"model": "regressor"} if regressor else {}   # classifier signature unchanged
    return ka.warmup_signature(kind="kernel_sweep", arch=ka._arch(), precision=precision,
                               build_rows=max_context_build_rows(),
                               infer_seg_rows=os.environ.get("FIREPFN_INFER_SEG_ROWS"), **extra)


def needed(clf, device: str) -> bool:
    """Whether ``ensure`` would sweep for this estimator's settings on ``device``."""
    from . import kernel_autotune as ka
    if _running or not str(device).startswith("cuda") or _done_key(clf, device) in _done:
        return False
    mode = _mode()
    if mode == "off" or ka._MODE == "strict":
        return False
    if mode == "auto" and (ka.TABLE_DIR / f"{ka._arch()}.json").exists():
        return False
    return not ka.warmup_covered(signature(clf.precision, _is_regressor(clf)))


def ensure(clf, device: str) -> dict | None:
    """Sweep if ``needed``; returns the sweep's report, or None."""
    if not needed(clf, device):
        return None
    return sweep(clf, device)


def sweep(clf, device: str) -> dict:
    """Autotune the kernel keys of ``clf``'s precision on ``device`` (see module docstring).
    Random number generators are left as they were; ``clf`` is not fitted."""
    global _running
    import sklearn.base

    from . import kernel_autotune as ka
    from .fla_autotune import _MODULES

    t0 = time.perf_counter()
    misses = ka.stats()["misses"]
    calls: dict = {}            # module -> (args, kwargs) of its first call

    def record(module, args, kwargs):
        calls.setdefault(module, (args, kwargs))

    model = clf._load_model(device)[0]
    from . import kernels as _k  # TabTune: fla's modules are instantiated as kernels.* stand-ins
    hooks = [m.register_forward_pre_hook(record, with_kwargs=True)
             for m in model.modules() if type(m).__module__ in _MODULES
             or isinstance(m, (_k.ShortConvolution, _k.FusedRMSNormGated))]
    dev = torch.device(device)
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    n_rows, n_query = 256, 64
    report: dict = {"device": str(device), "precision": clf.precision}
    _running = True
    try:
        with torch.random.fork_rng(devices=[index]), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rng = np.random.default_rng(0)
            X = rng.standard_normal((n_rows + n_query, 4), dtype=np.float32)
            regressor = _is_regressor(clf)
            est = sklearn.base.clone(clf).set_params(max_context_rows=None)
            if regressor:
                y = X[:, 0] + 0.1 * rng.standard_normal(len(X))
                est.fit(X[:n_rows], y[:n_rows]).predict(X[n_rows:])
            else:
                y = (X[:, 0] > 0).astype(np.int64)
                est.fit(X[:n_rows], y[:n_rows]).predict_proba(X[n_rows:])
            for h in hooks:
                h.remove()
            hooks = []
            # tokens per context row of a build: the small fit built one batch of all members
            from ..classifier import _member_batch_rows
            # the regressor builds one member's context at a time
            group = 1 if regressor else max(1, min(est.n_estimators, _member_batch_rows() // n_rows))
            built = group * n_rows
            buckets = []
            for module, (args, kwargs) in calls.items():
                x = args[0]
                tokens = x.numel() // x.shape[-1]
                max_tokens = tokens * max_context_build_rows() // built
                for nb in _nb_buckets(max_tokens)[1:]:          # NB = 1 ran in the small fit
                    t = min(nb * TOKENS_PER_NB, max_tokens)
                    new_args = [torch.randn((t, a.shape[-1]), dtype=a.dtype, device=a.device)
                                if torch.is_tensor(a) and a.shape[:-1] == x.shape[:-1] else a
                                for a in args]
                    with torch.inference_mode(), est._autocast():
                        module(*new_args, **kwargs)
                    del new_args
                    buckets.append(nb)
            del est, X, y
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
    finally:
        _running = False
        for h in hooks:
            h.remove()
    _done.add(_done_key(clf, device))
    ka.mark_warmup_covered(signature(clf.precision, _is_regressor(clf)))
    return {**report, "nb_buckets": sorted(set(buckets) | {1}),
            "autotuned": ka.stats()["misses"] - misses, "seconds": time.perf_counter() - t0}
