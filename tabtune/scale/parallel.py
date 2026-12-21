"""Concurrent prediction: ensembles over the same rows, shards over devices.

* :func:`parallel_predict` / :func:`ensemble_parallel_predict` run several
  models (or ensemble members) on the *same* rows concurrently.
* :func:`sharded_predict` splits the *rows* into contiguous shards, one per
  device, each predicted by its own model replica (:func:`make_replicas`), and
  concatenates the results in the original order.

Threads are the backend: torch and numpy release the GIL inside their
kernels, and replicas stay in-process (no pickling of fitted models). On a
CPU-only host, emulated devices (``Hardware.cpu(n_devices=4)``) exercise the
same code path with one replica per worker thread.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["parallel_predict", "ensemble_parallel_predict", "sharded_predict", "make_replicas",
           "shard_bounds"]


def _as_fn(member: Any, method: str) -> Callable[[Any], Any]:
    if callable(member) and not hasattr(member, method):
        return member
    fn = getattr(member, method, None)
    if fn is None:
        raise TypeError(f"{type(member).__name__} has no {method}()")
    return fn


def parallel_predict(
    adapters_or_fns: Sequence[Any],
    X: Any,
    n_jobs: int | None = None,
    backend: str = "thread",
    *,
    method: str = "predict",
    devices: Sequence[str] | None = None,
) -> list[np.ndarray]:
    """Predict ``X`` with every member concurrently.

    Args:
        adapters_or_fns: Fitted adapters / estimators, or plain callables ``X -> array``.
        X: Query rows ``(n, d)``.
        n_jobs: Worker count; defaults to ``min(len(members), os.cpu_count())``.
        backend: ``'thread'`` (default) or ``'sequential'``.
        method: Method called on non-callable members (``'predict'`` or ``'predict_proba'``).
        devices: Optional device per member (round-robin).

    Returns:
        One ``ndarray`` per member, in input order.
    """
    members = list(adapters_or_fns)
    if not members:
        return []
    if backend not in ("thread", "sequential"):
        raise ValueError(f"backend must be 'thread' or 'sequential', got {backend!r}")
    if devices:
        for i, member in enumerate(members):
            dev = devices[i % len(devices)]
            mover = getattr(member, "to", None)
            if callable(mover) and not callable(member):
                try:
                    mover(dev)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Scale] could not move member %d to %s: %s", i, dev, exc)
    fns = [_as_fn(m, method) for m in members]
    workers = n_jobs or min(len(fns), os.cpu_count() or 1)
    if backend == "sequential" or workers <= 1:
        return [np.asarray(fn(X)) for fn in fns]
    from concurrent.futures import ThreadPoolExecutor

    logger.info("[Scale] parallel_predict: %d members on %d threads", len(fns), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, X) for fn in fns]
        return [np.asarray(f.result()) for f in futures]


def ensemble_parallel_predict(
    adapters_or_fns: Sequence[Any],
    X: Any,
    n_jobs: int | None = None,
    backend: str = "thread",
    *,
    method: str = "predict_proba",
    weights: Sequence[float] | None = None,
    devices: Sequence[str] | None = None,
) -> np.ndarray:
    """Weighted average of the members' outputs, computed concurrently.

    Args:
        adapters_or_fns: Members (see :func:`parallel_predict`). For
            ``predict_proba`` all members must share the same ``classes_`` order.
        X: Query rows.
        n_jobs, backend, devices: See :func:`parallel_predict`.
        method: ``'predict_proba'`` (default) or ``'predict'`` (regression).
        weights: Non-negative member weights; uniform when ``None``.

    Returns:
        The averaged array, shape of a single member's output.
    """
    outs = parallel_predict(adapters_or_fns, X, n_jobs, backend, method=method, devices=devices)
    if not outs:
        raise ValueError("ensemble_parallel_predict needs at least one member")
    shapes = {o.shape for o in outs}
    if len(shapes) != 1:
        raise ValueError(f"members returned different shapes: {sorted(shapes)}")
    w = np.ones(len(outs)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(outs),) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per member, with positive sum")
    w = w / w.sum()
    return np.tensordot(w, np.stack([o.astype(float) for o in outs]), axes=1)


# ----------------------------------------------------------------- sharding
def shard_bounds(n: int, n_shards: int) -> list[tuple[int, int]]:
    """Contiguous ``(start, stop)`` row ranges of near-equal size (empty ones dropped)."""
    n_shards = max(1, min(int(n_shards), int(n))) if n else 1
    edges = np.linspace(0, n, n_shards + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def make_replicas(model: Any, devices: Sequence[str], *,
                  copy_fn: Callable[[Any], Any] = copy.deepcopy,
                  mover: Callable[[Any, str], Any] | None = None) -> list[Any]:
    """One model replica per device: ``model`` itself on ``devices[0]``, deep copies elsewhere.

    ``mover(replica, device)`` defaults to
    :func:`tabtune.scale.hardware.move_to_device`.
    """
    if mover is None:
        from .hardware import move_to_device as mover
    replicas = [model]
    for dev in list(devices)[1:]:
        replica = copy_fn(model)
        replica = mover(replica, dev) or replica
        replicas.append(replica)
    return replicas


def sharded_predict(
    members: Sequence[Any],
    X: Any,
    *,
    method: str = "predict",
    backend: str = "thread",
) -> np.ndarray:
    """Split the rows of ``X`` into ``len(members)`` shards and predict them concurrently.

    Args:
        members: One fitted replica (or callable ``X -> array``) per device.
        X: Query rows ``(n, d)``.
        method: Method called on non-callable members.
        backend: ``'thread'`` (default) or ``'sequential'``.

    Returns:
        Predictions for every row, in the original order (identical to a
        single replica's output for deterministic models).
    """
    members = list(members)
    if not members:
        raise ValueError("sharded_predict needs at least one replica")
    if backend not in ("thread", "sequential"):
        raise ValueError(f"backend must be 'thread' or 'sequential', got {backend!r}")
    from .oom import _concat, _take

    n = len(X)
    bounds = shard_bounds(n, len(members))
    fns = [_as_fn(m, method) for m in members[:len(bounds)]]
    if len(fns) <= 1 or backend == "sequential":
        parts = [fn(_take(X, a, b)) for fn, (a, b) in zip(fns, bounds, strict=True)]
        return _concat(parts)
    from concurrent.futures import ThreadPoolExecutor

    logger.info("[Scale] sharded predict: %d rows over %d replicas", n, len(fns))
    with ThreadPoolExecutor(max_workers=len(fns)) as pool:
        futures = [pool.submit(fn, _take(X, a, b)) for fn, (a, b) in zip(fns, bounds, strict=True)]
        parts = [f.result() for f in futures]
    return _concat(parts)
