"""Chunked prediction with an out-of-memory backoff ladder.

In-context tabular foundation models attend from every query row to the whole
training context, so peak memory grows with ``chunk_rows x n_context``. When a
forward pass runs out of memory, :func:`predict_with_policy` walks this ladder,
logging every rung:

1. **halve the chunk** (never below ``min_chunk_rows``);
2. at the minimum chunk, **lower the precision** (fp32 -> bf16 / fp16) through a
   ``set_precision`` callback, and retry from the initial chunk size;
3. then **fall back to the next device** (normally the CPU) through a
   ``to_device`` callback, again from the initial chunk size;
4. otherwise re-raise the original error.

Errors that are not out-of-memory conditions are never caught. A successful
chunk resets the consecutive-failure counter; ``max_retries`` bounds the
number of consecutive recoveries.

Example::

    policy = ResourcePolicy(chunk_rows=2048, min_chunk_rows=64)
    proba = predict_with_policy(model.predict_proba, X_test, policy)
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["ResourcePolicy", "predict_with_policy", "PolicyAdapter", "is_oom_error",
           "AUTO_CHUNK_ROWS", "PRECISION_BYTES"]

#: Chunk size used when ``chunk_rows='auto'`` and the input is larger.
AUTO_CHUNK_ROWS = 4096

#: Bytes per element of each precision (the ladder only moves to fewer bytes).
PRECISION_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}


@dataclass
class ResourcePolicy:
    """How to split and retry a prediction under memory pressure.

    Attributes:
        chunk_rows: Rows per forward pass, or ``'auto'`` (all rows up to
            :data:`AUTO_CHUNK_ROWS`).
        oom: ``'backoff'`` walks the ladder on out-of-memory errors;
            ``'raise'`` re-raises immediately.
        min_chunk_rows: Smallest chunk the ladder halves down to.
        precision_fallback: Precisions to try, in order, once the chunk is
            minimal; only entries with fewer bytes than the current precision
            are used (fp32 -> bf16 or fp16).
        device_fallback: Ordered devices to try after precision. The ladder
            continues from the device after ``current_device``.
        max_retries: Maximum consecutive out-of-memory recoveries (halvings,
            precision drops and device moves) without a successful chunk.
    """

    chunk_rows: int | str = "auto"
    oom: str = "backoff"
    min_chunk_rows: int = 32
    precision_fallback: Sequence[str] = ("bf16", "fp16")
    device_fallback: Sequence[str] = field(default_factory=lambda: ("cuda", "mps", "cpu"))
    max_retries: int = 24

    def __post_init__(self) -> None:
        if self.oom not in ("backoff", "raise"):
            raise ValueError(f"oom must be 'backoff' or 'raise', got {self.oom!r}")
        if self.chunk_rows != "auto":
            if not isinstance(self.chunk_rows, (int, np.integer)) or int(self.chunk_rows) < 1:
                raise ValueError(f"chunk_rows must be 'auto' or a positive int, got {self.chunk_rows!r}")
        if int(self.min_chunk_rows) < 1:
            raise ValueError("min_chunk_rows must be >= 1")
        if int(self.max_retries) < 0:
            raise ValueError("max_retries must be >= 0")
        bad = [p for p in self.precision_fallback if p not in PRECISION_BYTES]
        if bad:
            raise ValueError(f"unknown precision(s) {bad}; expected {sorted(PRECISION_BYTES)}")
        self.precision_fallback = tuple(self.precision_fallback)
        self.device_fallback = tuple(self.device_fallback)

    def initial_chunk(self, n_rows: int) -> int:
        """Return the first chunk size for ``n_rows`` query rows (at least 1)."""
        if self.chunk_rows == "auto":
            return max(1, min(int(n_rows), AUTO_CHUNK_ROWS))
        return max(1, min(int(n_rows), int(self.chunk_rows)))


def is_oom_error(exc: BaseException) -> bool:
    """Return whether ``exc`` signals an out-of-memory condition.

    Matches :class:`MemoryError`, ``torch.OutOfMemoryError`` and any
    :class:`RuntimeError` whose message contains ``'out of memory'`` (CUDA,
    MPS and XPU all phrase it that way).
    """
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get("torch")
    oom_type = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _empty_cache() -> None:
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache") and torch.backends.mps.is_available():
            mps.empty_cache()
    except Exception:  # pragma: no cover - best effort only
        pass


def _take(X: Any, start: int, stop: int) -> Any:
    if hasattr(X, "iloc"):
        return X.iloc[start:stop]
    if hasattr(X, "slice") and hasattr(X, "height"):  # polars
        return X.slice(start, stop - start)
    return X[start:stop]


def _concat(parts: list[Any]) -> Any:
    if not parts:
        return np.empty((0,))
    first = parts[0]
    if hasattr(first, "iloc"):
        import pandas as pd

        return pd.concat(parts, axis=0)
    if isinstance(first, dict):
        return {k: _concat([p[k] for p in parts]) for k in first}
    return np.concatenate([np.asarray(p) for p in parts], axis=0)


def predict_with_policy(
    fn: Callable[[Any], Any],
    X: Any,
    policy: ResourcePolicy | None = None,
    *,
    to_device: Callable[[str], Any] | None = None,
    current_device: str | None = None,
    set_precision: Callable[[str], Any] | None = None,
    current_precision: str = "fp32",
) -> Any:
    """Call ``fn`` on row chunks of ``X`` with the out-of-memory ladder.

    Args:
        fn: Prediction function taking a row slice of ``X`` and returning an
            array of shape ``(n_slice, ...)`` (or a DataFrame / dict of arrays).
        X: Query rows, shape ``(n, d)``; a DataFrame, ndarray or polars frame.
        policy: The policy; defaults to ``ResourcePolicy()``.
        to_device: Callback moving the model to a device name; required for
            the device-fallback rung. If it raises, the next device is tried.
        current_device: Device the model is on now; the fallback ladder
            continues after it. Defaults to the first ladder entry.
        set_precision: Callback switching the compute precision (e.g. the
            autocast dtype); required for the precision rung.
        current_precision: Precision in use now (``'fp32'``, ``'bf16'``,
            ``'fp16'``).

    Returns:
        The concatenation of ``fn`` over all chunks, in row order.

    Raises:
        Exception: The original out-of-memory error once the ladder is
            exhausted, or any non-memory error immediately.
    """
    policy = policy or ResourcePolicy()
    n = int(len(X))
    if n == 0:
        return fn(X)
    initial = chunk = policy.initial_chunk(n)
    ladder = list(policy.device_fallback)
    device = current_device if current_device is not None else (ladder[0] if ladder else None)
    next_devices = ladder[ladder.index(device) + 1:] if device in ladder else list(ladder)
    precision = current_precision
    next_precisions = [p for p in policy.precision_fallback
                       if PRECISION_BYTES[p] < PRECISION_BYTES.get(precision, 4)]

    parts: list[Any] = []
    start = 0
    failures = 0
    while start < n:
        stop = min(n, start + chunk)
        try:
            out = fn(_take(X, start, stop))
        except Exception as exc:
            if not is_oom_error(exc) or policy.oom == "raise":
                raise
            failures += 1
            if failures > policy.max_retries:
                logger.warning("[Scale] OOM retries exhausted (%d); re-raising", policy.max_retries)
                raise
            _empty_cache()
            # rung 1: halve the chunk
            if chunk > policy.min_chunk_rows:
                new_chunk = max(int(policy.min_chunk_rows), chunk // 2)
                logger.warning("[Scale] out of memory at chunk_rows=%d on %s; halving to %d",
                               chunk, device, new_chunk)
                chunk = new_chunk
                continue
            # rung 2: lower the precision
            lowered = False
            while next_precisions and set_precision is not None:
                target = next_precisions.pop(0)
                try:
                    set_precision(target)
                except Exception as prec_exc:  # noqa: BLE001 - try the next rung
                    logger.warning("[Scale] could not switch to %s: %s", target, prec_exc)
                    continue
                logger.warning("[Scale] out of memory at minimum chunk %d on %s in %s; "
                               "retrying in %s from chunk_rows=%d", chunk, device, precision,
                               target, initial)
                precision = target
                chunk = initial
                lowered = True
                break
            if lowered:
                continue
            # rung 3: next device (CPU fallback)
            moved = False
            while next_devices and to_device is not None:
                target = next_devices.pop(0)
                try:
                    to_device(target)
                except Exception as move_exc:  # noqa: BLE001 - try the next rung
                    logger.warning("[Scale] could not move model to %s: %s", target, move_exc)
                    continue
                logger.warning("[Scale] out of memory at minimum chunk %d on %s; moved to %s "
                               "(chunk_rows=%d)", chunk, device, target, initial)
                device = target
                chunk = initial
                moved = True
                break
            if not moved:
                logger.warning("[Scale] out of memory with no fallback left (chunk=%d, device=%s, "
                               "precision=%s)", chunk, device, precision)
                raise
            continue
        parts.append(out)
        start = stop
        failures = 0
    return _concat(parts)


class PolicyAdapter:
    """Wrap any adapter or estimator so ``predict``/``predict_proba`` follow a policy.

    Every other attribute (``fit_context``, ``classes_``, ``capabilities`` ...)
    is delegated to ``base``.

    Args:
        base: Adapter, estimator or pipeline exposing ``predict``.
        policy: The :class:`ResourcePolicy`.
        to_device: Optional device-move callback; defaults to ``base.to`` when
            ``base`` has one.
        current_device: Device the model is on now.
    """

    def __init__(self, base: Any, policy: ResourcePolicy | None = None, *,
                 to_device: Callable[[str], Any] | None = None,
                 current_device: str | None = None) -> None:
        self.base = base
        self.policy = policy or ResourcePolicy()
        if to_device is None and callable(getattr(base, "to", None)):
            to_device = base.to
        self.to_device = to_device
        self.current_device = current_device

    def fit_context(self, X: Any, y: Any) -> PolicyAdapter:
        self.base.fit_context(X, y)
        return self

    def fit(self, X: Any, y: Any = None) -> PolicyAdapter:
        self.base.fit(X, y)
        return self

    def _run(self, method: str, X: Any) -> Any:
        return predict_with_policy(getattr(self.base, method), X, self.policy,
                                   to_device=self.to_device, current_device=self.current_device)

    def predict(self, X: Any) -> Any:
        return self._run("predict", X)

    def predict_proba(self, X: Any) -> Any:
        return self._run("predict_proba", X)

    def __getattr__(self, name: str) -> Any:
        if name == "base":  # avoid recursion during unpickling
            raise AttributeError(name)
        return getattr(self.base, name)
