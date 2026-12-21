"""Measured memory planning: probe the real model, extrapolate the chunk size.

Instead of guessing activation sizes from architecture constants, the planner
runs the *actual* fitted model on three small query chunks (``s < 2s < 4s``
rows by default), measures the peak memory of each forward pass and fits

    peak(rows) = a + b * rows + c * rows**2        (a, b, c >= 0)

with non-negative least squares. The quadratic term is kept only when it
*materially* reduces the residual of the straight line (the linear misfit
exceeds ``curvature_tol`` of the largest peak and the quadratic fit at least
halves it); otherwise ``c = 0`` and the fit is the familiar line
``fixed + per_row * rows``. Superlinear models (attention over the query
rows, pairwise kernels) therefore get a curve that does not under-predict
large chunks, while linear models are not penalised by noise. With two probe
sizes the fit is the exact line through both points (the 0.2.4 behaviour).

The largest chunk that keeps the predicted peak under ``safety x available``
memory solves ``a + b n + c n^2 <= safety x available`` for ``n`` (the
positive root of the quadratic, or ``(budget - a) / b`` for a line), clamped
to ``[min_chunk, max_chunk]``.

Measurement:

* **CUDA**: ``torch.cuda.max_memory_allocated`` after
  ``reset_peak_memory_stats`` (exact for torch allocations).
* **CPU**: freed heap is first handed back to the OS (``malloc_trim`` on
  glibc), then a sampler thread polls the process RSS every ~0.5 ms during the
  call; ``tracemalloc`` tracks Python / NumPy allocations at the same time and
  the larger of the two peaks is used (torch's CPU allocator is invisible to
  ``tracemalloc`` but shows up in RSS).
* **MPS**: sampled ``torch.mps.current_allocated_memory``.

A warm-up call (a few rows) runs first so one-time costs (lazy weight loading,
kernel selection) do not land in the first measurement.

Caching: results are cached in-process per ``(model, n_context, n_features,
device, precision)`` and, persistently, in ``~/.cache/tabtune/scale/probes.json``
(``$XDG_CACHE_HOME`` is honoured). The disk key adds a device label (the GPU
name on CUDA) and the torch and tabtune versions, so an upgrade re-probes.
``TABTUNE_SCALE_CACHE`` overrides the location (a directory, or a path ending
in ``.json``); ``TABTUNE_SCALE_CACHE=off`` disables the disk cache. Writes are
atomic (temporary file + ``os.replace``) and an unreadable or corrupt file is
treated as empty. :func:`clear_probe_cache` forgets the in-process entries
(``disk=True`` also deletes the file).
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import gc
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .hardware import available_memory, device_kind

logger = logging.getLogger(__name__)

__all__ = ["ProbeResult", "MemoryProbe", "measure_peak", "probe_key", "clear_probe_cache",
           "probe_cache", "probe_cache_path", "fit_memory_curve", "CACHE_ENV",
           "ThroughputResult", "probe_throughput", "throughput_candidates"]

_PROBE_CACHE: dict[tuple, ProbeResult] = {}

#: Environment variable overriding (or, with ``off``, disabling) the disk cache.
CACHE_ENV = "TABTUNE_SCALE_CACHE"
_CACHE_OFF = ("off", "0", "false", "no", "none", "disabled")
_CACHE_FORMAT = 1
#: Resolution of sampled (RSS / MPS) peaks: allocator and page granularity.
RSS_NOISE_BYTES = float(1 << 20)
_CACHE_MAX_ENTRIES = 2_000
_DISK_LOCK = threading.Lock()
_WARNED: set[str] = set()


@dataclass(frozen=True)
class ThroughputResult:
    """Timed chunk sizes and the one chosen (see :func:`probe_throughput`).

    Attributes:
        sizes: Candidate chunk sizes, increasing.
        seconds_per_row: Median seconds per query row of each candidate.
        spread: ``(min, max)`` seconds per row of each candidate over the repeats.
        rows: Query rows predicted per timing.
        repeats: Timings per candidate.
        chosen: The selected chunk size.
        gain: ``1 - seconds_per_row[chosen] / seconds_per_row[largest]``.
        min_gain: Gain a smaller chunk needed to replace the largest one.
    """

    sizes: tuple[int, ...]
    seconds_per_row: tuple[float, ...]
    spread: tuple[tuple[float, float], ...]
    rows: int
    repeats: int
    chosen: int
    gain: float
    min_gain: float

    def describe(self) -> str:
        pts = ", ".join(f"{s}: {1e3 * t:.3f} ms/row" for s, t in
                        zip(self.sizes, self.seconds_per_row, strict=True))
        return (f"throughput probe on {self.rows} rows x {self.repeats} repeats ({pts}); "
                f"chunk {self.chosen} ({100 * self.gain:.0f}% faster than {self.sizes[-1]})")


def throughput_candidates(largest: int, n: int = 4, floor: int = 64) -> tuple[int, ...]:
    """``largest`` and up to ``n - 1`` halvings of it (not below ``floor``), increasing."""
    out = {int(largest)}
    size = int(largest)
    for _ in range(max(0, n - 1)):
        size //= 2
        if size < floor:
            break
        out.add(size)
    return tuple(sorted(out))


def probe_throughput(predict_fn: Callable[[Any], Any], X: Any, sizes: Sequence[int], *,
                     repeats: int = 3, min_gain: float = 0.10,
                     timer: Callable[[], float] = time.perf_counter) -> ThroughputResult:
    """Time ``predict_fn`` at several chunk sizes and keep the largest unless a smaller one pays.

    "Largest chunk that fits" minimises the number of forward passes, but a
    forward pass is not always cheapest per row at its largest size (cache
    misses, attention over the query rows, allocator pressure). Every
    candidate predicts the same ``max(sizes)`` rows of ``X``, cut into chunks
    of its size; the candidates are interleaved within each repeat so drift
    of a shared machine hits them alike, and the medians are compared.

    The largest candidate is kept unless the fastest one is at least
    ``min_gain`` faster per row (default 10%), so timing noise cannot move the
    chunk for nothing.

    Args:
        predict_fn: ``chunk -> predictions`` on the fitted model.
        X: Query rows (at least ``max(sizes)``; repeat rows if the query is short).
        sizes: Candidate chunk sizes (deduplicated, sorted).
        repeats: Timings per candidate (>= 1; use >= 3 on a shared machine).
        min_gain: Relative per-row speed-up a smaller chunk must reach.
        timer: Clock (tests).
    """
    sizes = tuple(sorted({int(s) for s in sizes if int(s) > 0}))
    if not sizes:
        raise ValueError("probe_throughput needs at least one positive chunk size")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    top = sizes[-1]
    if len(X) < top:
        raise ValueError(f"the throughput probe needs at least {top} query rows, got {len(X)}")
    take = (lambda a, b: X.iloc[a:b]) if hasattr(X, "iloc") else (lambda a, b: X[a:b])
    times: dict[int, list[float]] = {s: [] for s in sizes}
    for rep in range(repeats):
        order = sizes if rep % 2 == 0 else sizes[::-1]     # cancel linear drift within a pair
        for s in order:
            t0 = timer()
            for start in range(0, top, s):
                predict_fn(take(start, min(start + s, top)))
            times[s].append((timer() - t0) / top)
    med = {s: float(sorted(v)[len(v) // 2]) if len(v) % 2 else
           float((sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2) for s, v in times.items()}
    best = min(sizes, key=lambda s: (med[s], -s))
    chosen = best if med[best] <= (1.0 - min_gain) * med[top] else top
    gain = 1.0 - med[chosen] / med[top] if med[top] > 0 else 0.0
    result = ThroughputResult(sizes, tuple(med[s] for s in sizes),
                              tuple((min(times[s]), max(times[s])) for s in sizes), int(top),
                              int(repeats), int(chosen), float(gain), float(min_gain))
    logger.info("[Scale] %s", result.describe())
    return result


@dataclass(frozen=True)
class ProbeResult:
    """Measured points and the fitted memory curve.

    Attributes:
        sizes: The probed chunk sizes (two or three, increasing).
        peaks: Peak bytes measured for each size (above the pre-call baseline).
        fixed_bytes: Intercept ``a`` of the fitted curve (bytes independent of rows).
        bytes_per_row: Linear coefficient ``b``.
        device: Device the probe ran on.
        method: ``'cuda'``, ``'mps'``, ``'cpu-rss'`` or ``'custom'``.
        seconds: Wall time of the largest probe (rows/s estimate).
        bytes_per_row_sq: Quadratic coefficient ``c`` (0 for a linear fit).
        residual: RMS residual of the chosen fit, in bytes.
        linear_residual: RMS residual of the best straight line, in bytes.
    """

    sizes: tuple[int, ...]
    peaks: tuple[int, ...]
    fixed_bytes: float
    bytes_per_row: float
    device: str
    method: str
    seconds: float = 0.0
    bytes_per_row_sq: float = 0.0
    residual: float = 0.0
    linear_residual: float = 0.0

    @property
    def fit(self) -> str:
        """``'quadratic'`` when the curve kept a quadratic term, else ``'linear'``."""
        return "quadratic" if self.bytes_per_row_sq > 0 else "linear"

    def predict(self, rows: int) -> float:
        """Predicted peak bytes for a chunk of ``rows`` query rows."""
        n = float(rows)
        return self.fixed_bytes + self.bytes_per_row * n + self.bytes_per_row_sq * n * n

    def max_rows(self, available_bytes: float, safety: float = 0.6, min_chunk: int = 1,
                 max_chunk: int = 1 << 20) -> int:
        """Largest chunk whose predicted peak fits ``safety * available_bytes``.

        Solves ``a + b n + c n^2 <= safety * available`` for the largest
        integer ``n`` (exactly, after a floating-point root estimate), then
        clamps it to ``[min_chunk, max_chunk]``.
        """
        cap = safety * float(available_bytes)
        budget = cap - self.fixed_bytes
        b, c = self.bytes_per_row, self.bytes_per_row_sq
        if budget <= 0:
            return int(min_chunk)
        if b <= 0 and c <= 0:
            return int(max_chunk)
        if c > 0:
            n = int((-b + math.sqrt(b * b + 4.0 * c * budget)) / (2.0 * c))
        else:
            n = int(budget // b)
        # the root is a float estimate: settle on the exact integer boundary
        while n > 0 and self.predict(n) > cap:
            n -= 1
        while self.predict(n + 1) <= cap and n < max_chunk:
            n += 1
        return int(max(min_chunk, min(max_chunk, n)))

    def describe(self) -> str:
        points = ", ".join(f"{s} rows -> {p / 2**20:.1f} MiB"
                           for s, p in zip(self.sizes, self.peaks, strict=True))
        fit = (f"{self.fixed_bytes / 2**20:.1f} MiB + {self.bytes_per_row / 1024:.2f} KiB/row")
        if self.bytes_per_row_sq > 0:
            fit += (f" + {self.bytes_per_row_sq:.3g} B/row^2 (quadratic: residual "
                    f"{self.residual / 2**20:.2f} MiB vs {self.linear_residual / 2**20:.2f} MiB "
                    "linear)")
        return f"probe on {self.device} ({self.method}): {points}; fit {fit}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view (used by the disk cache)."""
        out = asdict(self)
        out["sizes"], out["peaks"] = list(self.sizes), list(self.peaks)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeResult:
        """Inverse of :meth:`to_dict` (unknown keys are ignored)."""
        fields = cls.__dataclass_fields__
        kw = {k: v for k, v in data.items() if k in fields}
        kw["sizes"] = tuple(int(v) for v in kw["sizes"])
        kw["peaks"] = tuple(int(v) for v in kw["peaks"])
        for name in ("fixed_bytes", "bytes_per_row", "seconds", "bytes_per_row_sq", "residual",
                     "linear_residual"):
            if name in kw:
                kw[name] = float(kw[name])
        return cls(**kw)


def fit_memory_curve(sizes: Sequence[int], peaks: Sequence[float], *,
                     curvature_tol: float = 0.02,
                     noise_bytes: float = 0.0) -> tuple[float, float, float, float, float]:
    """Fit ``peak = a + b n + c n^2`` (``a, b, c >= 0``) through measured points.

    Two points give the exact line through them (a slope at or below zero,
    i.e. per-row memory below the measurement noise, is replaced by the
    conservative ``max(peak) / max(size)`` with ``a = 0``). Three or more
    points are fitted by non-negative least squares, once as a line and once
    with the quadratic term; the quadratic is kept only when the line's RMS
    residual exceeds both ``curvature_tol x max(peaks)`` and ``noise_bytes``
    (the measurement's resolution) *and* the quadratic at least halves it.

    Returns:
        ``(a, b, c, residual, linear_residual)`` in bytes (RMS residuals).
    """
    n = [float(s) for s in sizes]
    p = [float(v) for v in peaks]
    if len(n) != len(p) or len(n) < 2:
        raise ValueError("need at least two (size, peak) points")
    top = max(max(p), 1.0)
    if len(n) == 2:
        slope = (p[1] - p[0]) / (n[1] - n[0])
        if slope <= 0:
            return 0.0, top / n[1], 0.0, 0.0, 0.0
        return max(p[0] - slope * n[0], 0.0), slope, 0.0, 0.0, 0.0
    import numpy as np
    from scipy.optimize import nnls

    x = np.asarray(n) / max(n)  # scaled for conditioning
    y = np.asarray(p)
    lin_coef, lin_norm = nnls(np.stack([np.ones_like(x), x], axis=1), y)
    quad_coef, quad_norm = nnls(np.stack([np.ones_like(x), x, x * x], axis=1), y)
    rms = 1.0 / math.sqrt(len(x))
    lin_res, quad_res = float(lin_norm) * rms, float(quad_norm) * rms
    scale = max(n)
    material = lin_res > max(curvature_tol * top, float(noise_bytes))
    if quad_coef[2] > 0 and material and quad_res <= 0.5 * lin_res:
        return (float(quad_coef[0]), float(quad_coef[1]) / scale,
                float(quad_coef[2]) / scale**2, quad_res, lin_res)
    a, b = float(lin_coef[0]), float(lin_coef[1]) / scale
    if b <= 0:
        return 0.0, top / max(n), 0.0, lin_res, lin_res
    return a, b, 0.0, lin_res, lin_res


def probe_key(model: str, n_context: int | None, n_features: int | None, device: str,
              precision: str) -> tuple:
    """Cache key of a probe."""
    return (str(model), n_context, n_features, str(device), str(precision))


def probe_cache() -> dict[tuple, ProbeResult]:
    """The process-wide probe cache (read-only use)."""
    return _PROBE_CACHE


def clear_probe_cache(disk: bool = False) -> None:
    """Forget every in-process probe; ``disk=True`` also deletes the disk cache file."""
    _PROBE_CACHE.clear()
    if disk:
        path = probe_cache_path()
        if path is not None:
            with _DISK_LOCK:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:  # pragma: no cover - permissions
                    logger.warning("[Scale] could not delete probe cache %s: %s", path, exc)


# ----------------------------------------------------------------- disk cache
def probe_cache_path() -> Path | None:
    """Location of the persistent probe cache, or ``None`` when it is disabled."""
    env = os.environ.get(CACHE_ENV, "").strip()
    if env.lower() in _CACHE_OFF:
        return None
    if env:
        path = Path(env).expanduser()
        return path if path.suffix == ".json" else path / "probes.json"
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "tabtune" / "scale" / "probes.json"


def _device_label(device: str) -> str:
    """The device plus, on CUDA, the GPU name (probes do not transfer across GPU models)."""
    torch = sys.modules.get("torch")
    if device_kind(device) == "cuda" and torch is not None:
        try:
            if torch.cuda.is_available():
                idx = torch.device(device).index or 0
                return f"{device} ({torch.cuda.get_device_name(idx)})"
        except Exception:  # noqa: BLE001 - label only
            pass
    return str(device)


def _versions() -> tuple[str, str]:
    torch = sys.modules.get("torch")
    torch_version = str(getattr(torch, "__version__", "none")) if torch is not None else "none"
    try:
        from .. import __version__ as tabtune_version
    except Exception:  # noqa: BLE001 - partial installs
        tabtune_version = "unknown"
    return torch_version, str(tabtune_version)


def _disk_key(key: tuple) -> str:
    model, n_context, n_features, device, precision = (tuple(key) + (None,) * 5)[:5]
    torch_version, tabtune_version = _versions()
    return json.dumps([str(model), n_context, n_features, _device_label(str(device)),
                       str(precision), torch_version, tabtune_version], default=str)


def _read_disk(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        if str(path) not in _WARNED:
            _WARNED.add(str(path))
            logger.warning("[Scale] ignoring unreadable probe cache %s (%s); it is rewritten "
                           "on the next probe", path, exc)
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict) or data.get("format") != _CACHE_FORMAT:
        return {}
    return entries


def _disk_get(key: tuple) -> ProbeResult | None:
    path = probe_cache_path()
    if path is None:
        return None
    with _DISK_LOCK:
        entry = _read_disk(path).get(_disk_key(key))
    if not isinstance(entry, dict):
        return None
    try:
        return ProbeResult.from_dict(entry["result"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.debug("[Scale] dropping malformed probe cache entry: %s", exc)
        return None


def _disk_put(key: tuple, result: ProbeResult) -> None:
    path = probe_cache_path()
    if path is None:
        return
    with _DISK_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            entries = _read_disk(path)
            entries[_disk_key(key)] = {"result": result.to_dict(), "saved_at": time.time()}
            if len(entries) > _CACHE_MAX_ENTRIES:  # drop the oldest
                ordered = sorted(entries.items(), key=lambda kv: kv[1].get("saved_at", 0.0))
                entries = dict(ordered[-_CACHE_MAX_ENTRIES:])
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".probes-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump({"format": _CACHE_FORMAT, "entries": entries}, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        except OSError as exc:
            logger.warning("[Scale] could not write probe cache %s: %s", path, exc)


# ----------------------------------------------------------------- measurement
_LIBC = None


def _malloc_trim() -> None:
    """Return freed heap pages to the OS so RSS deltas reflect new allocations."""
    global _LIBC
    if not sys.platform.startswith("linux"):
        return
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        _LIBC.malloc_trim(0)
    except (OSError, AttributeError):  # pragma: no cover - musl / exotic libc
        _LIBC = False


_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _rss() -> int:
    try:
        with open("/proc/self/statm", "rb") as fh:
            return int(fh.read().split()[1]) * _PAGE
    except OSError:  # pragma: no cover - non-Linux
        import psutil

        return int(psutil.Process().memory_info().rss)


class _Sampler(threading.Thread):
    def __init__(self, read: Callable[[], int], interval: float = 0.0005) -> None:
        super().__init__(daemon=True)
        self.read = read
        self.interval = interval
        self.peak = read()
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            v = self.read()
            if v > self.peak:
                self.peak = v
            time.sleep(self.interval)

    def stop(self) -> int:
        self._halt.set()
        self.join()
        v = self.read()
        return max(self.peak, v)


def _cpu_peak(fn: Callable[[], Any]) -> int:
    gc.collect()
    _malloc_trim()
    base = _rss()
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    tm_base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    sampler = _Sampler(_rss)
    sampler.start()
    try:
        fn()
    finally:
        rss_peak = sampler.stop() - base
        tm_peak = tracemalloc.get_traced_memory()[1] - tm_base
        if started:
            tracemalloc.stop()
    return int(max(rss_peak, tm_peak, 0))


def _cuda_peak(fn: Callable[[], Any], device: str) -> int:
    import torch

    dev = torch.device(device)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    fn()
    torch.cuda.synchronize(dev)
    return int(max(torch.cuda.max_memory_allocated(dev) - base, 0))


def _mps_peak(fn: Callable[[], Any]) -> int:  # pragma: no cover - macOS only
    import torch

    base = torch.mps.current_allocated_memory()
    sampler = _Sampler(torch.mps.current_allocated_memory)
    sampler.start()
    try:
        fn()
        torch.mps.synchronize()
    finally:
        peak = sampler.stop()
    return int(max(peak - base, 0))


def measure_peak(fn: Callable[[], Any], device: str = "cpu") -> tuple[int, str]:
    """Run ``fn()`` once and return ``(peak bytes above baseline, method)``."""
    kind = device_kind(device)
    if kind == "cuda":
        return _cuda_peak(fn, device), "cuda"
    if kind == "mps":
        return _mps_peak(fn), "mps"
    return _cpu_peak(fn), "cpu-rss"


# ----------------------------------------------------------------- the probe
class MemoryProbe:
    """Probe a predict function and turn the measurement into a chunk size.

    Args:
        sizes: Probe chunk sizes, strictly increasing: three (default
            ``(64, 128, 256)``, a curve fit) or two (an exact line).
        safety: Fraction of currently available memory a chunk may use.
        min_chunk: Lower clamp of the planned chunk.
        max_chunk: Upper clamp of the planned chunk.
        warmup_rows: Rows of the untimed warm-up call (0 disables it).
        measure: ``measure(fn, device) -> peak_bytes`` override (tests,
            exotic devices); defaults to :func:`measure_peak`.
        available: ``available(device) -> bytes`` override; defaults to
            :func:`~tabtune.scale.hardware.available_memory`.
        curvature_tol: Linear misfit, as a fraction of the largest peak, above
            which a quadratic term may be kept (see :func:`fit_memory_curve`).
        persist: Read and write the disk cache for keyed probes (see the
            module docstring; ``TABTUNE_SCALE_CACHE=off`` disables it globally).
        noise_bytes: Measurement resolution below which curvature is ignored;
            ``None`` uses :data:`RSS_NOISE_BYTES` for sampled measurements
            (CPU RSS, MPS) and 0 for exact ones (CUDA, a custom ``measure``).
    """

    def __init__(self, sizes: Sequence[int] = (64, 128, 256), safety: float = 0.6,
                 min_chunk: int = 16, max_chunk: int = 65_536, warmup_rows: int = 8,
                 measure: Callable[[Callable[[], Any], str], int] | None = None,
                 available: Callable[[str], int | None] | None = None, *,
                 curvature_tol: float = 0.02, persist: bool = True,
                 noise_bytes: float | None = None) -> None:
        sizes = tuple(int(s) for s in sizes)
        if len(sizes) < 2 or sizes[0] <= 0 or any(b <= a for a, b in zip(sizes, sizes[1:], strict=False)):
            raise ValueError("probe sizes must be at least two strictly increasing positive ints")
        if not 0 < safety <= 1:
            raise ValueError("safety must be in (0, 1]")
        self.sizes = sizes
        self.safety = float(safety)
        self.min_chunk = int(min_chunk)
        self.max_chunk = int(max_chunk)
        self.warmup_rows = int(warmup_rows)
        self.measure = measure
        self.available = available
        self.curvature_tol = float(curvature_tol)
        self.persist = bool(persist)
        self.noise_bytes = noise_bytes

    def probe(self, predict_fn: Callable[[Any], Any], X: Any, *, device: str = "cpu",
              key: tuple | None = None) -> ProbeResult:
        """Measure ``predict_fn`` on the first ``sizes[i]`` rows of ``X``.

        ``X`` needs at least ``sizes[-1]`` rows (repeat rows if the query is
        short). A cached result (in-process, then on disk) is returned when
        ``key`` was probed before.
        """
        if key is not None:
            if key in _PROBE_CACHE:
                logger.debug("[Scale] memory probe cache hit %s", key)
                return _PROBE_CACHE[key]
            cached = _disk_get(key) if self.persist else None
            if cached is not None:
                logger.info("[Scale] memory probe loaded from disk cache: %s", cached.describe())
                _PROBE_CACHE[key] = cached
                return cached
        top = self.sizes[-1]
        if len(X) < top:
            raise ValueError(f"the probe needs at least {top} query rows, got {len(X)}")
        take = (lambda a, b: X.iloc[a:b]) if hasattr(X, "iloc") else (lambda a, b: X[a:b])
        if self.warmup_rows:
            predict_fn(take(0, min(self.warmup_rows, self.sizes[0])))
        peaks = []
        method = "custom"
        seconds = 0.0
        for s in self.sizes:
            chunk = take(0, s)
            t0 = time.perf_counter()
            if self.measure is not None:
                peak = int(self.measure(lambda c=chunk: predict_fn(c), device))
            else:
                peak, method = measure_peak(lambda c=chunk: predict_fn(c), device)
            seconds = time.perf_counter() - t0
            peaks.append(peak)
        noise = self.noise_bytes
        if noise is None:
            noise = RSS_NOISE_BYTES if method in ("cpu-rss", "mps") else 0.0
        a, b, c, res, lin_res = fit_memory_curve(self.sizes, peaks,
                                                 curvature_tol=self.curvature_tol,
                                                 noise_bytes=noise)
        result = ProbeResult(self.sizes, tuple(int(p) for p in peaks), float(a), float(b),
                             str(device), method, seconds, float(c), float(res), float(lin_res))
        logger.info("[Scale] %s", result.describe())
        if key is not None:
            _PROBE_CACHE[key] = result
            if self.persist:
                _disk_put(key, result)
        return result

    def chunk_size(self, result: ProbeResult, device: str | None = None,
                   available_bytes: int | None = None) -> int:
        """Largest safe chunk for ``result`` given the device's free memory."""
        device = device or result.device
        if available_bytes is None:
            fn = self.available or available_memory
            available_bytes = fn(device)
        if available_bytes is None:
            fallback = self.sizes[-1]
            logger.warning("[Scale] free memory on %s unknown; using chunk %d", device, fallback)
            return fallback
        chunk = result.max_rows(available_bytes, self.safety, self.min_chunk, self.max_chunk)
        logger.info("[Scale] planned chunk_size=%d on %s (%.2f GiB free x safety %.2f, "
                    "predicted peak %.1f MiB, %s fit)", chunk, device, available_bytes / 1024**3,
                    self.safety, result.predict(chunk) / 2**20, result.fit)
        return chunk
