"""Time series forecasting at scale: context trimming, item batches, devices, streams.

``ScaledForecaster`` runs a :class:`~tabtune.TimeSeries.TimeSeriesPipeline`
over panels with any number of items and any history length, and over
long-format files that do not fit in memory::

    from tabtune.scale import ScaledForecaster

    fc = ScaledForecaster("Chronos2", horizon=24, schema=schema).fit(history)
    print(fc.explain())
    result = fc.predict()                                   # ForecastResult, all items
    fc.forecast_stream("history.parquet", "forecasts.parquet")  # out-of-core

What the plan (:class:`ForecastPlan`, also ``ScalePlan.for_forecast``) decides:

* **context**: ``min(spec.max_context, forecast_params['context_length'],
  context_length override)`` (e.g. 32,768 for ChakraTS, 8,192 for Chronos-2;
  ``None`` for the baselines). Histories longer than that are trimmed to their
  last ``context`` observations *before* the pipeline builds its panel, which
  is exactly what the pipeline would feed the model anyway (it cuts the panel
  to the same window), so forecasts are unchanged and host memory is bounded.
  Fine-tuning pipelines are fitted on the full history.
* **item batch**: items forecast per ``pipeline.predict`` call. Torch models
  are probed (:class:`~tabtune.scale.MemoryProbe` on 4 / 8 / 16 items with the
  longest histories, the curve extrapolated to ``safety x free memory``);
  weight-free baselines use a policy (``safety x device memory`` over a
  generous per-item estimate, at most 4,096 items).
* **devices**: one pipeline replica per device (deep copies moved with
  :func:`~tabtune.scale.move_to_device`), items sharded contiguously, one
  thread each, results concatenated in item order.
* **OOM**: each replica walks the :mod:`~tabtune.scale.oom` ladder over item
  batches: halve the batch (down to one item) -> a lower ``dtype`` when the
  adapter supports one (weights reloaded in it) -> the CPU.

Items are batched whole (every target and covariate row of an item stays
together) in the pipeline's own item order (sorted ids), and every batch goes
through the public ``TimeSeriesPipeline.predict(df, future_df=...)``, so the
concatenated result equals one unbatched ``predict`` exactly.

Zero-shot (``tuning_strategy='inference'``) pipelines learn nothing from the
history at ``fit`` (it validates, stores and loads weights), so
:meth:`ScaledForecaster.fit` fits the pipeline on a few items only and keeps
the (trimmed) history itself; ``pipeline.predict()`` without a frame then
covers those items only. Use :meth:`ScaledForecaster.predict`.

``forecast_stream`` reads a long-format CSV / Parquet file in row batches
(:func:`~tabtune.scale.iter_frames`), re-assembles complete items across
batch boundaries (the file must be grouped by item, as long-format exports
are), forecasts them with the reader / writer threads of
:func:`~tabtune.scale.stream.run_stages`, writes ``ForecastResult.to_pandas()``
rows incrementally and logs rows/s and the ETA.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .stream import StreamReport

logger = logging.getLogger(__name__)

__all__ = ["ForecastPlan", "ScaledForecaster", "ForecastStreamReport", "concat_forecasts",
           "trim_history", "MAX_ITEM_BATCH"]

#: Upper bound of a planned item batch (probe or policy).
MAX_ITEM_BATCH = 4_096
#: Bytes per history step and item assumed by the policy (raw frame, validated
#: copy, float64 panel, model input, quantile outputs; deliberately generous).
POLICY_BYTES_PER_STEP = 256
PROBE_ITEMS = (4, 8, 16)
_FIT_ITEMS = 16
_DTYPE_OF = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}
_PRECISION_OF = {v: k for k, v in _DTYPE_OF.items()}
_WEIGHT_FREE_FAMILIES = ("baseline",)


def _fmt(v: Any) -> str:
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


# ----------------------------------------------------------------- data helpers
def _parsed_times(column: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(column)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts.to_numpy(dtype="datetime64[ns]").astype("int64")


@dataclass
class _Panel:
    """A long frame ordered by (item, time) with per-item row bounds."""

    frame: pd.DataFrame
    items: np.ndarray
    starts: np.ndarray
    stops: np.ndarray

    def __len__(self) -> int:
        return len(self.items)

    def rows(self, lo: int, hi: int) -> pd.DataFrame:
        """Rows of items ``lo .. hi - 1`` (contiguous)."""
        return self.frame.iloc[int(self.starts[lo]):int(self.stops[hi - 1])]

    def pick(self, idx: Sequence[int]) -> pd.DataFrame:
        """Rows of arbitrary items (used by the probe)."""
        pos = np.concatenate([np.arange(self.starts[i], self.stops[i]) for i in idx])
        return self.frame.iloc[pos]


def _order(frame: pd.DataFrame, item_col: str | None, ts_col: str,
           context: int | None) -> _Panel:
    """Sort ``frame`` by (item, time) and keep the last ``context`` rows per item."""
    if item_col is None:
        codes = np.zeros(len(frame), dtype=np.int64)
        uniques = np.asarray([None], dtype=object)
    else:
        codes, uniques = pd.factorize(frame[item_col], sort=True)
        uniques = np.asarray(uniques)
    times = _parsed_times(frame[ts_col])
    order = np.lexsort((times, codes))
    c = codes[order]
    counts = np.bincount(c, minlength=len(uniques))
    if context is not None and len(c) and counts.max() > context:
        stops = np.cumsum(counts)
        from_end = stops[c] - 1 - np.arange(len(c))
        keep = from_end < context
        order, c = order[keep], c[keep]
        counts = np.minimum(counts, context)
    stops = np.cumsum(counts)
    starts = stops - counts
    present = counts > 0
    ordered = frame.iloc[order].reset_index(drop=True)
    return _Panel(ordered, uniques[present], starts[present], stops[present])


def trim_history(df: pd.DataFrame, schema: Any, context: int | None) -> pd.DataFrame:
    """``df`` sorted by (item, time) with each item's last ``context`` rows only.

    This is the window ``TimeSeriesPipeline`` feeds the model, so forecasting
    the trimmed frame gives the same result with less host memory.
    """
    return _order(df, schema.item_id, schema.timestamp, context).frame


def _reorder(panel: _Panel, order: np.ndarray) -> _Panel:
    """``panel`` with its items in ``order``."""
    lengths = (panel.stops - panel.starts)[order]
    pos = np.concatenate([np.arange(panel.starts[i], panel.stops[i]) for i in order])
    stops = np.cumsum(lengths)
    return _Panel(panel.frame.iloc[pos].reset_index(drop=True), panel.items[order],
                  stops - lengths, stops)


def _rows_in_item_order(result: Any, items: np.ndarray) -> Any:
    """``result`` with its rows sorted to follow ``items`` (stable within an item)."""
    from ..TimeSeries.forecast import ForecastResult

    rank = {item: i for i, item in enumerate(items.tolist())}
    key = np.array([rank[i] for i in result.item_ids])
    order = np.argsort(key, kind="stable")
    if np.array_equal(order, np.arange(len(order))):
        return result
    q = None if result.quantiles is None else np.asarray(result.quantiles)[order]
    return ForecastResult(
        item_ids=tuple(result.item_ids[i] for i in order),
        timestamps=np.asarray(result.timestamps)[order], point=np.asarray(result.point)[order],
        quantiles=q, quantile_levels=result.quantile_levels,
        targets=tuple(result.targets[i] for i in order), item_id_column=result.item_id_column,
        timestamp_column=result.timestamp_column, metadata=result.metadata)


def _cross_learning(pipe: Any) -> bool:
    """Whether the pipeline's adapter forecasts the items of one call jointly."""
    adapter = getattr(pipe, "adapter_", None)
    if adapter is not None and hasattr(adapter, "cross_learning"):
        return bool(adapter.cross_learning)
    value = (getattr(pipe, "model_params", None) or {}).get("cross_learning", False)
    return value is True or str(value).strip().lower() in ("1", "true", "yes", "on")


def concat_forecasts(parts: Sequence[Any], metadata: Mapping[str, Any] | None = None):
    """Concatenate :class:`~tabtune.TimeSeries.ForecastResult` objects row-wise, in order."""
    from ..TimeSeries.forecast import ForecastResult

    if not parts:
        raise ValueError("no forecasts to concatenate")
    first = parts[0]
    if len(parts) == 1 and not metadata:
        return first
    quantiles = None if first.quantiles is None else np.concatenate(
        [np.asarray(p.quantiles) for p in parts], axis=0)
    return ForecastResult(
        item_ids=tuple(i for p in parts for i in p.item_ids),
        timestamps=np.concatenate([np.asarray(p.timestamps) for p in parts], axis=0),
        point=np.concatenate([np.asarray(p.point) for p in parts], axis=0),
        quantiles=quantiles,
        quantile_levels=first.quantile_levels,
        targets=tuple(t for p in parts for t in p.targets),
        item_id_column=first.item_id_column,
        timestamp_column=first.timestamp_column,
        metadata={**dict(first.metadata), **dict(metadata or {})},
    )


# ----------------------------------------------------------------- the plan
def _resolve_model(model: Any) -> tuple[Any, Any]:
    """``(spec, pipeline or None)`` for a pipeline, a name or a spec."""
    from ..registry import get_time_series_model_spec

    if type(model).__name__ == "TimeSeriesPipeline":
        return model.spec, model
    if isinstance(model, str):
        return get_time_series_model_spec(model), None
    if hasattr(model, "max_context") and hasattr(model, "adapter"):
        return model, None
    raise TypeError(f"expected a TimeSeriesPipeline, a time series model name or a "
                    f"TimeSeriesModelSpec, got {type(model).__name__}")


def _weight_free(spec: Any) -> bool:
    return spec.family in _WEIGHT_FREE_FAMILIES


def _data_stats(data: Any, schema: Any) -> tuple[int | None, int | None, int | None]:
    """``(n_items, n_rows, max_history)`` of a long frame or an ``(items, history)`` tuple."""
    if data is None:
        return None, None, None
    if isinstance(data, tuple) and len(data) == 2:
        n_items, max_history = data
        rows = None if n_items is None or max_history is None else int(n_items) * int(max_history)
        return n_items, rows, max_history
    if isinstance(data, pd.DataFrame):
        if schema is None:
            raise ValueError("pass schema= to plan from a DataFrame")
        if schema.item_id is None:
            return 1, len(data), len(data)
        counts = data[schema.item_id].value_counts(sort=False)
        return int(len(counts)), int(len(data)), int(counts.max()) if len(counts) else 0
    raise TypeError("data must be a long-format DataFrame or an (n_items, max_history) tuple")


@dataclass(frozen=True)
class ForecastPlan:
    """Everything :class:`ScaledForecaster` will do, decided up front.

    Attributes:
        model: Time series model name.
        horizon: Forecast steps (``prediction_length``).
        n_items / n_rows / max_history: Panel shape the plan was made for.
        context_length: History rows kept per item (``None``: all).
        trim: Whether histories are trimmed before the pipeline sees them.
        item_batch: Items per ``pipeline.predict`` call, or ``'probe'``
            (measured at fit time).
        devices: One pipeline replica per device; items are sharded over them.
        precision: ``'fp32'`` / ``'bf16'`` / ``'fp16'`` (the adapter's
            ``dtype``), or ``None`` for the adapter's default.
        oom: ``'backoff'`` (halve batch -> lower dtype -> CPU) or ``'raise'``.
        safety: Fraction of free memory an item batch may use.
        weight_free: The model has no weights (baselines): no probe, CPU.
        limits: ``max_context``, ``max_horizon`` and ``family`` of the spec.
        reasons: ``(topic, explanation)`` pairs shown by :meth:`explain`.
        hardware: Description of the hardware the plan was made for.
        bucket_by_length: Form item batches from items sorted by history
            length, so a batch pads its histories to a similar length; results
            are returned in item order. Forecasts match the unbucketed ones
            to float tolerance (bitwise when lengths are equal or there is one
            call). Never applied to adapters with ``cross_learning=True``,
            whose forecasts depend on the batch composition.
    """

    model: str = "unknown"
    horizon: int | None = None
    n_items: int | None = None
    n_rows: int | None = None
    max_history: int | None = None
    context_length: int | None = None
    trim: bool = False
    item_batch: int | str = "probe"
    devices: tuple[str, ...] = ("cpu",)
    precision: str | None = None
    oom: str = "backoff"
    safety: float = 0.6
    weight_free: bool = False
    limits: Mapping[str, Any] = field(default_factory=dict)
    reasons: tuple[tuple[str, str], ...] = ()
    hardware: str = ""
    bucket_by_length: bool = True

    kind = "forecast"

    def __post_init__(self) -> None:
        from .plan import FrozenDict

        object.__setattr__(self, "limits", FrozenDict(self.limits or {}))
        devices = (self.devices,) if isinstance(self.devices, str) else self.devices
        object.__setattr__(self, "devices", tuple(str(d) for d in devices))
        object.__setattr__(self, "reasons", tuple((str(a), str(b)) for a, b in self.reasons))
        if not self.devices:
            raise ValueError("devices must name at least one device")
        if self.item_batch != "probe" and (isinstance(self.item_batch, bool) or not isinstance(
                self.item_batch, (int, np.integer)) or int(self.item_batch) < 1):
            raise ValueError(f"item_batch must be 'probe' or a positive int, got {self.item_batch!r}")
        if self.precision is not None and self.precision not in _DTYPE_OF:
            raise ValueError(f"precision must be one of {sorted(_DTYPE_OF)} or None")
        if self.oom not in ("backoff", "raise"):
            raise ValueError("oom must be 'backoff' or 'raise'")
        if not 0 < float(self.safety) <= 1:
            raise ValueError("safety must be in (0, 1]")
        if self.context_length is not None and int(self.context_length) < 1:
            raise ValueError("context_length must be >= 1")

    def replace(self, **changes: Any) -> ForecastPlan:
        """A copy with some fields changed (validated again)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view of the decisions."""
        out = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
               if f.name != "reasons"}
        out["devices"], out["limits"], out["kind"] = list(self.devices), dict(self.limits), "forecast"
        return out

    def explain(self) -> str:
        """Human-readable reasoning behind every choice."""
        shape = []
        if self.n_items is not None:
            shape.append(f"{_fmt(self.n_items)} items")
        if self.max_history is not None:
            shape.append(f"<= {_fmt(self.max_history)} steps each")
        if self.horizon is not None:
            shape.append(f"horizon {_fmt(self.horizon)}")
        lim = self.limits
        lines = [f"ForecastPlan for {self.model} ({lim.get('family') or 'unknown family'})"
                 + (f": {', '.join(shape)}" if shape else "")]
        if self.hardware:
            lines.append(f"  hardware      {self.hardware}")
        lines.append(f"  envelope      max_context={_fmt(lim.get('max_context'))}, "
                     f"max_horizon={_fmt(lim.get('max_horizon'))}")
        summary = {
            "context": ("all history" if self.context_length is None else
                        f"last {_fmt(self.context_length)} steps"
                        + (" (trimmed before the panel is built)" if self.trim else "")),
            "item_batch": str(self.item_batch),
            "devices": ", ".join(self.devices),
            "precision": self.precision or "model default",
            "oom": self.oom,
            "bucketing": "by history length" if self.bucket_by_length else "off (item order)",
        }
        why: dict[str, list[str]] = {}
        for topic, text in self.reasons:
            why.setdefault(topic, []).append(text)
        for topic, value in summary.items():
            lines.append(f"  {topic:<13} {value}")
            for r in why.get(topic, []):
                lines.append(f"  {'':<13}   - {r}")
        return "\n".join(lines)

    @classmethod
    def auto(cls, model: Any, data: Any = None, *, schema: Any = None, horizon: int | None = None,
             hardware: Any = None, context_length: int | None = None,
             item_batch: int | str | None = None, devices: Sequence[str] | str | None = None,
             precision: str | None = None, oom: str = "backoff",
             safety: float = 0.6, bucket_by_length: bool | None = None) -> ForecastPlan:
        """Plan forecasting ``data`` with ``model``.

        Args:
            model: ``TimeSeriesPipeline``, registry name or ``TimeSeriesModelSpec``.
            data: Long-format history (with ``schema``), an
                ``(n_items, max_history)`` tuple, or ``None``.
            schema: The ``TimeSeriesSchema`` (defaults to a fitted pipeline's).
            horizon: Forecast steps (defaults to the pipeline's ``prediction_length``).
            hardware: A :class:`~tabtune.scale.Hardware`; detected when ``None``.
            context_length: Cap the history below the model's context.
            item_batch: Items per call (``'probe'`` or an int); planned when ``None``.
            devices: Devices to shard items over; planned when ``None``.
            precision: ``'fp32'``, ``'bf16'`` or ``'fp16'`` (adapter ``dtype``).
            oom: ``'backoff'`` or ``'raise'``.
            safety: Fraction of free memory an item batch may use.
            bucket_by_length: Batch items by history length; planned (on,
                except for cross-learning adapters) when ``None``.
        """
        from .hardware import Hardware

        spec, pipe = _resolve_model(model)
        if schema is None and pipe is not None:
            schema = getattr(pipe, "schema_", None)
        if horizon is None and pipe is not None:
            horizon = int(pipe.forecast_config.prediction_length)
        n_items, n_rows, max_history = _data_stats(data, schema)
        hw = hardware if hardware is not None else Hardware.detect()
        reasons: list[tuple[str, str]] = []
        weight_free = _weight_free(spec)

        # ---- context
        limits = {"max_context": spec.max_context, "max_horizon": spec.max_horizon,
                  "family": spec.family}
        caps = []
        if spec.max_context is not None:
            caps.append((int(spec.max_context), f"{spec.name} attends to at most "
                                                 f"{_fmt(spec.max_context)} steps (spec max_context)"))
        requested = pipe.forecast_config.context_length if pipe is not None else None
        if requested is not None:
            caps.append((int(requested), f"forecast_params context_length={_fmt(requested)}"))
        if context_length is not None:
            caps.append((int(context_length), f"context_length={_fmt(context_length)} requested"
                                               " (shorter than the pipeline's own window: "
                                               "forecasts change)"))
        context = min(caps)[0] if caps else None
        if context is None:
            reasons.append(("context", f"{spec.name} declares no context limit: the whole "
                                       "history is used"))
        else:
            reasons.append(("context", min(caps)[1]))
        trim = context is not None and (max_history is None or max_history > context)
        if context is not None and max_history is not None:
            if trim:
                reasons.append(("context", f"longest history {_fmt(max_history)} > {_fmt(context)}:"
                                           " older steps are dropped before validation, "
                                           "exactly as the pipeline would cut them"))
            else:
                reasons.append(("context", f"longest history {_fmt(max_history)} fits"))
        if pipe is not None and pipe.tuning_strategy != "inference" and trim:
            reasons.append(("context", f"{pipe.tuning_strategy} trains on the full history; "
                                       "only forecasting inputs are trimmed"))
        if horizon is not None and spec.max_horizon is not None and horizon > spec.max_horizon:
            reasons.append(("context", f"horizon {horizon} exceeds max_horizon "
                                       f"{spec.max_horizon} (the pipeline's envelope_mode applies)"))

        # ---- devices
        if devices is not None:
            devs = (devices,) if isinstance(devices, str) else tuple(devices)
            reasons.append(("devices", "devices requested"))
        elif weight_free:
            devs = ("cpu",)
            reasons.append(("devices", f"{spec.name} has no weights: runs on the CPU"))
        else:
            explicit = None
            if pipe is not None:
                dev = pipe.tuning_params.get("device", pipe.model_params.get("device"))
                explicit = dev if isinstance(dev, str) and dev and dev != "auto" else None
            if explicit is not None:
                devs = (explicit,)
                reasons.append(("devices", f"the pipeline is configured for device {explicit!r}"))
            else:
                devs = hw.names
                reasons.append(("devices", f"{len(devs)} {hw.kind} devices: items are sharded, "
                                           "one pipeline replica per device" if len(devs) > 1
                                else f"single {hw.kind} device"))

        # ---- precision
        if precision is not None:
            reasons.append(("precision", f"precision={precision!r} requested (adapter dtype "
                                         f"{_DTYPE_OF[precision]})"))
        elif pipe is not None and pipe.model_params.get("dtype") in _PRECISION_OF:
            precision = _PRECISION_OF[pipe.model_params["dtype"]]
            reasons.append(("precision", f"model_params dtype={pipe.model_params['dtype']!r}"))
        else:
            reasons.append(("precision", "the adapter's default dtype (bfloat16 on CUDA where the"
                                         " backend recommends it, else float32)"))

        # ---- item batch
        if item_batch is not None:
            batch = item_batch
            reasons.append(("item_batch", f"item_batch={item_batch!r} requested"))
        elif n_items is not None and n_items <= PROBE_ITEMS[-1]:
            batch = max(1, int(n_items))
            reasons.append(("item_batch", f"{n_items} item(s): one batch"))
        elif weight_free:
            steps = (context or max_history or 1_024) + (horizon or 1)
            mem = hw.devices[0].total_memory or (8 << 30)
            fit = int(safety * mem // (steps * POLICY_BYTES_PER_STEP))
            batch = int(max(1, min(MAX_ITEM_BATCH, fit, n_items or MAX_ITEM_BATCH)))
            reasons.append(("item_batch", f"policy: {safety:g} x {mem / 2**30:.1f} GiB / "
                                          f"({_fmt(steps)} steps x {POLICY_BYTES_PER_STEP} B) per "
                                          f"item, capped at {_fmt(MAX_ITEM_BATCH)}"))
        else:
            batch = "probe"
            reasons.append(("item_batch", f"measured at fit time: peak memory of "
                                          f"{'/'.join(map(str, PROBE_ITEMS))} items with the "
                                          "longest histories, curve fit, largest batch under "
                                          "safety x free memory (tabtune.scale.memory)"))
        if oom == "backoff":
            reasons.append(("oom", "on out-of-memory: halve the item batch (down to 1) -> a "
                                   "lower dtype if the adapter supports one -> CPU"))

        # ---- length bucketing
        cross = pipe is not None and _cross_learning(pipe)
        if bucket_by_length is not None:
            bucket = bool(bucket_by_length) and not cross
            reasons.append(("bucketing", f"bucket_by_length={bool(bucket_by_length)} requested"
                            + ("; ignored: the adapter learns across items (cross_learning)"
                               if bucket_by_length and cross else "")))
        elif cross:
            bucket = False
            reasons.append(("bucketing", "the adapter learns across the items of a call "
                                         "(cross_learning=True): batches keep item order"))
        else:
            bucket = True
            reasons.append(("bucketing", "items are batched by history length (less padding "
                                         "when a panel spans several calls); results are "
                                         "returned in item order"))
        return cls(model=spec.name, horizon=horizon, n_items=n_items, n_rows=n_rows,
                   max_history=max_history, context_length=context, trim=trim, item_batch=batch,
                   devices=devs, precision=precision, oom=oom, safety=float(safety),
                   weight_free=weight_free, limits=limits, reasons=tuple(reasons),
                   hardware=hw.describe(), bucket_by_length=bucket)


# ----------------------------------------------------------------- execution
class _ForecastExecutor:
    """One pipeline replica on one device: item batches under the OOM ladder."""

    def __init__(self, pipeline: Any, device: str, item_batch: int, oom: str,
                 weight_free: bool) -> None:
        from .hardware import device_kind
        from .oom import PRECISION_BYTES, ResourcePolicy

        self.pipeline = pipeline
        self.device = device
        self.batches = 0
        self.oom_events = 0
        adapter = pipeline.adapter_
        supported = tuple(getattr(adapter, "supported_dtypes", ("float32",)))
        current = self.precision
        lower = tuple(p for p in ("bf16", "fp16") if _DTYPE_OF[p] in supported
                      and PRECISION_BYTES[p] < PRECISION_BYTES.get(current, 4))
        fallback = (device,) if weight_free or device_kind(device) == "cpu" else (device, "cpu")
        self.policy = ResourcePolicy(chunk_rows=int(item_batch), oom=oom, min_chunk_rows=1,
                                     precision_fallback=lower, device_fallback=fallback)

    @property
    def precision(self) -> str:
        adapter = self.pipeline.adapter_
        dtype = getattr(adapter, "dtype", None) or adapter.model_params.get("dtype") or "float32"
        return _PRECISION_OF.get(str(dtype), "fp32")

    def set_precision(self, precision: str) -> None:
        adapter = self.pipeline.adapter_
        dtype = _DTYPE_OF[precision]
        if dtype not in getattr(adapter, "supported_dtypes", ("float32",)):
            raise ValueError(f"{type(adapter).__name__} does not run in {dtype}")
        adapter.model_params["dtype"] = dtype
        if hasattr(adapter, "dtype"):
            adapter.dtype = dtype
        adapter._model = None  # reloaded in the new dtype on the next forecast

    def to_device(self, device: str) -> None:
        from .hardware import move_to_device

        move_to_device(self.pipeline.adapter_, device)
        self.device = device

    def forecast(self, frame: pd.DataFrame, future: pd.DataFrame | None):
        from .oom import is_oom_error

        try:
            with _quiet_batches():
                return self.pipeline.predict(frame, future_df=future)
        except Exception as exc:
            if is_oom_error(exc):
                self.oom_events += 1
            raise

    def run(self, panel: _Panel, lo: int, hi: int,
            future: Callable[[int, int], pd.DataFrame | None]) -> list[Any]:
        """Forecast items ``lo .. hi - 1``; returns the per-batch results in order.

        The ladder restarts from the policy's batch on every call; a batch that
        had to be halved becomes the new starting batch (sticky backoff), so a
        stream of calls does not run out of memory again and again.
        """
        from .oom import is_oom_error, predict_with_policy

        results: list[Any] = []
        since_oom: list[int] = []
        saw_oom = False

        def fn(idx: np.ndarray) -> np.ndarray:
            nonlocal saw_oom
            a, b = int(idx[0]), int(idx[-1]) + 1
            try:
                results.append(self.forecast(panel.rows(a, b), future(a, b)))
            except Exception as exc:
                if is_oom_error(exc):
                    saw_oom = True
                    since_oom.clear()
                raise
            since_oom.append(b - a)
            self.batches += 1
            return np.zeros(len(idx))

        predict_with_policy(fn, np.arange(lo, hi), self.policy, to_device=self.to_device,
                            current_device=self.device, set_precision=self.set_precision,
                            current_precision=self.precision)
        if saw_oom and since_oom and max(since_oom) < int(self.policy.chunk_rows):
            sticky = max(since_oom)
            logger.info("[Scale] %s: item batch lowered %d -> %d after out-of-memory",
                        self.device, int(self.policy.chunk_rows), sticky)
            self.policy = dataclasses.replace(self.policy, chunk_rows=sticky)
        return results


def _future_lookup(future_df: pd.DataFrame | None, schema: Any,
                   items: np.ndarray) -> Callable[[int, int], pd.DataFrame | None]:
    """``(lo, hi) -> future rows of items lo..hi-1`` (``None`` without a future frame)."""
    if future_df is None:
        return lambda lo, hi: None
    if schema.item_id is None:
        return lambda lo, hi: future_df
    col = schema.item_id
    codes, uniques = pd.factorize(future_df[col], sort=True)
    order = np.argsort(codes, kind="stable")
    ordered = future_df.iloc[order]
    counts = np.bincount(codes, minlength=len(uniques))
    stops = np.cumsum(counts)
    bounds = {u: (int(s - c), int(s)) for u, s, c in zip(uniques, stops, counts, strict=True)}

    def lookup(lo: int, hi: int) -> pd.DataFrame:
        first, last = bounds.get(items[lo]), bounds.get(items[hi - 1])
        if first is not None and last is not None:
            part = ordered.iloc[first[0]:last[1]]
            if part[col].nunique() == hi - lo:
                return part
        return future_df[future_df[col].isin(items[lo:hi])]

    return lookup


@dataclass
class ForecastStreamReport(StreamReport):
    """Outcome of :meth:`ScaledForecaster.forecast_stream`.

    ``rows`` / ``rows_per_second`` count history rows read; ``items`` and
    ``forecast_rows`` the items forecast and the output rows written.
    """

    items: int = 0
    forecast_rows: int = 0

    def __str__(self) -> str:
        return f"{self.items:,} items, {self.forecast_rows:,} forecast rows; " + super().__str__()


class ScaledForecaster:
    """Forecast panels of any size with a ``TimeSeriesPipeline``.

    Args:
        pipeline_or_model_name: A ``TimeSeriesPipeline`` (task
            ``'forecasting'``) or a registry name (a pipeline is built with
            ``forecast_params`` / ``pipeline_params``).
        plan: ``'auto'`` (default), a :class:`ForecastPlan`, or a dict of
            :meth:`ForecastPlan.auto` overrides (``context_length``,
            ``item_batch``, ``devices``, ``precision``, ``oom``, ``safety``,
            ``bucket_by_length``).
        schema: The ``TimeSeriesSchema`` (or pass it to :meth:`fit`).
        horizon: ``prediction_length`` when building from a name.
        forecast_params: Extra forecast parameters when building from a name.
        pipeline_params: Extra ``TimeSeriesPipeline`` arguments when building
            from a name (``tuning_params``, ``model_params``, ...).
        hardware: A :class:`~tabtune.scale.Hardware` (detected if omitted).
        probe: A :class:`~tabtune.scale.MemoryProbe` for ``item_batch='probe'``.

    Attributes (after fit):
        plan_: The resolved :class:`ForecastPlan`.
        pipeline_: The fitted pipeline (first replica).
        item_batch_: Items per ``pipeline.predict`` call.
        probe_: The :class:`~tabtune.scale.ProbeResult` when probed.
        stats_: What the last :meth:`predict` did (items, batches, seconds,
            OOM recoveries, final batch per device).
    """

    def __init__(self, pipeline_or_model_name: Any, plan: Any = "auto", *, schema: Any = None,
                 horizon: int | None = None, forecast_params: Mapping[str, Any] | None = None,
                 pipeline_params: Mapping[str, Any] | None = None, hardware: Any = None,
                 probe: Any = None) -> None:
        self.model = pipeline_or_model_name
        self.plan = plan
        self.schema = schema
        self.horizon = horizon
        self.forecast_params = dict(forecast_params or {})
        self.pipeline_params = dict(pipeline_params or {})
        self.hardware = hardware
        self.probe = probe

    # ------------------------------------------------------------ fitting
    def _pipeline(self):
        if not isinstance(self.model, str):
            if type(self.model).__name__ != "TimeSeriesPipeline":
                raise TypeError("ScaledForecaster wraps a TimeSeriesPipeline or a model name")
            if self.model.task_type != "forecasting":
                raise ValueError("ScaledForecaster needs task_type='forecasting'")
            return self.model
        from ..TimeSeries.pipeline import TimeSeriesPipeline

        params = dict(self.forecast_params)
        if self.horizon is not None:
            params["prediction_length"] = int(self.horizon)
        if "prediction_length" not in params:
            raise ValueError("pass horizon= (or forecast_params={'prediction_length': ...})")
        return TimeSeriesPipeline(self.model, forecast_params=params, **self.pipeline_params)

    def _resolve_plan(self, pipe: Any, df: pd.DataFrame, schema: Any) -> ForecastPlan:
        if isinstance(self.plan, ForecastPlan):
            return self.plan
        if self.plan is None or self.plan == "auto":
            return ForecastPlan.auto(pipe, df, schema=schema, hardware=self.hardware)
        if isinstance(self.plan, dict):
            return ForecastPlan.auto(pipe, df, schema=schema, hardware=self.hardware,
                                     **self.plan)
        raise TypeError(f"plan must be 'auto', a dict or a ForecastPlan, got {self.plan!r}")

    def fit(self, df: pd.DataFrame, schema: Any = None, *,
            future_df: pd.DataFrame | None = None) -> ScaledForecaster:
        """Plan, trim the history, fit the pipeline and prepare the replicas.

        Args:
            df: Long-format history, one row per (item, timestamp).
            schema: The ``TimeSeriesSchema`` (defaults to the constructor's).
            future_df: Known-covariate values over the horizon, if the schema
                names any.

        Returns:
            ``self``.
        """
        from .parallel import make_replicas

        schema = schema if schema is not None else self.schema
        if schema is None:
            raise ValueError("pass schema= to ScaledForecaster or fit()")
        if not isinstance(df, pd.DataFrame):
            raise TypeError("time series history must be a long-format DataFrame")
        if len(df) == 0:
            raise ValueError("cannot fit on an empty history")
        pipe = self._pipeline()
        plan = self._resolve_plan(pipe, df, schema)
        t0 = time.perf_counter()
        context = plan.context_length if plan.trim else None
        panel = _order(df, schema.item_id, schema.timestamp, context)
        self.schema_ = schema
        self.plan_ = plan
        self.history_ = panel
        self.future_df_ = future_df
        if pipe.tuning_strategy == "inference":
            k = min(len(panel), _FIT_ITEMS)
            fit_df = panel.rows(0, k)
            fit_future = _future_lookup(future_df, schema, panel.items)(0, k)
        else:
            fit_df, fit_future = df, future_df
        pipe.fit(fit_df, schema, future_df=fit_future)
        self.fit_seconds_ = time.perf_counter() - t0
        self.pipeline_ = pipe
        self.probe_ = None
        batch = plan.item_batch
        if batch == "probe":
            batch = self._probe_batch(panel)
        self.item_batch_ = int(max(1, batch))
        devices = plan.devices
        replicas = make_replicas(pipe, devices, mover=_move_pipeline) if len(devices) > 1 \
            else [pipe]
        self._executors = [_ForecastExecutor(r, d, self.item_batch_, plan.oom, plan.weight_free)
                           for r, d in zip(replicas, devices, strict=True)]
        if plan.precision is not None:
            for e in self._executors:
                if e.precision != plan.precision:
                    e.set_precision(plan.precision)
        self.stats_: dict[str, Any] = {}
        logger.info("[Scale] forecaster ready: %s, %d items, context %s, item batch %d on %s",
                    plan.model, len(panel), plan.context_length, self.item_batch_,
                    ", ".join(devices))
        return self

    def _probe_batch(self, panel: _Panel) -> int:
        from .memory import MemoryProbe, probe_key
        from .oom import is_oom_error

        plan = self.plan_
        probe = self.probe or MemoryProbe(sizes=PROBE_ITEMS, safety=plan.safety, min_chunk=1,
                                          max_chunk=MAX_ITEM_BATCH, warmup_rows=1)
        top = probe.sizes[-1]
        if len(panel) <= top:
            return len(panel)
        lengths = panel.stops - panel.starts
        longest = np.sort(np.argsort(-lengths, kind="stable")[:top])
        pipe = self.pipeline_
        future, col = self.future_df_, self.schema_.item_id

        def fn(idx: np.ndarray):
            fut = future
            if future is not None and col is not None:
                fut = future[future[col].isin(panel.items[idx])]
            with _quiet_batches():
                return pipe.predict(panel.pick(idx), future_df=fut)

        device = str(getattr(pipe.adapter_, "device", plan.devices[0]))
        key = probe_key(f"forecast/{plan.model}/{pipe.checkpoint}", plan.context_length,
                        plan.horizon, device, plan.precision or "default")
        try:
            result = probe.probe(fn, longest, device=device, key=key)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            logger.warning("[Scale] forecast probe ran out of memory; item batch 1")
            return 1
        self.probe_ = result
        return min(probe.chunk_size(result, device), len(panel))

    # ------------------------------------------------------------ prediction
    def _check_fitted(self) -> None:
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("call fit() first")

    def _prepare(self, df: pd.DataFrame | None) -> _Panel:
        if df is None:
            return self.history_
        return _order(df, self.schema_.item_id, self.schema_.timestamp, self.plan_.context_length)

    def predict(self, df: pd.DataFrame | None = None, *, future_df: pd.DataFrame | None = None):
        """Forecast every item of ``df`` (default: the fitted history).

        Args:
            df: Long-format history in the fitted schema; ``None`` uses the
                history given to :meth:`fit`.
            future_df: Known-covariate values over the horizon (default: the
                ones given to :meth:`fit` when ``df`` is ``None``).

        Returns:
            One :class:`~tabtune.TimeSeries.ForecastResult` for all items, in
            the pipeline's item order; equal to an unbatched
            ``pipeline.predict(df)``.
        """
        self._check_fitted()
        panel = self._prepare(df)
        if len(panel) == 0:
            raise ValueError("no items to forecast")
        if future_df is None and df is None:
            future_df = self.future_df_
        t0 = time.perf_counter()
        before = [(e.batches, e.oom_events) for e in self._executors]
        parts = self._run_items(panel, future_df)
        seconds = time.perf_counter() - t0
        self.stats_ = {
            "items": len(panel), "rows": len(panel.frame), "seconds": round(seconds, 4),
            "items_per_second": len(panel) / max(seconds, 1e-9),
            "batches": sum(e.batches - b for e, (b, _) in zip(self._executors, before, strict=True)),
            "oom_recoveries": sum(e.oom_events - o for e, (_, o)
                                  in zip(self._executors, before, strict=True)),
            "final_item_batch": {e.device: int(e.policy.chunk_rows) for e in self._executors},
            "devices": [e.device for e in self._executors],
        }
        meta = {"scale": {"items": len(panel), "batches": self.stats_["batches"],
                          "item_batch": self.item_batch_,
                          "context_length": self.plan_.context_length,
                          "devices": self.stats_["devices"]}}
        return concat_forecasts(parts, meta)

    def _run_items(self, panel: _Panel, future_df: pd.DataFrame | None) -> list[Any]:
        """``_run`` in item order, or over length-sorted items when the plan buckets."""
        if (getattr(self.plan_, "bucket_by_length", False) and len(panel) > 1
                and not _cross_learning(self.pipeline_)):
            order = np.argsort(panel.stops - panel.starts, kind="stable")
            if not np.array_equal(order, np.arange(len(order))):
                ordered = _reorder(panel, order)
                parts = self._run(ordered, _future_lookup(future_df, self.schema_, ordered.items))
                return [_rows_in_item_order(concat_forecasts(parts), panel.items)]
        return self._run(panel, _future_lookup(future_df, self.schema_, panel.items))

    def _run(self, panel: _Panel, lookup: Callable[[int, int], Any]) -> list[Any]:
        from .parallel import shard_bounds

        executors = self._executors
        if len(executors) == 1 or len(panel) < len(executors):
            return executors[0].run(panel, 0, len(panel), lookup)
        bounds = shard_bounds(len(panel), len(executors))
        from concurrent.futures import ThreadPoolExecutor

        logger.info("[Scale] forecasting %d items over %d replicas", len(panel), len(bounds))
        with ThreadPoolExecutor(max_workers=len(bounds)) as pool:
            futures = [pool.submit(e.run, panel, a, b, lookup)
                       for e, (a, b) in zip(executors, bounds, strict=False)]
            shards = [f.result() for f in futures]
        return [part for shard in shards for part in shard]

    # ------------------------------------------------------------ streaming
    def forecast_stream(self, source: Any, output: Any = None, *,
                        future_df: pd.DataFrame | None = None, batch_rows: int = 100_000,
                        total_rows: int | None = None, log_every: float = 5.0,
                        progress: Callable[[int, int | None, float], Any] | None = None,
                        prefetch: int = 2) -> ForecastStreamReport:
        """Forecast a long-format CSV / Parquet file (or frames) item batch by item batch.

        Args:
            source: Path (``.csv`` / ``.parquet``), DataFrame or iterable of
                frames in the fitted schema, **grouped by item** (all rows of
                an item contiguous; time order within an item is free).
            output: ``.csv`` / ``.parquet`` path, an open text stream, or
                ``None`` to collect the forecasts in ``report.predictions``.
            future_df: Known-covariate values over the horizon for every item
                (in memory; it is ``horizon`` rows per item).
            batch_rows: History rows read per batch. Items split across read
                batches are carried over and forecast once complete.
            total_rows: Rows in the source, for the ETA (looked up cheaply
                when ``None``).
            log_every: Seconds between rows/s + ETA log lines.
            progress: Optional ``(rows_read, total_rows, rows_per_s)`` callback.
            prefetch: Reader / writer pipeline depth (``0``: sequential).

        Returns:
            A :class:`ForecastStreamReport` (rows read, items, forecast rows,
            per-stage seconds).

        Raises:
            ValueError: If an item reappears after it was forecast (the source
                is not grouped by item).
        """
        from .stream import PredictionWriter, _Progress, count_rows, iter_frames, run_stages

        self._check_fitted()
        schema = self.schema_
        item_col = schema.item_id
        if total_rows is None:
            try:
                total_rows = count_rows(source)
            except Exception:  # noqa: BLE001 - ETA only
                total_rows = None
        columns = list(schema.columns)

        def complete_items():
            carry: pd.DataFrame | None = None
            done: set[Hashable] = set()
            for frame in iter_frames(source, batch_rows, columns):
                if carry is not None and len(carry):
                    frame = pd.concat([carry, frame], ignore_index=True)
                if item_col is None:
                    carry = frame
                    continue
                _check_grouped(frame, item_col, done)
                ids = frame[item_col].to_numpy()
                tail = ids == ids[-1]
                head, carry = frame[~tail], frame[tail]
                done.discard(ids[-1])  # may continue in the next read batch
                if len(head):
                    yield head
            if carry is not None and len(carry):
                yield carry

        writer = PredictionWriter(output)
        report = ForecastStreamReport(
            output=output if isinstance(output, (str, os.PathLike, type(None))) else repr(output),
            prefetch=int(prefetch))
        meter = _Progress(report, total_rows, log_every, progress)
        consumed = [0]

        def compute(frame: pd.DataFrame) -> pd.DataFrame:
            fut = future_df
            if fut is not None and item_col is not None:
                fut = fut[fut[item_col].isin(pd.unique(frame[item_col]))]
            return self.predict(frame, future_df=fut).to_pandas()

        def on_batch(frame: pd.DataFrame, out: pd.DataFrame) -> None:
            consumed[0] += len(frame)
            report.items += int(frame[item_col].nunique()) if item_col is not None else 1
            report.forecast_rows += len(out)
            meter.update(len(frame), out, done=consumed[0])

        try:
            times = run_stages(complete_items(), compute, writer.write, prefetch=prefetch,
                               on_batch=on_batch)
        finally:
            collected = writer.close()
        report.read_seconds, report.compute_seconds, report.write_seconds = times
        report.seconds = time.perf_counter() - meter.t0
        report.rows_per_second = report.rows / max(report.seconds, 1e-9)
        if collected is not None:
            report.predictions = collected
        logger.info("[Scale] forecast stream done: %s", report)
        return report

    # ------------------------------------------------------------ reporting
    def explain(self) -> str:
        """The plan's reasoning plus what fit / the last predict measured."""
        if not hasattr(self, "plan_"):
            pipe = self._pipeline() if not isinstance(self.model, str) else self.model
            return ForecastPlan.auto(pipe, None, schema=self.schema, horizon=self.horizon,
                                     hardware=self.hardware).explain()
        lines = [self.plan_.explain()]
        probe = getattr(self, "probe_", None)
        lines.append(f"  {'resolved':<13} item_batch={_fmt(self.item_batch_)}"
                     + (f" ({probe.describe()})" if probe is not None else ""))
        if self.stats_:
            s = self.stats_
            lines.append(f"  {'last predict':<13} {_fmt(s['items'])} items in {s['batches']} "
                         f"batch(es), {s['seconds']:.2f}s ({s['items_per_second']:,.0f} items/s), "
                         f"{s['oom_recoveries']} OOM recoveries; final item batch "
                         + ", ".join(f"{d}={_fmt(b)}" for d, b in s["final_item_batch"].items()))
        return "\n".join(lines)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_executors", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if hasattr(self, "pipeline_"):
            from .parallel import make_replicas

            devices = self.plan_.devices
            replicas = make_replicas(self.pipeline_, devices, mover=_move_pipeline) \
                if len(devices) > 1 else [self.pipeline_]
            self._executors = [_ForecastExecutor(r, d, self.item_batch_, self.plan_.oom,
                                                 self.plan_.weight_free)
                               for r, d in zip(replicas, devices, strict=True)]


def _quiet_batches():
    """Log each per-batch ``pipeline.predict`` at DEBUG (it runs inside one scaled operation)."""
    from ..logger import log_context

    return log_context(operation="scaled_forecast")


def _move_pipeline(pipeline: Any, device: str) -> Any:
    from .hardware import move_to_device

    if getattr(pipeline, "adapter_", None) is not None:
        move_to_device(pipeline.adapter_, device)
    return pipeline


def _check_grouped(frame: pd.DataFrame, item_col: str, done: set) -> None:
    """Raise unless every item's rows are contiguous (and none was forecast before)."""
    ids = frame[item_col].to_numpy()
    items = pd.unique(ids)
    runs = 1 + int(np.count_nonzero(ids[1:] != ids[:-1])) if len(ids) else 0
    again = [i for i in items if i in done]
    if again or runs != len(items):
        what = (f"item {again[0]!r} reappears after it was forecast" if again else
                "an item's rows are interleaved with other items")
        raise ValueError(f"{what}: forecast_stream needs the source grouped by {item_col!r} "
                         "(sort it by item first)")
    done.update(items)

