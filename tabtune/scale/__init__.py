"""The Scale Engine: run any TabTune model on large tables.

One line makes a registry model usable beyond its context limits, memory and
the machine's RAM::

    from tabtune.scale import ScaledModel, ScalePlan

    print(ScalePlan.auto("TabPFN", X_train, task="classification").explain())
    big = ScaledModel(TabularPipeline("TabPFN"), plan="auto").fit(X_train, y_train)
    big.predict_proba(X_test)                                   # chunked, OOM-safe
    big.predict_stream("queries.parquet", "predictions.parquet")  # out-of-core

Pieces (all importable from ``tabtune.scale``):

* planning: :class:`ScalePlan`, :class:`Hardware`;
* context strategies: :class:`SubsampleBagging`, :class:`RetrievalContext`,
  :class:`ContextRouter`, :class:`ContextDistiller` (coresets),
  :class:`TemporalContext`, :class:`FeatureSelect`;
* memory: :class:`MemoryProbe` (measured chunk sizes: 3-point probe, linear or
  quadratic fit, persistent disk cache), :class:`ResourcePolicy`
  / :func:`predict_with_policy` (OOM ladder: halve chunk -> lower precision ->
  CPU);
* reuse: :func:`enable_context_cache` / :func:`supports_context_cache`
  (native KV caches; the ``tabtune_context_cache`` hook);
* throughput: :func:`sharded_predict` (one replica per device),
  :func:`predict_stream` (CSV / Parquet in batches with rows/s and ETA; reader
  and writer threads overlap I/O with compute, :func:`run_stages`);
* time series: :class:`ScaledForecaster` / :class:`ForecastPlan` (context
  trimming, item batches under the OOM ladder, item sharding over devices,
  ``forecast_stream`` over long-format files);
* tuning: ``ScalePlan.auto(..., tune=True)`` races the context strategies
  (:class:`RaceResult`, successive halving within a time budget);
* :func:`doctor` / :func:`print_doctor` (``tabtune tabular doctor``).

Nothing heavy (torch, models) is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    # planning / execution
    "ScalePlan": (".plan", "ScalePlan"),
    "ScaledModel": (".scaled", "ScaledModel"),
    "Hardware": (".hardware", "Hardware"),
    "DeviceInfo": (".hardware", "DeviceInfo"),
    "move_to_device": (".hardware", "move_to_device"),
    # context strategies
    "AdapterStrategy": ("._base", "AdapterStrategy"),
    "SubsampleBagging": (".bagging", "SubsampleBagging"),
    "RetrievalContext": (".retrieval", "RetrievalContext"),
    "NeighborIndex": (".retrieval", "NeighborIndex"),
    "ContextRouter": (".router", "ContextRouter"),
    "ContextDistiller": (".coreset", "ContextDistiller"),
    "select_coreset": (".coreset", "select_coreset"),
    "TemporalContext": (".temporal", "TemporalContext"),
    "FeatureSelect": (".features", "FeatureSelect"),
    "FeatureSpace": ("._space", "FeatureSpace"),
    # memory
    "MemoryProbe": (".memory", "MemoryProbe"),
    "ProbeResult": (".memory", "ProbeResult"),
    "measure_peak": (".memory", "measure_peak"),
    "clear_probe_cache": (".memory", "clear_probe_cache"),
    "fit_memory_curve": (".memory", "fit_memory_curve"),
    "probe_cache_path": (".memory", "probe_cache_path"),
    "probe_throughput": (".memory", "probe_throughput"),
    "ThroughputResult": (".memory", "ThroughputResult"),
    "compare_precisions": (".precision", "compare_precisions"),
    "PrecisionCheck": (".precision", "PrecisionCheck"),
    "ResourcePolicy": (".oom", "ResourcePolicy"),
    "predict_with_policy": (".oom", "predict_with_policy"),
    "PolicyAdapter": (".oom", "PolicyAdapter"),
    "is_oom_error": (".oom", "is_oom_error"),
    # context caches
    "supports_context_cache": (".cache", "supports_context_cache"),
    "enable_context_cache": (".cache", "enable_context_cache"),
    # throughput
    "parallel_predict": (".parallel", "parallel_predict"),
    "ensemble_parallel_predict": (".parallel", "ensemble_parallel_predict"),
    "sharded_predict": (".parallel", "sharded_predict"),
    "make_replicas": (".parallel", "make_replicas"),
    "iter_frames": (".stream", "iter_frames"),
    "predict_stream": (".stream", "predict_stream"),
    "StreamReport": (".stream", "StreamReport"),
    "run_stages": (".stream", "run_stages"),
    # time series
    "ScaledForecaster": (".forecast", "ScaledForecaster"),
    "ForecastPlan": (".forecast", "ForecastPlan"),
    "ForecastStreamReport": (".forecast", "ForecastStreamReport"),
    # strategy race
    "RaceResult": (".race", "RaceResult"),
    # diagnostics
    "doctor": (".diagnostics", "doctor"),
    "print_doctor": (".diagnostics", "print_doctor"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'tabtune.scale' has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
