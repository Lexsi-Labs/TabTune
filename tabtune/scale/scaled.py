"""``ScaledModel``: run any TabTune model on large tables with one line.

::

    from tabtune.scale import ScaledModel

    big = ScaledModel(TabularPipeline("TabPFN"), plan="auto").fit(X_train, y_train)
    print(big.plan_.explain())
    proba = big.predict_proba(X_test)                       # chunked, OOM-safe
    big.predict_stream("queries.parquet", "preds.parquet")  # out-of-core

What :meth:`ScaledModel.fit` does, in order:

1. resolve the plan (``'auto'`` -> :meth:`ScalePlan.auto` on the training shape);
2. switch on the model's native context cache when the plan asks for it
   (:func:`tabtune.scale.cache.enable_context_cache`);
3. wrap the model's adapter in the planned strategies (:meth:`ScalePlan.build`)
   and condition it once on ``(X, y)``;
4. resolve the chunk size (``'probe'`` -> :class:`~tabtune.scale.MemoryProbe`);
5. create one replica per planned device.

Prediction splits the query over the replicas (one thread each), cuts every
shard into chunks, runs each chunk under ``torch.autocast`` at the planned
precision, and walks the OOM ladder (halve chunk -> lower precision -> CPU)
when a chunk runs out of memory. A model that is already fitted can be wrapped
without calling :meth:`fit` (prediction only).
"""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..adapters._frames import to_pandas, to_series
from ._base import experimental_notice
from .hardware import device_kind, move_to_device, torch_device_name
from .oom import ResourcePolicy, is_oom_error, predict_with_policy

__all__ = ["ScaledModel", "resolve_plan"]

logger = logging.getLogger(__name__)

#: Largest chunk the timing probe of ``chunk_size='probe-time'`` runs.
_TIME_PROBE_ROWS = 2_048


def _autocast(device: str, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    torch = sys.modules.get("torch")
    if torch is None:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device_kind(device), dtype=dtype)


def _lower_precisions(device: str) -> tuple[str, ...]:
    kind = device_kind(device)
    if kind == "cuda":
        torch = sys.modules.get("torch")
        try:
            return ("bf16",) if torch.cuda.is_bf16_supported() else ("fp16",)
        except Exception:  # pragma: no cover
            return ("fp16",)
    if kind == "mps":
        return ("fp16",)
    return ("bf16",)


class _Executor:
    """One model replica on one device: chunking, autocast and the OOM ladder."""

    def __init__(self, model: Any, device: str, precision: str, chunk: int, oom: str,
                 torch_model: bool, lower_precision: bool = True) -> None:
        self.model = model
        self.device = device
        self.precision = precision if torch_model else "fp32"
        self.torch_model = torch_model
        fallback_devices = (device,) if device_kind(device) == "cpu" or not torch_model \
            else (device, "cpu")
        self.policy = ResourcePolicy(
            chunk_rows=int(chunk), oom=oom, min_chunk_rows=max(1, min(16, int(chunk))),
            precision_fallback=_lower_precisions(device) if torch_model and lower_precision
            else (),
            device_fallback=fallback_devices)

    def set_precision(self, precision: str) -> None:
        self.precision = precision

    def to_device(self, device: str) -> None:
        move_to_device(self.model, device)
        self.device = device
        if device_kind(device) == "cpu":
            self.precision = "fp32"

    def call(self, method: str, X: Any) -> Any:
        with _autocast(self.device, self.precision):
            return getattr(self.model, method)(X)

    def run(self, method: str, X: Any) -> np.ndarray:
        return predict_with_policy(lambda chunk: self.call(method, chunk), X, self.policy,
                                   to_device=self.to_device, current_device=self.device,
                                   set_precision=self.set_precision,
                                   current_precision=self.precision)


class _FittedPredictor:
    """Prediction-only view of an already fitted pipeline / estimator."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.classes_ = getattr(model, "classes_", None)
        if self.classes_ is None and type(model).__name__ == "TabularPipeline":
            labels = model._get_model_class_labels() if model.task_type == "classification" else None
            self.classes_ = None if labels is None else np.asarray(labels)

    def predict(self, X):
        return np.asarray(self.model.predict(X))

    def predict_proba(self, X):
        return np.asarray(self.model.predict_proba(X), dtype=float)


def _is_fitted(model: Any) -> bool:
    if model is None or isinstance(model, str):
        return False
    if type(model).__name__ == "TabularPipeline":
        return bool(getattr(model, "_is_fitted", False))
    if type(model).__name__ == "ContextView":
        return bool(getattr(model.pipeline, "_is_fitted", False))
    if hasattr(model, "adapter_") or hasattr(model, "base_"):
        return True
    try:
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(model)
        return True
    except Exception:  # noqa: BLE001 - NotFittedError / foreign objects
        return False


def _columns_of(model: Any) -> list[str] | None:
    from ..commands._helpers import feature_names_of

    if type(model).__name__ == "TabularPipeline":
        X = getattr(model, "X_context_train_", None)
        if X is None:
            X = getattr(model, "X_raw_train", None)
        if X is not None:
            return [str(c) for c in X.columns]
    return feature_names_of(model)


def resolve_plan(plan: Any, model: Any, X: Any, task: str | None, *, y: Any = None,
                 hardware: Any = None):
    """Turn ``'auto'`` / ``None`` / dict / strategy / :class:`ScalePlan` into a plan."""
    from .plan import ScalePlan

    if isinstance(plan, ScalePlan):
        return plan
    if plan is None or (isinstance(plan, str) and plan == "auto"):
        return ScalePlan.auto(model, X, task, hardware, y=y)
    if isinstance(plan, dict):
        return ScalePlan.auto(model, X, task, hardware, y=y, **plan)
    if callable(getattr(plan, "wrap", None)):
        return ScalePlan.auto(model, X, task, hardware, y=y, strategy="full", features="all",
                              classes="native", wrapper=plan)
    raise TypeError(f"plan must be 'auto', None, a dict, a ScalePlan or a strategy with "
                    f".wrap(); got {plan!r}")


class ScaledModel(BaseEstimator):
    """Wrap a model so it runs on tables of any size.

    Args:
        model: ``TabularPipeline``, ``TabTuneClassifier`` / ``TabTuneRegressor``,
            a registry name, an adapter / strategy, or a plain sklearn
            estimator. Fitted models may be used for prediction directly.
        plan: ``'auto'`` (default), a :class:`~tabtune.scale.ScalePlan`, a dict
            of :meth:`ScalePlan.auto` overrides, or a strategy object (anything
            with ``.wrap(adapter)``) applied on top of an automatic plan.
        task: ``'classification'`` / ``'regression'`` (inferred if omitted).
        hardware: A :class:`~tabtune.scale.Hardware` (detected if omitted).
        probe: A :class:`~tabtune.scale.MemoryProbe` for ``chunk_size='probe'``.

    Attributes (after fit):
        plan_: The resolved plan.
        adapter_: The strategy-wrapped adapter.
        chunk_size_: Query rows per forward pass.
        probe_: The :class:`~tabtune.scale.ProbeResult` when probed.
        cache_mode_: Native context cache that was enabled, or ``None``.
        classes_: Class labels (classification).
    """

    def __init__(self, model: Any, plan: Any = "auto", *, task: str | None = None,
                 hardware: Any = None, probe: Any = None) -> None:
        self.model = model
        self.plan = plan
        self.task = task
        self.hardware = hardware
        self.probe = probe

    # ------------------------------------------------------------ fitting
    def _task_for(self, y: pd.Series | None) -> str:
        if self.task is not None:
            return self.task
        from ._base import infer_task_type
        from .plan import _inspect

        task = _inspect(self.model).task
        if task is None and y is not None:
            task = infer_task_type(y)
        return task or "classification"

    def _base_adapter(self, task: str):
        from ..adapters.estimator import EstimatorAdapter, as_adapter

        model = self.model
        name = type(model).__name__
        if isinstance(model, str):
            return as_adapter(model, task_type=task)
        if name in ("TabTuneClassifier", "TabTuneRegressor"):
            return model._make_adapter()
        if name == "TabularPipeline":
            from ..adapters.context_view import ContextView

            return ContextView(model)
        if hasattr(model, "fit_context"):
            return model
        if isinstance(model, BaseEstimator):
            from sklearn.base import clone

            return EstimatorAdapter(clone(model), task_type=task)
        return as_adapter(model, task_type=task)

    @staticmethod
    def _place(base: Any, device: str) -> None:
        """Point an unfitted torch estimator at the planned device."""
        from .cache import native_estimator

        est = native_estimator(base)
        current = getattr(est, "device", None)
        if est is None or current is None or not isinstance(current, str):
            return
        target = torch_device_name(device)
        if current in ("auto",) or torch_device_name(current) == target:
            return
        if _is_fitted(est):
            move_to_device(est, target)
        else:
            est.device = target
        logger.info("[Scale] placed %s on %s", type(est).__name__, target)

    def fit(self, X, y) -> ScaledModel:
        """Plan, condition the model once on ``(X, y)`` and prepare execution."""
        Xd = to_pandas(X)
        ys = to_series(y)
        if len(Xd) != len(ys):
            raise ValueError(f"X has {len(Xd)} rows but y has {len(ys)}")
        if len(Xd) == 0:
            raise ValueError("cannot fit on an empty dataset")
        task = self._task_for(ys)
        plan = resolve_plan(self.plan, self.model, Xd, task, y=ys, hardware=self.hardware)
        base = self._base_adapter(task)
        self.cache_mode_ = None
        if plan.context_cache:
            from .cache import enable_context_cache

            self.cache_mode_ = enable_context_cache(base)
        self._place(base, plan.devices[0])
        adapter = plan.build(base)
        t0 = time.perf_counter()
        adapter.fit_context(Xd, ys)
        self.fit_seconds_ = time.perf_counter() - t0
        self.plan_ = plan
        self.adapter_ = adapter
        self.task_type_ = task
        self.columns_ = [str(c) for c in Xd.columns]
        self.n_features_in_ = Xd.shape[1]
        self.classes_ = (np.asarray(adapter.classes_) if task == "classification"
                         and getattr(adapter, "classes_", None) is not None else None)
        if task == "classification" and self.classes_ is None:
            self.classes_ = np.asarray(sorted(pd.unique(ys)))
        logger.info("[Scale] fitted %s with %s in %.2fs", plan.model, plan.strategy,
                    self.fit_seconds_)
        self._setup(Xd)
        return self

    fit_context = fit

    def _setup(self, X: pd.DataFrame | None) -> None:
        from .parallel import make_replicas

        self.probe_ = None
        self.throughput_ = None
        self.precision_check_ = None
        # checked on the first query rows (rows inside the context understate the gap)
        self._precision_pending = bool(self.plan_.precision_check
                                       and self.plan_.precision != "fp32"
                                       and self._torch_model())
        if self.plan_.precision_check:
            experimental_notice("precision_check",
                                "low precision is compared with fp32 on the first query rows")
        if self.plan_.chunk_size == "probe-time":
            experimental_notice("chunk_size='probe-time'", "a timing probe picks the query "
                                "chunk; it changes retrieval / router predictions")
        plan = self.plan_
        chunk = plan.chunk_size
        if chunk in ("probe", "probe-time"):
            chunk = self._probe_chunk(X) if X is not None and len(X) else None
        self.chunk_size_ = int(chunk) if chunk is not None else None
        self._build_executors(make_replicas)

    def _build_executors(self, make_replicas=None) -> None:
        if make_replicas is None:
            from .parallel import make_replicas
        plan = self.plan_
        torch_model = self._torch_model()
        devices = plan.devices
        replicas = make_replicas(self.adapter_, devices) if len(devices) > 1 else [self.adapter_]
        chunk = self.chunk_size_ or 4096
        self._executors = [_Executor(r, d, plan.precision, chunk, plan.oom, torch_model,
                                     lower_precision=not plan.precision_check)
                           for r, d in zip(replicas, devices, strict=True)]

    def _torch_model(self) -> bool:
        from .plan import _inspect

        return _inspect(self.model).torch

    def _check_precision(self, Xq: pd.DataFrame) -> None:
        """Probe the planned low precision against fp32 on query rows; fp32 on disagreement."""
        from .precision import PROBE_ROWS, compare_precisions

        self._precision_pending = False
        plan = self.plan_
        Xq = Xq.iloc[:PROBE_ROWS].reset_index(drop=True)
        device = self._executors[0].device
        method = "predict_proba" if self.task_type_ == "classification" else "predict"
        if not hasattr(self.adapter_, method):
            return

        def at(precision):
            def fn(chunk):
                with _autocast(device, precision):
                    return getattr(self.adapter_, method)(chunk)
            return fn

        try:
            check = compare_precisions(at("fp32"), at(plan.precision), Xq, task=self.task_type_,
                                       precision=plan.precision)
        except Exception as exc:
            if is_oom_error(exc):
                logger.warning("[Scale] precision probe ran out of memory; keeping %s unchecked",
                               plan.precision)
                return
            from .precision import PrecisionCheck

            check = PrecisionCheck(plan.precision, self.task_type_, len(Xq), float("inf"), None,
                                   None, False, f"{plan.precision} forward pass failed: "
                                   f"{type(exc).__name__}: {str(exc)[:80]}")
        self.precision_check_ = check
        if check.ok:
            logger.info("[Scale] precision probe: %s accepted (%s)", plan.precision, check.reason)
            self.plan_ = plan.replace(reasons=plan.reasons + (
                ("precision", f"probe on {check.rows} rows: {check.reason}"),))
            return
        logger.warning("[Scale] precision probe refused %s (%s); using fp32", plan.precision,
                       check.reason)
        self.plan_ = plan.replace(precision="fp32", reasons=plan.reasons + (
            ("precision", f"{plan.precision} refused by the probe on {check.rows} rows "
                          f"({check.reason}): fp32"),))
        for e in self._executors:
            e.set_precision("fp32")

    def _time_chunk(self, fn, X: pd.DataFrame, chunk: int) -> int:
        """Timing probe after the memory probe (``chunk_size='probe-time'``)."""
        from .memory import probe_throughput, throughput_candidates

        top = int(min(chunk, _TIME_PROBE_ROWS))
        sizes = throughput_candidates(top)
        if len(sizes) < 2:
            return top
        Xq = X if len(X) >= top else X.sample(top, replace=True, random_state=0)
        Xq = Xq.iloc[:top].reset_index(drop=True)
        try:
            result = probe_throughput(fn, Xq, sizes)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            logger.warning("[Scale] throughput probe ran out of memory; keeping chunk %d", chunk)
            return chunk
        self.throughput_ = result
        # always a timed size: the untimed memory chunk above the probe is never returned
        return int(result.chosen)

    def _probe_chunk(self, X: pd.DataFrame) -> int:
        from .memory import MemoryProbe, probe_key

        plan = self.plan_
        probe = self.probe or MemoryProbe(safety=plan.safety)
        s2 = probe.sizes[-1]
        if getattr(self, "columns_", None):
            X = self._query(X)
        Xq = X if len(X) >= s2 else X.sample(s2, replace=True, random_state=0)
        Xq = Xq.iloc[:s2].reset_index(drop=True)
        device = plan.devices[0]
        method = "predict_proba" if self.task_type_ == "classification" else "predict"
        if not hasattr(self.adapter_, method):
            method = "predict"
        key = probe_key(f"{plan.model}/{plan.strategy}/{plan.features}", plan.context_rows,
                        plan.n_features, device, plan.precision)

        def fn(chunk):
            with _autocast(device, plan.precision):
                return getattr(self.adapter_, method)(chunk)

        try:
            result = probe.probe(fn, Xq, device=device, key=key)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            logger.warning("[Scale] memory probe itself ran out of memory; using chunk %d",
                           probe.min_chunk)
            return probe.min_chunk
        self.probe_ = result
        available = None
        if device_kind(device) == "cpu" and len(plan.devices) > 1:
            from .hardware import available_memory

            free = available_memory(device)
            available = None if free is None else free // len(plan.devices)
        chunk = probe.chunk_size(result, device, available)
        if plan.chunk_size == "probe-time":
            chunk = self._time_chunk(fn, X, chunk)
        return chunk

    # ------------------------------------------------------------ prediction
    def _ready(self, X: pd.DataFrame | None = None) -> None:
        if hasattr(self, "adapter_") and getattr(self, "_executors", None):
            return
        if hasattr(self, "adapter_"):  # unpickled: rebuild the replicas
            self._build_executors()
            return
        if not _is_fitted(self.model):
            from sklearn.exceptions import NotFittedError

            raise NotFittedError("call fit() first, or wrap an already fitted model")
        task = self._task_for(None)
        self.task_type_ = task
        cols = _columns_of(self.model)
        shape = (None, len(cols) if cols else (X.shape[1] if X is not None else None))
        self.plan_ = resolve_plan(self.plan, self.model, shape, task, hardware=self.hardware)
        self.adapter_ = _FittedPredictor(self.model)
        self.cache_mode_ = None
        if self.plan_.context_cache:
            from .cache import enable_fitted_context_cache

            self.cache_mode_ = enable_fitted_context_cache(self.model)
        self.columns_ = cols
        self.n_features_in_ = shape[1]
        self.classes_ = getattr(self.adapter_, "classes_", None)
        self._setup(X)

    def _query(self, X) -> pd.DataFrame:
        Xd = to_pandas(X, self.columns_)
        if self.columns_:
            missing = [c for c in self.columns_ if c not in Xd.columns]
            if missing:
                if Xd.shape[1] == len(self.columns_):
                    Xd = Xd.set_axis(self.columns_, axis=1)
                else:
                    raise ValueError(f"query is missing column(s) {missing[:5]}")
            Xd = Xd[self.columns_]
        return Xd.reset_index(drop=True)

    def _run(self, method: str, X) -> np.ndarray:
        if not hasattr(self, "adapter_"):
            self._ready(to_pandas(X))
        else:
            self._ready()
        Xd = self._query(X)
        if getattr(self, "_precision_pending", False) and len(Xd):
            self._check_precision(Xd)
        if len(self._executors) > 1 and len(Xd) >= len(self._executors):
            from .parallel import sharded_predict

            fns = [lambda part, e=e: e.run(method, part) for e in self._executors]
            return np.asarray(sharded_predict(fns, Xd))
        return np.asarray(self._executors[0].run(method, Xd))

    def predict(self, X) -> np.ndarray:
        """Labels (classification) or values (regression), chunked and OOM-safe."""
        out = self._run("predict", X)
        return out.astype(float).ravel() if self.task_type_ == "regression" else out

    def predict_proba(self, X) -> np.ndarray:
        """``(n, K)`` class probabilities; columns follow :attr:`classes_`."""
        if getattr(self, "task_type_", self._task_for(None)) != "classification":
            raise AttributeError("predict_proba is only available for classification")
        return np.asarray(self._run("predict_proba", X), dtype=float)

    def predict_stream(self, source: Any, output: Any = None, *, method: str | None = None,
                       batch_rows: int | None = None, keep_columns=(), log_every: float = 5.0,
                       progress=None, prefetch: int = 2):
        """Predict a CSV / Parquet file or an iterable of frames batch by batch.

        Args:
            source: Path (``.csv``, ``.parquet``), DataFrame or iterable of frames.
            output: Output path (``.csv`` / ``.parquet``), an open text stream,
                or ``None`` to collect predictions in ``report.predictions``.
            method: ``'predict'`` (default) or ``'predict_proba'``.
            batch_rows: Rows read per batch (default ``max(100_000, chunk x devices)``).
            keep_columns: Source columns copied next to the predictions.
            log_every: Seconds between throughput / ETA log lines.
            progress: Optional ``(rows_done, total, rows_per_s)`` callback.
            prefetch: Batches read ahead and written behind by the reader and
                writer threads (``0``: sequential); see :mod:`tabtune.scale.stream`.

        Returns:
            A :class:`~tabtune.scale.StreamReport`.
        """
        from .stream import iter_frames, predict_stream

        if not hasattr(self, "adapter_"):
            first = next(iter_frames(source, 1024), None) if isinstance(source, (str, pd.DataFrame)) \
                or hasattr(source, "__fspath__") else None
            self._ready(first)
        else:
            self._ready()
        method = method or "predict"
        chunk = self.chunk_size_ or 4096
        batch = batch_rows or max(100_000, chunk * len(self._executors))
        return predict_stream(self, source, output, method=method, batch_rows=batch,
                              columns=self.columns_, keep_columns=keep_columns,
                              classes=self.classes_, log_every=log_every, progress=progress,
                              prefetch=prefetch)

    def score(self, X, y) -> float:
        """Accuracy (classification) or R^2 (regression)."""
        from sklearn.metrics import accuracy_score, r2_score

        pred = self.predict(X)
        if self.task_type_ == "classification":
            return float(accuracy_score(np.asarray(to_series(y)), pred))
        return float(r2_score(np.asarray(to_series(y), dtype=float), pred))

    # ------------------------------------------------------------ adapter protocol
    @property
    def capabilities(self):
        from ..adapters.protocol import AdapterCapabilities

        adapter = getattr(self, "adapter_", None)
        caps = getattr(adapter, "capabilities", None)
        if caps is None:
            return AdapterCapabilities(task_type=getattr(self, "task_type_", "classification"),
                                       extra={"scaled": True})
        extra = dict(caps.extra)
        extra["scaled"] = True
        return AdapterCapabilities(task_type=caps.task_type, cheap_context_swap=False,
                                   max_rows=None, max_features=None, max_classes=None,
                                   native_nan=caps.native_nan, extra=extra)

    def spawn(self) -> ScaledModel:
        model = self.model.spawn() if hasattr(self.model, "spawn") else self.model
        return ScaledModel(model, self.plan, task=self.task, hardware=self.hardware,
                           probe=self.probe)

    def summary(self) -> dict[str, Any]:
        """What the engine decided and measured (after fit or the first predict)."""
        out: dict[str, Any] = {"plan": self.plan_.to_dict() if hasattr(self, "plan_") else None}
        for attr in ("chunk_size_", "cache_mode_", "fit_seconds_"):
            out[attr.rstrip("_")] = getattr(self, attr, None)
        probe = getattr(self, "probe_", None)
        out["probe"] = probe.describe() if probe is not None else None
        timing = getattr(self, "throughput_", None)
        out["throughput"] = timing.describe() if timing is not None else None
        check = getattr(self, "precision_check_", None)
        out["precision_check"] = check.to_dict() if check is not None else None
        out["devices"] = [e.device for e in getattr(self, "_executors", [])]
        return out

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_executors", None)  # replicas are rebuilt on first use
        return state
