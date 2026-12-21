"""``ContextView``: cheap context swaps over any ``TabularPipeline``.

In-context learners "train" by storing a context. Many model-agnostic
algorithms (Shapley by recontextualisation, retrieval contexts, bagging,
leave-one-out data valuation, imputation chains ...) need to *re-condition*
a model on a different context thousands of times. Re-running
``TabularPipeline.fit`` each time would reload weights and refit
preprocessing. ``ContextView`` swaps the context in the cheapest way the
wrapped model allows (see :mod:`tabtune.adapters._groups`) and falls back to
a full refit only when that is provably safe.

Example::

    pipe = TabularPipeline("TabICLv2").fit(X_train, y_train)
    view = ContextView(pipe)
    view.fit_context(X_train.iloc[:200], y_train.iloc[:200])
    proba = view.predict_proba(X_test)        # columns follow view.classes_
    view.restore()                            # back to the original context

Side effects: for the ``raw`` group the pipeline is never mutated (a shallow
copy of the estimator holds the new context). For ``mitra``/``processed``
the pipeline is mutated in place; call :meth:`restore` (or use the view as a
context manager) to put the original context back.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._align import align_proba
from ._frames import to_pandas, to_series
from ._groups import TABPFN, VERIFIED_GROUPS, _classes, resolve_swap_group
from .protocol import AdapterCapabilities, ContextSwapError

__all__ = ["ContextView", "pipeline_config"]

logger = logging.getLogger(__name__)

_SAMPLING_KEYS = (
    "context_sampling_strategy", "context_resampling_strategy", "context_size",
    "sampling_context_size", "strat_set", "hybrid_ratio", "sampling_seed",
    "allow_replacement", "kmeans_centers", "min_pos", "oversample_weight",
    "class_balance", "context_prior_correction", "context_decision",
)


def pipeline_config(pipe) -> dict[str, Any]:
    """Constructor kwargs that rebuild an equivalent, *unfitted* pipeline.

    Context-sampling keys are dropped so a rebuilt pipeline conditions on
    exactly the context it is given.
    """
    proc = {k: v for k, v in dict(getattr(pipe, "processor_params", {}) or {}).items()
            if k not in _SAMPLING_KEYS}
    tuning = dict(getattr(pipe, "tuning_params", {}) or {})
    return {
        "model_name": pipe.model_name,
        "task_type": pipe.task_type,
        "tuning_strategy": pipe.tuning_strategy,
        "tuning_params": tuning,
        "processor_params": proc,
        "model_params": dict(getattr(pipe, "model_params", {}) or {}),
        "model_checkpoint_path": getattr(pipe, "model_checkpoint_path", None),
        "finetune_mode": getattr(pipe, "finetune_mode", None),
        "envelope_mode": getattr(pipe, "envelope_mode", "warn"),
        "license_mode": getattr(pipe, "license_mode", "research"),
        "validate": getattr(pipe, "validate", True),
    }


def _fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    from ..caching import fingerprint_data

    return f"{fingerprint_data(X)}|{fingerprint_data(y.to_frame())}"


def _refit_raw(model, X, y):
    """``model.fit(X, y)`` without reloading a checkpoint (instance shadowing)."""
    if getattr(model, "model_", None) is not None and hasattr(model, "_load_model"):
        model._load_model = lambda: None
        try:
            return model.fit(X, y)
        finally:
            del model._load_model
    return model.fit(X, y)


class ContextView:
    """Adapter over a ``TabularPipeline`` with cheap context swapping.

    Args:
        pipeline: A ``TabularPipeline`` (fitted or not). An unfitted pipeline
            is fitted by the first :meth:`fit_context` call.
        mode: ``'auto'`` (cheap swap for groups proven by tests, otherwise a
            safe refit), ``'cheap'`` (force the group's cheap swap, raise if
            none exists) or ``'refit'`` (always rebuild a fresh pipeline,
            re-fine-tuning if the pipeline was fine-tuned).
        pipeline_factory: Zero-argument callable returning a fresh unfitted
            pipeline. Defaults to rebuilding from :func:`pipeline_config`.
        verify: After construction, check that swapping in the original
            context reproduces the pipeline's own predictions; downgrade to
            ``refit`` if not.
    """

    def __init__(
        self,
        pipeline,
        *,
        mode: str = "auto",
        pipeline_factory: Callable[[], Any] | None = None,
        verify: bool = False,
    ) -> None:
        if mode not in ("auto", "cheap", "refit"):
            raise ValueError("mode must be 'auto', 'cheap' or 'refit'")
        self.pipeline = pipeline
        self._original_pipeline = pipeline
        self.mode = mode
        self.pipeline_factory = pipeline_factory
        self.verify = verify
        self.task_type = getattr(pipeline, "task_type", "classification")
        self._active_model = None  # raw group: shallow copy holding the context
        self._columns: list[str] | None = None
        self._fp: str | None = None
        self.classes_: np.ndarray | None = None
        self.group = resolve_swap_group(pipeline)
        self._orig_X = None
        self._orig_y = None
        if getattr(pipeline, "_is_fitted", False):
            self._capture_original()
            if verify:
                self._verify()

    # ------------------------------------------------------------------ setup
    def _capture_original(self) -> None:
        pipe = self.pipeline
        self.group = resolve_swap_group(pipe)
        X = getattr(pipe, "X_context_train_", None)
        y = getattr(pipe, "y_context_train_", None)
        if X is None:
            X, y = getattr(pipe, "X_raw_train", None), getattr(pipe, "y_raw_train", None)
        self._orig_X, self._orig_y = X, y
        if X is not None:
            self._columns = [c for c in X.columns]
            self._fp = _fingerprint(X, to_series(y))
        if self.task_type == "classification":
            labels = pipe._get_model_class_labels()
            if labels is None and y is not None:
                labels = sorted(pd.unique(to_series(y)))
            self.classes_ = np.asarray(labels) if labels is not None else None

    @property
    def effective_group(self) -> str:
        if self.mode == "refit":
            return "refit"
        if self.mode == "cheap":
            return self.group
        return self.group if self.group in VERIFIED_GROUPS else "refit"

    def _verify(self) -> None:
        X = self._orig_X
        if X is None or len(X) == 0:
            return
        probe = X.head(min(16, len(X)))
        try:
            if self.task_type == "classification":
                ref = align_proba(self.pipeline.predict_proba(probe),
                                  self.pipeline._get_model_class_labels(), self.classes_)
                self._swap(X, to_series(self._orig_y), force=True)
                got = self.predict_proba(probe)
            else:
                ref = np.asarray(self.pipeline.predict(probe), dtype=float)
                self._swap(X, to_series(self._orig_y), force=True)
                got = np.asarray(self.predict(probe), dtype=float)
            ok = np.allclose(ref, got, atol=1e-5)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[ContextView] verification raised %r; using refit", exc)
            ok = False
        if not ok:
            logger.warning("[ContextView] cheap swap for group %r did not reproduce the "
                           "pipeline's predictions; falling back to refit", self.group)
            self.group = "refit"
            self._active_model = None
            self.restore()

    # --------------------------------------------------------------- protocol
    @property
    def capabilities(self) -> AdapterCapabilities:
        spec = getattr(self.pipeline, "spec", None)
        env = getattr(spec, "envelope", None)
        g = self.effective_group
        return AdapterCapabilities(
            task_type=self.task_type,
            cheap_context_swap=g != "refit",
            cheap_feature_subset=g == "raw",
            differentiable=g in ("mitra",),
            has_embeddings=isinstance(getattr(self.pipeline, "model", None), _classes(TABPFN)),
            max_rows=getattr(env, "max_rows", None),
            max_features=getattr(env, "max_features", None),
            max_classes=getattr(env, "max_classes", None),
            native_nan=bool(getattr(env, "native_nan", False)),
            extra={"group": g, "model_name": getattr(self.pipeline, "model_name", None)},
        )

    def fit_context(self, X, y) -> ContextView:
        """Condition the wrapped model on ``(X, y)`` as cheaply as possible."""
        X = to_pandas(X, self._columns)
        y = to_series(y)
        if not getattr(self.pipeline, "_is_fitted", False):
            self.pipeline.fit(X, y)
            self._capture_original()
            if self.verify:
                self._verify()
            return self
        self._swap(X, y)
        return self

    fit = fit_context

    def _swap(self, X: pd.DataFrame, y: pd.Series, force: bool = False) -> None:
        fp = _fingerprint(X, y)
        if not force and fp == self._fp:
            return
        if self._columns is not None and list(X.columns) != self._columns:
            raise ValueError("fit_context columns differ from the original context; "
                             "use project(columns) for a feature subset")
        g = self.effective_group
        pipe = self.pipeline
        if g == "raw":
            model = copy.copy(self._original_pipeline.model)
            _refit_raw(model, X, y)
            self._active_model = model
        elif g == "mitra":
            Xp, yp = self._transform_xy(X, y)
            pipe.X_train_processed_, pipe.y_train_processed_ = Xp, yp
            self._bump(X, y)
        elif g == "processed":
            Xp = pipe.processor.transform(X)
            model = pipe.model
            if isinstance(model, _classes(TABPFN)):
                from ..TuningManager.tuning import _refit_keeping_weights

                yp = np.asarray(y)
                _refit_keeping_weights(model, Xp, yp)
            else:
                enc = getattr(getattr(pipe.processor, "custom_preprocessor_", None),
                              "label_encoder_", None)
                yp = enc.transform(y) if enc is not None else np.asarray(y)
                model.fit(Xp, yp)
            pipe.X_train_processed_, pipe.y_train_processed_ = Xp, yp
            self._bump(X, y)
        else:
            self._refit(X, y)
        self._fp = fp

    def _transform_xy(self, X, y):
        pipe = self.pipeline
        res = pipe.processor.transform(X, y)
        if isinstance(res, tuple):
            Xp, yp = res
        else:
            Xp = res
            yp = pipe.processor.custom_preprocessor_.label_encoder_.transform(y)
        return np.asarray(Xp), np.asarray(yp)

    def _bump(self, X, y) -> None:
        pipe = self.pipeline
        pipe._fit_counter = getattr(pipe, "_fit_counter", 0) + 1
        pipe.X_context_train_, pipe.y_context_train_ = X.copy(), y.copy()

    def _new_pipeline(self):
        if self.pipeline_factory is not None:
            return self.pipeline_factory()
        from ..TabularPipeline.pipeline import TabularPipeline

        return TabularPipeline(**pipeline_config(self._original_pipeline))

    def _refit(self, X, y) -> None:
        if self.mode != "refit" and getattr(self._original_pipeline, "tuning_strategy",
                                            "inference") != "inference":
            raise ContextSwapError(
                f"{self._original_pipeline.model_name!r} was fine-tuned "
                f"(tuning_strategy={self._original_pipeline.tuning_strategy!r}) and has no "
                "verified cheap context swap; pass mode='refit' to re-fine-tune on each "
                "new context, or mode='cheap' to force the experimental swap."
            )
        fresh = self._new_pipeline()
        fresh.fit(X, y)
        self.pipeline = fresh

    def restore(self) -> None:
        """Return to the context the pipeline was originally fitted on."""
        self._active_model = None
        if self.pipeline is not self._original_pipeline:
            self.pipeline = self._original_pipeline
        elif self.effective_group in ("mitra", "processed") and self._orig_X is not None:
            self._swap(self._orig_X, to_series(self._orig_y), force=True)
        if self._orig_X is not None:
            self._fp = _fingerprint(self._orig_X, to_series(self._orig_y))

    def __enter__(self) -> ContextView:
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

    def spawn(self) -> ContextView:
        """An independent view over the same original pipeline.

        A fitted pipeline is shared (swaps never mutate it for the ``raw``
        group). An unfitted pipeline would be fitted in place by whichever
        view conditions first, so each spawn then gets its own unfitted
        pipeline (from ``pipeline_factory`` or the captured configuration).
        """
        pipe = self._original_pipeline
        if not getattr(pipe, "_is_fitted", False):
            pipe = self._new_pipeline()
        return ContextView(pipe, mode=self.mode, pipeline_factory=self.pipeline_factory)

    # ------------------------------------------------------------- prediction
    def _query(self, X) -> pd.DataFrame:
        return to_pandas(X, self._columns)

    def predict_proba(self, X) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("predict_proba is only available for classification")
        X = self._query(X)
        if self._active_model is not None:
            m = self._active_model
            return align_proba(m.predict_proba(X), list(m.classes_), self.classes_)
        pipe = self.pipeline
        proba = pipe.predict_proba(X)
        labels = pipe._get_model_class_labels()
        if labels is None or self.classes_ is None:
            return np.asarray(proba, dtype=float)
        return align_proba(proba, labels, self.classes_)

    def predict(self, X) -> np.ndarray:
        X = self._query(X)
        if self.task_type == "classification":
            proba = self.predict_proba(X)
            return np.asarray(self.classes_)[np.argmax(proba, axis=1)]
        if self._active_model is not None:
            return np.asarray(self._active_model.predict(X), dtype=float)
        return np.asarray(self.pipeline.predict(X), dtype=float)

    def predict_quantiles(self, X, quantiles: Sequence[float] | None = None) -> dict:
        """Regression quantiles from the active (possibly swapped) context.

        Same contract as ``TabularPipeline.predict_quantiles``: a dict from
        quantile level to an ``(n,)`` array. After a cheap swap of the ``raw``
        group the swapped estimator answers, not the pipeline's original
        context.
        """
        if self.task_type != "regression":
            raise ValueError("predict_quantiles() is only available for regression tasks.")
        X = self._query(X)
        q = None if quantiles is None else list(quantiles)
        if self._active_model is not None:
            pipe = copy.copy(self._original_pipeline)
            pipe.model = self._active_model
            return pipe.predict_quantiles(X, q)
        return self.pipeline.predict_quantiles(X, q)

    # ------------------------------------------------------------ projection
    def project(self, columns: Sequence[str]) -> _ProjectedView:
        """A view restricted to ``columns`` (feature-subset refits)."""
        return _ProjectedView(self, list(columns))

    def __repr__(self) -> str:
        return (f"ContextView(model={getattr(self.pipeline, 'model_name', '?')!r}, "
                f"group={self.effective_group!r}, mode={self.mode!r})")


class _ProjectedView:
    """Feature-subset view: ``fit_context`` / ``predict*`` on ``columns`` only.

    For the ``raw`` group the estimator is refitted directly on the subset (a
    shallow copy, the pipeline's preprocessing is bypassed). Other groups build
    a fresh pipeline on the subset columns.
    """

    def __init__(self, parent: ContextView, columns: list[str]) -> None:
        self.parent = parent
        self.columns = columns
        self.task_type = parent.task_type
        self.classes_ = parent.classes_
        self._model = None
        self._pipe = None

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self.parent.capabilities

    def fit_context(self, X, y) -> _ProjectedView:
        X = to_pandas(X)[self.columns]
        y = to_series(y)
        p = self.parent
        if p.effective_group == "raw":
            model = copy.copy(p._original_pipeline.model)
            _refit_raw(model, X, y)
            self._model = model
        else:
            if p.mode != "refit" and getattr(p._original_pipeline, "tuning_strategy",
                                             "inference") != "inference":
                raise ContextSwapError("feature-subset refits of a fine-tuned pipeline need "
                                       "mode='refit'")
            fresh = p._new_pipeline()
            fresh.fit(X, y)
            self._pipe = fresh
        return self

    fit = fit_context

    def predict_proba(self, X) -> np.ndarray:
        X = to_pandas(X)[self.columns]
        if self._model is not None:
            return align_proba(self._model.predict_proba(X), list(self._model.classes_),
                               self.classes_)
        proba = self._pipe.predict_proba(X)
        return align_proba(proba, self._pipe._get_model_class_labels(), self.classes_)

    def predict(self, X) -> np.ndarray:
        if self.task_type == "classification":
            return np.asarray(self.classes_)[np.argmax(self.predict_proba(X), axis=1)]
        X = to_pandas(X)[self.columns]
        target = self._model if self._model is not None else self._pipe
        return np.asarray(target.predict(X), dtype=float)
