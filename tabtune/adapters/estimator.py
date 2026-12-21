"""Adapters for plain scikit-learn estimators and the ``as_adapter`` dispatcher."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._align import align_proba
from ._frames import to_pandas, to_series
from .protocol import AdapterCapabilities, TabularAdapter

__all__ = ["EstimatorAdapter", "as_adapter"]


def _infer_task(estimator) -> str:
    kind = getattr(estimator, "_estimator_type", None)
    if kind is None:
        try:
            from sklearn.base import is_classifier

            kind = "classifier" if is_classifier(estimator) else None
        except Exception:  # pragma: no cover
            kind = None
    if kind == "classifier" or hasattr(estimator, "predict_proba"):
        return "classification"
    return "regression"


class EstimatorAdapter:
    """Wrap any scikit-learn estimator as a :class:`TabularAdapter`.

    ``fit_context`` clones the template estimator and fits the clone, so the
    template is never mutated. A ``KNeighborsClassifier`` behaves exactly like
    an in-context learner (fit stores the data), which makes it the fastest
    stand-in for tests.

    Args:
        estimator: Unfitted (or fitted) sklearn estimator used as a template.
        task_type: Overrides the inferred task.
        classes: Full label set; inferred from the first context otherwise.
        feature_names: Column names used when numpy input arrives.
    """

    def __init__(self, estimator, task_type: str | None = None,
                 classes: Sequence | None = None,
                 feature_names: Sequence[str] | None = None) -> None:
        self.estimator = estimator
        self.task_type = task_type or _infer_task(estimator)
        self.classes_ = np.asarray(classes) if classes is not None else None
        self._columns = list(feature_names) if feature_names is not None else None
        self._fitted = None
        self._full_columns: list[str] | None = None
        if hasattr(estimator, "classes_") and self.classes_ is None and self.task_type == "classification":
            self.classes_ = np.asarray(estimator.classes_)
            self._fitted = estimator

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(task_type=self.task_type, cheap_context_swap=True,
                                   cheap_feature_subset=True,
                                   extra={"estimator": type(self.estimator).__name__})

    def fit_context(self, X, y) -> EstimatorAdapter:
        from sklearn.base import clone

        X = to_pandas(X, self._columns)
        y = to_series(y)
        if self._columns is None:
            self._columns = list(X.columns)
        if self.task_type == "classification" and self.classes_ is None:
            self.classes_ = np.asarray(sorted(pd.unique(y), key=lambda v: (str(type(v)), v)))
        try:
            est = clone(self.estimator)
        except Exception:
            import copy

            est = copy.deepcopy(self.estimator)
        est.fit(X, y)
        self._fitted = est
        return self

    fit = fit_context

    def _check(self):
        if self._fitted is None:
            raise RuntimeError("call fit_context() before predicting")
        return self._fitted

    def predict_proba(self, X) -> np.ndarray:
        est = self._check()
        X = to_pandas(X, self._columns)
        proba = est.predict_proba(X)
        return align_proba(proba, list(est.classes_), self.classes_)

    def predict(self, X) -> np.ndarray:
        est = self._check()
        X = to_pandas(X, self._columns)
        if self.task_type == "classification" and hasattr(est, "predict_proba"):
            return np.asarray(self.classes_)[np.argmax(self.predict_proba(X), axis=1)]
        out = est.predict(X)
        return np.asarray(out, dtype=float) if self.task_type == "regression" else np.asarray(out)

    def project(self, columns: Sequence[str]) -> EstimatorAdapter:
        return _ProjectedEstimator(self, list(columns))

    def spawn(self) -> EstimatorAdapter:
        return EstimatorAdapter(self.estimator, self.task_type, self.classes_, self._columns)

    def __repr__(self) -> str:
        return f"EstimatorAdapter({type(self.estimator).__name__}, task={self.task_type!r})"


class _ProjectedEstimator(EstimatorAdapter):
    def __init__(self, parent: EstimatorAdapter, columns: list[str]) -> None:
        super().__init__(parent.estimator, parent.task_type, parent.classes_)
        self.columns = columns

    def fit_context(self, X, y):
        return super().fit_context(to_pandas(X)[self.columns], y)

    fit = fit_context

    def predict_proba(self, X):
        return super().predict_proba(to_pandas(X)[self.columns])

    def predict(self, X):
        return super().predict(to_pandas(X)[self.columns])


def as_adapter(obj: Any, *, task_type: str | None = None, **kwargs) -> TabularAdapter:
    """Return a :class:`TabularAdapter` for ``obj``.

    * an object already implementing the protocol is returned unchanged;
    * a ``TabularPipeline`` becomes a :class:`~tabtune.adapters.ContextView`;
    * a ``TabTuneClassifier`` / ``TabTuneRegressor`` yields its adapter
      (fitted or freshly created);
    * a registry or plugin name (``str``) goes through
      :func:`tabtune.adapters.create`;
    * any other sklearn-like estimator becomes an :class:`EstimatorAdapter`.
    """
    if obj is None:
        raise TypeError("as_adapter() needs a model, got None")
    if isinstance(obj, str):
        from .plugins import create

        return create(obj, task_type=task_type or "classification", **kwargs)
    adapter = getattr(obj, "adapter_", None)
    if adapter is not None:
        return adapter
    if type(obj).__name__ in ("TabTuneClassifier", "TabTuneRegressor"):
        return obj._make_adapter()
    if type(obj).__name__ == "TabularPipeline":
        from .context_view import ContextView

        return ContextView(obj, **kwargs)
    if hasattr(obj, "fit_context") and hasattr(obj, "predict"):
        return obj
    if hasattr(obj, "fit") and hasattr(obj, "predict"):
        return EstimatorAdapter(obj, task_type=task_type, **kwargs)
    raise TypeError(f"cannot adapt object of type {type(obj).__name__}")
