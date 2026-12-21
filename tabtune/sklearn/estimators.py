"""``TabTuneClassifier`` and ``TabTuneRegressor``."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from ..adapters._frames import column_names, to_pandas, to_series

__all__ = ["TabTuneClassifier", "TabTuneRegressor"]


def _validate_X(X):
    """sklearn-style input checks that still allow mixed-type DataFrames."""
    import scipy.sparse as sp

    if sp.issparse(X):
        raise TypeError("Sparse data was passed to a TabTune estimator, but sparse input is "
                        "not supported; convert it with X.toarray() first.")
    if isinstance(X, (np.ndarray, list, tuple)):
        from sklearn.utils import check_array

        arr = np.asarray(X)
        check_array(arr, accept_sparse=False, dtype=None, ensure_all_finite=False,
                    ensure_min_samples=1, ensure_min_features=1)
        return
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) == 2 and shape[1] == 0:
        raise ValueError(f"0 feature(s) (shape={tuple(shape)}) while a minimum of 1 is required.")


class _TabTuneBase(BaseEstimator):
    """Shared implementation. Constructor arguments are stored verbatim (clone-safe).

    ``scale`` turns on the Scale Engine (:mod:`tabtune.scale`): ``None``
    (default) runs the model as is; ``'auto'`` plans context strategy, feature
    handling, chunking, precision and devices from the model's envelope and
    the training shape; a :class:`~tabtune.scale.ScalePlan` pins the plan; a
    dict passes overrides to :meth:`ScalePlan.auto` (e.g.
    ``{"strategy": "retrieval", "k": 256}``); a strategy object with
    ``.wrap(adapter)`` (``RetrievalContext(k=64)``, ``ECOCClassifier()``) is
    applied on top of an automatic plan.
    """

    _task_type = "classification"

    def __init__(
        self,
        model: Any = "TabICLv2",
        tuning_strategy: str = "inference",
        tuning_params: dict | None = None,
        processor_params: dict | None = None,
        model_params: dict | None = None,
        model_checkpoint_path: str | None = None,
        finetune_mode: str | None = None,
        cache: Any = None,
        envelope_mode: str = "warn",
        license_mode: str = "research",
        validate: bool = True,
        scale: Any = None,
    ) -> None:
        self.model = model
        self.tuning_strategy = tuning_strategy
        self.tuning_params = tuning_params
        self.processor_params = processor_params
        self.model_params = model_params
        self.model_checkpoint_path = model_checkpoint_path
        self.finetune_mode = finetune_mode
        self.cache = cache
        self.envelope_mode = envelope_mode
        self.license_mode = license_mode
        self.validate = validate
        self.scale = scale

    # ---------------------------------------------------------------- build
    def _make_adapter(self):
        """Create a fresh, unfitted adapter for ``self.model``."""
        from ..adapters.estimator import EstimatorAdapter
        from ..adapters.plugins import create

        model = self.model
        if isinstance(model, str):
            kwargs = dict(
                tuning_strategy=self.tuning_strategy,
                tuning_params=dict(self.tuning_params or {}),
                processor_params=dict(self.processor_params or {}),
                model_params=dict(self.model_params or {}),
                model_checkpoint_path=self.model_checkpoint_path,
                finetune_mode=self.finetune_mode,
                cache=self.cache,
                envelope_mode=self.envelope_mode,
                license_mode=self.license_mode,
                validate=self.validate,
            )
            from ..adapters.plugins import get_plugin

            if get_plugin(model) is not None:
                adapter = create(model, task_type=self._task_type,
                                 model_params=dict(self.model_params or {}))
            else:
                adapter = create(model, task_type=self._task_type, **kwargs)
        elif hasattr(model, "fit_context"):
            adapter = model.spawn() if hasattr(model, "spawn") else model
        elif isinstance(model, BaseEstimator) or hasattr(model, "fit"):
            adapter = EstimatorAdapter(clone(model) if isinstance(model, BaseEstimator) else model,
                                       task_type=self._task_type)
        else:
            raise TypeError(f"unsupported model {model!r}")
        return adapter

    def fit(self, X, y=None):
        """Fit (set the context of) the underlying model."""
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        _validate_X(X)
        if isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[1] == 1:
            import warnings

            from sklearn.exceptions import DataConversionWarning

            warnings.warn("A column-vector y was passed when a 1d array was expected. Please "
                          "change the shape of y to (n_samples,), for example using ravel().",
                          DataConversionWarning, stacklevel=2)
        names = column_names(X)
        Xd = to_pandas(X)
        ys = to_series(y)
        if len(Xd) != len(ys):
            raise ValueError(f"X has {len(Xd)} rows but y has {len(ys)}")
        if len(Xd) == 0:
            raise ValueError("cannot fit on an empty dataset")
        self.n_features_in_ = Xd.shape[1]
        if names is not None and all(isinstance(c, str) for c in getattr(X, "columns", [])):
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self._columns_ = list(Xd.columns)
        self.adapter_ = self._make_adapter()
        if self.scale is not None:
            from ..scale.scaled import ScaledModel

            self.adapter_ = ScaledModel(self.adapter_, plan=self.scale, task=self._task_type)
        self.adapter_.fit_context(Xd, ys)
        return self

    def _prep(self, X):
        check_is_fitted(self, "adapter_")
        _validate_X(X)
        Xd = to_pandas(X, self._columns_)
        if Xd.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {Xd.shape[1]} features, but {type(self).__name__} "
                             f"is expecting {self.n_features_in_} features as input")
        if list(Xd.columns) != self._columns_:
            if hasattr(self, "feature_names_in_") and set(map(str, Xd.columns)) == set(self._columns_):
                Xd = Xd[self._columns_]
            else:
                Xd = Xd.set_axis(self._columns_, axis=1)
        return Xd

    def _allow_nan(self) -> bool:
        # Registry models go through TabTune's DataProcessor, which imputes.
        if isinstance(self.model, str):
            return True
        try:
            from sklearn.utils import get_tags

            return bool(get_tags(self.model).input_tags.allow_nan)
        except Exception:
            return False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = True
        tags.input_tags.allow_nan = self._allow_nan()
        return tags

    def _more_tags(self):  # sklearn < 1.6
        return {"non_deterministic": True, "allow_nan": self._allow_nan()}


class TabTuneClassifier(ClassifierMixin, _TabTuneBase):
    """scikit-learn classifier backed by any TabTune model.

    Example::

        from sklearn.model_selection import cross_val_score
        clf = TabTuneClassifier(model="TabICLv2")
        cross_val_score(clf, X, y, cv=5)
    """

    _task_type = "classification"

    def fit(self, X, y):
        super().fit(X, y)
        classes = getattr(self.adapter_, "classes_", None)
        if classes is None:
            ys = to_series(y)
            classes = np.unique(ys)
        self.classes_ = np.asarray(classes)
        return self

    def predict_proba(self, X) -> np.ndarray:
        Xd = self._prep(X)
        return np.asarray(self.adapter_.predict_proba(Xd), dtype=float)

    def predict(self, X) -> np.ndarray:
        Xd = self._prep(X)
        try:
            proba = self.adapter_.predict_proba(Xd)
        except (AttributeError, NotImplementedError):
            return np.asarray(self.adapter_.predict(Xd))
        return self.classes_[np.argmax(proba, axis=1)]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.poor_score = True
        return tags


class TabTuneRegressor(RegressorMixin, _TabTuneBase):
    """scikit-learn regressor backed by any TabTune model."""

    _task_type = "regression"

    def predict(self, X) -> np.ndarray:
        Xd = self._prep(X)
        return np.asarray(self.adapter_.predict(Xd), dtype=float).ravel()

    def predict_quantiles(self, X, quantiles=(0.1, 0.5, 0.9)) -> dict:
        """Quantile predictions when the underlying pipeline supports them."""
        pipe = getattr(self.adapter_, "pipeline", None)
        if pipe is None or not hasattr(pipe, "predict_quantiles"):
            raise NotImplementedError("the underlying model does not expose quantiles")
        return pipe.predict_quantiles(self._prep(X), list(quantiles))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.regressor_tags.poor_score = True
        return tags
