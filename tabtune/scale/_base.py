"""Shared machinery for adapter *strategies* (context, thinking, manyclass).

A strategy is two things at once:

* a **configuration object** with :meth:`AdapterStrategy.wrap` so it can be
  handed to ``TabTuneClassifier(scale=...)`` or a ``ScalePlan(wrapper=...)``;
* a :class:`~tabtune.adapters.TabularAdapter` itself (``fit_context`` /
  ``predict`` / ``predict_proba`` / ``classes_`` / ``capabilities``), so
  strategies compose: ``RetrievalContext(base=SubsampleBagging(base=knn))``.

Strategies inherit from :class:`sklearn.base.BaseEstimator` purely for
``get_params`` / ``set_params`` / ``clone`` support: constructor arguments are
stored verbatim and every fitted attribute ends with an underscore.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..adapters._align import align_proba
from ..adapters._frames import to_pandas, to_series
from ..adapters.protocol import AdapterCapabilities

__all__ = [
    "AdapterStrategy",
    "ContextSlots",
    "infer_task_type",
    "resolve_adapter",
    "fresh_copy",
    "predict_on",
    "full_classes",
    "stratified_indices",
    "ClassPrior",
    "experimental_notice",
]

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "TabICLv2"

#: Default pseudo-count of the absent-class smoothing (see :class:`ClassPrior`).
ABSENT_CLASS_PSEUDOCOUNT = 1.0


def experimental_notice(name: str, detail: str = "") -> None:
    """Log the one-line notice of an experimental option (called once per fit)."""
    from .._internal.experimental import experimental_notice as _notice

    _notice("scale", name, detail, logger=logger)


def infer_task_type(y: pd.Series) -> str:
    """Guess ``'classification'`` / ``'regression'`` from a target vector."""
    y = to_series(y)
    if pd.api.types.is_float_dtype(y) and y.nunique(dropna=True) > 20:
        return "regression"
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if pd.api.types.is_float_dtype(y):
        vals = y.dropna().to_numpy()
        if not np.all(np.isclose(vals, np.round(vals))):
            return "regression"
    return "classification"


def _peek_adapter(base: Any):
    """Adapter view of ``base`` for reading capabilities, without building models.

    Registry names are not resolved here (that would construct a pipeline);
    returns ``None`` for them and for ``None``.
    """
    if base is None or isinstance(base, str):
        return None
    try:
        from ..adapters.estimator import as_adapter

        return as_adapter(base)
    except Exception:
        return None


def resolve_adapter(base: Any, task_type: str | None = None):
    """Return a *fresh* adapter for ``base`` (``None`` → TabICLv2).

    Adapter instances with ``spawn()`` are spawned so the caller's object is
    never conditioned behind its back; anything else goes through
    :func:`tabtune.adapters.as_adapter`.
    """
    from ..adapters.estimator import as_adapter

    if base is None:
        logger.info("[Scale] no base model given; defaulting to %s", _DEFAULT_MODEL)
        return as_adapter(_DEFAULT_MODEL, task_type=task_type or "classification")
    if isinstance(base, BaseEstimator) and not hasattr(base, "fit_context"):
        from sklearn.base import clone

        try:
            base = clone(base)
        except Exception:  # pragma: no cover - non-clonable estimators
            pass
        return as_adapter(base, task_type=task_type)
    if hasattr(base, "fit_context") and hasattr(base, "spawn"):
        return base.spawn()
    return as_adapter(base, task_type=task_type)


def fresh_copy(adapter):
    """An *independent* copy of a fitted adapter, or ``None`` if unsafe.

    Independent copies let a strategy keep several conditioned models alive at
    once (one per bag / cluster / candidate). This is safe for plain
    estimator adapters, for ``ContextView`` in the ``raw`` group once its
    pipeline is fitted (swaps go to shallow copies) and for strategies.
    Pipelines whose swap mutates the pipeline in place (``mitra``,
    ``processed``) return ``None`` and callers fall back to re-conditioning a
    single adapter lazily at prediction time.
    """
    name = type(adapter).__name__
    if isinstance(adapter, AdapterStrategy):
        return adapter.spawn()
    if name in ("EstimatorAdapter", "_ProjectedEstimator"):
        if name == "_ProjectedEstimator":
            return None
        return adapter.spawn()
    if name == "ContextView":
        fitted = getattr(adapter.pipeline, "_is_fitted", False)
        if fitted and adapter.effective_group == "raw":
            return adapter.spawn()
    return None


def full_classes(y: pd.Series, preset=None) -> np.ndarray:
    """Sorted unique labels (``preset`` wins when given)."""
    if preset is not None:
        return np.asarray(preset)
    vals = pd.unique(to_series(y).dropna())
    try:
        return np.asarray(sorted(vals))
    except TypeError:
        return np.asarray(sorted(vals, key=lambda v: (str(type(v)), str(v))))


class ClassPrior:
    """Class frequencies of a stored context, for absent-class smoothing.

    A model conditioned on a context that lacks class ``k`` cannot predict it,
    and column alignment fills that class with exactly 0 (infinite log-loss
    when it is the true class). :meth:`smooth` gives every class absent from
    the rows a model was conditioned on the probability
    ``prior[k] * c / (n_rows + c)`` (the posterior mean of a rate with a
    ``c``-row prior at the class frequency of the full stored context, with
    ``c = pseudocount``) and rescales the present classes so each row sums
    to 1. Rows whose context holds every class are returned unchanged.

    Args:
        y: Labels of the full stored context.
        classes: The strategy's label set (proba column order).
        pseudocount: ``c`` above; ``0`` keeps the zero columns.
    """

    def __init__(self, y: pd.Series | np.ndarray, classes, pseudocount: float = 1.0) -> None:
        if pseudocount < 0:
            raise ValueError("absent_class_pseudocount must be >= 0")
        self.pseudocount = float(pseudocount)
        index = pd.Index([str(c) for c in np.asarray(classes).tolist()])
        labels = pd.Series(np.asarray(y)).astype(str)
        self.codes = np.asarray(index.get_indexer(labels), dtype=int)
        K = len(index)
        counts = np.bincount(self.codes[self.codes >= 0], minlength=K).astype(float)
        self.prior = counts / max(counts.sum(), 1.0)
        self.n_classes = K

    def present(self, rows: np.ndarray) -> np.ndarray:
        """``(K,)`` booleans: the classes that occur in ``rows``."""
        codes = self.codes[np.asarray(rows, dtype=int)]
        out = np.zeros(self.n_classes, dtype=bool)
        out[codes[codes >= 0]] = True
        return out

    def smooth(self, proba: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """``proba`` of a model conditioned on ``rows``, with absent classes smoothed."""
        if self.pseudocount <= 0:
            return proba
        present = self.present(rows)
        if present.all():
            return proba
        from ._aggregate import smooth_absent_classes

        return smooth_absent_classes(proba, present, self.prior, len(rows), self.pseudocount)


def predict_on(adapter, X: pd.DataFrame, task_type: str, classes,
               prior: ClassPrior | None = None, rows: np.ndarray | None = None) -> np.ndarray:
    """Predict with ``adapter`` and align proba columns to ``classes``.

    Returns ``(n, K)`` probabilities for classification and ``(n,)`` floats
    for regression. With ``prior`` and the context ``rows`` the adapter was
    conditioned on (indices into the stored context), classes absent from
    those rows get a small prior-based probability instead of 0
    (:meth:`ClassPrior.smooth`).
    """
    if task_type == "classification":
        proba = np.asarray(adapter.predict_proba(X), dtype=float)
        model_classes = getattr(adapter, "classes_", None)
        if model_classes is None:
            if proba.shape[1] != len(classes):
                raise ValueError("base adapter exposes no classes_ and its proba width "
                                 f"({proba.shape[1]}) differs from the label set ({len(classes)})")
        else:
            proba = align_proba(proba, list(np.asarray(model_classes)), classes)
        if prior is not None and rows is not None:
            proba = prior.smooth(proba, rows)
        return proba
    return np.asarray(adapter.predict(X), dtype=float).ravel()


def stratified_indices(y: np.ndarray | None, size: int, rng: np.random.Generator,
                       n: int | None = None) -> np.ndarray:
    """Draw ``size`` row indices without replacement, stratified on ``y``.

    Every class keeps at least one row when ``size`` allows it (proportional
    allocation with largest-remainder rounding; rows needed for the
    one-row minimum are taken only from classes holding more than one row).
    When ``size`` is below the class count the most frequent classes are
    kept. ``y=None`` draws uniformly from ``range(n)``. Returned indices are
    sorted so the original row order is preserved.
    """
    if y is None:
        assert n is not None
        size = min(size, n)
        return np.sort(rng.choice(n, size=size, replace=False))
    y = np.asarray(y)
    n = len(y)
    size = min(size, n)
    if size >= n:
        return np.arange(n)
    labels, inverse = np.unique(y.astype(str) if y.dtype == object else y, return_inverse=True)
    counts = np.bincount(inverse)
    quota = counts / n * size
    alloc = np.floor(quota).astype(int)
    alloc = np.maximum(alloc, np.minimum(1, counts))  # keep every class if possible
    while alloc.sum() > size:  # too many because of the min-1 rule
        excess = alloc - quota
        if (alloc > 1).any():  # never drop a class while a larger one can give a row
            excess = np.where(alloc > 1, excess, -np.inf)
        j = int(np.argmax(excess))
        alloc[j] -= 1
    rem = size - alloc.sum()
    if rem > 0:
        order = np.argsort(-(quota - alloc))
        for j in order:
            if rem == 0:
                break
            if alloc[j] < counts[j]:
                alloc[j] += 1
                rem -= 1
    out = []
    for j in range(len(labels)):
        idx = np.flatnonzero(inverse == j)
        if alloc[j] > 0:
            out.append(rng.choice(idx, size=min(alloc[j], len(idx)), replace=False))
    return np.sort(np.concatenate(out)) if out else np.arange(0)


class ContextSlots:
    """Several contexts served by one base adapter.

    Each *slot* is a context ``(rows, columns)`` of the stored training data.
    When the base adapter supports independent copies (see
    :func:`fresh_copy`) every slot is conditioned once, eagerly, and kept;
    otherwise the single base adapter is re-conditioned lazily before each
    slot's prediction (cheap for in-context learners; always correct).

    Args:
        base: The (already warmed-up) base adapter.
        X, y: The full training context.
        task_type: ``'classification'`` or ``'regression'``.
        classes: Full label set (classification).
        absent_class_pseudocount: Smoothing of classes missing from a slot's
            context (see :class:`ClassPrior`); ``0`` keeps the zero column.
    """

    def __init__(self, base, X: pd.DataFrame, y: pd.Series, task_type: str, classes,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT) -> None:
        self.base = base
        self.prior = (ClassPrior(y, classes, absent_class_pseudocount)
                      if task_type == "classification" else None)
        self.X = X
        self.y = y
        self.task_type = task_type
        self.classes = classes
        self.slots: list[tuple[np.ndarray, list[str] | None]] = []
        self.models: list[Any] = []
        self.persistent = True
        self._current: int | None = None

    def add(self, rows: np.ndarray, columns: Sequence[str] | None = None) -> int:
        rows = np.asarray(rows, dtype=int)
        cols = list(columns) if columns is not None else None
        self.slots.append((rows, cols))
        slot = len(self.slots) - 1
        model = None
        if self.persistent:
            model = self._condition_copy(rows, cols)
            if model is None:
                self.persistent = False
                self.models = []
        if self.persistent:
            self.models.append(model)
        return slot

    def _context(self, rows, cols):
        Xc = self.X.iloc[rows]
        if cols is not None:
            Xc = Xc[cols]
        return Xc, self.y.iloc[rows]

    def _condition_copy(self, rows, cols):
        Xc, yc = self._context(rows, cols)
        if cols is not None:
            if not hasattr(self.base, "project"):
                return None
            model = self.base.project(cols)
            return model.fit_context(Xc, yc)
        model = fresh_copy(self.base)
        if model is None:
            return None
        return model.fit_context(Xc, yc)

    def predict(self, slot: int, Xq: pd.DataFrame) -> np.ndarray:
        rows, cols = self.slots[slot]
        Xq = Xq[cols] if cols is not None else Xq
        if self.persistent:
            model = self.models[slot]
        else:
            Xc, yc = self._context(rows, cols)
            if cols is not None:
                model = self.base.project(cols) if hasattr(self.base, "project") else self.base
                model.fit_context(Xc, yc)
            else:
                if self._current != slot:
                    self.base.fit_context(Xc, yc)
                    self._current = slot
                model = self.base
        return predict_on(model, Xq, self.task_type, self.classes, self.prior, rows)


class AdapterStrategy(BaseEstimator):
    """Base class: strategy config + :class:`TabularAdapter` in one object.

    Subclasses implement :meth:`_fit` (store context, build indexes) and
    :meth:`_predict_matrix` (``(n, K)`` proba or ``(n,)`` regression values).

    Args:
        base: The model the strategy drives: a registry name, a
            ``TabularPipeline``, an sklearn estimator, any adapter, or another
            strategy. ``None`` means TabICLv2.
    """

    _component = "Context"
    classes_: np.ndarray | None = None

    def __init__(self, base: Any = None) -> None:
        self.base = base

    # ---------------------------------------------------------- config side
    def wrap(self, adapter) -> AdapterStrategy:
        """Return a copy of this strategy driving ``adapter``."""
        params = self.get_params(deep=False)
        params["base"] = adapter
        return type(self)(**params)

    def spawn(self) -> AdapterStrategy:
        """An unfitted copy with an independent base."""
        params = self.get_params(deep=False)
        base = params.get("base")
        if base is not None and hasattr(base, "fit_context") and hasattr(base, "spawn"):
            params["base"] = base.spawn()
        return type(self)(**params)

    # --------------------------------------------------------- adapter side
    @property
    def task_type(self) -> str:
        t = getattr(self, "task_type_", None)
        if t is not None:
            return t
        base = getattr(self, "base_", None)
        if base is not None:
            return base.capabilities.task_type
        peek = _peek_adapter(self.base)
        if peek is not None:
            return peek.capabilities.task_type
        return "classification"

    @property
    def capabilities(self) -> AdapterCapabilities:
        base = getattr(self, "base_", None)
        if base is None:
            base = _peek_adapter(self.base)
        if base is None:
            return AdapterCapabilities(task_type=self.task_type,
                                       extra={"strategy": type(self).__name__})
        caps = base.capabilities
        extra = dict(caps.extra)
        extra["strategy"] = type(self).__name__
        return AdapterCapabilities(
            task_type=caps.task_type, cheap_context_swap=caps.cheap_context_swap,
            cheap_feature_subset=False, differentiable=False,
            has_embeddings=False, max_rows=self._scaled_max_rows(caps.max_rows),
            max_features=caps.max_features, max_classes=caps.max_classes,
            native_nan=caps.native_nan, extra=extra,
        )

    def _scaled_max_rows(self, max_rows: int | None) -> int | None:
        """Row limit of the strategy (``None``: the strategy lifts the limit)."""
        return None

    def _prepare(self, X, y) -> tuple[pd.DataFrame, pd.Series]:
        X = to_pandas(X)
        y = to_series(y)
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if len(X) == 0:
            raise ValueError("cannot fit on an empty context")
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        self.columns_ = list(X.columns)
        peek = _peek_adapter(self.base)
        base_task = peek.capabilities.task_type if peek is not None else None
        self.task_type_ = base_task or infer_task_type(y)
        self.base_ = resolve_adapter(self.base, self.task_type_)
        if self.task_type_ == "classification":
            self.classes_ = full_classes(y, getattr(self.base_, "classes_", None)
                                         if _classes_cover(self.base_, y) else None)
            if getattr(self.base_, "classes_", None) is None:
                try:
                    self.base_.classes_ = self.classes_
                except Exception:  # pragma: no cover - read-only attribute
                    pass
        else:
            self.classes_ = None
        return X, y

    def fit_context(self, X, y) -> AdapterStrategy:
        """Store the context ``(X, y)`` and prepare the strategy."""
        X, y = self._prepare(X, y)
        self._fit(X, y)
        return self

    fit = fit_context

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict_matrix(self, X: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _query(self, X) -> pd.DataFrame:
        if not hasattr(self, "base_"):
            raise RuntimeError(f"call fit_context() on {type(self).__name__} before predicting")
        X = to_pandas(X, self.columns_)
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"query is missing columns {missing[:5]}")
        return X[self.columns_].reset_index(drop=True)

    def predict_proba(self, X) -> np.ndarray:
        """``(n, K)`` class probabilities; columns follow :attr:`classes_`."""
        if self.task_type != "classification":
            raise AttributeError("predict_proba is only available for classification")
        Xq = self._query(X)
        if len(Xq) == 0:
            return np.zeros((0, len(self.classes_)))
        return self._predict_matrix(Xq)

    def predict(self, X) -> np.ndarray:
        """Labels (classification) or ``(n,)`` floats (regression)."""
        Xq = self._query(X)
        if self.task_type == "classification":
            if len(Xq) == 0:
                return np.asarray(self.classes_)[:0]
            return np.asarray(self.classes_)[np.argmax(self._predict_matrix(Xq), axis=1)]
        if len(Xq) == 0:
            return np.zeros(0)
        return self._predict_matrix(Xq)

    def _warm_up(self, X: pd.DataFrame, y: pd.Series, max_rows: int | None,
                 rng: np.random.Generator) -> np.ndarray:
        """Condition ``base_`` once on a representative (stratified) subset.

        This fits preprocessing / weights of an unfitted pipeline and fixes the
        base's label set. Returns the indices used.
        """
        n = len(X)
        if max_rows is None or n <= max_rows:
            idx = np.arange(n)
        else:
            yy = y.to_numpy() if self.task_type_ == "classification" else None
            idx = stratified_indices(yy, max_rows, rng, n=n)
        self.base_.fit_context(X.iloc[idx], y.iloc[idx])
        return idx


def _classes_cover(adapter, y: pd.Series) -> bool:
    """``adapter.classes_`` is preset and contains every label of ``y``."""
    cls = getattr(adapter, "classes_", None)
    if cls is None:
        return False
    have = {str(c) for c in np.asarray(cls).tolist()}
    return all(str(v) in have for v in pd.unique(to_series(y).dropna()))
