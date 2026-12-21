"""Shared machinery for :mod:`tabtune.explain`.

* :func:`resolve_adapter` / :func:`ensure_fitted`: turn anything
  :func:`tabtune.adapters.as_adapter` accepts into a usable, fitted adapter.
* :class:`OutputSpec`: which scalar(s) of the model are explained
  (class probabilities, log-odds, one-hot votes, or a regression output).
* :class:`ImputeGame` / :class:`RecontextGame`: cooperative games
  ``v: 2^N -> R^{n x m}`` over the ``d`` features, evaluated for a batch of
  ``n`` query rows at once and cached per coalition.

Coalitions are boolean masks of shape ``(c, d)``; ``True`` means the feature
is *present*.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "resolve_adapter",
    "is_fitted",
    "ensure_fitted",
    "discover_context",
    "OutputSpec",
    "ImputeGame",
    "RecontextGame",
    "masks_from_ints",
    "build_imputed_frame",
]

logger = logging.getLogger(__name__)

_EPS = 1e-6


@contextmanager
def _quiet_model_logs() -> Iterator[None]:
    """Hold TabTune's INFO logs back while a game refits and queries the model.

    One explanation runs hundreds of fits and predictions; their per-call
    "started / complete" lines would bury everything else. Warnings and errors
    still show, and a caller who set DEBUG keeps every line.
    """
    root = logging.getLogger("tabtune")
    previous = root.level
    if root.getEffectiveLevel() != logging.INFO:
        yield
        return
    root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.setLevel(previous)


# --------------------------------------------------------------------------- adapters
def _sk_is_fitted(est: Any) -> bool:
    try:
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted
    except ImportError:  # pragma: no cover - sklearn is a core dependency
        return False
    try:
        check_is_fitted(est)
        return True
    except (NotFittedError, TypeError, ValueError, AttributeError):
        return False


def resolve_adapter(model: Any, task_type: str | None = None):
    """Return a :class:`~tabtune.adapters.TabularAdapter` for ``model``.

    Same as :func:`tabtune.adapters.as_adapter`, except that an already
    *fitted* scikit-learn regressor (or any fitted estimator) is used as is
    instead of being treated as an unfitted template, so explanations describe
    exactly the model the user trained.
    """
    from ..adapters import EstimatorAdapter, as_adapter

    adapter = as_adapter(model, task_type=task_type) if task_type else as_adapter(model)
    if isinstance(adapter, EstimatorAdapter) and getattr(adapter, "_fitted", None) is None:
        est = adapter.estimator
        if _sk_is_fitted(est):
            adapter._fitted = est
            names = getattr(est, "feature_names_in_", None)
            if names is not None and adapter._columns is None:
                adapter._columns = [str(c) for c in names]
            if adapter.task_type == "classification" and adapter.classes_ is None:
                cls = getattr(est, "classes_", None)
                if cls is not None:
                    adapter.classes_ = np.asarray(cls)
    return adapter


def is_fitted(adapter: Any) -> bool:
    """Best-effort check whether ``adapter`` can predict right now."""
    if hasattr(adapter, "_fitted"):
        return adapter._fitted is not None
    pipe = getattr(adapter, "pipeline", None)
    if pipe is not None and hasattr(pipe, "_is_fitted"):
        return bool(pipe._is_fitted)
    if hasattr(adapter, "_model") and hasattr(adapter, "_pipe"):
        return adapter._model is not None or adapter._pipe is not None
    return True  # unknown adapter type: assume it is usable


def ensure_fitted(adapter: Any, X: pd.DataFrame | None, y: pd.Series | None,
                  component: str = "Explain") -> Any:
    """Fit ``adapter`` on ``(X, y)`` when it is not fitted yet."""
    if is_fitted(adapter):
        return adapter
    if X is None or y is None:
        raise RuntimeError(f"[{component}] the model is not fitted; pass a fitted model or "
                           "call fit(X_context, y_context) first")
    logger.debug("[%s] fitting unfitted adapter on the context (%d rows)", component, len(X))
    adapter.fit_context(X, y)
    return adapter


def discover_context(adapter: Any) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """Return the context ``(X, y)`` a fitted adapter is conditioned on, if known."""
    from ..adapters import to_series

    X = getattr(adapter, "_orig_X", None)
    y = getattr(adapter, "_orig_y", None)
    if X is not None and y is not None:
        return X, to_series(y)
    return None, None


def task_of(adapter: Any) -> str:
    try:
        return adapter.capabilities.task_type
    except Exception:  # pragma: no cover - defensive
        return getattr(adapter, "task_type", "classification")


# --------------------------------------------------------------------------- outputs
class OutputSpec:
    """Which model output(s) are explained.

    Args:
        task: ``'classification'`` or ``'regression'``.
        classes: Full label set (classification).
        output: ``'proba'`` (class probabilities), ``'log_odds'``
            (``log p/(1-p)`` per class), or ``'predict'`` (one-hot of the
            predicted label; the raw prediction for regression).
        class_index: Restrict to one class, given as a class label (preferred)
            or a column index. ``None`` keeps all ``K`` classes.

    Calling the spec with a predictor and a frame returns an ``(n, m)`` array,
    ``m = K`` (or 1 when ``class_index`` is set, or for regression).
    """

    def __init__(self, task: str, classes: Sequence | None, output: str = "proba",
                 class_index: Any = None) -> None:
        if output not in ("proba", "predict", "log_odds"):
            raise ValueError("output must be 'proba', 'predict' or 'log_odds'")
        self.task = task
        self.output = output
        if task == "regression":
            self.classes = None
            self.columns = None
            self.names: list[Any] = ["prediction"]
            return
        if classes is None:
            raise ValueError("[Explain] classification adapter has no classes_; fit it first")
        self.classes = np.asarray(classes)
        K = len(self.classes)
        if class_index is None:
            self.columns = None
            self.names = list(self.classes.tolist())
        else:
            idx = self.class_position(class_index)
            self.columns = [idx]
            self.names = [self.classes.tolist()[idx]]
        self.n_classes = K

    def class_position(self, class_index: Any) -> int:
        labels = self.classes.tolist()
        if class_index in labels:
            return labels.index(class_index)
        str_labels = [str(c) for c in labels]
        if str(class_index) in str_labels:
            return str_labels.index(str(class_index))
        if isinstance(class_index, (int, np.integer)) and 0 <= int(class_index) < len(labels):
            return int(class_index)
        raise ValueError(f"class_index {class_index!r} is neither a class label nor a column "
                         f"index of classes {labels}")

    @property
    def n_outputs(self) -> int:
        return len(self.names)

    def _transform(self, p: np.ndarray) -> np.ndarray:
        if self.output == "log_odds":
            p = np.clip(p, _EPS, 1 - _EPS)
            p = np.log(p) - np.log1p(-p)
        if self.columns is not None:
            p = p[:, self.columns]
        return p

    def __call__(self, predictor: Any, X: pd.DataFrame) -> np.ndarray:
        if self.task == "regression":
            out = np.asarray(predictor.predict(X), dtype=float)
            return out.reshape(len(X), -1)[:, :1]
        if self.output == "predict":
            labels = np.asarray(predictor.predict(X))
            onehot = np.zeros((len(X), len(self.classes)), dtype=float)
            pos = {str(c): i for i, c in enumerate(self.classes.tolist())}
            for r, lab in enumerate(labels.tolist()):
                onehot[r, pos[str(lab)]] = 1.0
            p = onehot
        else:
            p = np.asarray(predictor.predict_proba(X), dtype=float)
            if p.shape[1] != len(self.classes):
                raise ValueError(f"predict_proba returned {p.shape[1]} columns, expected "
                                 f"{len(self.classes)}")
        return self._transform(p)

    def prior(self, y: pd.Series) -> np.ndarray:
        """Output of the empty coalition: the context label prior, shape ``(m,)``.

        Classification: empirical class frequencies of ``y`` (one-hot of the
        majority class for ``output='predict'``); regression: mean of ``y``.
        """
        if self.task == "regression":
            return np.array([float(np.mean(np.asarray(y, dtype=float)))])
        labels = [str(c) for c in self.classes.tolist()]
        counts = pd.Series([str(v) for v in np.asarray(y).tolist()]).value_counts()
        freq = np.array([counts.get(c, 0) for c in labels], dtype=float)
        freq = freq / max(freq.sum(), 1.0)
        if self.output == "predict":
            onehot = np.zeros_like(freq)
            onehot[int(np.argmax(freq))] = 1.0
            freq = onehot
        return self._transform(freq[None, :])[0]


# --------------------------------------------------------------------------- games
def masks_from_ints(ints: np.ndarray, d: int) -> np.ndarray:
    """Bitmask integers ``(c,)`` → boolean masks ``(c, d)`` (bit ``j`` = feature ``j``)."""
    ints = np.asarray(ints, dtype=np.int64)
    return ((ints[:, None] >> np.arange(d, dtype=np.int64)[None, :]) & 1).astype(bool)


def build_imputed_frame(X: pd.DataFrame, background: pd.DataFrame,
                        masks: np.ndarray) -> pd.DataFrame:
    """Interventional composite rows ``(x_S, b_{N\\S})``.

    Args:
        X: ``(n, d)`` query rows.
        background: ``(B, d)`` background rows.
        masks: ``(c, d)`` boolean coalitions.

    Returns:
        DataFrame with ``c * n * B`` rows ordered ``(coalition, row, background)``;
        column dtypes follow ``X``.
    """
    c, n, B = masks.shape[0], len(X), len(background)
    cols: dict[str, Any] = {}
    for j, name in enumerate(X.columns):
        xv = X[name].to_numpy()
        bv = background[name].to_numpy()
        if xv.dtype != bv.dtype:
            xv, bv = xv.astype(object), bv.astype(object)
        m = masks[:, j][:, None, None]
        vals = np.where(m, xv[None, :, None], bv[None, None, :])
        cols[name] = np.broadcast_to(vals, (c, n, B)).reshape(-1)
    frame = pd.DataFrame(cols, columns=list(X.columns))
    for name, dtype in X.dtypes.items():
        if frame[name].dtype != dtype:
            try:
                frame[name] = frame[name].astype(dtype)
            except (TypeError, ValueError):  # pragma: no cover - mixed types
                pass
    return frame


class _BaseGame:
    """Cached cooperative game over ``d`` features for ``n`` query rows.

    ``values(masks)`` returns an array ``(c, n, m)``.
    """

    def __init__(self, X: pd.DataFrame, spec: OutputSpec) -> None:
        self.X = X
        self.spec = spec
        self.n_players = X.shape[1]
        self.n_rows = len(X)
        self.n_outputs = spec.n_outputs
        self._cache: dict[bytes, np.ndarray] = {}
        self.n_evaluations = 0

    def values(self, masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(masks, dtype=bool)
        if masks.ndim != 2 or masks.shape[1] != self.n_players:
            raise ValueError(f"masks must have shape (c, {self.n_players}), got {masks.shape}")
        keys = [m.tobytes() for m in masks]
        todo: dict[bytes, int] = {}
        for k, i in zip(keys, range(len(keys)), strict=True):
            if k not in self._cache and k not in todo:
                todo[k] = i
        if todo:
            idx = np.fromiter(todo.values(), dtype=np.int64)
            with _quiet_model_logs():
                new = self._evaluate(masks[idx])
            self.n_evaluations += len(idx)
            for k, v in zip(todo, new, strict=True):
                self._cache[k] = v
        return np.stack([self._cache[k] for k in keys], axis=0)

    def _evaluate(self, masks: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def empty_value(self) -> np.ndarray:
        return self.values(np.zeros((1, self.n_players), dtype=bool))[0]

    @property
    def full_value(self) -> np.ndarray:
        return self.values(np.ones((1, self.n_players), dtype=bool))[0]


class ImputeGame(_BaseGame):
    """Interventional (marginal) removal.

    ``v(S)(x) = (1/B) sum_b f(x_S, b_{N\\S})`` over background rows ``b``
    (Janzing et al., 2020; Lundberg & Lee, 2017, Eq. (11) with feature
    independence). ``v(N) = f(x)`` and ``v(∅) = mean_b f(b)``.
    """

    def __init__(self, predictor: Any, X: pd.DataFrame, background: pd.DataFrame,
                 spec: OutputSpec, max_rows_per_call: int = 200_000) -> None:
        super().__init__(X, spec)
        if list(background.columns) != list(X.columns):
            background = background[list(X.columns)]
        if len(background) == 0:
            raise ValueError("[Explain] background must contain at least one row")
        self.predictor = predictor
        self.background = background.reset_index(drop=True)
        self.max_rows_per_call = int(max_rows_per_call)
        self._empty: np.ndarray | None = None

    def _evaluate(self, masks: np.ndarray) -> np.ndarray:
        c, n, B, m = masks.shape[0], self.n_rows, len(self.background), self.n_outputs
        out = np.empty((c, n, m), dtype=float)
        full = masks.all(axis=1)
        empty = ~masks.any(axis=1)
        if full.any():
            out[full] = self.spec(self.predictor, self.X)[None]
        if empty.any():
            if self._empty is None:
                self._empty = self.spec(self.predictor, self.background).mean(axis=0)
            out[empty] = self._empty[None, None, :]
        rest = np.flatnonzero(~(full | empty))
        chunk = max(1, self.max_rows_per_call // max(1, n * B))
        for start in range(0, len(rest), chunk):
            sel = rest[start:start + chunk]
            frame = build_imputed_frame(self.X, self.background, masks[sel])
            pred = self.spec(self.predictor, frame)
            out[sel] = pred.reshape(len(sel), n, B, m).mean(axis=2)
        return out


class RecontextGame(_BaseGame):
    """Remove-and-recontextualise (Rundel et al., 2024, arXiv:2403.10923).

    For an in-context learner, removing features means re-conditioning the
    model on a context restricted to the present features:
    ``v(S)(x) = f_{D_S}(x_S)`` with ``D_S = (X_ctx[:, S], y_ctx)``, the model
    refitted (``adapter.project(S).fit_context``) once per coalition and
    evaluated on all query rows together. ``v(∅)`` is the context label prior
    (class frequencies / mean target), the Bayes-optimal prediction without
    features. Fitted predictors are kept in ``predictor_cache`` keyed by
    coalition so later ``explain`` calls reuse them.
    """

    def __init__(self, adapter: Any, X: pd.DataFrame, X_context: pd.DataFrame,
                 y_context: pd.Series, spec: OutputSpec,
                 predictor_cache: OrderedDict | None = None, cache_size: int = 4096) -> None:
        super().__init__(X, spec)
        if not hasattr(adapter, "project"):
            raise TypeError("[Explain] removal='recontext' needs an adapter with project(columns)")
        self.adapter = adapter
        self.X_context = X_context[list(X.columns)]
        self.y_context = y_context
        self.prior = spec.prior(y_context)
        self.predictor_cache = predictor_cache if predictor_cache is not None else OrderedDict()
        self.cache_size = int(cache_size)

    def predictor(self, mask: np.ndarray) -> Any:
        key = mask.tobytes()
        pred = self.predictor_cache.get(key)
        if pred is not None:
            self.predictor_cache.move_to_end(key)
            return pred
        cols = [c for c, keep in zip(self.X.columns, mask, strict=True) if keep]
        pred = self.adapter.project(cols).fit_context(self.X_context[cols], self.y_context)
        self.predictor_cache[key] = pred
        while len(self.predictor_cache) > self.cache_size:
            self.predictor_cache.popitem(last=False)
        return pred

    def _evaluate(self, masks: np.ndarray) -> np.ndarray:
        out = np.empty((masks.shape[0], self.n_rows, self.n_outputs), dtype=float)
        for i, mask in enumerate(masks):
            if not mask.any():
                out[i] = self.prior[None, :]
                continue
            cols = [c for c, keep in zip(self.X.columns, mask, strict=True) if keep]
            out[i] = self.spec(self.predictor(mask), self.X[cols])
        return out
