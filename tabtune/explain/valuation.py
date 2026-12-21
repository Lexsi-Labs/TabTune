"""Data valuation of *context* rows.

For an in-context learner the training set is the prompt, so "which context
rows help or hurt?" is cheap to answer by re-conditioning:

* :func:`loo_values` - leave-one-out: ``U(D) - U(D \\ {i})`` with one
  ``fit_context`` per row (Cook, 1977; Koh & Liang, 2017 for the influence
  view).
* :func:`knn_shapley` - exact Data Shapley of an unweighted K-NN classifier
  in ``O(N log N)`` per validation point (Jia et al., 2019, *Efficient
  task-specific data valuation for nearest neighbor algorithms*, Thm. 1): a
  fast model-free proxy.
* :func:`tmc_shapley` - Truncated Monte-Carlo Data Shapley for the actual
  model (Ghorbani & Zou, 2019, Alg. 1).

All functions return a ``pandas.Series`` indexed like the context rows;
larger values mean more helpful rows, and mislabelled rows tend to get the
lowest (negative) values.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ._core import resolve_adapter, task_of
from .global_ import score

__all__ = ["loo_values", "knn_shapley", "tmc_shapley", "ContextValuator"]

logger = logging.getLogger(__name__)

_METRIC_ALIASES = {"log_loss": "log_loss", "accuracy": "accuracy", "mse": "mse", "r2": "r2",
                   "mae": "mae", "roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"}


def _inputs(X_ctx, y_ctx, X_val, y_val):
    from ..adapters import to_pandas, to_series

    Xc, yc = to_pandas(X_ctx), to_series(y_ctx)
    Xv, yv = to_pandas(X_val, list(Xc.columns)), to_series(y_val)
    if len(Xc) != len(yc) or len(Xv) != len(yv):
        raise ValueError("X and y lengths differ")
    if len(Xc) < 2:
        raise ValueError("need at least two context rows")
    return Xc, yc, Xv[list(Xc.columns)], yv


def _working_adapter(model: Any):
    adapter = resolve_adapter(model)
    spawned = adapter.spawn() if hasattr(adapter, "spawn") else None
    return adapter, (spawned if spawned is not None else adapter), spawned is not None


def _utility(adapter, Xv, yv, metric: str | Callable, task: str) -> float:
    m = _METRIC_ALIASES.get(metric, metric) if isinstance(metric, str) else metric
    return score(adapter, Xv, yv, m, task)


def _default_metric(metric: str | Callable | None, task: str) -> str | Callable:
    if metric is not None:
        return metric
    return "log_loss" if task == "classification" else "mse"


def loo_values(model: Any, X_ctx: Any, y_ctx: Any, X_val: Any, y_val: Any,
               metric: str | Callable | None = "log_loss") -> pd.Series:
    """Leave-one-out values of context rows.

    Args:
        model: Anything ``as_adapter`` accepts (an independent copy is used
            via ``spawn()`` when available, so the caller's model keeps its
            context).
        X_ctx, y_ctx: ``(N, d)`` / ``(N,)`` context rows to value.
        X_val, y_val: Validation rows defining the utility.
        metric: ``'log_loss'`` (mean log-likelihood), ``'accuracy'``,
            ``'mse'`` / ``'mae'`` (negated), ``'r2'``, ``'roc_auc'`` or a
            callable ``(y_true, y_pred) -> score`` (larger is better). For
            regression models ``'log_loss'`` falls back to ``'mse'``.

    Returns:
        Series ``U(D) - U(D \\ {i})`` indexed like ``X_ctx`` (name ``'loo'``).
    """
    Xc, yc, Xv, yv = _inputs(X_ctx, y_ctx, X_val, y_val)
    original, adapter, independent = _working_adapter(model)
    adapter.fit_context(Xc, yc)
    task = task_of(adapter)
    if task == "regression" and metric in ("log_loss", "accuracy", None):
        metric = "mse"
    metric = _default_metric(metric, task)
    full = _utility(adapter, Xv, yv, metric, task)
    vals = np.empty(len(Xc))
    pos = np.arange(len(Xc))
    for i in range(len(Xc)):
        keep = pos != i
        adapter.fit_context(Xc.iloc[keep], yc.iloc[keep])
        vals[i] = full - _utility(adapter, Xv, yv, metric, task)
    if not independent:
        adapter.fit_context(Xc, yc)  # restore the caller's context
    logger.debug("[Explain] LOO valuation of %d context rows (%s)", len(Xc), metric)
    return pd.Series(vals, index=Xc.index, name="loo")


def _encode(Xc: pd.DataFrame, Xv: pd.DataFrame, standardize: bool) -> tuple[np.ndarray,
                                                                           np.ndarray]:
    both = pd.concat([Xc, Xv], keys=["c", "v"])
    cat = [c for c in both.columns
           if not pd.api.types.is_numeric_dtype(both[c]) or pd.api.types.is_bool_dtype(both[c])]
    enc = pd.get_dummies(both, columns=cat, dtype=float) if cat else both.astype(float)
    A = enc.loc["c"].to_numpy(dtype=float)
    B = enc.loc["v"].to_numpy(dtype=float)
    med = np.nanmedian(A, axis=0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    if standardize:
        mu, sd = A.mean(axis=0), A.std(axis=0)
        sd[sd < 1e-12] = 1.0
        A, B = (A - mu) / sd, (B - mu) / sd
    return A, B


def knn_shapley(X_ctx: Any, y_ctx: Any, X_val: Any, y_val: Any, k: int = 5,
                standardize: bool = True) -> pd.Series:
    """Exact K-NN Shapley values (Jia et al., 2019, Theorem 1).

    For a validation point with training points sorted by distance
    ``α_1, ..., α_N`` (nearest first) and utility = fraction of the ``K``
    nearest neighbours carrying the validation label::

        s_{α_N} = 1[y_{α_N} = y] / N
        s_{α_i} = s_{α_{i+1}} + (1[y_{α_i} = y] - 1[y_{α_{i+1}} = y]) / K * min(K, i) / i

    Values are averaged over validation points. Euclidean distances on
    standardised numeric features and one-hot encoded categoricals.

    Returns:
        Series indexed like ``X_ctx`` (name ``'knn_shapley'``).
    """
    Xc, yc, Xv, yv = _inputs(X_ctx, y_ctx, X_val, y_val)
    if k < 1:
        raise ValueError("k must be >= 1")
    A, B = _encode(Xc, Xv, standardize)
    N = len(A)
    yc_s = np.asarray([str(v) for v in yc.tolist()])
    yv_s = np.asarray([str(v) for v in yv.tolist()])
    d2 = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None, :] - 2.0 * B @ A.T  # (n_val, N)
    order = np.argsort(d2, axis=1, kind="stable")
    match = (yc_s[order] == yv_s[:, None]).astype(float)  # (n_val, N) sorted by distance
    s = np.zeros_like(match)
    s[:, N - 1] = match[:, N - 1] / N
    for i in range(N - 2, -1, -1):  # i is 0-based; the paper's index is i + 1
        rank = i + 1
        s[:, i] = s[:, i + 1] + (match[:, i] - match[:, i + 1]) / k * min(k, rank) / rank
    vals = np.zeros((len(B), N))
    np.put_along_axis(vals, order, s, axis=1)
    return pd.Series(vals.mean(axis=0), index=Xc.index, name="knn_shapley")


def tmc_shapley(model: Any, X_ctx: Any, y_ctx: Any, X_val: Any, y_val: Any,
                metric: str | Callable | None = "accuracy", n_permutations: int = 50,
                tolerance: float = 0.01, random_state: int | None = 0) -> pd.Series:
    """Truncated Monte-Carlo Data Shapley (Ghorbani & Zou, 2019, Alg. 1).

    Context rows are added in random order; the marginal gain in validation
    utility of each addition is averaged over permutations. A permutation is
    truncated once the prefix utility is within ``tolerance * |U(D)|`` of the
    full-context utility (later rows get zero gain). Prefixes too small for
    the model (e.g. fewer rows than K neighbours) receive the empty-context
    utility (uniform prediction / mean target).

    Returns:
        Series indexed like ``X_ctx`` (name ``'tmc_shapley'``).
    """
    Xc, yc, Xv, yv = _inputs(X_ctx, y_ctx, X_val, y_val)
    original, adapter, independent = _working_adapter(model)
    adapter.fit_context(Xc, yc)
    task = task_of(adapter)
    if task == "regression" and metric in ("log_loss", "accuracy", None):
        metric = "mse"
    metric = _default_metric(metric, task)
    full = _utility(adapter, Xv, yv, metric, task)
    empty = _empty_utility(adapter, Xv, yv, metric, task, yc)
    rng = np.random.default_rng(random_state)
    N = len(Xc)
    total = np.zeros(N)
    for _ in range(max(1, int(n_permutations))):
        perm = rng.permutation(N)
        prev = empty
        for t in range(N):
            if abs(full - prev) <= tolerance * max(abs(full), 1e-12):
                break  # truncation: remaining marginals are zero
            idx = perm[:t + 1]
            try:
                adapter.fit_context(Xc.iloc[idx], yc.iloc[idx])
                cur = _utility(adapter, Xv, yv, metric, task)
            except Exception:  # prefix too small for the model
                cur = empty
            total[perm[t]] += cur - prev
            prev = cur
    if not independent:
        adapter.fit_context(Xc, yc)
    return pd.Series(total / max(1, int(n_permutations)), index=Xc.index, name="tmc_shapley")


def _empty_utility(adapter, Xv, yv, metric, task, yc) -> float:
    """Utility of a featureless, data-free predictor (uniform proba / context mean)."""

    class _Const:
        classes_ = getattr(adapter, "classes_", None)

        def predict_proba(self, X):
            K = len(self.classes_)
            return np.full((len(X), K), 1.0 / K)

        def predict(self, X):
            if task == "classification":
                return np.asarray(self.classes_)[np.zeros(len(X), dtype=int)]
            return np.full(len(X), float(np.mean(np.asarray(yc, dtype=float))))

    return _utility(_Const(), Xv, yv, metric, task)


class ContextValuator:
    """Convenience wrapper: value, rank and prune context rows.

    Args:
        model: Anything ``as_adapter`` accepts (not needed for ``'knn_shapley'``).
        method: ``'loo'``, ``'knn_shapley'``, ``'tmc'`` or ``'all'`` (LOO and
            KNN-Shapley side by side, plus their mean rank as ``'consensus'``).
        metric: Utility for model-based methods.
        k: Neighbours for ``'knn_shapley'``.
        n_permutations / tolerance / random_state: For ``'tmc'``.

    Example::

        val = ContextValuator(model, method="loo").fit(X_ctx, y_ctx, X_val, y_val)
        X_clean, y_clean = val.prune(fraction=0.05)
    """

    def __init__(self, model: Any = None, method: str = "loo",
                 metric: str | Callable | None = "log_loss", k: int = 5,
                 n_permutations: int = 50, tolerance: float = 0.01,
                 random_state: int | None = 0) -> None:
        if method not in ("loo", "knn_shapley", "tmc", "all"):
            raise ValueError("method must be 'loo', 'knn_shapley', 'tmc' or 'all'")
        if method in ("loo", "tmc", "all") and model is None:
            raise ValueError(f"method={method!r} needs a model")
        self.model = model
        self.method = method
        self.metric = metric
        self.k = int(k)
        self.n_permutations = int(n_permutations)
        self.tolerance = float(tolerance)
        self.random_state = random_state
        self.values_: pd.Series | None = None
        self.table_: pd.DataFrame | None = None

    def fit(self, X_ctx: Any, y_ctx: Any, X_val: Any, y_val: Any) -> ContextValuator:
        from ..adapters import to_pandas, to_series

        self._X, self._y = to_pandas(X_ctx), to_series(y_ctx)
        if self.method == "loo":
            self.values_ = loo_values(self.model, X_ctx, y_ctx, X_val, y_val, self.metric)
        elif self.method == "knn_shapley":
            self.values_ = knn_shapley(X_ctx, y_ctx, X_val, y_val, k=self.k)
        elif self.method == "tmc":
            self.values_ = tmc_shapley(self.model, X_ctx, y_ctx, X_val, y_val, self.metric,
                                       self.n_permutations, self.tolerance, self.random_state)
        else:
            loo = loo_values(self.model, X_ctx, y_ctx, X_val, y_val, self.metric)
            knn = knn_shapley(X_ctx, y_ctx, X_val, y_val, k=self.k)
            table = pd.concat([loo, knn], axis=1)
            table["consensus"] = table.rank(pct=True).mean(axis=1)
            self.table_ = table
            self.values_ = table["consensus"].rename("consensus")
        return self

    def _check(self) -> pd.Series:
        if self.values_ is None:
            raise RuntimeError("call fit() first")
        return self.values_

    def lowest(self, n: int = 10) -> pd.Series:
        """The ``n`` least valuable context rows."""
        return self._check().sort_values().head(n)

    def highest(self, n: int = 10) -> pd.Series:
        """The ``n`` most valuable context rows."""
        return self._check().sort_values(ascending=False).head(n)

    def prune(self, fraction: float | None = 0.05, threshold: float | None = None
              ) -> tuple[pd.DataFrame, pd.Series]:
        """Drop the lowest-value rows (a ``fraction``, or all below ``threshold``)."""
        vals = self._check()
        if threshold is not None:
            drop = vals.index[vals < threshold]
        else:
            n_drop = int(np.floor(float(fraction or 0.0) * len(vals)))
            drop = vals.sort_values().index[:n_drop]
        keep = ~self._X.index.isin(drop)
        return self._X[keep], self._y[keep]
