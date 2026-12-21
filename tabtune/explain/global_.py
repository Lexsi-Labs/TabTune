"""Global, model-agnostic explanations: permutation importance, PDP / ICE.

* :func:`permutation_importance` - drop in a score when one feature column is
  randomly permuted (Breiman, 2001; Fisher et al., 2019 "model reliance").
* :func:`partial_dependence` - partial dependence (Friedman, 2001, Eq. (53))
  and individual conditional expectation curves (Goldstein et al., 2015).
* :func:`feature_effects_report` - one table combining both, with effect size
  and direction per feature.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._core import ensure_fitted, resolve_adapter, task_of

__all__ = ["permutation_importance", "partial_dependence", "PartialDependence",
           "feature_effects_report", "score"]

logger = logging.getLogger(__name__)

_EPS = 1e-12


def _is_categorical(s: pd.Series) -> bool:
    return (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
            or pd.api.types.is_bool_dtype(s) or pd.api.types.is_string_dtype(s))


def score(adapter: Any, X: pd.DataFrame, y: pd.Series, metric: str | Callable | None,
          task: str) -> float:
    """Score ``adapter`` on ``(X, y)``; larger is better.

    Strings: ``'accuracy'``, ``'balanced_accuracy'``, ``'log_loss'`` (negated),
    ``'roc_auc'`` (binary / OvR), ``'r2'``, ``'mse'`` / ``'mae'`` (negated).
    A callable receives ``(y_true, y_pred)`` (labels or values) and must
    return a larger-is-better score. Default: accuracy / R².
    """
    from sklearn import metrics as skm

    y_arr = np.asarray(y)
    if callable(metric):
        return float(metric(y_arr, adapter.predict(X)))
    metric = metric or ("accuracy" if task == "classification" else "r2")
    if metric in ("log_loss", "roc_auc"):
        proba = np.asarray(adapter.predict_proba(X), dtype=float)
        classes = list(np.asarray(adapter.classes_).tolist())
        pos = {str(c): i for i, c in enumerate(classes)}
        idx = np.array([pos[str(v)] for v in y_arr.tolist()])
        if metric == "log_loss":
            return float(np.mean(np.log(np.clip(proba[np.arange(len(idx)), idx], _EPS, 1.0))))
        if proba.shape[1] == 2:
            return float(skm.roc_auc_score(idx == 1, proba[:, 1]))
        present = np.unique(idx)
        p = proba[:, present]
        p = p / np.clip(p.sum(axis=1, keepdims=True), _EPS, None)
        return float(skm.roc_auc_score(idx, p, multi_class="ovr", labels=present))
    pred = adapter.predict(X)
    if metric == "accuracy":
        return float(np.mean(np.asarray([str(a) for a in pred]) ==
                             np.asarray([str(b) for b in y_arr])))
    if metric == "balanced_accuracy":
        return float(skm.balanced_accuracy_score([str(v) for v in y_arr],
                                                 [str(v) for v in pred]))
    pred = np.asarray(pred, dtype=float)
    y_f = y_arr.astype(float)
    if metric == "r2":
        return float(skm.r2_score(y_f, pred))
    if metric == "mse":
        return -float(np.mean((y_f - pred) ** 2))
    if metric == "mae":
        return -float(np.mean(np.abs(y_f - pred)))
    raise ValueError(f"unknown metric {metric!r}")


def permutation_importance(model: Any, X: Any, y: Any, metric: str | Callable | None = None,
                           n_repeats: int = 5, random_state: int | None = 0,
                           features: Sequence[str] | None = None) -> pd.DataFrame:
    """Permutation feature importance.

    ``importance_j = score(X, y) - mean_r score(X with column j permuted, y)``.

    Args:
        model: A fitted model (anything ``as_adapter`` accepts). An unfitted
            model is fitted on ``(X, y)`` with a warning (in-sample importance).
        X: ``(n, d)`` evaluation rows (ideally held out).
        y: ``(n,)`` targets.
        metric: See :func:`score`.
        n_repeats: Permutations per feature.
        random_state: Seed.
        features: Subset of columns to evaluate (default: all).

    Returns:
        DataFrame indexed by feature with ``importance_mean``, ``importance_std``
        and ``baseline_score``, sorted by importance.
    """
    from ..adapters import to_pandas, to_series

    X = to_pandas(X)
    y = to_series(y)
    if len(X) != len(y):
        raise ValueError("X and y have different lengths")
    adapter = resolve_adapter(model)
    from ._core import is_fitted

    if not is_fitted(adapter):
        logger.warning("[Explain] permutation_importance got an unfitted model; fitting on the "
                       "evaluation data (importances are in-sample)")
    ensure_fitted(adapter, X, y)
    task = task_of(adapter)
    rng = np.random.default_rng(random_state)
    base = score(adapter, X, y, metric, task)
    feats = list(features) if features is not None else list(X.columns)
    rows = []
    for f in feats:
        drops = []
        for _ in range(max(1, int(n_repeats))):
            Xp = X.copy()
            Xp[f] = X[f].to_numpy()[rng.permutation(len(X))]
            drops.append(base - score(adapter, Xp, y, metric, task))
        rows.append({"feature": f, "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops)), "baseline_score": base})
    out = pd.DataFrame(rows).set_index("feature")
    return out.sort_values("importance_mean", ascending=False)


@dataclass
class PartialDependence:
    """Result of :func:`partial_dependence`.

    Attributes:
        feature: The varied feature.
        grid: ``(G,)`` grid values.
        average: ``(G,)`` or ``(G, K)`` partial dependence.
        individual: ``(n, G)`` or ``(n, G, K)`` ICE curves (``None`` for
            ``kind='average'``).
        output_names: Class labels or ``['prediction']``.
    """

    feature: str
    grid: np.ndarray
    average: np.ndarray
    individual: np.ndarray | None
    output_names: list[Any]

    def to_frame(self) -> pd.DataFrame:
        """Average curve as a DataFrame (one column per output)."""
        avg = self.average.reshape(len(self.grid), -1)
        cols = [f"pd_{c}" for c in self.output_names] if avg.shape[1] > 1 else ["pd"]
        df = pd.DataFrame(avg, columns=cols)
        df.insert(0, self.feature, self.grid)
        return df

    def effect_range(self) -> float:
        """``max - min`` of the average curve (max over outputs)."""
        avg = self.average.reshape(len(self.grid), -1)
        return float(np.max(avg.max(axis=0) - avg.min(axis=0)))

    def plot(self, ax: Any = None, output: int = -1, ice: bool = True):
        """Matplotlib PDP (+ICE) plot on an off-screen figure; returns the axes."""
        from matplotlib.figure import Figure

        if ax is None:
            ax = Figure(figsize=(5, 3.5)).add_subplot(111)
        x = np.arange(len(self.grid)) if self.grid.dtype == object else self.grid
        avg = self.average.reshape(len(self.grid), -1)[:, output]
        if ice and self.individual is not None:
            ind = self.individual.reshape(self.individual.shape[0], len(self.grid), -1)
            for row in ind[:, :, output]:
                ax.plot(x, row, color="#9bb7d4", lw=0.6, alpha=0.5)
        ax.plot(x, avg, color="#1f3f66", lw=2.0, label="partial dependence")
        ax.set_xlabel(self.feature)
        ax.set_ylabel(str(self.output_names[output]))
        return ax


def _grid(values: pd.Series, grid: int | Sequence) -> np.ndarray:
    if not isinstance(grid, (int, np.integer)):
        return np.asarray(list(grid))
    if _is_categorical(values):
        return np.asarray(pd.Series(values).dropna().unique().tolist(), dtype=object)
    v = values.dropna().to_numpy(dtype=float)
    uniq = np.unique(v)
    if len(uniq) <= grid:
        return uniq
    return np.unique(np.quantile(v, np.linspace(0.0, 1.0, int(grid))))


def _model_output(adapter: Any, X: pd.DataFrame, task: str) -> np.ndarray:
    if task == "classification":
        return np.asarray(adapter.predict_proba(X), dtype=float)
    return np.asarray(adapter.predict(X), dtype=float).reshape(-1, 1)


def partial_dependence(model: Any, X: Any, feature: str, grid: int | Sequence = 20,
                       kind: str = "average", class_index: Any = None,
                       max_rows: int | None = 500, random_state: int | None = 0
                       ) -> PartialDependence:
    """Partial dependence / ICE of a fitted model on one feature.

    ``PD(z) = (1/n) sum_i f(z, x_{i, -j})`` (Friedman, 2001); ICE keeps the
    per-row curves (Goldstein et al., 2015).

    Args:
        model: Fitted model (anything ``as_adapter`` accepts).
        X: ``(n, d)`` rows over which to average.
        feature: Column to vary.
        grid: Number of quantile grid points (numeric) or explicit values;
            categorical columns use their observed levels.
        kind: ``'average'`` (PDP) or ``'individual'`` (PDP + ICE).
        class_index: Restrict a classifier's output to one class.
        max_rows: Random subsample of ``X`` for speed (``None``: all rows).
        random_state: Seed for the subsample.

    Returns:
        :class:`PartialDependence`.
    """
    from ..adapters import to_pandas

    if kind not in ("average", "individual", "both"):
        raise ValueError("kind must be 'average' or 'individual'")
    X = to_pandas(X)
    if feature not in X.columns:
        raise KeyError(f"feature {feature!r} not in X")
    adapter = resolve_adapter(model)
    ensure_fitted(adapter, None, None)
    task = task_of(adapter)
    if max_rows is not None and len(X) > max_rows:
        idx = np.sort(np.random.default_rng(random_state).choice(len(X), max_rows,
                                                                 replace=False))
        X = X.iloc[idx]
    g = _grid(X[feature], grid)
    n, G = len(X), len(g)
    big = pd.concat([X] * G, ignore_index=True)
    col = np.repeat(g, n)
    try:
        big[feature] = pd.Series(col).astype(X[feature].dtype).to_numpy()
    except (TypeError, ValueError):
        big[feature] = col
    out = _model_output(adapter, big, task)  # (G*n, m)
    m = out.shape[1]
    ice = out.reshape(G, n, m).transpose(1, 0, 2)  # (n, G, m)
    names: list[Any] = (list(np.asarray(adapter.classes_).tolist())
                        if task == "classification" else ["prediction"])
    if class_index is not None and task == "classification":
        from ._core import OutputSpec

        k = OutputSpec(task, adapter.classes_, "proba").class_position(class_index)
        ice = ice[:, :, [k]]
        names = [names[k]]
    avg = ice.mean(axis=0)
    if avg.shape[1] == 1:
        avg, ice = avg[:, 0], ice[:, :, 0]
    return PartialDependence(feature=str(feature), grid=g, average=avg,
                             individual=ice if kind != "average" else None,
                             output_names=names)


def feature_effects_report(model: Any, X: Any, y: Any = None,
                           features: Sequence[str] | None = None, grid: int = 20,
                           n_repeats: int = 5, metric: str | Callable | None = None,
                           class_index: Any = None, random_state: int | None = 0
                           ) -> pd.DataFrame:
    """Per-feature summary of global effects.

    Columns: ``importance_mean`` / ``importance_std`` (permutation importance,
    only when ``y`` is given), ``pd_range`` (size of the partial-dependence
    effect), ``direction`` (``'increasing'``, ``'decreasing'``,
    ``'non-monotone'`` or ``'categorical'`` from the Spearman correlation of
    the PD curve with its grid) and ``pd_spearman``.

    For multiclass models without ``class_index`` the PD range is the largest
    over classes and the direction refers to the last class.
    """
    from scipy.stats import spearmanr

    from ..adapters import to_pandas

    X = to_pandas(X)
    feats = list(features) if features is not None else list(X.columns)
    rows = {f: {} for f in feats}
    if y is not None:
        pi = permutation_importance(model, X, y, metric=metric, n_repeats=n_repeats,
                                    random_state=random_state, features=feats)
        for f in feats:
            rows[f]["importance_mean"] = float(pi.loc[f, "importance_mean"])
            rows[f]["importance_std"] = float(pi.loc[f, "importance_std"])
    for f in feats:
        pd_res = partial_dependence(model, X, f, grid=grid, class_index=class_index,
                                    random_state=random_state)
        rows[f]["pd_range"] = pd_res.effect_range()
        avg = pd_res.average.reshape(len(pd_res.grid), -1)[:, -1]
        if pd_res.grid.dtype == object or len(pd_res.grid) < 3:
            rows[f]["pd_spearman"] = float("nan")
            rows[f]["direction"] = "categorical" if pd_res.grid.dtype == object else (
                "increasing" if avg[-1] > avg[0] else "decreasing")
        else:
            rho = spearmanr(pd_res.grid.astype(float), avg).statistic
            rho = 0.0 if not np.isfinite(rho) else float(rho)
            rows[f]["pd_spearman"] = rho
            rows[f]["direction"] = ("increasing" if rho >= 0.8 else
                                    "decreasing" if rho <= -0.8 else "non-monotone")
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "feature"
    key = "importance_mean" if y is not None else "pd_range"
    return df.sort_values(key, ascending=False)
