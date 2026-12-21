"""Feature selection for tables wider than a model's ``max_features``.

Subspace bagging (``SubsampleBagging(feature_fraction=F/d)``) covers moderately
wide tables: every bag sees a random ``F``-column subspace and the ensemble
sees all columns. Far wider tables (``d > 4F``) would need so many bags that
a single supervised selection is the better trade: :class:`FeatureSelect`
keeps the ``k`` columns with the highest relevance score on the context and
conditions the base model on them.

Scores (all computed once on the context, never on queries):

* ``'f_score'`` (default): ANOVA F statistic for classification / squared
  Pearson correlation with ``y`` for regression, on median-imputed numeric
  columns; categorical columns are scored through their integer codes'
  per-level target means (a one-way ANOVA on levels).
* ``'variance'``: unsupervised variance of the standardised-by-range column.

Ties are broken by column order, so the selection is deterministic.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ._base import AdapterStrategy, predict_on

__all__ = ["FeatureSelect", "score_features"]

logger = logging.getLogger(__name__)


def _numeric(col: pd.Series, y: np.ndarray | None, task: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(col):
        codes = col.astype("category").cat.codes.to_numpy().astype(float)
        codes[codes < 0] = np.nan
        if y is None or task == "classification":
            return codes
        # target-mean encoding of the levels (one-way ANOVA on levels)
        frame = pd.DataFrame({"c": codes, "y": y})
        means = frame.groupby("c")["y"].mean()
        return frame["c"].map(means).to_numpy(dtype=float)
    return pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)


def score_features(X: pd.DataFrame, y: pd.Series | None, task: str = "classification",
                   method: str = "f_score") -> np.ndarray:
    """Relevance score per column of ``X`` (higher is better)."""
    if method not in ("f_score", "variance"):
        raise ValueError("method must be 'f_score' or 'variance'")
    yv = None if y is None else np.asarray(y)
    scores = np.zeros(X.shape[1])
    for j, c in enumerate(X.columns):
        v = _numeric(X[c], yv, task)
        ok = np.isfinite(v)
        if ok.sum() < 3:
            continue
        med = np.median(v[ok])
        v = np.where(ok, v, med)
        sd = v.std()
        if sd <= 1e-12:
            continue
        if method == "variance" or yv is None:
            rng = v.max() - v.min()
            scores[j] = float(np.var(v / rng)) if rng > 0 else 0.0
            continue
        if task == "classification":
            labels, inv = np.unique(yv.astype(str), return_inverse=True)
            k = len(labels)
            if k < 2:
                continue
            grand = v.mean()
            counts = np.bincount(inv)
            means = np.bincount(inv, weights=v) / np.maximum(counts, 1)
            between = float(np.sum(counts * (means - grand) ** 2)) / (k - 1)
            within = float(np.sum((v - means[inv]) ** 2)) / max(len(v) - k, 1)
            scores[j] = between / max(within, 1e-12)
        else:
            yy = yv.astype(float)
            ysd = yy.std()
            if ysd <= 1e-12:
                continue
            r = float(np.mean((v - v.mean()) * (yy - yy.mean())) / (sd * ysd))
            scores[j] = r * r
    return scores


class FeatureSelect(AdapterStrategy):
    """Condition the base model on the ``k`` most relevant columns.

    Args:
        base: Model to drive.
        k: Columns to keep (default: the base's envelope ``max_features``).
        method: ``'f_score'`` or ``'variance'`` (see the module docstring).
    """

    def __init__(self, base: Any = None, k: int | None = None, method: str = "f_score") -> None:
        self.base = base
        self.k = k
        self.method = method

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        k = self.k or self.base_.capabilities.max_features or X.shape[1]
        k = int(min(k, X.shape[1]))
        if k < 1:
            raise ValueError("k must be >= 1")
        scores = score_features(X, y, self.task_type_, self.method)
        order = np.argsort(-scores, kind="stable")[:k]
        self.selected_ = [X.columns[j] for j in np.sort(order)]
        self.scores_ = pd.Series(scores, index=X.columns)
        logger.info("[Scale] FeatureSelect(%s): %d -> %d columns", self.method, X.shape[1], k)
        self.base_.fit_context(X[self.selected_], y)

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        return predict_on(self.base_, Xq[self.selected_], self.task_type_, self.classes_)
