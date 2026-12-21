"""Ordinal classification via the Frank & Hall (2001) cumulative decomposition.

Frank, E. & Hall, M. (2001). "A Simple Approach to Ordinal Classification",
ECML. For ``K`` ordered classes ``c_0 < ... < c_{K-1}`` we train ``K - 1``
binary heads estimating ``P(y > c_k | x)``. Class probabilities follow from

    P(c_0)     = 1 - P(y > c_0)
    P(c_k)     = P(y > c_{k-1}) - P(y > c_k)          (0 < k < K-1)
    P(c_{K-1}) = P(y > c_{K-2})

Independent heads can produce non-monotone cumulative estimates (and hence
negative class probabilities); we apply a monotone correction making
``P(y > c_k)`` non-increasing in ``k`` (running minimum) before differencing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ._common import as_frame, fit_binary, positive_proba
from .base import TaskWrapper

logger = logging.getLogger(__name__)

__all__ = ["OrdinalClassifier", "ordinal_mae"]


class OrdinalClassifier(TaskWrapper):
    """Frank & Hall ordinal classifier.

    Args:
        base: base binary classifier (see :func:`make_base`).
        classes: the ordered class labels. ``None`` sorts the observed labels.

    Attributes:
        classes_: ordered class labels, shape (K,).
        estimators_: ``K - 1`` fitted heads for ``P(y > classes_[k])``.
    """

    task_name: ClassVar[str] = "ordinal"
    base_task: ClassVar[str] = "classification"

    def __init__(self, base: Any = None, classes: Sequence | None = None) -> None:
        self.base = base
        self.classes = classes

    def _ranks(self, y) -> np.ndarray:
        lookup = {c: i for i, c in enumerate(self.classes_.tolist())}
        try:
            return np.array([lookup[v] for v in pd.Series(y).tolist()], dtype=int)
        except KeyError as exc:
            raise ValueError(f"label {exc.args[0]!r} not in classes {self.classes_.tolist()}") \
                from None

    def fit(self, X, y) -> OrdinalClassifier:
        """Fit ``K - 1`` cumulative binary heads.

        Args:
            X: features (n, d).
            y: ordinal labels (n,).
        """
        Xd = as_frame(X)
        ys = pd.Series(np.asarray(y).ravel())
        if len(Xd) != len(ys):
            raise ValueError(f"X has {len(Xd)} rows but y has {len(ys)}")
        if self.classes is not None:
            self.classes_ = np.asarray(list(self.classes))
        else:
            self.classes_ = np.asarray(sorted(pd.unique(ys)))
        if len(self.classes_) < 2:
            raise ValueError("OrdinalClassifier needs at least two classes")
        ranks = self._ranks(ys)
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.estimators_ = [fit_binary(self._make_base, Xd, (ranks > k).astype(int))
                            for k in range(len(self.classes_) - 1)]
        logger.info("[Tasks] OrdinalClassifier fitted %d cumulative heads", len(self.estimators_))
        return self

    def predict_cumulative(self, X) -> np.ndarray:
        """Monotone-corrected ``P(y > c_k)``, shape (n, K - 1), non-increasing in k."""
        check_is_fitted(self, "estimators_")
        Xd = as_frame(X, list(self.feature_names_in_))
        cum = np.column_stack([positive_proba(e, Xd) for e in self.estimators_])
        cum = np.clip(cum, 0.0, 1.0)
        return np.minimum.accumulate(cum, axis=1)

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities over the ordered ``classes_``, shape (n, K)."""
        cum = self.predict_cumulative(X)
        n = cum.shape[0]
        upper = np.column_stack([np.ones(n), cum])
        lower = np.column_stack([cum, np.zeros(n)])
        proba = np.clip(upper - lower, 0.0, None)
        s = proba.sum(axis=1, keepdims=True)
        return proba / np.where(s > 0, s, 1.0)

    def predict(self, X) -> np.ndarray:
        """Most probable class (Frank & Hall decision rule)."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_expected_rank(self, X) -> np.ndarray:
        """Expected class rank ``E[rank(y)] = sum_k P(y > c_k)``, shape (n,)."""
        return self.predict_cumulative(X).sum(axis=1)

    def score(self, X, y, sample_weight=None) -> float:
        """Accuracy."""
        from sklearn.metrics import accuracy_score

        return float(accuracy_score(y, self.predict(X), sample_weight=sample_weight))


def ordinal_mae(y_true, y_pred, classes: Sequence | None = None) -> float:
    """Mean absolute error in rank space.

    Args:
        y_true, y_pred: ordinal labels (n,).
        classes: the ordered label set; ``None`` sorts the union of labels.

    Returns:
        ``mean(|rank(y_true) - rank(y_pred)|)``.
    """
    yt = pd.Series(np.asarray(y_true).ravel())
    yp = pd.Series(np.asarray(y_pred).ravel())
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred differ in length")
    order = list(classes) if classes is not None else sorted(set(yt) | set(yp))
    lookup = {c: i for i, c in enumerate(order)}
    try:
        rt = np.array([lookup[v] for v in yt])
        rp = np.array([lookup[v] for v in yp])
    except KeyError as exc:
        raise ValueError(f"label {exc.args[0]!r} not in classes") from None
    return float(np.mean(np.abs(rt - rp)))
