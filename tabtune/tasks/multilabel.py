"""Multilabel classification by reduction to binary classification heads.

Two classic reductions are provided:

* :class:`BinaryRelevance` - one independent binary classifier per label
  (Tsoumakas & Katakis, 2007).
* :class:`ClassifierChain` - label ``j`` is predicted from ``X`` and the
  previous labels in the chain (Read et al., 2011, "Classifier chains for
  multi-label classification"), which lets the model exploit label
  dependencies.

Any base model accepted by :func:`tabtune.tasks.base.make_base` (a registry
name, a ``TabTuneClassifier``, an adapter or an sklearn classifier) powers the
binary heads.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ._common import as_frame, as_matrix, fit_binary, positive_proba
from .base import TaskWrapper

logger = logging.getLogger(__name__)

__all__ = ["BinaryRelevance", "ClassifierChain", "multilabel_metrics"]


def _check_label_matrix(Y: Any) -> tuple[np.ndarray, list[str]]:
    arr, names = as_matrix(Y, prefix="label")
    try:
        arr = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("multilabel targets must be a 0/1 matrix") from exc
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError("multilabel targets must contain only 0/1 values")
    return arr.astype(int), names


class BinaryRelevance(TaskWrapper):
    """One binary classifier per label.

    Args:
        base: base model for each binary head (see :func:`make_base`).
        threshold: probability threshold used by :meth:`predict`.

    Attributes:
        labels_: label names (DataFrame columns or ``label0..``).
        estimators_: list of fitted binary classifiers, one per label.
    """

    task_name: ClassVar[str] = "multilabel"
    base_task: ClassVar[str] = "classification"

    def __init__(self, base: Any = None, threshold: float = 0.5) -> None:
        self.base = base
        self.threshold = threshold

    def fit(self, X, Y) -> BinaryRelevance:
        """Fit one head per label.

        Args:
            X: features, shape (n, d).
            Y: 0/1 label matrix, shape (n, L) (DataFrame or array).
        """
        Xd = as_frame(X)
        Ym, names = _check_label_matrix(Y)
        if len(Xd) != len(Ym):
            raise ValueError(f"X has {len(Xd)} rows but Y has {len(Ym)}")
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.labels_ = names
        self.estimators_ = [fit_binary(self._make_base, Xd, Ym[:, j])
                            for j in range(Ym.shape[1])]
        logger.info("[Tasks] BinaryRelevance fitted %d label heads", len(self.estimators_))
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Positive-class probabilities, shape (n, L)."""
        check_is_fitted(self, "estimators_")
        Xd = as_frame(X, list(self.feature_names_in_))
        return np.column_stack([positive_proba(e, Xd) for e in self.estimators_])

    def predict(self, X) -> np.ndarray:
        """0/1 label predictions, shape (n, L)."""
        return (self.predict_proba(X) >= self.threshold).astype(int)


class ClassifierChain(TaskWrapper):
    """Classifier chain over the labels.

    During training label ``order[j]`` is fit on ``X`` plus the *true* values
    of the labels earlier in the chain; at prediction time the earlier labels
    are replaced by the chain's own hard (thresholded) predictions, as in
    Read et al. (2011).

    Args:
        base: base model for each binary head.
        order: ``None`` (label order), ``'random'`` (seeded permutation) or an
            explicit sequence of label indices.
        random_state: seed for ``order='random'``.
        threshold: probability threshold for the hard predictions.

    Attributes:
        order_: the label order used (indices into ``labels_``).
    """

    task_name: ClassVar[str] = "multilabel_chain"
    base_task: ClassVar[str] = "classification"

    def __init__(self, base: Any = None, order: Any = None, random_state: int = 0,
                 threshold: float = 0.5) -> None:
        self.base = base
        self.order = order
        self.random_state = random_state
        self.threshold = threshold

    def _resolve_order(self, n_labels: int) -> list[int]:
        if self.order is None:
            return list(range(n_labels))
        if isinstance(self.order, str):
            if self.order != "random":
                raise ValueError("order must be None, 'random' or a sequence of indices")
            return [int(i) for i in np.random.default_rng(self.random_state).permutation(n_labels)]
        order = [int(i) for i in self.order]
        if sorted(order) != list(range(n_labels)):
            raise ValueError(f"order must be a permutation of range({n_labels})")
        return order

    @staticmethod
    def _chain_col(name: str) -> str:
        return f"__chain_{name}"

    def fit(self, X, Y) -> ClassifierChain:
        """Fit the chain. ``Y`` is an (n, L) 0/1 matrix."""
        Xd = as_frame(X)
        Ym, names = _check_label_matrix(Y)
        if len(Xd) != len(Ym):
            raise ValueError(f"X has {len(Xd)} rows but Y has {len(Ym)}")
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.labels_ = names
        self.order_ = self._resolve_order(Ym.shape[1])
        Z = Xd.copy()
        self.estimators_ = []
        for j in self.order_:
            self.estimators_.append(fit_binary(self._make_base, Z, Ym[:, j]))
            Z[self._chain_col(names[j])] = Ym[:, j].astype(float)
        logger.info("[Tasks] ClassifierChain fitted %d heads (order=%s)", len(self.estimators_),
                    self.order_)
        return self

    def _run(self, X) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        Z = as_frame(X, list(self.feature_names_in_)).copy()
        proba = np.zeros((len(Z), len(self.labels_)))
        for est, j in zip(self.estimators_, self.order_, strict=True):
            p = positive_proba(est, Z)
            proba[:, j] = p
            Z[self._chain_col(self.labels_[j])] = (p >= self.threshold).astype(float)
        return proba

    def predict_proba(self, X) -> np.ndarray:
        """Positive-class probabilities, shape (n, L) (conditional on the chain)."""
        return self._run(X)

    def predict(self, X) -> np.ndarray:
        """0/1 label predictions, shape (n, L)."""
        return (self._run(X) >= self.threshold).astype(int)


def multilabel_metrics(Y_true, Y_pred, Y_proba=None) -> dict[str, float]:
    """Standard multilabel metrics.

    Args:
        Y_true: (n, L) 0/1 ground truth.
        Y_pred: (n, L) 0/1 predictions.
        Y_proba: optional (n, L) scores for ranking metrics.

    Returns:
        dict with ``hamming_loss``, ``subset_accuracy``, ``f1_micro``,
        ``f1_macro`` and (if ``Y_proba``) ``lrap`` (label ranking average
        precision).
    """
    from sklearn.metrics import (
        f1_score,
        hamming_loss,
        label_ranking_average_precision_score,
    )

    yt, _ = _check_label_matrix(Y_true)
    yp, _ = _check_label_matrix(Y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch {yt.shape} vs {yp.shape}")
    out = {
        "hamming_loss": float(hamming_loss(yt, yp)),
        "subset_accuracy": float(np.mean(np.all(yt == yp, axis=1))),
        "f1_micro": float(f1_score(yt, yp, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
    }
    if Y_proba is not None:
        proba = np.asarray(pd.DataFrame(Y_proba).to_numpy(), dtype=float)
        if proba.shape != yt.shape:
            raise ValueError(f"Y_proba shape {proba.shape} != {yt.shape}")
        out["lrap"] = float(label_ranking_average_precision_score(yt, proba))
    return out
