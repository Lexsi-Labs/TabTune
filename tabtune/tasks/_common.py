"""Small shared helpers for the task reductions (internal)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..adapters._frames import to_pandas

logger = logging.getLogger(__name__)

__all__ = ["as_frame", "as_matrix", "ConstantClassifier", "fit_binary", "positive_proba",
           "fit_estimator"]


def as_frame(X: Any, columns: list[str] | None = None) -> pd.DataFrame:
    """Return ``X`` as a DataFrame with string column names.

    Args:
        X: array-like (n, d), DataFrame, polars or pyarrow table.
        columns: names to use when ``X`` carries none (numpy input).

    Returns:
        A DataFrame of shape (n, d). Existing DataFrames are not copied.
    """
    df = to_pandas(X, columns)
    if not all(isinstance(c, str) for c in df.columns):
        df = df.set_axis([str(c) for c in df.columns], axis=1)
    if columns is not None and list(df.columns) != list(columns):
        if set(df.columns) == set(columns):
            df = df[list(columns)]
        elif df.shape[1] == len(columns):
            df = df.set_axis(list(columns), axis=1)
        else:
            raise ValueError(f"X has {df.shape[1]} columns, expected {len(columns)}")
    return df


def as_matrix(Y: Any, prefix: str = "y") -> tuple[np.ndarray, list[str]]:
    """Return a 2-D target matrix (n, T) and its column names."""
    if isinstance(Y, pd.DataFrame):
        return Y.to_numpy(), [str(c) for c in Y.columns]
    if isinstance(Y, pd.Series):
        return Y.to_numpy().reshape(-1, 1), [str(Y.name) if Y.name is not None else f"{prefix}0"]
    arr = np.asarray(Y)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"targets must be 1-D or 2-D, got shape {arr.shape}")
    return arr, [f"{prefix}{j}" for j in range(arr.shape[1])]


class ConstantClassifier:
    """Fallback 'model' for a binary sub-problem whose labels are all equal.

    Many classifiers refuse single-class targets; a reduction (one label of a
    multilabel problem, a late survival interval ...) can legitimately be
    constant, so this stub predicts the observed constant probability.
    """

    def __init__(self, value: float) -> None:
        self.value = float(value)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.value), np.full(n, self.value)])

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), int(self.value >= 0.5))


def fit_binary(factory, X: pd.DataFrame, y: np.ndarray):
    """Fit a fresh classifier on a 0/1 target, or a constant stub if single-class.

    Args:
        factory: zero-argument callable returning an unfitted classifier.
        X: features (n, d).
        y: binary target (n,).
    """
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return ConstantClassifier(float(y[0]) if len(y) else 0.0)
    est = factory()
    est.fit(X, pd.Series(y))
    return est


def fit_estimator(factory, X: pd.DataFrame, y, sample_weight=None):
    """Fit a fresh estimator, passing ``sample_weight`` only if supported."""
    est = factory()
    if sample_weight is not None:
        try:
            est.fit(X, y, sample_weight=sample_weight)
            return est
        except TypeError:
            logger.debug("[Tasks] %s does not accept sample_weight; ignoring it",
                         type(est).__name__)
    est.fit(X, y)
    return est


def positive_proba(est, X: pd.DataFrame, positive=1) -> np.ndarray:
    """Probability of the ``positive`` class, shape (n,) (0 if never seen)."""
    proba = np.asarray(est.predict_proba(X), dtype=float)
    classes = list(getattr(est, "classes_", range(proba.shape[1])))
    for j, c in enumerate(classes):
        try:
            if c == positive or (isinstance(c, (bool, np.bool_)) and bool(c) == bool(positive)):
                return proba[:, j]
        except Exception:  # pragma: no cover - exotic label types
            continue
    return np.zeros(proba.shape[0])
