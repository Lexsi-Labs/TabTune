"""Numeric representation of mixed-type rows for distances (retrieval, routing)."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["FeatureSpace"]

_MAX_LEVELS = 32


class FeatureSpace:
    """Map a mixed-type DataFrame to a dense float matrix for distance search.

    Numeric columns are median-imputed and (optionally) standardized;
    datetimes become seconds since the epoch; other columns are one-hot
    encoded over their ``_MAX_LEVELS`` most frequent context levels (unseen
    levels map to the all-zero vector).

    Args:
        standardize: Z-score numeric columns using context statistics.
    """

    def __init__(self, standardize: bool = True) -> None:
        self.standardize = standardize

    def fit(self, X: pd.DataFrame) -> FeatureSpace:
        self.numeric_: list[str] = []
        self.levels_: dict[str, list] = {}
        self.center_: dict[str, float] = {}
        self.scale_: dict[str, float] = {}
        # Kept apart from ``center_`` so that non-string column names work and a
        # real column named "<c>__median" cannot collide with an imputation value.
        self.median_: dict = {}
        for c in X.columns:
            col = X[c]
            if pd.api.types.is_bool_dtype(col) or not (
                    pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col)):
                self.levels_[c] = list(col.astype(str).value_counts().index[:_MAX_LEVELS])
                continue
            v = self._num(col)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            v = np.where(np.isfinite(v), v, med)
            self.numeric_.append(c)
            if self.standardize:
                sd = float(np.std(v))
                self.center_[c] = float(np.mean(v))
                self.scale_[c] = sd if sd > 1e-12 else 1.0
            else:
                self.center_[c], self.scale_[c] = 0.0, 1.0
            self.median_[c] = med
        return self

    @staticmethod
    def _num(col: pd.Series) -> np.ndarray:
        if pd.api.types.is_datetime64_any_dtype(col):
            return (col.astype("int64").to_numpy() / 1e9).astype(float)
        return pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Return a ``(n, d')`` float32 matrix."""
        parts = []
        for c in self.numeric_:
            v = self._num(X[c])
            v = np.where(np.isfinite(v), v, self.median_[c])
            parts.append(((v - self.center_[c]) / self.scale_[c])[:, None])
        for c, levels in self.levels_.items():
            s = X[c].astype(str).to_numpy()
            parts.append(np.stack([(s == lv) for lv in levels], axis=1).astype(float)
                         if levels else np.zeros((len(X), 0)))
        if not parts:
            return np.zeros((len(X), 1), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
