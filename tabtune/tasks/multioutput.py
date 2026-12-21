"""Multi-output regression by fitting one regression head per target."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._common import as_frame, as_matrix
from .base import TaskWrapper

logger = logging.getLogger(__name__)

__all__ = ["MultiOutputRegressor"]


class MultiOutputRegressor(TaskWrapper):
    """One independent regressor per target column.

    Args:
        base: base regression model (see :func:`make_base`).

    Attributes:
        targets_: target names.
        estimators_: fitted regressors, one per target.
    """

    task_name: ClassVar[str] = "multioutput_regression"
    base_task: ClassVar[str] = "regression"

    def __init__(self, base: Any = None) -> None:
        self.base = base

    def fit(self, X, Y) -> MultiOutputRegressor:
        """Fit the heads.

        Args:
            X: features (n, d).
            Y: targets (n, T) (a 1-D target is treated as T = 1).
        """
        Xd = as_frame(X)
        Ym, names = as_matrix(Y, prefix="target")
        if len(Xd) != len(Ym):
            raise ValueError(f"X has {len(Xd)} rows but Y has {len(Ym)}")
        Ym = Ym.astype(float)
        if not np.isfinite(Ym).all():
            raise ValueError("targets contain NaN or inf")
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.targets_ = names
        self.estimators_ = []
        for j in range(Ym.shape[1]):
            est = self._make_base()
            est.fit(Xd, Ym[:, j])
            self.estimators_.append(est)
        logger.info("[Tasks] MultiOutputRegressor fitted %d targets", len(self.estimators_))
        return self

    def predict(self, X) -> np.ndarray:
        """Predictions of shape (n, T)."""
        check_is_fitted(self, "estimators_")
        Xd = as_frame(X, list(self.feature_names_in_))
        return np.column_stack([np.asarray(e.predict(Xd), dtype=float).ravel()
                                for e in self.estimators_])

    def score(self, X, Y, sample_weight=None) -> float:
        """Uniform-average R^2 over targets."""
        from sklearn.metrics import r2_score

        Ym, _ = as_matrix(Y)
        return float(r2_score(Ym, self.predict(X), sample_weight=sample_weight))
