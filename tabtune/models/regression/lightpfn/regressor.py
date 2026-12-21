"""LightPFN regression wrapper for TabTune pipeline compatibility.

Mirrors the other regression wrappers: a thin sklearn-friendly adapter that
normalises inputs (sparse to dense) before delegating to the vendored
estimator. ``predict`` is LightPFN's point prediction (the predictive mean);
``predict_quantiles`` returns its quantiles.
"""
from __future__ import annotations

import logging

import pandas as pd
from scipy.sparse import issparse

from tabtune.models.lightpfn.tabtune_support import LightPFNTabTuneRegressor

logger = logging.getLogger(__name__)


class LightPFNRegressorWrapper(LightPFNTabTuneRegressor):
    """Wrapper for the LightPFN regressor, for TabTune pipeline compatibility."""

    def __init__(self, tuning_strategy: str = "inference", **kwargs):
        if tuning_strategy not in ("inference", "finetune", "peft"):
            raise ValueError(
                f"Regression supports 'inference', 'finetune' or 'peft'. Got: {tuning_strategy!r}"
            )
        filtered = {
            k: v for k, v in kwargs.items() if k not in ("task_type", "tuning_strategy")
        }
        super().__init__(tuning_strategy=tuning_strategy, **filtered)

    @staticmethod
    def _densify(X):
        if issparse(X):
            return X.toarray()
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                if isinstance(X[col].dtype, pd.SparseDtype):
                    X = X.copy()
                    X[col] = X[col].sparse.to_dense()
        return X

    def fit(self, X, y, cat="auto"):
        return super().fit(self._densify(X), y, cat=cat)

    def predict(self, X):
        return super().predict(self._densify(X))

    def predict_quantiles(self, X, quantiles=None):
        return super().predict_quantiles(self._densify(X), quantiles=quantiles)
