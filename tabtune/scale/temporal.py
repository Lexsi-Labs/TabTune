"""Recency-aware context selection for drifting data.

Under concept drift the most useful context rows are the recent ones. Two
modes are provided:

* ``'recent'``: keep the ``max_rows`` most recent rows (a sliding window);
* ``'weighted_sample'``: sample ``max_rows`` rows without replacement with
  probability proportional to ``0.5 ** (age / half_life)`` (exponential
  forgetting), so old rows are still occasionally represented.

The time column is dropped before rows reach the model unless
``keep_time=True``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ._base import ABSENT_CLASS_PSEUDOCOUNT, AdapterStrategy, ClassPrior, predict_on

__all__ = ["TemporalContext"]

logger = logging.getLogger(__name__)


def _as_float_time(col: pd.Series) -> tuple[np.ndarray, str]:
    """Numeric time (days for datetimes) and its unit label."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.astype("int64").to_numpy() / 86_400e9, "days"
    if not pd.api.types.is_numeric_dtype(col):
        parsed = pd.to_datetime(col, errors="coerce")
        if parsed.notna().all():
            return parsed.astype("int64").to_numpy() / 86_400e9, "days"
        raise ValueError(f"time column {col.name!r} is neither numeric nor datetime")
    return col.to_numpy(dtype=float), "units"


class TemporalContext(AdapterStrategy):
    """Select the context by recency.

    Args:
        base: Model to drive.
        time_column: Name of the time column in ``X`` (numeric or datetime).
        half_life: Half-life of the recency weight in time units (days for
            datetimes). Default: a quarter of the context's time span.
        max_rows: Rows to keep (default: envelope ``max_rows`` or all rows).
        mode: ``'recent'`` or ``'weighted_sample'``.
        keep_time: Pass the time column to the model as a feature.
        random_state: Seed for ``'weighted_sample'``.
        absent_class_pseudocount: Smoothing of classes missing from the kept
            rows (see :class:`~tabtune.scale._base.ClassPrior`); ``0`` keeps
            the zero column.
    """

    def __init__(self, base: Any = None, time_column: str | None = None,
                 half_life: float | None = None, max_rows: int | None = None,
                 mode: str = "recent", keep_time: bool = False, random_state: int = 0,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT) -> None:
        self.base = base
        self.time_column = time_column
        self.half_life = half_life
        self.max_rows = max_rows
        self.mode = mode
        self.keep_time = keep_time
        self.random_state = random_state
        self.absent_class_pseudocount = absent_class_pseudocount

    def _model_columns(self) -> list[str]:
        if self.keep_time:
            return list(self.columns_)
        return [c for c in self.columns_ if c != self.time_column]

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.time_column is None or self.time_column not in X.columns:
            raise ValueError(f"time_column {self.time_column!r} not found in X")
        if self.mode not in ("recent", "weighted_sample"):
            raise ValueError("mode must be 'recent' or 'weighted_sample'")
        t, unit = _as_float_time(X[self.time_column])
        n = len(X)
        cap = self.max_rows or self.base_.capabilities.max_rows or n
        cap = int(min(cap, n))
        span = float(np.nanmax(t) - np.nanmin(t)) if n > 1 else 0.0
        half_life = self.half_life if self.half_life is not None else max(span / 4.0, 1e-12)
        if half_life <= 0:
            raise ValueError("half_life must be positive")
        age = np.nanmax(t) - t
        age = np.where(np.isfinite(age), age, np.nanmax(age) if np.isfinite(age).any() else 0.0)
        weights = 0.5 ** (age / half_life)
        if self.mode == "recent" or cap >= n:
            order = np.argsort(-t, kind="stable")
            idx = np.sort(order[:cap])
        else:
            rng = np.random.default_rng(self.random_state)
            p = weights / weights.sum()
            idx = np.sort(rng.choice(n, size=cap, replace=False, p=p))
        self.half_life_ = half_life
        self.time_unit_ = unit
        self.weights_ = weights
        self.selected_indices_ = idx
        self.prior_ = (ClassPrior(y, self.classes_, self.absent_class_pseudocount)
                       if self.task_type_ == "classification" else None)
        cols = self._model_columns()
        if not cols:
            raise ValueError("no feature left after dropping the time column")
        logger.info("[Scale] TemporalContext(%s): kept %d/%d rows (half-life %.4g %s)",
                    self.mode, len(idx), n, half_life, unit)
        self.base_.fit_context(X.iloc[idx][cols], y.iloc[idx])

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        return predict_on(self.base_, Xq[self._model_columns()], self.task_type_, self.classes_,
                          getattr(self, "prior_", None), self.selected_indices_)
