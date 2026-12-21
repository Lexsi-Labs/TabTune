"""CV+ and jackknife+ prediction intervals (Barber, Candes, Ramdas & Tibshirani, 2021).

Split conformal wastes data: the calibration split never trains the model.
CV+ and jackknife+ ("Predictive inference with the jackknife+", Annals of
Statistics 49(1)) use every row for both. The data are split into ``K``
folds; for each fold a model :math:`\\hat\\mu_{-k}` is refitted on the other
folds and the out-of-fold residual :math:`R_i = |y_i - \\hat\\mu_{-k(i)}(x_i)|`
is recorded. The interval for a test point is (Eq. (9) of the paper)

.. math::

    \\Big[\\hat q^-_{\\alpha}\\{\\hat\\mu_{-k(i)}(x) - R_i\\},\\;
          \\hat q^+_{\\alpha}\\{\\hat\\mu_{-k(i)}(x) + R_i\\}\\Big],

with :math:`\\hat q^+_\\alpha` the :math:`\\lceil (1-\\alpha)(n+1) \\rceil`-th
smallest value and :math:`\\hat q^-_\\alpha` the
:math:`\\lfloor \\alpha (n+1) \\rfloor`-th smallest. The worst-case guarantee is
:math:`1 - 2\\alpha` (jackknife+) / :math:`1 - 2\\alpha - \\sqrt{2/n}` (CV+); in
practice coverage sits at :math:`\\approx 1 - \\alpha`. Jackknife+ is the
``K = n`` special case.

For in-context learners, whose "fit" is a context write and whose cost is the
forward pass, :meth:`CVPlusRegressor.fit_predict_interval` (new in this
release) conditions each fold model once and predicts its out-of-fold rows
*and* the test rows in the same call (``K`` forward calls instead of ``2 K``);
the interval is identical to ``fit`` + ``predict_interval``.

Refits go through :func:`tabtune.adapters.as_adapter` and ``fit_context``, so
the model can be an unfitted scikit-learn estimator, a ``TabularPipeline``
(cheap context swaps for in-context learners), an adapter, or a zero-argument
factory returning any of these.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["CVPlusRegressor", "JackknifePlusRegressor"]


def _fresh_adapter(model: Any) -> Any:
    """Return an independent adapter for one refit."""
    from ..adapters import as_adapter

    is_factory = isinstance(model, type) or (
        callable(model) and not any(hasattr(model, a) for a in ("fit", "fit_context", "predict"))
    )
    if is_factory:
        return as_adapter(model(), task_type="regression")
    adapter = as_adapter(model, task_type="regression")
    pipe = getattr(adapter, "pipeline", None)
    if pipe is not None and not getattr(pipe, "_is_fitted", False):
        return copy.deepcopy(adapter)
    spawn = getattr(adapter, "spawn", None)
    if callable(spawn):
        return spawn()
    return copy.deepcopy(adapter)


class CVPlusRegressor:
    """CV+ prediction intervals with ``K``-fold refits.

    Args:
        model: Unfitted regressor template, ``TabularPipeline``, adapter, or a
            zero-argument factory.
        n_folds: Number of folds ``K`` (``>= 2``).
        alpha: Target miscoverage.
        random_state: Seed for the fold assignment.

    Attributes:
        fold_models_: The ``K`` refitted adapters.
        residuals_: Out-of-fold absolute residuals ``(n,)``.
        fold_of_: Fold index of each training row ``(n,)``.
    """

    def __init__(self, model: Any, n_folds: int = 10, alpha: float = 0.1, *,
                 random_state: int | None = 0, chunk_size: int = 2048) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha}")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.model = model
        self.n_folds = int(n_folds)
        self.alpha = float(alpha)
        self.random_state = random_state
        self.chunk_size = int(chunk_size)
        self.fold_models_: list[Any] | None = None
        self.residuals_: np.ndarray | None = None
        self.fold_of_: np.ndarray | None = None

    def _folds(self, n: int) -> np.ndarray:
        k = min(self.n_folds, n)
        perm = np.random.default_rng(self.random_state).permutation(n)
        fold = np.empty(n, dtype=int)
        fold[perm] = np.arange(n) % k
        return fold

    def fit(self, X: Any, y: Any) -> CVPlusRegressor:
        """Refit one model per fold and record out-of-fold residuals.

        Args:
            X: Features ``(n, d)`` (DataFrame or array).
            y: Targets ``(n,)``.
        """
        from ..adapters import to_pandas, to_series

        X = to_pandas(X)
        y = to_series(y).astype(float)
        n = len(X)
        if len(y) != n:
            raise ValueError(f"X has {n} rows but y has {len(y)}")
        if n < 3:
            raise ValueError("CV+ needs at least 3 rows")
        self._fit(X, y, None)
        return self

    def _fit(self, X: Any, y: Any, X_test: Any) -> np.ndarray | None:
        """Fold fits; returns the ``(m, K)`` test predictions when ``X_test`` is given."""
        n = len(X)
        fold = self._folds(n)
        k = int(fold.max()) + 1
        models, residuals = [], np.empty(n)
        test_preds = []
        for f in range(k):
            test = fold == f
            adapter = _fresh_adapter(self.model)
            tr, te = np.flatnonzero(~test), np.flatnonzero(test)
            adapter.fit_context(X.iloc[tr], y.iloc[tr])
            if X_test is None:
                pred = np.asarray(adapter.predict(X.iloc[te]), dtype=float).ravel()
            else:
                import pandas as pd

                both = pd.concat([X.iloc[te], X_test], axis=0, ignore_index=True)
                out = np.asarray(adapter.predict(both), dtype=float).ravel()
                pred = out[: len(te)]
                test_preds.append(out[len(te):])
            residuals[test] = np.abs(y.to_numpy()[test] - pred)
            models.append(adapter)
        self.fold_models_, self.residuals_, self.fold_of_ = models, residuals, fold
        logger.info("[Conformal] %s fitted %d fold models on n=%d", type(self).__name__, k, n)
        if X_test is None:
            return None
        return np.column_stack(test_preds)

    def fit_predict_interval(self, X: Any, y: Any,
                             X_test: Any) -> tuple[np.ndarray, np.ndarray]:
        """Fit and return ``(lower, upper)`` for ``X_test`` with batched fold queries.

        Each fold model predicts its out-of-fold rows and ``X_test`` in one call. The
        result equals ``fit(X, y).predict_interval(X_test)`` for models whose
        predictions do not depend on which other query rows share the call.
        """
        from ..adapters import to_pandas, to_series

        X = to_pandas(X)
        y = to_series(y).astype(float)
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if len(X) < 3:
            raise ValueError("CV+ needs at least 3 rows")
        X_test = to_pandas(X_test)
        X_test = X_test.reset_index(drop=True)
        preds = self._fit(X, y, X_test)
        return self._cv_plus_interval(preds, len(X_test))

    calibrate = fit

    def _require(self) -> None:
        if self.fold_models_ is None:
            raise RuntimeError("call fit(X, y) first")

    def predict_interval(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` arrays of shape ``(m,)``."""
        from ..adapters import to_pandas

        self._require()
        X = to_pandas(X)
        preds = np.column_stack([np.asarray(m.predict(X), dtype=float).ravel()
                                 for m in self.fold_models_])  # (m, K)
        return self._cv_plus_interval(preds, len(X))

    def _cv_plus_interval(self, preds: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.residuals_)
        k_hi = math.ceil((1.0 - self.alpha) * (n + 1))
        k_lo = math.floor(self.alpha * (n + 1))
        lower = np.full(m, -np.inf)
        upper = np.full(m, np.inf)
        for start in range(0, m, self.chunk_size):
            sl = slice(start, start + self.chunk_size)
            mu = preds[sl][:, self.fold_of_]  # (c, n): mu_{-k(i)}(x)
            if k_hi <= n:
                upper[sl] = np.partition(mu + self.residuals_, k_hi - 1, axis=1)[:, k_hi - 1]
            if k_lo >= 1:
                lower[sl] = np.partition(mu - self.residuals_, k_lo - 1, axis=1)[:, k_lo - 1]
        if k_hi > n or k_lo < 1:
            logger.warning("[Conformal] n=%d too small for alpha=%.3f; interval is unbounded",
                           n, self.alpha)
        return lower, upper

    def predict(self, X: Any) -> np.ndarray:
        """Point prediction: mean of the fold models."""
        from ..adapters import to_pandas

        self._require()
        X = to_pandas(X)
        return np.mean([np.asarray(m.predict(X), dtype=float).ravel()
                        for m in self.fold_models_], axis=0)

    def coverage(self, X: Any, y: Any) -> dict[str, float]:
        """``{'coverage', 'avg_width', 'n'}`` on labelled data."""
        truth = np.asarray(getattr(y, "values", y), dtype=float).ravel()
        lo, hi = self.predict_interval(X)
        inside = (truth >= lo) & (truth <= hi)
        return {"coverage": float(inside.mean()), "avg_width": float(np.mean(hi - lo)),
                "n": int(len(truth))}


class JackknifePlusRegressor(CVPlusRegressor):
    """Jackknife+ intervals: CV+ with leave-one-out refits (``K = n``).

    ``n`` refits are needed, so this is meant for cheap models or in-context
    learners with cheap context swaps. ``max_n`` guards against accidental
    huge loops.
    """

    def __init__(self, model: Any, alpha: float = 0.1, *, max_n: int = 5000,
                 chunk_size: int = 512) -> None:
        super().__init__(model, n_folds=2, alpha=alpha, random_state=0, chunk_size=chunk_size)
        self.max_n = int(max_n)

    def _folds(self, n: int) -> np.ndarray:
        if n > self.max_n:
            raise ValueError(f"jackknife+ would need {n} refits (max_n={self.max_n}); "
                             "use CVPlusRegressor instead")
        return np.arange(n)
