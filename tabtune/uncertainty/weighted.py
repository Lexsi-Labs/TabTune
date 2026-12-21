"""Weighted split conformal regression under covariate shift.

Split conformal assumes calibration and test points are exchangeable. Under
*covariate shift* - :math:`P(x)` changes between calibration and deployment
while :math:`P(y \\mid x)` stays put (a new branch's applicant mix, a new
hospital's case mix) - Tibshirani, Barber, Candes & Ramdas (2019,
"Conformal Prediction Under Covariate Shift", NeurIPS) restore validity by
re-weighting the calibration scores with the likelihood ratio
:math:`w(x) = dP_{test}(x) / dP_{cal}(x)`. The threshold for a test point
:math:`x` is the :math:`(1-\\alpha)` quantile of the weighted distribution
(Eq. (6)-(7) of the paper)

.. math::

    \\sum_{i=1}^{n} p_i(x)\\, \\delta_{V_i} + p_{n+1}(x)\\, \\delta_{+\\infty},
    \\qquad p_i(x) = \\frac{w(X_i)}{\\sum_j w(X_j) + w(x)} .

The ratio is unknown in practice; it is estimated with a probabilistic
*domain classifier* trained to separate calibration rows (label 0) from
unlabelled target rows (label 1): :math:`\\hat w(x) = \\frac{\\hat c(x)}{1-\\hat
c(x)} \\cdot \\frac{n_{cal}}{n_{target}}` (Sec. 4 of the paper). The guarantee is
exact for the true ratio and approximate for an estimated one.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .conformal import _check_alpha, _reject_training_frame

logger = logging.getLogger(__name__)

__all__ = ["WeightedConformalRegressor"]


def _numeric(X: Any) -> pd.DataFrame:
    """Numeric design matrix for the domain classifier (one-hot for categoricals)."""
    from ..adapters import to_pandas

    df = to_pandas(X)
    df = pd.get_dummies(df, dummy_na=False).astype(float)
    return df


class WeightedConformalRegressor:
    """Covariate-shift weighted split conformal intervals.

    Args:
        pipeline: Fitted regressor with ``predict``.
        alpha: Target miscoverage.
        domain_classifier: Unfitted sklearn classifier with ``predict_proba``
            used to estimate the likelihood ratio; defaults to a standardised
            ``LogisticRegression``.
        clip: Ratio estimates are clipped to ``[1/clip, clip]`` for stability.

    Attributes:
        scores_: Calibration absolute residuals ``(n,)``.
        cal_weights_: Estimated ratios at the calibration points ``(n,)``.
        effective_sample_size_: Kish ESS of the calibration weights.
    """

    def __init__(self, pipeline: Any, alpha: float = 0.1, *, domain_classifier: Any = None,
                 clip: float = 1e3) -> None:
        if not hasattr(pipeline, "predict"):
            raise TypeError(f"{type(pipeline).__name__} has no predict()")
        self.pipeline = pipeline
        self.alpha = _check_alpha(alpha)
        self.domain_classifier = domain_classifier
        self.clip = float(clip)
        self.scores_: np.ndarray | None = None
        self._X_cal: Any = None
        self._domain: Any = None
        self._columns: list[str] | None = None
        self._fill: pd.Series | None = None
        self._ratio_const = 1.0
        self.cal_weights_: np.ndarray | None = None
        self.effective_sample_size_: float | None = None

    def calibrate(self, X_cal: Any, y_cal: Any) -> WeightedConformalRegressor:
        """Store calibration residuals :math:`|y - \\hat\\mu(x)|`."""
        _reject_training_frame(self.pipeline, X_cal, caller="WeightedConformalRegressor")
        y = np.asarray(getattr(y_cal, "values", y_cal), dtype=float).ravel()
        pred = np.asarray(self.pipeline.predict(X_cal), dtype=float).ravel()
        if pred.shape != y.shape:
            raise ValueError(f"predict returned {pred.shape} for {y.shape} targets")
        self.scores_ = np.abs(y - pred)
        self._X_cal = X_cal
        self._domain = None
        return self

    def fit_shift(self, X_target: Any) -> WeightedConformalRegressor:
        """Fit the domain classifier between calibration and unlabelled target rows."""
        if self.scores_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")
        from sklearn.base import clone

        A = _numeric(self._X_cal)
        B = _numeric(X_target).reindex(columns=A.columns, fill_value=0.0)
        self._columns = list(A.columns)
        # Missing numeric values: impute with the calibration medians (the default
        # LogisticRegression cannot take NaN, so NaN inputs used to raise).
        self._fill = A.median().fillna(0.0)
        A, B = A.fillna(self._fill), B.fillna(self._fill)
        Z = np.vstack([A.to_numpy(), B.to_numpy()])
        d = np.r_[np.zeros(len(A)), np.ones(len(B))]
        if self.domain_classifier is None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        else:
            clf = clone(self.domain_classifier)
        clf.fit(Z, d)
        self._domain = clf
        self._ratio_const = len(A) / max(len(B), 1)
        self.cal_weights_ = self.likelihood_ratio(self._X_cal)
        w = self.cal_weights_
        self.effective_sample_size_ = float(w.sum() ** 2 / np.sum(w ** 2))
        logger.info("[Conformal] weighted conformal: domain classifier fitted, ESS=%.1f of %d",
                    self.effective_sample_size_, len(w))
        return self

    def likelihood_ratio(self, X: Any) -> np.ndarray:
        """Estimated :math:`\\hat w(x)` for every row ``(n,)``."""
        if self._domain is None:
            raise RuntimeError("call fit_shift(X_target) first")
        Z = _numeric(X).reindex(columns=self._columns, fill_value=0.0)
        if self._fill is not None:
            Z = Z.fillna(self._fill)
        Z = Z.to_numpy()
        c = np.clip(self._domain.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6)
        w = c / (1 - c) * self._ratio_const
        return np.clip(w, 1.0 / self.clip, self.clip)

    def _thresholds(self, w_test: np.ndarray) -> np.ndarray:
        order = np.argsort(self.scores_, kind="stable")
        s_sorted = self.scores_[order]
        cumw = np.cumsum(self.cal_weights_[order])
        total = cumw[-1]
        # Smallest score with cumulative normalised weight >= 1 - alpha (Eq. (7)).
        target = (1.0 - self.alpha) * (total + w_test)
        idx = np.searchsorted(cumw, target - 1e-12 * (total + w_test), side="left")
        q = np.full(len(w_test), np.inf)
        ok = idx < len(s_sorted)
        q[ok] = s_sorted[idx[ok]]
        if (~ok).any():
            logger.warning("[Conformal] %d test points get infinite intervals (weight mass of "
                           "the test point too large)", int((~ok).sum()))
        return q

    def predict_interval(self, X: Any, X_target: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` arrays ``(m,)``.

        Args:
            X: Test features.
            X_target: Unlabelled sample from the deployment distribution used
                to fit the domain classifier when :meth:`fit_shift` has not
                been called; defaults to ``X`` itself.
        """
        if self.scores_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")
        if self._domain is None:
            self.fit_shift(X if X_target is None else X_target)
        pred = np.asarray(self.pipeline.predict(X), dtype=float).ravel()
        q = self._thresholds(self.likelihood_ratio(X))
        return pred - q, pred + q

    def coverage(self, X: Any, y: Any, X_target: Any = None) -> dict[str, float]:
        """``{'coverage', 'avg_width', 'n'}`` (infinite widths excluded from the mean)."""
        truth = np.asarray(getattr(y, "values", y), dtype=float).ravel()
        lo, hi = self.predict_interval(X, X_target)
        inside = (truth >= lo) & (truth <= hi)
        width = hi - lo
        finite = np.isfinite(width)
        return {"coverage": float(inside.mean()),
                "avg_width": float(width[finite].mean()) if finite.any() else float("inf"),
                "n": int(len(truth))}
