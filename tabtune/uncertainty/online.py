"""Online (adaptive) conformal prediction for streams whose distribution drifts.

Experimental.

Split conformal fixes one threshold on a calibration split. When the data drift, the
threshold goes stale and coverage on the stream can fall far below ``1 - alpha``. Online
methods observe each label after predicting and move the threshold so that the long-run
miscoverage tracks ``alpha`` under *arbitrary* drift:

* ``'aci'`` - adaptive conformal inference (Gibbs & Candes 2021): the working level
  :math:`\\alpha_{t+1} = \\alpha_t + \\gamma(\\alpha - \\mathrm{err}_t)`, and the threshold
  is the finite-sample :math:`(1 - \\alpha_t)` conformal quantile of the score pool.
  :math:`\\alpha_t \\le 0` gives the maximal set, :math:`\\alpha_t \\ge 1` the empty set.
* ``'qt'`` - quantile tracking, the proportional core of conformal PID control
  (Angelopoulos, Candes & Tibshirani 2023): the threshold itself moves,
  :math:`q_{t+1} = q_t + \\eta(\\mathrm{err}_t - \\alpha)` with
  :math:`\\eta = \\mathrm{lr} \\cdot B` and :math:`B` the largest calibration score. It
  never produces infinite sets. (The saturating integrator and scorecaster of the full
  PID method are not implemented.)

Both guarantee :math:`|\\frac{1}{T}\\sum_t \\mathrm{err}_t - \\alpha| \\to 0` for any
sequence (ACI: at rate :math:`O(1 / (\\gamma T))`); neither guarantees coverage in any
particular window.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import bisect
import logging
import math
from typing import Any

import numpy as np

from .._internal.experimental import experimental_notice
from .conformal import ConformalClassifier, ConformalRegressor, _label_indices, _proba_matrix

logger = logging.getLogger(__name__)

__all__ = ["OnlineConformal"]


class OnlineConformal:
    """Adaptive conformal sets / intervals on a time-ordered stream (experimental).

    Args:
        conformal: An uncalibrated or calibrated :class:`ConformalClassifier`
            (``'lac'`` or deterministic ``'aps'``) or :class:`ConformalRegressor`; it
            provides the score and the set / interval for a threshold.
        method: ``'aci'`` or ``'qt'``.
        gamma: ACI step size.
        lr: Quantile-tracking learning rate (relative to the largest calibration score).
        window: ACI only - if set, the score pool is a sliding window of the last
            ``window`` scores (calibration scores first, then each revealed stream
            score); ``None`` keeps the calibration scores fixed.

    Attributes:
        alpha: Target miscoverage (taken from ``conformal``).
        cal_scores_: Calibration scores.
    """

    def __init__(self, conformal: Any, method: str = "aci", *, gamma: float = 0.005,
                 lr: float = 0.01, window: int | None = None) -> None:
        if not isinstance(conformal, (ConformalClassifier, ConformalRegressor)):
            raise TypeError("conformal must be a ConformalClassifier or ConformalRegressor")
        if isinstance(conformal, ConformalClassifier) and conformal.randomized:
            raise ValueError("OnlineConformal needs a deterministic score (randomized=False)")
        if method not in ("aci", "qt"):
            raise ValueError(f"method must be 'aci' or 'qt', got {method!r}")
        if gamma <= 0 or lr <= 0:
            raise ValueError("gamma and lr must be > 0")
        if window is not None and window < 1:
            raise ValueError("window must be >= 1")
        self.conformal = conformal
        self.method = method
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.window = window
        self.alpha = conformal.alpha
        self.cal_scores_: np.ndarray | None = None

    @property
    def _is_classifier(self) -> bool:
        return isinstance(self.conformal, ConformalClassifier)

    def _scores(self, X: Any, y: Any) -> tuple[np.ndarray, Any]:
        if self._is_classifier:
            proba = _proba_matrix(self.conformal.pipeline, X)
            return self.conformal._scores(proba, _label_indices(y, self.conformal.classes_)), proba
        return self.conformal._scores(X, y), None

    def calibrate(self, X_cal: Any, y_cal: Any) -> OnlineConformal:
        """Calibrate the wrapped conformal predictor and keep its calibration scores."""
        self.conformal.calibrate(X_cal, y_cal)
        self.cal_scores_, _ = self._scores(X_cal, y_cal)
        return self

    @staticmethod
    def _quantile(sorted_scores: list[float], level_alpha: float) -> float:
        if level_alpha <= 0:
            return math.inf
        if level_alpha >= 1:
            return -math.inf
        n = len(sorted_scores)
        k = math.ceil((n + 1) * (1.0 - level_alpha))
        return math.inf if k > n else float(sorted_scores[max(k, 1) - 1])

    def run(self, X: Any, y: Any) -> dict[str, np.ndarray]:
        """Process a labelled stream in order (predict row t, then reveal ``y_t``).

        Returns:
            ``{'threshold', 'covered', 'size'}`` per row (``size`` = set size or interval
            width; ``0`` for an empty set) plus ``'alpha_t'`` (ACI) and, for regression,
            ``'lower'`` / ``'upper'``.
        """
        if self.cal_scores_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")
        experimental_notice("uncertainty", f"OnlineConformal(method={self.method!r})",
                            logger=logger)
        scores, proba = self._scores(X, y)
        n = len(scores)
        # Deterministic APS always keeps the top label, so a row whose true label is the
        # top label is covered whatever the threshold.
        forced = np.zeros(n, dtype=bool)
        if self._is_classifier and self.conformal.method == "aps":
            forced = proba.argmax(axis=1) == _label_indices(y, self.conformal.classes_)
        q = np.empty(n)
        alpha_t = np.empty(n)
        a_t = self.alpha
        pool = sorted(self.cal_scores_.tolist())
        fifo = list(self.cal_scores_.tolist())
        q_t = self._quantile(pool, self.alpha)
        if not math.isfinite(q_t):
            q_t = float(np.max(self.cal_scores_))
        eta = self.lr * float(np.max(np.abs(self.cal_scores_)))
        for t in range(n):
            if self.method == "aci":
                q[t] = self._quantile(pool, a_t)
                alpha_t[t] = a_t
                err = float(scores[t] > q[t] and not forced[t])
                a_t = a_t + self.gamma * (self.alpha - err)
                if self.window is not None:
                    fifo.append(float(scores[t]))
                    bisect.insort(pool, float(scores[t]))
                    while len(fifo) > self.window:
                        old = fifo.pop(0)
                        del pool[bisect.bisect_left(pool, old)]
            else:
                q[t] = q_t
                alpha_t[t] = np.nan
                err = float(scores[t] > q_t and not forced[t])
                q_t = q_t + eta * (err - self.alpha)
        covered = (scores <= q) | forced
        out: dict[str, np.ndarray] = {"threshold": q, "covered": covered, "alpha_t": alpha_t}
        if self._is_classifier:
            sets = self.conformal._sets(proba, q)
            out["size"] = sets.sum(axis=1).astype(float)
            out["sets"] = sets
        else:
            finite = np.where(np.isfinite(q), q, 0.0)
            lo, hi = self.conformal._interval(X, finite)
            lo = np.where(q == np.inf, -np.inf, lo)
            hi = np.where(q == np.inf, np.inf, hi)
            empty = q == -np.inf
            lo, hi = np.where(empty, np.nan, lo), np.where(empty, np.nan, hi)
            out["lower"], out["upper"] = lo, hi
            out["size"] = np.where(empty, 0.0, np.maximum(hi - lo, 0.0))
        return out
