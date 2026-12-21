"""Regularized Adaptive Prediction Sets (RAPS).

APS (Romano et al., 2020) adapts set size to ambiguity, but with many classes
the long tail of tiny, noisy probabilities inflates its sets. RAPS
(Angelopoulos, Bates, Malik & Jordan, 2021, "Uncertainty Sets for Image
Classifiers using Conformal Prediction", ICLR) adds a penalty for every label
ranked beyond ``k_reg``:

.. math::

    s(x, y) = \\rho_x(y) + u \\cdot \\hat\\pi_x(y)
              + \\lambda \\, (o_x(y) - k_{reg})^+ ,

where :math:`\\rho_x(y)` is the mass of labels ranked strictly above
:math:`y`, :math:`o_x(y)` the 1-based rank of :math:`y`, and :math:`u` is
:math:`U(0, 1)` in the randomized version or ``1`` in the deterministic one
(Eq. (4) and Algorithm 2 of the paper). The conformal threshold is the usual
:math:`\\lceil (n+1)(1-\\alpha) \\rceil`-th smallest calibration score, so the
marginal guarantee :math:`P(y \\in C(x)) \\ge 1-\\alpha` is unchanged.

When ``k_reg`` or ``lam`` are ``None`` they are tuned on a fraction of the
calibration split (Sec. 2.3 of the paper: ``k_reg`` is the
:math:`(1-\\alpha)` quantile of true-label ranks, ``lambda`` minimises the
mean set size over a grid); the remaining points calibrate the threshold, so
validity is preserved.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .conformal import (
    _check_alpha,
    _conformal_quantile,
    _label_indices,
    _proba_matrix,
    _reject_training_frame,
    _resolve_classes,
)

logger = logging.getLogger(__name__)

__all__ = ["RAPSClassifier"]

_LAMBDA_GRID = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0)


class RAPSClassifier:
    """RAPS conformal prediction sets over any probabilistic classifier.

    Args:
        pipeline: Fitted object exposing ``predict_proba`` (and ``classes_``).
        alpha: Target miscoverage.
        k_reg: Rank after which labels are penalised; ``None`` tunes it.
        lam: Penalty weight :math:`\\lambda`; ``None`` tunes it.
        randomized: Use the randomized score/set rule (exact coverage, sets may
            be empty). Deterministic by default; the deterministic sets always
            contain the top label.
        tune_fraction: Share of the calibration split used for tuning when
            ``k_reg`` or ``lam`` is ``None``.
        random_state: Seed for randomization and the tuning split.

    Attributes:
        classes_, q_hat_, n_cal_, k_reg_, lam_.
    """

    def __init__(
        self,
        pipeline: Any,
        alpha: float = 0.1,
        *,
        k_reg: int | None = None,
        lam: float | None = None,
        randomized: bool = False,
        tune_fraction: float = 0.2,
        random_state: int | None = 0,
    ) -> None:
        if not hasattr(pipeline, "predict_proba"):
            raise TypeError(f"RAPSClassifier needs predict_proba; {type(pipeline).__name__} "
                            "has none.")
        if k_reg is not None and k_reg < 0:
            raise ValueError("k_reg must be >= 0")
        if lam is not None and lam < 0:
            raise ValueError("lam must be >= 0")
        if not 0.0 < tune_fraction < 1.0:
            raise ValueError("tune_fraction must be in (0, 1)")
        self.pipeline = pipeline
        self.alpha = _check_alpha(alpha)
        self.k_reg = k_reg
        self.lam = lam
        self.randomized = bool(randomized)
        self.tune_fraction = float(tune_fraction)
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self.classes_: np.ndarray | None = None
        self.q_hat_: float | None = None
        self.n_cal_: int | None = None
        self.k_reg_: int | None = None
        self.lam_: float | None = None

    # ------------------------------------------------------------ internals
    @staticmethod
    def _sorted(proba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(-proba, axis=1, kind="stable")
        sp = np.take_along_axis(proba, order, axis=1)
        return order, sp, np.cumsum(sp, axis=1)

    def _true_scores(self, proba: np.ndarray, y_idx: np.ndarray, k_reg: int, lam: float,
                     u: np.ndarray | None) -> np.ndarray:
        order, sp, cum = self._sorted(proba)
        rank = np.argmax(order == y_idx[:, None], axis=1)  # 0-based rank
        rows = np.arange(len(y_idx))
        penalty = lam * np.maximum(rank + 1 - k_reg, 0)
        if u is None:
            # Same arithmetic as the deterministic set rule in ``_sets``
            # (``cum + penalty``); ``(cum - p) + p`` rounds differently and could
            # drop a test label tied with the threshold.
            return cum[rows, rank] + penalty
        above = cum[rows, rank] - sp[rows, rank]
        return above + u * sp[rows, rank] + penalty

    def _sets(self, proba: np.ndarray, q_hat: float, k_reg: int, lam: float,
              randomized: bool) -> np.ndarray:
        order, sp, cum = self._sorted(proba)
        k = proba.shape[1]
        penalty = lam * np.maximum(np.arange(1, k + 1) - k_reg, 0)[None, :]
        if randomized:
            u = self._rng.uniform(size=(proba.shape[0], 1))
            score = cum - sp + u * sp + penalty
            include = score <= q_hat
        else:
            include = (cum + penalty) <= q_hat
            include[:, 0] = True
        sets = np.empty_like(include)
        np.put_along_axis(sets, order, include, axis=1)
        return sets

    def _tune(self, proba: np.ndarray, y_idx: np.ndarray) -> tuple[int, float]:
        order = np.argsort(-proba, axis=1, kind="stable")
        ranks = np.argmax(order == y_idx[:, None], axis=1) + 1
        k_reg = self.k_reg
        if k_reg is None:
            k_reg = int(np.quantile(ranks, 1 - self.alpha, method="higher"))
        lam = self.lam
        if lam is None:
            # Split the tuning points in two so the size is estimated on held-out points.
            half = max(1, len(y_idx) // 2)
            best = (math.inf, 0.0)
            if math.ceil((half + 1) * (1 - self.alpha)) > half:
                # Too few tuning points for a finite quantile at this alpha: every
                # candidate would be skipped, so say so once instead of warning per lambda.
                logger.info(
                    "[Conformal] RAPS: %d tuning points are too few to tune lambda at "
                    "alpha=%.3f; using lambda=0. Pass lam= or a larger calibration split.",
                    len(y_idx), self.alpha,
                )
                return int(k_reg), 0.0
            for cand in _LAMBDA_GRID:
                s = self._true_scores(proba[:half], y_idx[:half], k_reg, cand, None)
                q = _conformal_quantile(s, self.alpha)
                if not np.isfinite(q):
                    continue
                size = self._sets(proba[half:], q, k_reg, cand, False).sum(axis=1).mean()
                if size < best[0] - 1e-12:
                    best = (size, cand)
            lam = best[1]
        return int(k_reg), float(lam)

    # ------------------------------------------------------------ public API
    def calibrate(self, X_cal: Any, y_cal: Any) -> RAPSClassifier:
        """Tune (optionally) and fit the RAPS threshold on a held-out split."""
        _reject_training_frame(self.pipeline, X_cal, caller="RAPSClassifier.calibrate")
        proba = _proba_matrix(self.pipeline, X_cal)
        classes = _resolve_classes(self.pipeline)
        if classes is None:
            classes = np.unique(np.asarray(getattr(y_cal, "values", y_cal)))
        if proba.shape[1] != len(classes):
            raise ValueError(f"predict_proba returned {proba.shape[1]} columns for "
                             f"{len(classes)} classes")
        y_idx = _label_indices(y_cal, classes)
        n = len(y_idx)
        if self.k_reg is None or self.lam is None:
            perm = np.random.default_rng(self.random_state).permutation(n)
            n_tune = max(2, int(round(self.tune_fraction * n)))
            tune, cal = perm[:n_tune], perm[n_tune:]
            k_reg, lam = self._tune(proba[tune], y_idx[tune])
        else:
            cal = np.arange(n)
            k_reg, lam = int(self.k_reg), float(self.lam)
        u = self._rng.uniform(size=len(cal)) if self.randomized else None
        scores = self._true_scores(proba[cal], y_idx[cal], k_reg, lam, u)
        self.classes_ = classes
        self.k_reg_, self.lam_ = k_reg, lam
        self.n_cal_ = int(len(cal))
        self.q_hat_ = _conformal_quantile(scores, self.alpha)
        logger.info("[Conformal] RAPS calibrated: k_reg=%d lambda=%.4g q_hat=%.4f n_cal=%d",
                    k_reg, lam, self.q_hat_, self.n_cal_)
        return self

    def _require(self) -> None:
        if self.q_hat_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")

    def predict_set(self, X: Any) -> np.ndarray:
        """Boolean membership ``(n, K)``; columns follow :attr:`classes_`."""
        self._require()
        proba = _proba_matrix(self.pipeline, X)
        return self._sets(proba, self.q_hat_, self.k_reg_, self.lam_, self.randomized)

    def set_sizes(self, X: Any) -> np.ndarray:
        """Prediction-set size per row."""
        return self.predict_set(X).sum(axis=1)

    def coverage(self, X: Any, y: Any) -> dict[str, float]:
        """``{'coverage', 'avg_set_size', 'n'}`` on labelled data."""
        self._require()
        sets = self.predict_set(X)
        y_idx = _label_indices(y, self.classes_)
        covered = sets[np.arange(len(y_idx)), y_idx]
        return {"coverage": float(covered.mean()), "avg_set_size": float(sets.sum(1).mean()),
                "n": int(len(y_idx))}
