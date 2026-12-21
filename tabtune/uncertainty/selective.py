"""Selective classification (abstention) with Learn-then-Test risk control.

Experimental. A selective classifier predicts only when its top-label
probability clears a threshold :math:`\\lambda` and abstains otherwise. The
*selective risk* is the error rate among the rows it answers.
:class:`SelectiveClassifier` picks :math:`\\lambda` on a held-out calibration
split with Learn-then-Test (Angelopoulos, Bates, Candes, Jordan & Lei 2021).

What is guaranteed: if calibration and future rows are i.i.d. draws from the
same distribution, then over the draw of the calibration split

.. math:: P\\big(R(\\hat\\lambda) > \\varepsilon\\big) \\le \\delta,

where :math:`R(\\lambda)` is the *population* selective risk, the expected error
rate among rows the classifier answers. What is not guaranteed: the error rate
on any particular finite batch of test rows. That fluctuates around
:math:`R(\\hat\\lambda)`, and on a small batch it exceeds :math:`\\varepsilon`
more often than :math:`\\delta`. Nor does the bound survive distribution shift
between calibration and deployment.

How: for every candidate threshold, the null hypothesis "selective risk >
epsilon" is tested with the exact binomial tail p-value of the errors among the
accepted calibration rows. The candidates are a grid fixed before seeing the
data (``n_grid`` evenly spaced probabilities in ``[0, 1]``, or ``grid=``) and
are tested in sequence from the most confident down; fixed-sequence testing
needs no multiplicity correction. The sequence starts at the first threshold
that accepts at least ``min_accepted`` calibration rows (default: 5% of them)
and never fewer than the smallest count at which zero errors could reject the
null (:math:`\\lceil \\log\\delta / \\log(1-\\varepsilon) \\rceil`); thresholds
before it are skipped rather than counted as failures. The skip depends only on
the probabilities, not on the labels, so the guarantee is unchanged; starting
on a larger accepted set keeps one early error among the most confident rows
from ending the sequence. The answered set is the largest one whose null is
rejected before the first failure; if none is, the classifier abstains on
everything.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .._internal.experimental import experimental_notice
from .conformal import _label_indices, _proba_matrix, _reject_training_frame, _resolve_classes

logger = logging.getLogger(__name__)

__all__ = ["SelectiveClassifier"]


class SelectiveClassifier:
    """Risk-controlled abstention over any probabilistic classifier (experimental).

    The confidence score is the top-label probability. See the module docstring
    for exactly what the guarantee covers.

    Args:
        pipeline: Fitted object with ``predict_proba``.
        risk: Target selective risk :math:`\\varepsilon` (error rate among answered rows).
        delta: Allowed failure probability of the guarantee.
        n_grid: Number of candidate thresholds, evenly spaced in ``[0, 1]``.
        grid: Explicit candidate thresholds (overrides ``n_grid``); must be fixed
            before looking at the calibration data.
        min_accepted: Accepted calibration rows at which the test sequence
            starts: an int (rows) or a float in (0, 1) (fraction of the
            calibration rows). Default 0.05.

    Attributes:
        threshold_: Probability threshold (``inf`` = abstain on everything).
        cal_coverage_: Fraction of calibration rows answered at the threshold.
        classes_.
    """

    def __init__(self, pipeline: Any, risk: float = 0.05, delta: float = 0.1, *,
                 n_grid: int = 1000, grid: Any = None, min_accepted: float = 0.05) -> None:
        if not 0.0 < risk < 1.0 or not 0.0 < delta < 1.0:
            raise ValueError("risk and delta must lie in (0, 1)")
        if isinstance(min_accepted, bool) or not (
                (isinstance(min_accepted, (int, np.integer)) and min_accepted >= 1)
                or (isinstance(min_accepted, float) and 0.0 < min_accepted < 1.0)):
            raise ValueError("min_accepted must be an int >= 1 or a float in (0, 1)")
        self.min_accepted = min_accepted
        if not hasattr(pipeline, "predict_proba"):
            raise TypeError(f"{type(pipeline).__name__} has no predict_proba")
        self.pipeline = pipeline
        self.risk = float(risk)
        self.delta = float(delta)
        self.n_grid = int(n_grid)
        self.grid = None if grid is None else np.asarray(grid, dtype=float).ravel()
        self.threshold_: float | None = None
        self.cal_coverage_: float | None = None
        self.classes_: np.ndarray | None = None

    def calibrate(self, X_cal: Any, y_cal: Any) -> SelectiveClassifier:
        """Choose the threshold on a held-out split."""
        from scipy.stats import binom

        experimental_notice("uncertainty", "SelectiveClassifier",
                            f"risk={self.risk}, delta={self.delta}", logger=logger)
        _reject_training_frame(self.pipeline, X_cal, caller="SelectiveClassifier.calibrate")
        proba = _proba_matrix(self.pipeline, X_cal)
        classes = _resolve_classes(self.pipeline)
        if classes is None:
            classes = np.unique(np.asarray(getattr(y_cal, "values", y_cal)))
        y = _label_indices(y_cal, classes)
        self.classes_ = classes
        conf = proba.max(axis=1)
        wrong = (proba.argmax(axis=1) != y).astype(int)
        grid = self.grid if self.grid is not None else np.linspace(0.0, 1.0, self.n_grid)
        grid = np.sort(np.unique(grid))[::-1]  # most confident first
        # accepted rows at threshold v: confidence >= v
        order = np.argsort(-conf, kind="stable")
        c_sorted, w_cum = conf[order], np.cumsum(wrong[order])
        n_acc = np.searchsorted(-c_sorted, -grid, side="right")
        k_err = np.where(n_acc > 0, w_cum[np.maximum(n_acc - 1, 0)], 0)
        threshold = np.inf
        n_min = int(np.ceil(np.log(self.delta) / np.log1p(-self.risk)))
        start = (int(np.ceil(self.min_accepted * len(conf))) if isinstance(self.min_accepted, float)
                 else int(self.min_accepted))
        n_min = max(n_min, start)  # label-free: depends on the row count only
        pvals = binom.cdf(k_err, np.maximum(n_acc, 1), self.risk)
        for v, n_v, p in zip(grid, n_acc, pvals, strict=True):
            if n_v < n_min:
                continue
            if p > self.delta:
                break
            threshold = float(v)
        self.threshold_ = threshold
        self.cal_coverage_ = float((conf >= threshold).mean())
        logger.info("[Selective] threshold=%.4f answers %.1f%% of calibration rows",
                    threshold, 100 * self.cal_coverage_)
        return self

    def predict_selective(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(labels, accept)``: argmax labels and a boolean mask of answered rows."""
        if self.threshold_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")
        proba = _proba_matrix(self.pipeline, X)
        return np.asarray(self.classes_)[proba.argmax(axis=1)], proba.max(axis=1) >= self.threshold_

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        """``{'coverage', 'selective_risk', 'n'}`` on labelled data.

        ``selective_risk`` here is the empirical error rate on these rows, which
        is not what the guarantee bounds (see the module docstring).
        """
        labels, accept = self.predict_selective(X)
        truth = np.asarray(getattr(y, "values", y)).ravel()
        wrong = labels != truth
        return {"coverage": float(accept.mean()),
                "selective_risk": float(wrong[accept].mean()) if accept.any() else 0.0,
                "n": int(len(truth))}
