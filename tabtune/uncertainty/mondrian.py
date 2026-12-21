"""Mondrian (class- or group-conditional) split conformal classification.

Plain split conformal guarantees *marginal* coverage: 90% on average over the
population. A regulator, however, asks whether the 90% holds *for each class*
(rare defaults must not be under-covered to pay for easy non-defaults) or *for
each protected group*. Mondrian conformal prediction answers that by running
one conformal calibration per stratum (Vovk et al., 2005, Sec. 4.5; Vovk,
2012, "Conditional validity of inductive conformal predictors"): the
threshold :math:`\\hat q_g` of stratum :math:`g` is the
:math:`\\lceil (n_g+1)(1-\\alpha) \\rceil`-th smallest score among the
calibration points of that stratum, which buys

.. math:: P(y \\in C(x) \\mid g(x, y) = g) \\ge 1 - \\alpha \\quad \\text{for every } g.

Three taxonomies are supported:

* ``condition='class'`` - label-conditional ("class-conditional") coverage.
  A candidate label :math:`k` enters the set when its score is below the
  threshold of class :math:`k`.
* ``condition='group'`` - coverage conditional on an externally supplied
  group array (e.g. a sensitive attribute). The group of a test row is known
  at prediction time and selects the threshold for all labels.
* ``condition='difficulty'`` (experimental) - groups are quantile bins of a
  per-row difficulty score that the caller passes as ``difficulty=`` (for
  example the disagreement between ensemble members). Bin edges come from the
  calibration rows, so the per-bin guarantee holds for the bins as fitted.
  There is no built-in score: bins of the model's own entropy did not improve
  conditional coverage in testing.

The price of conditional validity is variance: each stratum is calibrated on
fewer points, so very small strata get conservative (possibly maximal) sets.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

import logging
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

__all__ = ["MondrianConformalClassifier", "score_matrix"]


def _bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Interior quantile edges of ``values`` (duplicates removed, so bins may merge)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.empty(0)
    return np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))


def _assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float).ravel()
    v = np.where(np.isfinite(v), v, np.inf)  # NaN difficulty goes to the hardest bin
    return np.searchsorted(edges, v, side="right")


def score_matrix(proba: np.ndarray, method: str = "lac") -> np.ndarray:
    """Nonconformity score of every candidate label.

    Args:
        proba: Probability matrix ``(n, K)``.
        method: ``'lac'`` (score :math:`1 - p_k`) or ``'aps'`` (deterministic
            APS: cumulative mass of all labels ranked at or above :math:`k`;
            Romano et al., 2020).

    Returns:
        Score matrix ``(n, K)``; lower means more conforming.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise ValueError(f"proba must be 2-D (n, K), got shape {proba.shape}")
    if method == "lac":
        return 1.0 - proba
    if method != "aps":
        raise ValueError(f"method must be 'lac' or 'aps', got {method!r}")
    order = np.argsort(-proba, axis=1, kind="stable")
    cumulative = np.cumsum(np.take_along_axis(proba, order, axis=1), axis=1)
    scores = np.empty_like(cumulative)
    np.put_along_axis(scores, order, cumulative, axis=1)
    return scores


class MondrianConformalClassifier:
    """Class- or group-conditional split conformal prediction sets.

    Args:
        pipeline: Fitted object with ``predict_proba`` (and ideally
            ``classes_``) - a ``TabularPipeline``, a scikit-learn classifier,
            an adapter, or a fitted :class:`~tabtune.uncertainty.Recalibrator`.
        method: ``'lac'`` or ``'aps'`` nonconformity score.
        alpha: Target miscoverage per stratum, ``0 < alpha < 1``.
        condition: ``'class'`` (label-conditional), ``'group'`` (conditional
            on the ``groups`` array passed to :meth:`calibrate` and
            :meth:`predict_set`) or ``'difficulty'`` (experimental: quantile
            bins of the ``difficulty`` array passed to :meth:`calibrate` and
            :meth:`predict_set`).
        min_stratum_size: Strata with fewer calibration points fall back to
            the marginal threshold (logged). ``0`` disables the fallback, in
            which case a tiny stratum gets the conservative ``+inf`` threshold.
        n_bins: ``condition='difficulty'`` only - number of quantile bins.

    Attributes:
        classes_: Labels in probability-column order.
        q_hat_: Marginal threshold (used for unseen / tiny strata).
        q_hat_by_stratum_: ``{stratum: threshold}``.
        n_by_stratum_: ``{stratum: n_cal}``.
        difficulty_edges_: Bin edges (``condition='difficulty'``).

    Example:
        >>> mcp = MondrianConformalClassifier(clf, alpha=0.1)      # doctest: +SKIP
        >>> mcp.calibrate(X_cal, y_cal).coverage(X_test, y_test)   # doctest: +SKIP
    """

    def __init__(
        self,
        pipeline: Any,
        method: str = "lac",
        alpha: float = 0.1,
        *,
        condition: str = "class",
        min_stratum_size: int = 0,
        n_bins: int = 5,
    ) -> None:
        if method not in ("lac", "aps"):
            raise ValueError(f"method must be 'lac' or 'aps', got {method!r}")
        if condition not in ("class", "group", "difficulty"):
            raise ValueError(
                f"condition must be 'class', 'group' or 'difficulty', got {condition!r}")
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        if not hasattr(pipeline, "predict_proba"):
            raise TypeError(
                f"MondrianConformalClassifier needs predict_proba; "
                f"{type(pipeline).__name__} has none."
            )
        self.pipeline = pipeline
        self.method = method
        self.alpha = _check_alpha(alpha)
        self.condition = condition
        self.min_stratum_size = int(min_stratum_size)
        self.n_bins = int(n_bins)
        self.classes_: np.ndarray | None = None
        self.q_hat_: float | None = None
        self.q_hat_by_stratum_: dict[Any, float] = {}
        self.n_by_stratum_: dict[Any, int] = {}
        self.difficulty_edges_: np.ndarray | None = None

    @staticmethod
    def _difficulty(proba: np.ndarray, difficulty: Any) -> np.ndarray:
        if difficulty is None:
            raise ValueError(
                "condition='difficulty' needs difficulty= scores, one per row "
                "(for example the disagreement between ensemble members)."
            )
        d = np.asarray(getattr(difficulty, "values", difficulty), dtype=float).ravel()
        if d.shape[0] != proba.shape[0]:
            raise ValueError(f"difficulty has {d.shape[0]} entries for {proba.shape[0]} rows")
        return d

    # ------------------------------------------------------------ calibration
    def calibrate(self, X_cal: Any, y_cal: Any, groups: Any = None, *,
                  difficulty: Any = None) -> MondrianConformalClassifier:
        """Fit one conformal threshold per stratum.

        Args:
            X_cal: Calibration features (disjoint from the training context).
            y_cal: Calibration labels ``(n,)`` in the original label space.
            groups: Group labels ``(n,)``; required when ``condition='group'``.
            difficulty: Difficulty scores ``(n,)``; required when
                ``condition='difficulty'`` (higher means harder; NaN goes to
                the hardest bin).

        Returns:
            ``self``.
        """
        _reject_training_frame(self.pipeline, X_cal, caller="MondrianConformalClassifier")
        proba = _proba_matrix(self.pipeline, X_cal)
        classes = _resolve_classes(self.pipeline)
        if classes is None:
            classes = np.unique(np.asarray(getattr(y_cal, "values", y_cal)))
        if proba.shape[1] != len(classes):
            raise ValueError(
                f"predict_proba returned {proba.shape[1]} columns for {len(classes)} classes"
            )
        y_idx = _label_indices(y_cal, classes)
        scores = score_matrix(proba, self.method)[np.arange(len(y_idx)), y_idx]
        if self.condition == "class":
            strata = np.asarray(classes)[y_idx]
            keys = list(classes.tolist())
        elif self.condition == "difficulty":
            from .._internal.experimental import experimental_notice

            experimental_notice(
                "uncertainty", "MondrianConformalClassifier(condition='difficulty')",
                logger=logger,
            )
            d = self._difficulty(proba, difficulty)
            self.difficulty_edges_ = _bin_edges(d, self.n_bins)
            strata = _assign_bins(d, self.difficulty_edges_)
            keys = list(range(len(self.difficulty_edges_) + 1))
        else:
            strata = self._groups(groups, len(y_idx))
            keys = list(dict.fromkeys(strata.tolist()))
        self.classes_ = classes
        self.q_hat_ = _conformal_quantile(scores, self.alpha)
        self.q_hat_by_stratum_, self.n_by_stratum_ = {}, {}
        for key in keys:
            mask = strata == key
            n_g = int(mask.sum())
            self.n_by_stratum_[key] = n_g
            if n_g == 0 or (self.min_stratum_size and n_g < self.min_stratum_size):
                logger.warning(
                    "[Conformal] Mondrian stratum %r has n_cal=%d; using marginal threshold.",
                    key, n_g,
                )
                self.q_hat_by_stratum_[key] = self.q_hat_
            else:
                self.q_hat_by_stratum_[key] = _conformal_quantile(scores[mask], self.alpha)
        logger.info("[Conformal] Mondrian (%s, %s) calibrated %d strata on n_cal=%d",
                    self.condition, self.method, len(keys), len(y_idx))
        return self

    @staticmethod
    def _groups(groups: Any, n: int) -> np.ndarray:
        if groups is None:
            raise ValueError("condition='group' needs a groups array")
        g = np.asarray(getattr(groups, "values", groups)).ravel()
        if g.shape[0] != n:
            raise ValueError(f"groups has {g.shape[0]} entries for {n} rows")
        return g

    def _require(self) -> None:
        if self.q_hat_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")

    # ------------------------------------------------------------- prediction
    def thresholds(self, n: int, groups: Any = None) -> np.ndarray:
        """Per-row (group) or per-column (class) threshold array, broadcastable to ``(n, K)``."""
        self._require()
        if self.condition == "class":
            return np.array([self.q_hat_by_stratum_.get(c, self.q_hat_)
                             for c in self.classes_.tolist()])[None, :]
        g = self._groups(groups, n)
        unseen = {v for v in g.tolist() if v not in self.q_hat_by_stratum_}
        if unseen:
            logger.warning("[Conformal] unseen groups %s use the marginal threshold",
                           sorted(map(str, unseen)))
        return np.array([self.q_hat_by_stratum_.get(v, self.q_hat_) for v in g.tolist()])[:, None]

    def _strata(self, proba: np.ndarray, groups: Any, difficulty: Any) -> Any:
        if self.condition == "difficulty":
            return _assign_bins(self._difficulty(proba, difficulty), self.difficulty_edges_)
        return groups

    def predict_set(self, X: Any, groups: Any = None, *, difficulty: Any = None) -> np.ndarray:
        """Boolean membership ``(n, K)``, columns ordered as :attr:`classes_`."""
        self._require()
        proba = _proba_matrix(self.pipeline, X)
        scores = score_matrix(proba, self.method)
        strata = self._strata(proba, groups, difficulty)
        sets = scores <= self.thresholds(proba.shape[0], strata)
        if self.method == "aps":
            top = np.argmax(proba, axis=1)
            sets[np.arange(len(top)), top] = True
        return sets

    def set_sizes(self, X: Any, groups: Any = None, *, difficulty: Any = None) -> np.ndarray:
        """Prediction-set size per row."""
        return self.predict_set(X, groups, difficulty=difficulty).sum(axis=1)

    def coverage(self, X: Any, y: Any, groups: Any = None, *,
                 difficulty: Any = None) -> dict[str, Any]:
        """Empirical coverage overall and per stratum.

        Returns:
            ``{'coverage', 'avg_set_size', 'n', 'per_stratum': {g: {...}}}``.
        """
        self._require()
        sets = self.predict_set(X, groups, difficulty=difficulty)
        y_idx = _label_indices(y, self.classes_)
        covered = sets[np.arange(len(y_idx)), y_idx]
        sizes = sets.sum(axis=1)
        if self.condition == "class":
            strata = np.asarray(self.classes_)[y_idx]
        elif self.condition == "difficulty":
            strata = self._strata(_proba_matrix(self.pipeline, X), None, difficulty)
        else:
            strata = self._groups(groups, len(y_idx))
        per = {}
        for key in dict.fromkeys(strata.tolist()):
            m = strata == key
            per[key] = {"coverage": float(covered[m].mean()),
                        "avg_set_size": float(sizes[m].mean()), "n": int(m.sum())}
        return {"coverage": float(covered.mean()), "avg_set_size": float(sizes.mean()),
                "n": int(len(y_idx)), "per_stratum": per}
