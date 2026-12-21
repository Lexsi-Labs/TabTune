"""One-call uncertainty summary: calibration metrics plus conformal coverage.

``evaluate_calibration`` answers "are the probabilities calibrated?";
:class:`~tabtune.uncertainty.ConformalClassifier` answers "can I get sets with
guaranteed coverage?". :func:`uncertainty_report` runs both and adds the
size-stratified coverage score - the diagnostic that shows where the marginal
guarantee hides conditional failures.

.. versionadded:: 0.2.0
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .conformal import ConformalClassifier, ConformalRegressor, _label_indices

logger = logging.getLogger(__name__)

__all__ = ["size_stratified_coverage", "uncertainty_report"]

#: Strata smaller than this many test points are ignored by the SSCS: a
#: one-point stratum makes the worst-group value a coin flip, not a diagnostic.
_MIN_STRATUM = 10


def size_stratified_coverage(
    set_sizes: np.ndarray,
    covered: np.ndarray,
    *,
    min_stratum: int = _MIN_STRATUM,
) -> float:
    """Worst-group coverage when test points are stratified by set size.

    The definition implemented here: group test points by their **exact**
    prediction-set size, compute empirical coverage within each group with at
    least ``min_stratum`` points, and return the smallest group value. A
    marginally valid conformal predictor can still fail this badly - small sets
    on examples it wrongly finds easy, large sets elsewhere - and that failure
    is exactly what marginal coverage cannot see. Values close to the marginal
    coverage mean the sets adapt to difficulty; values far below it mean the
    guarantee is being carried by the easy strata.

    Args:
        set_sizes: Prediction-set size per test point, shape ``(n,)``.
        covered: Whether the true label was in the set, shape ``(n,)``.
        min_stratum: Minimum stratum size to include. Strata below it are
            skipped; if every stratum is below it, the marginal coverage is
            returned as the fallback.

    Returns:
        The worst qualifying stratum's coverage, or ``nan`` on empty input.

    .. versionadded:: 0.2.0
    """
    sizes = np.asarray(set_sizes).ravel()
    hits = np.asarray(covered, dtype=float).ravel()
    if sizes.size == 0:
        return float("nan")
    worst = float("inf")
    for size in np.unique(sizes):
        mask = sizes == size
        if int(mask.sum()) < min_stratum:
            continue
        worst = min(worst, float(hits[mask].mean()))
    if worst == float("inf"):
        logger.debug(
            "[Uncertainty] No set-size stratum reached %d points; "
            "falling back to marginal coverage.",
            min_stratum,
        )
        return float(hits.mean())
    return worst


def _is_classification(pipeline: Any) -> bool:
    """Decide the task from the pipeline, duck-typing where necessary."""
    task_type = getattr(pipeline, "task_type", None)
    if task_type is not None:
        return task_type == "classification"
    return hasattr(pipeline, "predict_proba")


def uncertainty_report(
    pipeline: Any,
    X_test: Any,
    y_test: Any,
    *,
    X_cal: Any = None,
    y_cal: Any = None,
    alpha: float = 0.1,
    n_bins: int = 15,
    method: str = "lac",
    extended: bool = False,
) -> dict[str, float]:
    """Summarise a fitted pipeline's uncertainty behaviour in one dict.

    For classification the calibration block (``ece``, ``mce``, ``brier``) is
    always returned, reusing :func:`tabtune.evaluation.metrics.calibration_metrics`
    so the numbers agree with ``evaluate()`` and the leaderboard. When a
    calibration split is also given, a :class:`ConformalClassifier` is fitted
    on it and evaluated on the test split, adding ``coverage``,
    ``avg_set_size``, ``sscs`` (see :func:`size_stratified_coverage`) and
    ``alpha``.

    The calibration block needs the label of each probability column. It is
    taken from the calibration split's conformal fit, else from the
    estimator's own ``classes_``, else from a ``TabularPipeline``'s training
    labels, else from the classes in ``y_test``. If ``y_test`` lacks a class
    and none of the others is available, the
    block is NaN and a warning is logged; pass ``X_cal``/``y_cal`` then.

    For regression there are no probabilities to score, so the report *requires*
    the calibration split and returns ``coverage``, ``avg_width`` and ``alpha``
    from a :class:`ConformalRegressor` with the ``'absolute'`` score.

    Args:
        pipeline: Fitted pipeline or scikit-learn estimator.
        X_test: Held-out test features the report is computed on.
        y_test: Test labels/targets.
        X_cal: Optional calibration features, disjoint from both the training
            and test data.
        y_cal: Optional calibration labels/targets.
        alpha: Target miscoverage for the conformal block.
        n_bins: Confidence buckets for ECE/MCE.
        method: Conformal score for classification, ``'lac'`` or ``'aps'``.
        extended: Add the report-v2 block (opt-in, see
            :mod:`tabtune.uncertainty.metrics`). Classification: ``log_loss``,
            ``refinement_loss`` / ``calibration_loss`` (cross-fitted temperature),
            ``smooth_ece``, ``classwise_ece``, ``aurc`` / ``augrc`` (max-probability
            confidence) and, for binary tasks, ``spiegelhalter_z``. Regression with
            ``predict_quantiles``: ``pit_ks`` and ``quantile_score`` on 99 levels, and
            ``interval_score`` of the conformal intervals.

    Returns:
        Metric mapping as described above.

    Raises:
        ValueError: If only one of ``X_cal``/``y_cal`` is given, or for a
            regression pipeline without a calibration split.

    .. versionadded:: 0.2.0
    """
    if (X_cal is None) != (y_cal is None):
        raise ValueError(
            "Pass X_cal and y_cal together (or neither); got only one of them."
        )

    if not _is_classification(pipeline):
        if X_cal is None:
            raise ValueError(
                "uncertainty_report for regression needs a calibration split: "
                "pass X_cal and y_cal so a ConformalRegressor can be fitted."
            )
        conformal = ConformalRegressor(pipeline, method="absolute", alpha=alpha)
        conformal.calibrate(X_cal, y_cal)
        measured = conformal.coverage(X_test, y_test)
        result = {
            "coverage": measured["coverage"],
            "avg_width": measured["avg_width"],
            "alpha": float(alpha),
        }
        if extended:
            result.update(_extended_regression(pipeline, conformal, X_test, y_test, alpha))
        return result

    from ..evaluation.metrics import calibration_metrics

    conformal_probe = ConformalClassifier(pipeline, method=method, alpha=alpha)
    proba = np.asarray(pipeline.predict_proba(X_test), dtype=float)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])

    labels = None
    if X_cal is not None:
        conformal_probe.calibrate(X_cal, y_cal)
        labels = conformal_probe.classes_
    else:
        # A scikit-learn estimator's own ``classes_`` gives the column order in the
        # label space it was fitted on. TabularPipeline has none: its columns are the
        # training labels in sorted order (its model's ``classes_`` can be the encoded
        # space, so that is not used).
        own = getattr(pipeline, "classes_", None)
        train_y = getattr(pipeline, "y_context_train_", None)
        if own is None and train_y is not None:
            own = np.unique(train_y.dropna().to_numpy())
        if own is not None and len(own) == proba.shape[1]:
            labels = np.asarray(own)
        else:
            n_test = len(np.unique(np.asarray(getattr(y_test, "values", y_test))))
            if n_test != proba.shape[1]:
                logger.warning(
                    "[uncertainty_report] y_test has %d classes but predict_proba has %d "
                    "columns, so the columns cannot be matched to labels: ece, mce and "
                    "brier are NaN. Pass X_cal and y_cal to resolve the class order.",
                    n_test, proba.shape[1],
                )

    calibration = calibration_metrics(y_test, proba, n_bins=n_bins, labels=labels)
    out: dict[str, float] = {
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "brier": calibration["brier_score"],
    }
    if extended:
        out.update(_extended_classification(proba, y_test, labels, n_bins))
    if X_cal is None:
        return out

    sets = conformal_probe.predict_set(X_test)
    y_index = _label_indices(y_test, conformal_probe.classes_)
    covered = sets[np.arange(len(y_index)), y_index]
    sizes = sets.sum(axis=1)
    out.update(
        {
            "coverage": float(np.mean(covered)),
            "avg_set_size": float(np.mean(sizes)),
            "sscs": size_stratified_coverage(sizes, covered),
            "alpha": float(alpha),
        }
    )
    return out


def _extended_classification(proba: np.ndarray, y_test: Any, labels: Any,
                             n_bins: int) -> dict[str, float]:
    from . import metrics as M

    names = ("log_loss", "refinement_loss", "calibration_loss", "smooth_ece",
             "classwise_ece", "aurc", "augrc")
    if labels is None:
        uniq = np.unique(np.asarray(getattr(y_test, "values", y_test)))
        labels = uniq if len(uniq) == proba.shape[1] else None
    if labels is None:
        return {k: float("nan") for k in names}
    y_idx = _label_indices(y_test, np.asarray(labels))
    correct = (proba.argmax(axis=1) == y_idx).astype(float)
    conf = proba.max(axis=1)
    out = dict(M.calibration_refinement(proba, y_idx))
    out.update(smooth_ece=M.smooth_ece(conf, correct),
               classwise_ece=M.classwise_ece(proba, y_idx, n_bins=n_bins),
               aurc=M.aurc(conf, correct), augrc=M.augrc(conf, correct))
    if proba.shape[1] == 2:
        out["spiegelhalter_z"] = M.spiegelhalter_z(proba[:, 1], y_idx)
    return out


def _extended_regression(pipeline: Any, conformal: Any, X_test: Any, y_test: Any,
                         alpha: float) -> dict[str, float]:
    from . import metrics as M

    truth = np.asarray(getattr(y_test, "values", y_test), dtype=float).ravel()
    lo, hi = conformal.predict_interval(X_test)
    out = {"interval_score": M.interval_score(lo, hi, truth, alpha)}
    if hasattr(pipeline, "predict_quantiles"):
        levels = np.round(np.arange(1, 100) * 0.01, 2)  # 0.01, ..., 0.99
        pred = pipeline.predict_quantiles(X_test, quantiles=[float(q) for q in levels])
        Q = np.column_stack([np.asarray(pred[float(q)], dtype=float).ravel() for q in levels])
        out["pit_ks"] = M.pit_ks(M.pit_values(Q, levels, truth))
        out["quantile_score"] = M.quantile_score(Q, levels, truth)
    return out
