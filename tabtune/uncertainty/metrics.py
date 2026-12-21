"""Uncertainty metrics beyond binned ECE (report v2).

* :func:`smooth_ece` - SmoothECE (Blasiok & Nakkiran 2023): kernel-smoothed residual
  with a reflected Gaussian kernel on ``[0, 1]`` and the bandwidth at the fixed point
  ``smECE_sigma = sigma``. Consistent, unlike binned ECE. Confidences are first
  binned onto the 512-point kernel grid, so the cost is independent of ``n``.
* :func:`classwise_ece` - mean over classes of the binned ECE of ``p_k`` against
  ``1{y = k}``.
* :func:`calibration_refinement` - proper-loss split (Berta et al. 2025): refinement
  loss = loss after a cross-fitted temperature recalibration; calibration loss = the
  rest.
* :func:`aurc`, :func:`augrc` - area under the risk-coverage and the generalized
  risk-coverage curve (Traub et al. 2024); ties in confidence get averaged ranks.
* :func:`spiegelhalter_z` - calibration test statistic for binary probabilities.
* Regression: :func:`pit_values` / :func:`pit_ks` (probability integral transform of
  the targets under the predictive quantiles), :func:`quantile_score` (twice the mean
  pinball loss over the levels, a CRPS approximation; the same number as
  :func:`tabtune.TimeSeries.probabilistic.crps_from_quantiles` with
  ``weighting='uniform'``), :func:`interval_score`.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "augrc",
    "aurc",
    "calibration_refinement",
    "classwise_ece",
    "interval_score",
    "pit_ks",
    "pit_values",
    "quantile_cdf",
    "quantile_score",
    "smooth_ece",
    "spiegelhalter_z",
]


def _ranks_desc(confidence: np.ndarray) -> np.ndarray:
    """1-based ranks by descending confidence, ties averaged."""
    from scipy.stats import rankdata

    return rankdata(-np.asarray(confidence, dtype=float), method="average")


def augrc(confidence: Any, correct: Any) -> float:
    """Area under the generalized risk-coverage curve.

    ``mean_k (1/n) sum_{rank_i <= k} err_i`` = ``sum_i err_i (n - r_i + 1) / n^2``.
    """
    err = 1.0 - np.asarray(correct, dtype=float).ravel()
    n = len(err)
    if n == 0:
        return float("nan")
    r = _ranks_desc(confidence)
    return float(np.sum(err * (n - r + 1.0)) / n ** 2)


def augrc_rows(confidence: Any, correct: Any) -> np.ndarray:
    """Per-row contributions to :func:`augrc` (they sum to it)."""
    err = 1.0 - np.asarray(correct, dtype=float).ravel()
    n = len(err)
    r = _ranks_desc(confidence)
    return err * (n - r + 1.0) / n ** 2


def aurc(confidence: Any, correct: Any) -> float:
    """Area under the (selective) risk-coverage curve, ``mean_k`` of the top-k error rate."""
    conf = np.asarray(confidence, dtype=float).ravel()
    err = 1.0 - np.asarray(correct, dtype=float).ravel()
    n = len(err)
    if n == 0:
        return float("nan")
    # ties: average the risk over all orderings of a tie block by using averaged errors
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], err[order]
    blocks = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1, n]
    e_avg = np.empty(n)
    for a, b in zip(blocks[:-1], blocks[1:], strict=True):
        e_avg[a:b] = e[a:b].mean()
    k = np.arange(1, n + 1)
    return float(np.mean(np.cumsum(e_avg) / k))


def _binned_ece(conf: np.ndarray, hit: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    b = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    total = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(total)


def classwise_ece(proba: Any, y_index: Any, n_bins: int = 15) -> float:
    """Mean over classes of the equal-width binned ECE of ``p_k`` vs ``1{y = k}``."""
    P = np.asarray(proba, dtype=float)
    y = np.asarray(y_index, dtype=int).ravel()
    return float(np.mean([_binned_ece(P[:, k], (y == k).astype(float), n_bins)
                          for k in range(P.shape[1])]))


_SMECE_GRID = 512


def _smece_sigma(w: np.ndarray, r: np.ndarray, sigma: float) -> float:
    """smECE at bandwidth ``sigma`` from per-cell mass ``w`` and residual sums ``r``.

    Rows are placed at their grid-cell centres (``t``), so the kernel is a
    ``grid x grid`` matrix: O(grid^2) per bandwidth, independent of ``n``.
    """
    t = (np.arange(_SMECE_GRID) + 0.5) / _SMECE_GRID
    d = t[:, None]
    f = t[None, :]
    # reflected Gaussian kernel on [0, 1]: images at -f and 2 - f
    k = (np.exp(-0.5 * ((d - f) / sigma) ** 2)
         + np.exp(-0.5 * ((d + f) / sigma) ** 2)
         + np.exp(-0.5 * ((d - 2.0 + f) / sigma) ** 2))
    k /= sigma * np.sqrt(2 * np.pi)
    h = (k * r[None, :]).sum(axis=1) / w.sum()
    return float(np.mean(np.abs(h)))


def smooth_ece(confidence: Any, correct: Any) -> float:
    """SmoothECE with the fixed-point bandwidth (``smECE_sigma(f) = sigma``).

    Confidences are binned onto the 512 cells of the kernel grid before
    smoothing (a location error of at most 1/1024), so the cost does not grow
    with the number of rows.

    Args:
        confidence: Predicted probability of the event (top-label confidence for
            multiclass), shape ``(n,)``.
        correct: Event indicator (``1`` if the top label is right), shape ``(n,)``.
    """
    f = np.clip(np.asarray(confidence, dtype=float).ravel(), 0.0, 1.0)
    y = np.asarray(correct, dtype=float).ravel()
    if len(f) == 0:
        return float("nan")
    cell = np.minimum((f * _SMECE_GRID).astype(int), _SMECE_GRID - 1)
    w = np.bincount(cell, minlength=_SMECE_GRID).astype(float)
    r = np.bincount(cell, weights=y - f, minlength=_SMECE_GRID)
    lo, hi = 1e-4, 1.0
    if _smece_sigma(w, r, lo) <= lo:
        return _smece_sigma(w, r, lo)
    for _ in range(40):  # smECE_sigma is non-increasing in sigma: bisect the fixed point
        mid = np.sqrt(lo * hi)
        if _smece_sigma(w, r, mid) > mid:
            lo = mid
        else:
            hi = mid
    return float(_smece_sigma(w, r, hi))


def calibration_refinement(proba: Any, y_index: Any, *, n_folds: int = 5,
                           random_state: int = 0) -> dict[str, float]:
    """Split log-loss into refinement (after cross-fitted temperature) and calibration."""
    from ._scaling import apply_temperature, fit_temperature

    P = np.asarray(proba, dtype=float)
    y = np.asarray(y_index, dtype=int).ravel()
    n = len(y)
    nll = -np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0))
    folds = np.empty(n, dtype=int)
    folds[np.random.default_rng(random_state).permutation(n)] = np.arange(n) % n_folds
    rec = np.empty(n)
    for f in range(n_folds):
        te = folds == f
        if not te.any() or te.all():
            rec[te] = nll[te]
            continue
        T, _ = fit_temperature(P[~te], y[~te])
        Q = apply_temperature(P[te], T)
        rec[te] = -np.log(np.clip(Q[np.arange(te.sum()), y[te]], 1e-12, 1.0))
    return {"log_loss": float(nll.mean()), "refinement_loss": float(rec.mean()),
            "calibration_loss": float(nll.mean() - rec.mean())}


def spiegelhalter_z(p: Any, y: Any) -> float:
    """Spiegelhalter's Z for binary probabilities ``p`` of the event ``y in {0, 1}``."""
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    num = np.sum((y - p) * (1.0 - 2.0 * p))
    den = np.sqrt(np.sum((1.0 - 2.0 * p) ** 2 * p * (1.0 - p)))
    return float(num / den) if den > 0 else float("nan")


def quantile_cdf(Q: np.ndarray, levels: np.ndarray, y: np.ndarray, *,
                 clip: bool = True) -> np.ndarray:
    """Predictive CDF :math:`F(y \\mid x)` from per-row quantiles.

    Piecewise-linear interpolation of the points ``(Q[i, j], levels[j])``. Beyond
    the outermost levels the outermost segment is extended linearly; with
    ``clip=True`` the result is clipped to ``[0, 1]``.

    Args:
        Q: Strictly increasing quantiles, shape ``(n, L)`` with ``L >= 2``.
        levels: Increasing quantile levels, shape ``(L,)``.
        y: Evaluation points, shape ``(n,)``.
        clip: Clip to ``[0, 1]``.

    Returns:
        ``F(y)`` per row, shape ``(n,)``.
    """
    Q = np.asarray(Q, dtype=float)
    levels = np.asarray(levels, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    L = Q.shape[1]
    a = np.clip((Q < y[:, None]).sum(axis=1) - 1, 0, L - 2)
    rows = np.arange(len(y))
    qa, qb = Q[rows, a], Q[rows, a + 1]
    ta, tb = levels[a], levels[a + 1]
    F = ta + (y - qa) * (tb - ta) / (qb - qa)
    return np.clip(F, 0.0, 1.0) if clip else F


def pit_values(Q: Any, levels: Any, y: Any) -> np.ndarray:
    """PIT ``F(y | x)`` from per-row quantiles (piecewise-linear CDF, clipped tails)."""
    Qm = np.sort(np.asarray(Q, dtype=float), axis=1)
    scale = 1e-9 * (1.0 + np.abs(Qm).max(axis=1, keepdims=True))
    steps = np.maximum(np.diff(Qm, axis=1), scale)
    Qm = np.concatenate([Qm[:, :1], Qm[:, :1] + np.cumsum(steps, axis=1)], axis=1)
    return quantile_cdf(Qm, np.asarray(levels, dtype=float), y)


def pit_ks(pit: Any) -> float:
    """Kolmogorov-Smirnov distance of PIT values from Uniform(0, 1)."""
    u = np.sort(np.asarray(pit, dtype=float).ravel())
    n = len(u)
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def quantile_score(Q: Any, levels: Any, y: Any) -> float:
    """Twice the mean pinball loss over the levels (CRPS approximation).

    Same rule as :func:`tabtune.TimeSeries.probabilistic.crps_from_quantiles`
    with ``weighting='uniform'``, to which it delegates.
    """
    from ..TimeSeries.probabilistic import crps_from_quantiles

    return float(crps_from_quantiles(y, np.asarray(Q, dtype=float), levels,
                                     weighting="uniform"))


def interval_score(lower: Any, upper: Any, y: Any, alpha: float) -> float:
    """Gneiting-Raftery interval score of central ``1 - alpha`` intervals (lower = better)."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    yy = np.asarray(y, dtype=float).ravel()
    s = (hi - lo) + (2.0 / alpha) * (lo - yy) * (yy < lo) + (2.0 / alpha) * (yy - hi) * (yy > hi)
    return float(np.mean(s))
