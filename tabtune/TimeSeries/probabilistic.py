"""Proper scoring rules for probabilistic forecasts.

* :func:`crps_from_quantiles` - CRPS approximated from quantile forecasts via
  the quantile decomposition ``CRPS(F, y) = 2 * int_0^1 rho_tau(y - F^{-1}(tau)) dtau``
  (Gneiting & Raftery, 2007, JASA 102(477), Eq. (21); Laio & Tamea, 2007).
  With levels on a regular grid the integral is the mean pinball loss times 2.
* :func:`crps_gaussian` - closed form for a Gaussian predictive distribution
  (Gneiting et al., 2005, Mon. Wea. Rev. 133, Eq. (5)).
* :func:`energy_score` - multivariate generalisation of CRPS from samples
  (Gneiting & Raftery, 2007, Eq. (22)).
* :func:`weighted_quantile_loss` - the scale-free WQL of GluonTS / fev-bench
  / GIFT-Eval (same definition as :func:`tabtune.TimeSeries.metrics.score_forecast`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "pinball_loss",
    "crps_from_quantiles",
    "crps_gaussian",
    "energy_score",
    "weighted_quantile_loss",
]


def _as_quantile_matrix(quantile_preds: Mapping[float, Any] | np.ndarray,
                        levels: Sequence[float] | None, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(Q (n, L) array, levels (L,))`` sorted by level."""
    if isinstance(quantile_preds, Mapping):
        lv = np.asarray(sorted(float(k) for k in quantile_preds), dtype=float)
        lookup = {float(k): v for k, v in quantile_preds.items()}
        Q = np.column_stack([np.asarray(lookup[q], dtype=float).ravel() for q in lv])
    else:
        if levels is None:
            raise ValueError("levels are required when quantile_preds is an array")
        Q = np.asarray(quantile_preds, dtype=float)
        if Q.ndim == 1:
            Q = Q[:, None]
        lv = np.asarray(levels, dtype=float)
        if Q.shape[-1] != lv.size:
            raise ValueError(f"quantile_preds has {Q.shape[-1]} columns but {lv.size} levels")
        Q = Q.reshape(-1, lv.size)
        order = np.argsort(lv)
        lv, Q = lv[order], Q[:, order]
    if Q.shape[0] != n:
        raise ValueError(f"quantile_preds has {Q.shape[0]} rows but y has {n}")
    if np.any((lv <= 0) | (lv >= 1)):
        raise ValueError("quantile levels must lie strictly inside (0, 1)")
    return Q, lv


def pinball_loss(y: np.ndarray, q: np.ndarray, level: float | np.ndarray) -> np.ndarray:
    """Elementwise pinball (quantile) loss ``rho_tau(y - q) = (y - q)(tau - 1{y < q})``."""
    u = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    tau = np.asarray(level, dtype=float)
    return np.maximum(tau * u, (tau - 1.0) * u)


def crps_from_quantiles(
    y: Any,
    quantile_preds: Mapping[float, Any] | np.ndarray,
    levels: Sequence[float] | None = None,
    *,
    reduce: str = "mean",
    weighting: str = "cell",
) -> float | np.ndarray:
    """CRPS approximated from quantile forecasts.

    Uses ``CRPS ~= 2 * sum_l w_l rho_{tau_l}(y - q_l)``, a Riemann sum of the
    quantile decomposition. With ``weighting='cell'`` (default) ``w_l`` is the
    width of the level cell around ``tau_l`` (midpoints between neighbouring
    levels, outer cells extended to 0 and 1), so the weights sum to one and
    the tails are accounted for; with ``'uniform'`` ``w_l = 1 / L``, i.e. the
    plain ``2 * mean pinball`` used by several benchmarks. For 99 Gaussian
    quantiles the cell rule is within 0.1 % of :func:`crps_gaussian`, the
    uniform rule within about 1 %.

    Args:
        y: ``(n,)`` observations (any shape; flattened).
        quantile_preds: ``{level: (n,) array}`` or an ``(n, L)`` array.
        levels: The ``L`` levels when ``quantile_preds`` is an array.
        reduce: ``'mean'`` (float) or ``'none'`` (per-observation ``(n,)``).
        weighting: ``'cell'`` or ``'uniform'`` (see above).

    Returns:
        Mean CRPS or per-observation CRPS (same units as ``y``).
    """
    y = np.asarray(y, dtype=float).ravel()
    Q, lv = _as_quantile_matrix(quantile_preds, levels, y.size)
    edges = np.concatenate([[0.0], (lv[1:] + lv[:-1]) / 2.0, [1.0]])
    if weighting == "cell":
        w = np.diff(edges)
    elif weighting == "uniform":
        w = np.full(lv.size, 1.0 / lv.size)
    else:
        raise ValueError(f"weighting must be 'cell' or 'uniform', got {weighting!r}")
    per_obs = 2.0 * (pinball_loss(y[:, None], Q, lv[None, :]) * w[None, :]).sum(axis=1)
    return per_obs if reduce == "none" else float(per_obs.mean())


def crps_gaussian(y: Any, mu: Any, sigma: Any, *, reduce: str = "mean") -> float | np.ndarray:
    """Closed-form CRPS of ``N(mu, sigma^2)`` at ``y``.

    ``CRPS = sigma * [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]``, ``z = (y - mu)/sigma``.
    """
    from scipy.stats import norm

    y, mu, sigma = np.broadcast_arrays(np.asarray(y, float), np.asarray(mu, float),
                                       np.asarray(sigma, float))
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    z = (y - mu) / sigma
    out = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return out if reduce == "none" else float(np.mean(out))


def energy_score(y: Any, samples: Any, *, beta: float = 1.0, reduce: str = "mean"
                 ) -> float | np.ndarray:
    """Energy score of a multivariate sample forecast (lower is better).

    ``ES = E||X - y||^beta - 0.5 E||X - X'||^beta`` with the second term
    estimated without bias over the ``m (m - 1)`` ordered pairs of distinct samples.

    Args:
        y: ``(n, d)`` observations (``(d,)`` is treated as ``n = 1``).
        samples: ``(m, n, d)`` forecast samples (``(m, d)`` when ``n = 1``).
        beta: Exponent in ``(0, 2)``; 1 gives the usual energy score.
        reduce: ``'mean'`` or ``'none'`` (per observation ``(n,)``).
    """
    y = np.asarray(y, dtype=float)
    S = np.asarray(samples, dtype=float)
    if y.ndim == 1:
        y = y[None, :]
        if S.ndim == 2:
            S = S[:, None, :]
    if S.ndim != 3 or S.shape[1:] != y.shape:
        raise ValueError(f"samples must be (m, n, d) matching y {y.shape}, got {S.shape}")
    if not 0 < beta < 2:
        raise ValueError("beta must be in (0, 2)")
    m = S.shape[0]
    term1 = (np.linalg.norm(S - y[None], axis=-1) ** beta).mean(axis=0)
    if m > 1:
        diffs = np.linalg.norm(S[:, None] - S[None, :], axis=-1) ** beta  # (m, m, n)
        term2 = diffs.sum(axis=(0, 1)) / (m * (m - 1))
    else:
        term2 = np.zeros(y.shape[0])
    out = term1 - 0.5 * term2
    return out if reduce == "none" else float(out.mean())


def weighted_quantile_loss(y: Any, quantile_preds: Mapping[float, Any] | np.ndarray,
                           levels: Sequence[float] | None = None) -> float:
    """``WQL = 2 * sum_{t,l} rho_l(y_t - q_{t,l}) / (L * sum_t |y_t|)``."""
    y = np.asarray(y, dtype=float).ravel()
    Q, lv = _as_quantile_matrix(quantile_preds, levels, y.size)
    total = np.abs(y).sum()
    if total == 0:
        return float("nan")
    return float(2.0 * pinball_loss(y[:, None], Q, lv[None, :]).sum() / (total * lv.size))
