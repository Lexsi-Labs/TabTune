"""Experimental post-hoc probability calibrators beyond temperature scaling.

All parametric maps are fitted by maximum a-posteriori estimation on the calibration
split: mean negative log-likelihood plus ``||theta - theta_id||^2 / (2 n)``, i.e. a unit
Gaussian prior centred on the identity map. With few calibration rows the fit therefore
stays near the identity; with many the prior vanishes. Inputs and outputs are probability
matrices ``(n, K)`` with columns in class order and integer targets ``0..K-1``.

* ``vector`` (multiclass or binary): ``softmax(w * log p + b)`` with per-class ``w, b``
  (Guo et al. 2017).
* ``beta`` (binary): ``logit p' = a log p - b log(1 - p) + c`` (Kull et al. 2017).
* ``quadratic`` (binary): ``logit p' = c + a l + q l^2`` with ``l = logit p`` (the
  quadratic scaling of Berta et al. 2025).

None of them beat temperature scaling in testing (vector scaling: 1-3 wins
against 8-9 ties out of 12 cases), so they are opt-in and experimental.

.. versionadded:: 0.2.5
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._scaling import _EPS

__all__ = ["CALIBRATORS", "fit_calibrator"]

CALIBRATORS = ("vector", "beta", "quadratic")
BINARY_ONLY = ("beta", "quadratic")


def _log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, _EPS, 1.0))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))),
                    np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def _fit_binary_map(Phi: np.ndarray, y: np.ndarray, theta0: np.ndarray) -> np.ndarray:
    """MAP logistic fit of ``sigmoid(Phi @ theta)``; prior N(theta0, I), scaled by 1/n."""
    from scipy.optimize import minimize

    n = len(y)

    def f(theta):
        z = Phi @ theta
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        d = theta - theta0
        g = Phi.T @ (_sigmoid(z) - y) / n + d / n
        return nll + 0.5 * d @ d / n, g

    res = minimize(f, theta0.copy(), jac=True, method="L-BFGS-B")
    return res.x


def _binary_features(kind: str, p1: np.ndarray) -> np.ndarray:
    lp, lq = _log(p1), _log(1.0 - p1)
    if kind == "beta":
        return np.column_stack([lp, -lq, np.ones_like(lp)])
    ell = lp - lq
    return np.column_stack([ell, ell ** 2, np.ones_like(ell)])


_THETA0 = {"beta": np.array([1.0, 1.0, 0.0]), "quadratic": np.array([1.0, 0.0, 0.0])}


def _fit_vector(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.optimize import minimize

    n, K = proba.shape
    L = _log(proba)
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0
    theta0 = np.concatenate([np.ones(K), np.zeros(K)])

    def f(theta):
        w, b = theta[:K], theta[K:]
        z = L * w + b
        zmax = z.max(axis=1, keepdims=True)
        lse = zmax[:, 0] + np.log(np.exp(z - zmax).sum(axis=1))
        nll = np.mean(lse - z[np.arange(n), y])
        G = (_softmax(z) - Y) / n
        d = theta - theta0
        g = np.concatenate([(G * L).sum(axis=0), G.sum(axis=0)]) + d / n
        return nll + 0.5 * d @ d / n, g

    return minimize(f, theta0.copy(), jac=True, method="L-BFGS-B").x


def fit_calibrator(kind: str, proba: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Fit one calibrator; return a function mapping probability matrices to new ones.

    Args:
        kind: ``'vector'``, ``'beta'`` or ``'quadratic'``.
        proba: Calibration probabilities ``(n, K)``.
        y: Integer targets ``(n,)``.
    """
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)
    K = proba.shape[1]
    if kind in BINARY_ONLY and K != 2:
        raise ValueError(f"calibrator {kind!r} is binary-only; got {K} classes")
    if kind == "vector":
        theta = _fit_vector(proba, y)
        w, b = theta[:K], theta[K:]
        return lambda P: _softmax(_log(np.asarray(P, dtype=float)) * w + b)
    if kind in ("beta", "quadratic"):
        theta = _fit_binary_map(_binary_features(kind, proba[:, 1]), y.astype(float),
                                _THETA0[kind])

        def apply(P, theta=theta):
            p1 = _sigmoid(_binary_features(kind, np.asarray(P, dtype=float)[:, 1]) @ theta)
            return np.column_stack([1.0 - p1, p1])
        return apply
    raise ValueError(f"unknown calibrator {kind!r}; known: {list(CALIBRATORS)}")

