"""Aggregation of per-context predictions (bags, routed experts).

Pure-numpy helpers behind :class:`~tabtune.scale.SubsampleBagging` and the
shared absent-class smoothing (:class:`~tabtune.scale._base.ClassPrior`):
pooling rules, out-of-bag pooling, a post-pool temperature and the smoothing
itself. Member predictions are ``(B, n, K)`` probabilities (classification)
or ``(B, n)`` values (regression); ``mask`` is a ``(B, n)`` boolean array that
is true where member ``b`` may be used for row ``i`` (out-of-bag rows).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "pool",
    "row_loss",
    "fit_temperature",
    "apply_temperature",
    "smooth_absent_classes",
    "prior_correct",
]

_EPS = 1e-12


def pool(preds: np.ndarray, weights: np.ndarray | None = None, mask: np.ndarray | None = None,
         pooling: str = "arithmetic", floor: float = _EPS) -> tuple[np.ndarray, np.ndarray]:
    """Pool member predictions; returns ``(pooled, covered)``.

    Args:
        preds: ``(B, n, K)`` probabilities or ``(B, n)`` regression values.
        weights: ``(B,)`` non-negative member weights (default: uniform).
        mask: ``(B, n)`` usable members per row (default: all).
        pooling: ``'arithmetic'`` (weighted mean) or ``'geometric'`` (weighted
            mean of log-probabilities, renormalised; classification only,
            identical to averaging logits).
        floor: Probabilities are clipped to ``[floor, 1]`` before the log of
            geometric pooling (default ``1e-12``).

    Returns:
        ``pooled`` with the member axis removed and ``covered`` ``(n,)``,
        false for rows with no usable member (their pooled value is the
        unmasked pool).
    """
    if pooling not in ("arithmetic", "geometric"):
        raise ValueError("pooling must be 'arithmetic' or 'geometric'")
    preds = np.asarray(preds, dtype=float)
    B, n = preds.shape[:2]
    w = np.ones(B) if weights is None else np.asarray(weights, dtype=float)
    W = np.broadcast_to(w[:, None], (B, n)).copy()
    if mask is not None:
        W *= np.asarray(mask, dtype=float)
    tot = W.sum(axis=0)
    covered = tot > 0
    W[:, ~covered] = w[:, None]
    tot = W.sum(axis=0)
    tot[tot == 0] = 1.0
    W = W / tot
    if preds.ndim == 2:
        if pooling == "geometric":
            raise ValueError("geometric pooling needs class probabilities")
        return (W * preds).sum(axis=0), covered
    if pooling == "arithmetic":
        return np.einsum("bn,bnk->nk", W, preds), covered
    logp = np.einsum("bn,bnk->nk", W, np.log(np.clip(preds, floor, 1.0)))
    logp -= logp.max(axis=1, keepdims=True)
    out = np.exp(logp)
    return out / out.sum(axis=1, keepdims=True), covered


def row_loss(pred: np.ndarray, y: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Per-row loss: NLL for ``(n, K)`` probabilities (``y`` = column index,
    probabilities clipped to ``eps``), squared error for ``(n,)`` values."""
    pred = np.asarray(pred, dtype=float)
    if pred.ndim == 1:
        return (pred - np.asarray(y, dtype=float)) ** 2
    p = np.clip(pred, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(p)), np.asarray(y, dtype=int)])


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """``proba ** (1 / temperature)``, renormalised (``T > 1`` flattens)."""
    if temperature == 1.0:
        return proba
    logp = np.log(np.clip(proba, _EPS, 1.0)) / float(temperature)
    logp -= logp.max(axis=1, keepdims=True)
    out = np.exp(logp)
    return out / out.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = (0.25, 4.0),
                    ) -> float:
    """One temperature minimising the NLL of ``apply_temperature(proba, T)``."""
    from scipy.optimize import minimize_scalar

    if len(proba) < 2:
        return 1.0
    res = minimize_scalar(lambda t: float(row_loss(apply_temperature(proba, np.exp(t)), y).mean()),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(res.x))


def smooth_absent_classes(proba: np.ndarray, present: np.ndarray, prior: np.ndarray,
                          n_context: int, pseudo_count: float = 1.0) -> np.ndarray:
    """Give classes absent from a context a small prior-based probability.

    A model conditioned on a context without class ``k`` cannot predict it,
    and column alignment fills that class with exactly 0. With ``n_context``
    rows that contained none of class ``k``, its probability is set to
    ``prior[k] * pseudo_count / (n_context + pseudo_count)`` (the posterior
    mean of a rate with a ``pseudo_count``-row prior at the global class
    frequency); the present classes are scaled to keep each row summing to 1.
    Rows that give the present classes no mass at all get the prior over them.
    """
    present = np.asarray(present, dtype=bool)
    if pseudo_count <= 0 or present.all():
        return proba
    floor = np.asarray(prior, dtype=float) * pseudo_count / (n_context + pseudo_count)
    floor = np.where(present, 0.0, floor)
    out = np.asarray(proba, dtype=float) * present[None, :]
    s = out.sum(axis=1, keepdims=True)
    empty = s[:, 0] <= 0
    if empty.any():
        fill = np.where(present, np.asarray(prior, dtype=float), 0.0)
        fill = fill / fill.sum() if fill.sum() > 0 else present / present.sum()
        out[empty] = fill
        s[empty] = 1.0
    out = out / s * (1.0 - floor.sum())
    return out + floor[None, :]


def prior_correct(proba: np.ndarray, *, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Bayes prior-shift correction: ``p(y | x) ∝ proba * target(y) / source(y)``.

    ``source`` is the class distribution the probabilities were produced under
    (for an in-context model: the class frequencies of its context), ``target``
    the distribution they should follow (for example the full training pool).
    Classes with ``source == 0`` keep a ratio of 1; each row is renormalised,
    and a row with no mass left is returned unchanged.

    Args:
        proba: ``(n, K)`` probabilities, columns in the order of the priors.
        source: ``(K,)`` class frequencies behind ``proba``.
        target: ``(K,)`` class frequencies to correct towards.

    Returns:
        ``(n, K)`` corrected probabilities.
    """
    proba = np.asarray(proba, dtype=float)
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = target / source
    ratio = np.where(source > 0, ratio, 1.0)
    p = proba * ratio
    tot = p.sum(axis=1, keepdims=True)
    return np.where(tot > 0, p / np.where(tot > 0, tot, 1.0), proba)
