"""Probability-column alignment helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["align_proba"]


def align_proba(proba, model_classes: Sequence, full_classes: Sequence) -> np.ndarray:
    """Re-order and zero-fill ``proba`` so its columns follow ``full_classes``.

    Args:
        proba: ``(n, k)`` probabilities whose columns follow ``model_classes``.
        model_classes: Labels of the ``k`` columns of ``proba``.
        full_classes: The target label order (length ``K >= k``).

    Returns:
        ``(n, K)`` float array. Classes absent from ``model_classes`` get a
        zero column; rows are renormalised to sum to one.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    model_classes = list(np.asarray(model_classes).tolist())
    full = list(np.asarray(full_classes).tolist())
    if model_classes == full:
        return proba
    index = {c: i for i, c in enumerate(full)}
    out = np.zeros((proba.shape[0], len(full)), dtype=float)
    for j, c in enumerate(model_classes):
        if c in index:
            out[:, index[c]] += proba[:, j]
        else:
            # Label types may differ (np.int64 vs str); fall back to str match.
            key = {str(k): v for k, v in index.items()}.get(str(c))
            if key is not None:
                out[:, key] += proba[:, j]
    s = out.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return out / s
