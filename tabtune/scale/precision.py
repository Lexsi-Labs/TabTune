"""Precision probe: check a low-precision forward pass against fp32 before using it.

``bf16`` / ``fp16`` autocast halves activation memory, and for most in-context
models the predictions barely move. "Barely" is model- and data-dependent
(long contexts, extreme feature scales and regression heads are the usual
suspects), so the plan can ask for evidence first::

    ScalePlan.auto(model, X, precision="bf16", precision_check=True)

On the first prediction :class:`~tabtune.scale.ScaledModel` then predicts the
first query rows (at most one probe batch) twice, in fp32 and in the planned
precision, and :func:`compare_precisions`
refuses the low precision (the plan falls back to fp32 and says so) when

* classification: the largest absolute probability gap exceeds
  :data:`PROBA_GAP_TOL`, or the predicted class agrees on fewer than
  :data:`ARGMAX_AGREEMENT_TOL` of the rows;
* regression: the largest absolute difference, relative to the spread
  (standard deviation) of the fp32 predictions, exceeds :data:`REL_ERROR_TOL`;
* either: the low-precision output is not finite.

The check is off by default (experimental); it costs two forward passes of the probe batch.
With the check on, the out-of-memory ladder no longer lowers the precision on
its own (an unchecked precision would defeat the check).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = ["PrecisionCheck", "compare_precisions", "PROBA_GAP_TOL", "ARGMAX_AGREEMENT_TOL",
           "REL_ERROR_TOL", "PROBE_ROWS"]

#: Largest tolerated absolute gap between low-precision and fp32 probabilities.
PROBA_GAP_TOL = 0.01
#: Smallest tolerated share of probe rows with the same predicted class.
ARGMAX_AGREEMENT_TOL = 0.995
#: Largest tolerated |low - fp32| relative to the spread of the fp32 predictions (regression).
REL_ERROR_TOL = 0.01
#: Rows of the probe batch.
PROBE_ROWS = 256


@dataclass(frozen=True)
class PrecisionCheck:
    """Outcome of one precision probe.

    Attributes:
        precision: The low precision that was tested.
        task: ``'classification'`` or ``'regression'``.
        rows: Rows in the probe batch.
        max_abs_gap: Largest absolute difference to fp32 (probabilities or predictions).
        argmax_agreement: Share of rows with the same predicted class
            (``None`` for regression).
        rel_error: ``max_abs_gap`` over the spread of the fp32 predictions
            (``None`` for classification).
        ok: Whether the low precision is accepted.
        reason: Why it was accepted or refused.
    """

    precision: str
    task: str
    rows: int
    max_abs_gap: float
    argmax_agreement: float | None
    rel_error: float | None
    ok: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_precisions(predict_ref: Callable[[Any], Any], predict_low: Callable[[Any], Any],
                       X: Any, *, task: str, precision: str = "bf16",
                       proba_gap_tol: float | None = None,
                       argmax_agreement_tol: float | None = None,
                       rel_error_tol: float | None = None) -> PrecisionCheck:
    """Compare a low-precision predict function with its fp32 reference on ``X``.

    Args:
        predict_ref: ``X -> probabilities (n, K)`` or predictions ``(n,)`` in fp32.
        predict_low: The same call in the low precision.
        X: Probe batch.
        task: ``'classification'`` or ``'regression'``.
        precision: Name of the low precision (reported only).
        proba_gap_tol / argmax_agreement_tol / rel_error_tol: Tolerances;
            ``None`` uses the module constants.

    Returns:
        A :class:`PrecisionCheck`; ``ok`` is ``False`` when a tolerance is
        exceeded or the low-precision output is not finite.
    """
    gap_tol = PROBA_GAP_TOL if proba_gap_tol is None else proba_gap_tol
    agree_tol = ARGMAX_AGREEMENT_TOL if argmax_agreement_tol is None else argmax_agreement_tol
    rel_tol = REL_ERROR_TOL if rel_error_tol is None else rel_error_tol
    ref = np.asarray(predict_ref(X), dtype=np.float64)
    low = np.asarray(predict_low(X), dtype=np.float64)
    n = int(ref.shape[0])
    clf = task == "classification"

    def result(gap, agree, rel, ok, reason):
        return PrecisionCheck(precision, task, n, float(gap), agree, rel, bool(ok), reason)

    if low.shape != ref.shape:
        return result(np.inf, None, None, False,
                      f"{precision} output shape {low.shape} differs from fp32 {ref.shape}")
    if not np.isfinite(low).all():
        return result(np.inf, None, None, False, f"{precision} output is not finite")
    gap = float(np.max(np.abs(low - ref))) if ref.size else 0.0
    if clf:
        agree = float(np.mean(np.argmax(low, axis=1) == np.argmax(ref, axis=1))) if n else 1.0
        if gap > gap_tol:
            return result(gap, agree, None, False,
                          f"max probability gap {gap:.4g} > {gap_tol:g}")
        if agree < agree_tol:
            return result(gap, agree, None, False,
                          f"argmax agreement {agree:.4f} < {agree_tol:g}")
        return result(gap, agree, None, True,
                      f"max probability gap {gap:.4g} <= {gap_tol:g}, argmax agreement "
                      f"{agree:.4f}")
    spread = float(np.std(ref))
    scale = spread if spread > 0 else max(float(np.max(np.abs(ref))) if ref.size else 0.0, 1e-12)
    rel = gap / scale
    if rel > rel_tol:
        return result(gap, None, rel, False,
                      f"max error {gap:.4g} is {rel:.4g} of the prediction spread > {rel_tol:g}")
    return result(gap, None, rel, True,
                  f"max error {gap:.4g} is {rel:.4g} of the prediction spread <= {rel_tol:g}")
