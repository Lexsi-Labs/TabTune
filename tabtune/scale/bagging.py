"""Subsample bagging: average a model over several row (and feature) subsets.

The standard way to run an in-context learner on more rows than its context
holds: draw ``n_bags`` stratified subsamples of at most ``max_rows`` rows,
condition the model on each and average the predictions (TabPFN's
"subsample ensembling"; also a variance-reduction ensemble in its own right).

Experimental options (off by default, classification only): geometric pooling
(``pool='geometric'``, the renormalised mean of log-probabilities) and one
post-pool temperature fitted on out-of-bag rows (``calibrate=True``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ._aggregate import apply_temperature, fit_temperature, pool
from ._base import (
    ABSENT_CLASS_PSEUDOCOUNT,
    AdapterStrategy,
    ContextSlots,
    experimental_notice,
    stratified_indices,
)

__all__ = ["SubsampleBagging"]

logger = logging.getLogger(__name__)

_DEFAULT_MAX_ROWS = 10_000


class SubsampleBagging(AdapterStrategy):
    """Average predictions over ``n_bags`` context subsamples.

    Args:
        base: Model to drive.
        n_bags: Number of subsamples.
        max_rows: Rows per bag (default: the base's envelope ``max_rows``,
            else 10,000). When the context already fits and
            ``feature_fraction == 1`` a single bag (the full context) is used,
            since identical bags would only repeat work.
        stratify: Keep class proportions (and every class) in each bag.
        feature_fraction: Fraction of columns per bag (random subspace); bags
            use ``base.project(columns)`` when available.
        random_state: Seed.
        absent_class_pseudocount: Smoothing of classes missing from a bag
            (see :class:`~tabtune.scale._base.ClassPrior`); ``0`` keeps the
            zero column.
        pool: Experimental. ``'arithmetic'`` (mean of probabilities, the
            default) or ``'geometric'`` (mean of log-probabilities,
            renormalised; classification only).
        calibrate: Experimental. Fit one temperature on the pooled
            out-of-bag predictions of ``oob_rows`` training rows and apply it
            to the pooled prediction (classification only; one extra forward
            call per bag). Use only when ``n / max_rows >= 10``.
        oob_rows: Size of the stratified sample of training rows used by
            ``calibrate``.
    """

    def __init__(self, base: Any = None, n_bags: int = 8, max_rows: int | None = None,
                 stratify: bool = True, feature_fraction: float = 1.0,
                 random_state: int = 0,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT,
                 pool: str = "arithmetic", calibrate: bool = False,
                 oob_rows: int = 1000) -> None:
        self.base = base
        self.n_bags = n_bags
        self.max_rows = max_rows
        self.stratify = stratify
        self.feature_fraction = feature_fraction
        self.random_state = random_state
        self.absent_class_pseudocount = absent_class_pseudocount
        self.pool = pool
        self.calibrate = calibrate
        self.oob_rows = oob_rows

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.n_bags < 1:
            raise ValueError("n_bags must be >= 1")
        if not 0 < self.feature_fraction <= 1:
            raise ValueError("feature_fraction must be in (0, 1]")
        if self.pool not in ("arithmetic", "geometric"):
            raise ValueError("pool must be 'arithmetic' or 'geometric'")
        if self.oob_rows < 1:
            raise ValueError("oob_rows must be >= 1")
        classification = self.task_type_ == "classification"
        if self.pool == "geometric" and not classification:
            raise ValueError("pool='geometric' needs a classification task")
        if self.calibrate and not classification:
            raise ValueError("calibrate=True is for classification only")
        if self.pool == "geometric":
            experimental_notice("SubsampleBagging(pool='geometric')")
        if self.calibrate:
            experimental_notice("SubsampleBagging(calibrate=True)",
                                f"one extra forward call of {self.oob_rows} rows per bag")
        rng = np.random.default_rng(self.random_state)
        n, d = X.shape
        rows = self.max_rows or self.base_.capabilities.max_rows or _DEFAULT_MAX_ROWS
        rows = int(min(rows, n))
        n_feat = max(1, int(round(self.feature_fraction * d)))
        n_bags = self.n_bags
        if rows >= n and n_feat >= d:
            logger.info("[Scale] SubsampleBagging: context fits (%d rows); one full bag", n)
            n_bags = 1
        self.rows_per_bag_ = rows
        self.n_bags_ = n_bags
        yy = y.to_numpy() if (self.stratify and classification) else None
        first = stratified_indices(yy, rows, rng, n=n)
        self.base_.fit_context(X.iloc[first], y.iloc[first])  # warm-up / fixes label set
        self.slots_ = ContextSlots(self.base_, X, y, self.task_type_, self.classes_,
                                   self.absent_class_pseudocount)
        use_oob = self.calibrate and n_bags > 1
        if self.calibrate and not use_oob:
            logger.info("[Scale] SubsampleBagging: one bag, calibrate=True is skipped")
        oob_pred: list[np.ndarray] = []
        oob_mask: list[np.ndarray] = []
        if use_oob:
            oob_rng = np.random.default_rng([int(self.random_state), 7])
            oob_idx = stratified_indices(yy, min(self.oob_rows, n), oob_rng, n=n)
            code = {str(c): i for i, c in enumerate(np.asarray(self.classes_).tolist())}
            oob_y = np.asarray([code[str(v)] for v in y.iloc[oob_idx].tolist()])
            X_oob = X.iloc[oob_idx]
        self.bags_: list[tuple[np.ndarray, list[str] | None]] = []
        for b in range(n_bags):
            idx = first if b == 0 else stratified_indices(yy, rows, rng, n=n)
            cols = None
            if n_feat < d:
                cols = [X.columns[j] for j in np.sort(rng.choice(d, size=n_feat, replace=False))]
            self.bags_.append((idx, cols))
            self.slots_.add(idx, cols)
            if use_oob:
                oob_pred.append(self.slots_.predict(b, X_oob))
                oob_mask.append(~np.isin(oob_idx, idx))
        self.temperature_ = 1.0
        if use_oob:
            pooled, covered = pool(np.stack(oob_pred), None, np.stack(oob_mask), self.pool)
            if covered.sum() > 1:
                self.temperature_ = fit_temperature(pooled[covered], oob_y[covered])
        logger.info("[Scale] SubsampleBagging: %d bags x %d rows x %d features",
                    n_bags, rows, n_feat)

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        preds = [self.slots_.predict(b, Xq) for b in range(self.n_bags_)]
        if self.pool == "arithmetic":
            out = np.mean(preds, axis=0)
        else:
            out = pool(np.stack(preds), None, None, self.pool)[0]
        if self.temperature_ != 1.0:
            out = apply_temperature(out, self.temperature_)
        return out
