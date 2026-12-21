"""Context distillation by coreset selection.

Replace a large context by a small, representative subset of *real* rows:

* ``'kmeans'``: per-class KMeans; the row nearest each centroid is kept.
* ``'herding'``: kernel herding (Chen, Welling & Smola, UAI 2010) with an RBF
  kernel in standardized space. Greedily picks the row maximising
  ``mean_i k(x, x_i) - (1/(t+1)) sum_{s in S} k(x, s)`` (Eq. 4 of Chen et al.),
  so the empirical kernel mean of the coreset tracks that of the data.
* ``'stratified'``: stratified random sample.

Classification allocates the budget across classes proportionally (each class
keeps at least one row); regression stratifies on deciles of ``y``.
Experimental: ``class_balance`` moves the class allocation from proportional
(0) to equal (1); ``ContextDistiller(prior_correction=True)`` then rescales the
predicted probabilities back to the training class frequencies.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ._aggregate import prior_correct
from ._base import (
    ABSENT_CLASS_PSEUDOCOUNT,
    AdapterStrategy,
    ClassPrior,
    experimental_notice,
    predict_on,
    stratified_indices,
)
from ._space import FeatureSpace

__all__ = ["ContextDistiller", "select_coreset"]

logger = logging.getLogger(__name__)

_HERDING_MAX = 4000  # candidate / reference rows per stratum for herding
_KMEANS_CANDIDATES = 50  # kmeans clusters at most ``50 * m`` candidate rows per stratum
_MINIBATCH_ABOVE = 256  # MiniBatchKMeans for coresets larger than this per stratum


def _balanced_alloc(counts: np.ndarray, size: int, balance: float) -> np.ndarray:
    """Rows per class with shares ``count ** (1 - balance)``; classes that run out
    of rows pass their surplus on to the others (water-filling)."""
    size = int(min(size, counts.sum()))
    share = counts.astype(float) ** (1.0 - balance)
    alloc = np.zeros(len(counts), dtype=int)
    open_ = np.ones(len(counts), dtype=bool)
    while True:
        rem = size - alloc[~open_].sum()
        quota = np.where(open_, share, 0.0)
        quota = quota / quota.sum() * rem
        full = open_ & (quota >= counts)
        if not full.any():
            break
        alloc[full] = counts[full]
        open_ &= ~full
        if not open_.any():
            return alloc
    alloc[open_] = np.floor(quota[open_]).astype(int)
    if size >= len(counts):
        alloc[open_] = np.maximum(alloc[open_], 1)
    while alloc.sum() > size:
        j = int(np.argmax(np.where(open_ & (alloc > 1), alloc - quota, -np.inf)))
        alloc[j] -= 1
    for j in np.argsort(-(quota - alloc)):
        if alloc.sum() >= size:
            break
        if open_[j] and alloc[j] < counts[j]:
            alloc[j] += 1
    return alloc


def _allocate(strata: np.ndarray, size: int, balance: float = 0.0) -> dict:
    labels, counts = np.unique(strata, return_counts=True)
    # One quota rule for every balance (0 = proportional with largest-remainder
    # rounding and a one-row minimum per stratum when ``size`` allows it).
    return dict(zip(labels.tolist(), _balanced_alloc(counts, size, balance).tolist(),
                    strict=True))


def _kmeans_select(Z: np.ndarray, m: int, seed: int) -> np.ndarray:
    """Row nearest to each of ``m`` KMeans centroids.

    Large strata are first reduced to ``50 * m`` uniformly drawn candidates
    (the centroids of a 50x oversample are a close approximation and keep the
    cost linear in ``m`` rather than in the stratum size), and coresets above
    256 rows per stratum use ``MiniBatchKMeans``.
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans

    if m >= len(Z):
        return np.arange(len(Z))
    cand = np.arange(len(Z))
    if len(Z) > _KMEANS_CANDIDATES * m:
        rng = np.random.default_rng(seed)
        cand = np.sort(rng.choice(len(Z), size=_KMEANS_CANDIDATES * m, replace=False))
    Zc = Z[cand]
    m = min(m, len(np.unique(Zc, axis=0)))
    if m > _MINIBATCH_ABOVE:
        km = MiniBatchKMeans(n_clusters=m, n_init=1, random_state=seed,
                             batch_size=max(1024, 4 * m)).fit(Zc)
    else:
        km = KMeans(n_clusters=m, n_init=2, random_state=seed).fit(Zc)
    d = km.transform(Zc)
    chosen: list[int] = []
    taken = np.zeros(len(Z), dtype=bool)
    for c in range(m):  # nearest unused row to each centroid
        order = np.argsort(d[:, c], kind="stable")
        j = next(int(i) for i in order if not taken[i])
        taken[j] = True
        chosen.append(j)
    return cand[np.asarray(chosen, dtype=int)]


def _herding_select(Z: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    n = len(Z)
    if m >= n:
        return np.arange(n)
    cand = np.arange(n) if n <= _HERDING_MAX else np.sort(rng.choice(n, _HERDING_MAX, replace=False))
    ref = cand
    Zc, Zr = Z[cand], Z[ref]
    sq = ((Zc[:, None, :] - Zr[None, :, :]) ** 2).sum(-1)
    med = np.median(sq[sq > 0]) if (sq > 0).any() else 1.0
    gamma = 1.0 / max(med, 1e-12)  # median heuristic bandwidth
    K = np.exp(-gamma * sq)  # (n_cand, n_ref) with ref == cand
    mean_embed = K.mean(axis=1)
    acc = np.zeros(len(cand))
    chosen: list[int] = []
    avail = np.ones(len(cand), dtype=bool)
    for t in range(min(m, len(cand))):
        score = mean_embed - acc / (t + 1)
        score[~avail] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        avail[j] = False
        acc += K[:, j]
    return cand[np.asarray(chosen, dtype=int)]


def select_coreset(X: pd.DataFrame, y: pd.Series, size: int, method: str = "kmeans",
                   task_type: str = "classification", random_state: int = 0,
                   standardize: bool = True, class_balance: float = 0.0) -> np.ndarray:
    """Return sorted indices of a coreset of ``size`` rows.

    Args:
        X: ``(n, d)`` context features.
        y: ``(n,)`` targets.
        size: Coreset size (``>= n`` returns every row).
        method: ``'kmeans'`` | ``'herding'`` | ``'stratified'``.
        task_type: Determines the stratification (classes or y deciles).
        random_state: Seed.
        class_balance: Experimental. Class allocation for classification,
            from proportional (``0``, default) to equal rows per class
            (``1``): class ``c`` gets a share proportional to
            ``count_c ** (1 - class_balance)``. Ignored for regression.
    """
    if method not in ("kmeans", "herding", "stratified"):
        raise ValueError("method must be 'kmeans', 'herding' or 'stratified'")
    if not 0 <= class_balance <= 1:
        raise ValueError("class_balance must be in [0, 1]")
    n = len(X)
    if size >= n:
        return np.arange(n)
    rng = np.random.default_rng(random_state)
    yv = np.asarray(y)
    if task_type == "classification":
        strata = yv.astype(str)
    else:
        qs = np.unique(np.quantile(yv, np.linspace(0, 1, 11)[1:-1]))
        strata = np.digitize(yv, qs).astype(str)
        class_balance = 0.0
    if method == "stratified":
        if class_balance == 0:
            return stratified_indices(strata, size, rng)
        out = [rng.choice(np.flatnonzero(strata == s), size=m, replace=False)
               for s, m in _allocate(strata, size, class_balance).items() if m > 0]
        return np.sort(np.concatenate(out))
    Z = FeatureSpace(standardize).fit_transform(X)
    out = []
    for s, m in _allocate(strata, size, class_balance).items():
        idx = np.flatnonzero(strata == s)
        if m <= 0:
            continue
        if method == "kmeans":
            sel = _kmeans_select(Z[idx], m, random_state)
        else:
            sel = _herding_select(Z[idx], m, rng)
        out.append(idx[sel])
    return np.sort(np.concatenate(out))


class ContextDistiller(AdapterStrategy):
    """Condition the base model on a small coreset of the context.

    After :meth:`fit_context`, ``coreset_`` holds the distilled ``(X, y)`` and
    ``coreset_indices_`` the selected row positions.

    Args:
        base: Model to drive.
        size: Coreset size.
        method: ``'kmeans'`` | ``'herding'`` | ``'stratified'``.
        random_state: Seed.
        absent_class_pseudocount: Smoothing of classes missing from the
            coreset (only possible when ``size`` is below the class count; see
            :class:`~tabtune.scale._base.ClassPrior`); ``0`` keeps the zero
            column.
        class_balance: Experimental. See :func:`select_coreset` (``0``:
            proportional; ``0.5`` is the measured recommendation).
        prior_correction: Experimental. Rescale predicted probabilities by
            training class frequency / coreset class frequency
            (classification); a no-op when the coreset keeps the class
            proportions. Meant for ``class_balance > 0``.
    """

    def __init__(self, base: Any = None, size: int = 1000, method: str = "kmeans",
                 random_state: int = 0,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT,
                 class_balance: float = 0.0, prior_correction: bool = False) -> None:
        self.base = base
        self.size = size
        self.method = method
        self.random_state = random_state
        self.absent_class_pseudocount = absent_class_pseudocount
        self.class_balance = class_balance
        self.prior_correction = prior_correction

    def _scaled_max_rows(self, max_rows):
        return None

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.size < 1:
            raise ValueError("size must be >= 1")
        if self.class_balance or self.prior_correction:
            experimental_notice(f"ContextDistiller(class_balance={self.class_balance:g}, "
                                f"prior_correction={bool(self.prior_correction)})")
        idx = select_coreset(X, y, self.size, self.method, self.task_type_, self.random_state,
                             class_balance=self.class_balance)
        self._prior_pair = None
        self.prior_ = None
        if self.task_type_ == "classification":
            self.prior_ = ClassPrior(y, self.classes_, self.absent_class_pseudocount)
            codes = self.prior_.codes
            K = len(self.classes_)
            full = np.bincount(codes[codes >= 0], minlength=K).astype(float)
            core = np.bincount(codes[idx][codes[idx] >= 0], minlength=K).astype(float)
            self.class_counts_ = (full, core)
            if self.prior_correction and core.sum() > 0:
                self._prior_pair = (core / core.sum(), full / full.sum())
        self.coreset_indices_ = idx
        self.coreset_ = (X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True))
        logger.info("[Scale] ContextDistiller(%s): %d -> %d rows", self.method, len(X), len(idx))
        self.base_.fit_context(*self.coreset_)

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        pred = predict_on(self.base_, Xq, self.task_type_, self.classes_,
                          getattr(self, "prior_", None), self.coreset_indices_)
        if getattr(self, "_prior_pair", None) is not None:
            source, target = self._prior_pair
            pred = prior_correct(pred, source=source, target=target)
        return pred
