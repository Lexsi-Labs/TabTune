"""Cluster-routed contexts (MixturePFN-style mixture of in-context experts).

The training context is partitioned with KMeans; each cluster becomes the
context of one "expert" (the same base model conditioned on that cluster),
and each test row is routed to its nearest cluster (``assign='nearest'``) or
to its two nearest clusters with inverse-distance weights (``'soft'``).

Reference:
    Xu et al., "Mixture of In-Context Prompters for Tabular PFNs"
    (MixturePFN), ICLR 2025, arXiv:2405.16156.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ._base import (
    ABSENT_CLASS_PSEUDOCOUNT,
    AdapterStrategy,
    ContextSlots,
    experimental_notice,
    stratified_indices,
)
from ._space import FeatureSpace

__all__ = ["ContextRouter"]

logger = logging.getLogger(__name__)


class ContextRouter(AdapterStrategy):
    """Route each query to the context of its KMeans cluster.

    Args:
        base: Model to drive.
        n_clusters: Number of clusters (reduced when the context is small so
            every cluster keeps at least ``min_cluster_size`` rows).
        assign: ``'nearest'`` (hard routing) or ``'soft'`` (top-2 clusters,
            weights proportional to inverse centroid distance).
        random_state: KMeans seed.
        min_cluster_size: Small clusters are padded with the context rows
            closest to their centroid up to this size.
        max_rows: Per-cluster context cap (default: the envelope's
            ``max_rows``); see ``truncate`` for which rows an oversized cluster
            keeps (MixturePFN's bounded prompt size).
        standardize: Z-score numeric columns before clustering.
        absent_class_pseudocount: Smoothing of classes missing from an
            expert's context (see :class:`~tabtune.scale._base.ClassPrior`);
            ``0`` keeps the zero column.
        truncate: Rows kept from a cluster larger than ``max_rows``:
            ``'nearest'`` (default; the rows closest to the centroid, which
            can drop whole classes and the cluster's border region) or the
            experimental ``'stratified'`` (a class-stratified random sample of
            the cluster that keeps every class and its proportions).
    """

    def __init__(self, base: Any = None, n_clusters: int = 8, assign: str = "nearest",
                 random_state: int = 0, min_cluster_size: int = 20, max_rows: int | None = None,
                 standardize: bool = True,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT,
                 truncate: str = "nearest") -> None:
        self.base = base
        self.n_clusters = n_clusters
        self.assign = assign
        self.random_state = random_state
        self.min_cluster_size = min_cluster_size
        self.max_rows = max_rows
        self.standardize = standardize
        self.absent_class_pseudocount = absent_class_pseudocount
        self.truncate = truncate

    def _scaled_max_rows(self, max_rows):
        return None

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        from sklearn.cluster import KMeans

        if self.assign not in ("nearest", "soft"):
            raise ValueError("assign must be 'nearest' or 'soft'")
        if self.truncate not in ("nearest", "stratified"):
            raise ValueError("truncate must be 'nearest' or 'stratified'")
        if self.truncate == "stratified":
            experimental_notice("ContextRouter(truncate='stratified')")
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        cap = self.max_rows if self.max_rows is not None else self.base_.capabilities.max_rows
        self._warm_up(X, y, cap if cap is not None else 10_000, rng)
        self.feature_space_ = FeatureSpace(self.standardize).fit(X)
        Z = self.feature_space_.transform(X)
        k = int(max(1, min(self.n_clusters, n // max(1, self.min_cluster_size))))
        k = min(k, len(np.unique(Z, axis=0)))
        self.n_clusters_ = max(k, 1)
        km = KMeans(n_clusters=self.n_clusters_, n_init=4, random_state=self.random_state)
        labels = km.fit_predict(Z)
        self.kmeans_ = km
        dist = km.transform(Z)  # (n, C) distances to centroids
        self.slots_ = ContextSlots(self.base_, X, y, self.task_type_, self.classes_,
                                   self.absent_class_pseudocount)
        yy = y.to_numpy() if self.task_type_ == "classification" else None
        self.cluster_sizes_ = []
        for c in range(self.n_clusters_):
            rows = np.flatnonzero(labels == c)
            order = np.argsort(dist[:, c], kind="stable")
            if len(rows) < self.min_cluster_size:
                extra = [i for i in order if labels[i] != c][: self.min_cluster_size - len(rows)]
                rows = np.concatenate([rows, np.asarray(extra, dtype=int)])
            if cap is not None and len(rows) > cap:
                if self.truncate == "stratified":
                    rows = rows[stratified_indices(None if yy is None else yy[rows], cap, rng,
                                                   n=len(rows))]
                else:
                    rows = rows[np.argsort(dist[rows, c], kind="stable")[:cap]]
            rows = np.sort(rows)
            self.cluster_sizes_.append(len(rows))
            self.slots_.add(rows)
        logger.info("[Scale] ContextRouter: %d clusters, sizes %s", self.n_clusters_,
                    self.cluster_sizes_)

    def route(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(clusters (n, m), weights (n, m))`` used for each query."""
        Xq = self._query(X)
        d = self.kmeans_.transform(self.feature_space_.transform(Xq))
        if self.assign == "nearest" or self.n_clusters_ == 1:
            return np.argmin(d, axis=1)[:, None], np.ones((len(Xq), 1))
        top = np.argsort(d, axis=1)[:, :2]
        dd = np.take_along_axis(d, top, axis=1)
        w = 1.0 / np.maximum(dd, 1e-9)
        return top, w / w.sum(axis=1, keepdims=True)

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        clusters, weights = self.route(Xq)
        cls = self.classes_
        out = (np.zeros((len(Xq), len(cls))) if self.task_type_ == "classification"
               else np.zeros(len(Xq)))
        for c in np.unique(clusters):
            mask = clusters == c  # (n, m)
            rows = np.flatnonzero(mask.any(axis=1))
            pred = self.slots_.predict(int(c), Xq.iloc[rows])
            w = (weights * mask).sum(axis=1)[rows]
            out[rows] += pred * (w[:, None] if pred.ndim == 2 else w)
        return out
