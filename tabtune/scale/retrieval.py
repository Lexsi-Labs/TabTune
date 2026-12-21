"""Per-query retrieval contexts (LoCalPFN-style local in-context learning).

Each test row is predicted from a context made of its ``k`` nearest training
rows instead of the whole (possibly huge) training set. This both scales ICL
models past their row limit and makes them *local* learners, which LoCalPFN
showed fixes underfitting on large / complex datasets.

References:
    Thomas et al., "Retrieval & Fine-Tuning for In-Context Tabular Models"
    (LoCalPFN), NeurIPS 2024, arXiv:2406.05207.
    Localized TabICLv2 (per-query kNN context for TabICLv2).
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._base import (
    ABSENT_CLASS_PSEUDOCOUNT,
    AdapterStrategy,
    ClassPrior,
    experimental_notice,
    predict_on,
)
from ._space import FeatureSpace

__all__ = ["RetrievalContext", "NeighborIndex", "label_feature_weights"]

logger = logging.getLogger(__name__)

_WEIGHT_ROWS = 8000  # rows used to estimate label-aware feature weights


def _feature_columns(space: FeatureSpace) -> list[np.ndarray]:
    """Columns of ``space.transform`` that belong to each original feature."""
    groups, start = [], 0
    for _ in space.numeric_:
        groups.append(np.arange(start, start + 1))
        start += 1
    for levels in space.levels_.values():
        groups.append(np.arange(start, start + len(levels)))
        start += len(levels)
    return groups


def label_feature_weights(Z: np.ndarray, y: np.ndarray, groups: list[np.ndarray],
                          task_type: str = "classification", floor: float = 0.1,
                          random_state: int = 0) -> np.ndarray:
    """Per-column weights of the retrieval space from label relevance (experimental).

    One score per original feature: the permutation importance of a small
    ``HistGradientBoosting`` model on held-out rows (3 permutations, log-loss
    or squared error). Scores are clipped at 0, scaled to mean 1 and mixed with
    a uniform ``floor`` so no feature is dropped; at most 8,000 rows are used.

    Returns:
        ``(Z.shape[1],)`` weights; multiply the space by their square root.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import log_loss, mean_squared_error

    rng = np.random.default_rng(random_state)
    n = len(Z)
    rows = np.arange(n) if n <= _WEIGHT_ROWS else np.sort(rng.choice(n, _WEIGHT_ROWS, replace=False))
    clf = task_type == "classification"
    yv = np.asarray(y)[rows]
    if clf:
        yv = np.unique(yv.astype(str), return_inverse=True)[1]
    else:
        yv = yv.astype(float)
    keep = [j for j, g in enumerate(groups) if len(g)]
    F = np.zeros((len(rows), len(keep)))
    for c, j in enumerate(keep):
        g = groups[j]
        if len(g) == 1:
            F[:, c] = Z[rows, g[0]]
        else:  # one-hot block -> level code (0: none of the kept levels)
            F[:, c] = (Z[rows][:, g] > 0.5) @ np.arange(1, len(g) + 1)
    perm = rng.permutation(len(rows))
    n_val = max(1, len(rows) // 4)
    va, tr = perm[:n_val], perm[n_val:]
    cls = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
    model = cls(max_iter=100, random_state=random_state).fit(F[tr], yv[tr])

    def loss(Fv: np.ndarray) -> float:
        if clf:
            return float(log_loss(yv[va], model.predict_proba(Fv), labels=model.classes_))
        return float(mean_squared_error(yv[va], model.predict(Fv)))

    if clf:  # held-out rows of classes the model never saw cannot be scored
        va = va[np.isin(yv[va], model.classes_)]
    base = loss(F[va])
    score = np.zeros(len(keep))
    for c in range(len(keep)):
        for _ in range(3):
            Fp = F[va].copy()
            Fp[:, c] = Fp[rng.permutation(len(va)), c]
            score[c] += (loss(Fp) - base) / 3
    score = np.clip(np.nan_to_num(np.asarray(score, dtype=float)), 0.0, None)
    score = score / score.mean() if score.sum() > 0 else np.ones_like(score)
    score = (1.0 - floor) * score + floor
    w = np.ones(Z.shape[1])
    for c, j in enumerate(keep):
        w[groups[j]] = score[c]
    return w


class NeighborIndex:
    """Exact k-nearest-neighbour search with an optional faiss backend.

    Args:
        metric: ``'euclidean'``, ``'cosine'`` or any sklearn metric name.
        index: ``'auto'`` (faiss for >=100k rows when installed and the metric
            is euclidean/cosine, else sklearn), ``'faiss'`` or ``'sklearn'``.
    """

    def __init__(self, metric: str = "euclidean", index: str = "auto") -> None:
        if index not in ("auto", "faiss", "sklearn"):
            raise ValueError("index must be 'auto', 'faiss' or 'sklearn'")
        self.metric = metric
        self.index = index

    def fit(self, Z: np.ndarray) -> NeighborIndex:
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        self.n_ = len(Z)
        backend = self.index
        faiss_ok = self.metric in ("euclidean", "cosine", "l2")
        if backend == "auto":
            backend = "sklearn"
            if faiss_ok and self.n_ >= 100_000:
                try:
                    import faiss  # noqa: F401

                    backend = "faiss"
                except ImportError:
                    backend = "sklearn"
        if backend == "faiss":
            if not faiss_ok:
                raise ValueError(f"faiss backend supports euclidean/cosine, not {self.metric!r}")
            try:
                import faiss
            except ImportError as exc:
                raise ImportError("index='faiss' needs faiss: pip install faiss-cpu") from exc
            if self.metric == "cosine":
                Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
                self._faiss = faiss.IndexFlatIP(Z.shape[1])
            else:
                self._faiss = faiss.IndexFlatL2(Z.shape[1])
            self._faiss.add(Z)
        else:
            from sklearn.neighbors import NearestNeighbors

            metric = "euclidean" if self.metric == "l2" else self.metric
            self._nn = NearestNeighbors(metric=metric).fit(Z)
        self.backend_ = backend
        return self

    def query(self, Zq: np.ndarray, k: int) -> np.ndarray:
        """Return ``(n_q, k)`` neighbour indices, nearest first."""
        k = min(k, self.n_)
        Zq = np.ascontiguousarray(Zq, dtype=np.float32)
        if self.backend_ == "faiss":
            if self.metric == "cosine":
                Zq = Zq / np.maximum(np.linalg.norm(Zq, axis=1, keepdims=True), 1e-12)
            _, idx = self._faiss.search(Zq, k)
            return idx.astype(int)
        return self._nn.kneighbors(Zq, n_neighbors=k, return_distance=False)


class RetrievalContext(AdapterStrategy):
    """Per-query kNN context selection for any model.

    For every query row the ``k`` nearest context rows (in the chosen space)
    form the context the base model is conditioned on.

    **Query grouping (approximation).** Conditioning once per query costs one
    ``fit_context`` per test row. With ``group_queries=True`` queries are
    clustered (KMeans in the retrieval space, about ``group_size`` queries per
    group) and each group shares one context: the union of its members'
    neighbour lists, filled round-robin by neighbour rank (all rank-0
    neighbours, then rank-1, ...) until ``max_context`` rows. Every query
    therefore sees at least its nearest ``max_context / group_size``
    neighbours and, when the union fits, a superset of its own ``k``. With
    ``group_queries=False`` the procedure is exact (one context per query).
    With ``k >= n`` the full context is used and predictions equal the
    full-context prediction exactly.

    Args:
        base: Model to drive (see :class:`~tabtune.scale._base.AdapterStrategy`).
        k: Neighbours per query.
        space: ``'raw'`` (standardized features) or ``'embed'`` (the base
            adapter's ``embed(X)``; falls back to raw with a warning).
        metric: Distance metric.
        index: ``'auto'`` | ``'faiss'`` | ``'sklearn'``.
        group_queries: Share contexts between nearby queries (see above).
        standardize: Z-score numeric columns in the raw space.
        group_size: Target number of queries per group.
        max_context: Cap on a group's context size (default
            ``min(4k, envelope max_rows)``, at least ``k``). It also bounds the
            warm-up fit.
        random_state: Seed for query clustering.
        absent_class_pseudocount: Smoothing of classes missing from a
            group's context (see :class:`~tabtune.scale._base.ClassPrior`);
            ``0`` keeps the zero column.
        feature_weights: Experimental label-aware retrieval space (raw space
            only): ``'importance'`` (permutation importance of a small
            gradient-boosting model, see :func:`label_feature_weights`) or an
            array with one non-negative weight per column of the retrieval
            space. ``None`` (default) keeps the unweighted space.
        weight_floor: Uniform share mixed into the ``'importance'`` weights.

    Example::

        clf = TabTuneClassifier(model="TabICLv2", scale={"strategy": "retrieval", "k": 512})
    """

    def __init__(self, base: Any = None, k: int = 512, space: str = "raw",
                 metric: str = "euclidean", index: str = "auto", group_queries: bool = True,
                 standardize: bool = True, group_size: int = 32, max_context: int | None = None,
                 random_state: int = 0,
                 absent_class_pseudocount: float = ABSENT_CLASS_PSEUDOCOUNT,
                 feature_weights: Any = None, weight_floor: float = 0.1) -> None:
        self.base = base
        self.k = k
        self.space = space
        self.metric = metric
        self.index = index
        self.group_queries = group_queries
        self.standardize = standardize
        self.group_size = group_size
        self.max_context = max_context
        self.random_state = random_state
        self.absent_class_pseudocount = absent_class_pseudocount
        self.feature_weights = feature_weights
        self.weight_floor = weight_floor

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if self.space not in ("raw", "embed"):
            raise ValueError("space must be 'raw' or 'embed'")
        if isinstance(self.feature_weights, str) and self.feature_weights != "importance":
            raise ValueError("feature_weights must be None, 'importance' or an array")
        if not 0 <= self.weight_floor <= 1:
            raise ValueError("weight_floor must be in [0, 1]")
        rng = np.random.default_rng(self.random_state)
        self.X_, self.y_ = X, y
        self.prior_ = (ClassPrior(y, self.classes_, self.absent_class_pseudocount)
                       if self.task_type_ == "classification" else None)
        n = len(X)
        self.full_context_ = self.k >= n
        if self.full_context_:
            logger.info("[Scale] RetrievalContext: k=%d >= n=%d, using the full context",
                        self.k, n)
            self.base_.fit_context(X, y)
            return
        max_rows = self.base_.capabilities.max_rows
        warm = max_rows if max_rows is not None else 10_000
        if self.max_context is not None:  # a forced budget also bounds the warm-up fit
            warm = min(warm, max(int(self.max_context), 1))
        self._warm_up(X, y, warm, rng)
        self.space_used_ = self.space
        if self.space == "embed" and not hasattr(self.base_, "embed"):
            warnings.warn("RetrievalContext(space='embed'): the base adapter has no embed(); "
                          "falling back to the raw feature space", UserWarning, stacklevel=3)
            logger.warning("[Scale] base adapter has no embed(); using raw space")
            self.space_used_ = "raw"
        if self.space_used_ == "embed":
            self._embed_ctx = (X, y)
            Z = np.asarray(self.base_.embed(X), dtype=np.float32).reshape(n, -1)
        else:
            self.feature_space_ = FeatureSpace(self.standardize).fit(X)
            Z = self.feature_space_.transform(X)
        self.weights_: np.ndarray | None = None
        self.weight_seconds_ = 0.0
        if self.feature_weights is not None:
            if self.space_used_ != "raw":
                raise ValueError("feature_weights needs space='raw'")
            t0 = time.perf_counter()
            if isinstance(self.feature_weights, str):
                experimental_notice("RetrievalContext(feature_weights='importance')",
                                    "label-aware retrieval space")
                w = label_feature_weights(Z, y.to_numpy(), _feature_columns(self.feature_space_),
                                          self.task_type_, self.weight_floor, self.random_state)
            else:
                w = np.asarray(self.feature_weights, dtype=float).ravel()
                if w.shape != (Z.shape[1],) or (w < 0).any():
                    raise ValueError(f"feature_weights must be {Z.shape[1]} non-negative values")
            self.weights_ = w
            self._wscale = np.sqrt(w).astype(np.float32)
            Z = Z * self._wscale
            self.weight_seconds_ = time.perf_counter() - t0
        self.index_ = NeighborIndex(self.metric, self.index).fit(Z)
        self._context_key: tuple | None = None

    def _embed_query(self, Xq: pd.DataFrame) -> np.ndarray:
        if self.space_used_ == "embed":
            # embeddings depend on the conditioning context: restore the warm-up one
            Xc, yc = self._embed_ctx
            self.base_.fit_context(Xc, yc)
            self._context_key = None
            return np.asarray(self.base_.embed(Xq), dtype=np.float32).reshape(len(Xq), -1)
        Zq = self.feature_space_.transform(Xq)
        return Zq if getattr(self, "weights_", None) is None else Zq * self._wscale

    def neighbors(self, X) -> np.ndarray:
        """``(n_q, k)`` indices (into the stored context) of each query's neighbours."""
        Xq = self._query(X)
        if self.full_context_:
            return np.tile(np.arange(len(self.X_)), (len(Xq), 1))
        return self.index_.query(self._embed_query(Xq), self.k)

    def _group_labels(self, Zq: np.ndarray) -> np.ndarray:
        nq = len(Zq)
        if not self.group_queries:
            return np.arange(nq)
        n_groups = max(1, math.ceil(nq / max(1, self.group_size)))
        if n_groups == 1:
            return np.zeros(nq, dtype=int)
        from sklearn.cluster import KMeans

        n_groups = min(n_groups, len(np.unique(Zq, axis=0)))
        if n_groups <= 1:
            return np.zeros(nq, dtype=int)
        km = KMeans(n_clusters=n_groups, n_init=3, random_state=self.random_state)
        return km.fit_predict(Zq)

    def _cap(self) -> int:
        if self.max_context is not None:
            return max(int(self.max_context), 1)
        max_rows = self.base_.capabilities.max_rows
        cap = 4 * self.k
        if max_rows is not None:
            cap = min(cap, max_rows)
        return max(cap, min(self.k, len(self.X_)))

    @staticmethod
    def _union_round_robin(nbrs: np.ndarray, cap: int) -> np.ndarray:
        """Union of neighbour lists, filled by rank until ``cap`` rows."""
        if nbrs.shape[0] == 1:
            return np.sort(nbrs[0, :cap])
        seen: dict[int, None] = {}
        for r in range(nbrs.shape[1]):
            for j in nbrs[:, r]:
                seen.setdefault(int(j), None)
                if len(seen) >= cap:
                    return np.sort(np.fromiter(seen, dtype=int))
        return np.sort(np.fromiter(seen, dtype=int))

    def _predict_matrix(self, Xq: pd.DataFrame) -> np.ndarray:
        task, classes = self.task_type_, self.classes_
        if self.full_context_:
            return predict_on(self.base_, Xq, task, classes)
        Zq = self._embed_query(Xq)
        nbrs = self.index_.query(Zq, self.k)
        labels = self._group_labels(Zq)
        cap = self._cap()
        out = (np.zeros((len(Xq), len(classes))) if task == "classification"
               else np.zeros(len(Xq)))
        sizes = []
        for g in np.unique(labels):
            members = np.flatnonzero(labels == g)
            rows = self._union_round_robin(nbrs[members], cap)
            sizes.append(len(rows))
            key = (len(rows), hash(rows.tobytes()))
            if key != self._context_key:
                self.base_.fit_context(self.X_.iloc[rows], self.y_.iloc[rows])
                self._context_key = key
            out[members] = predict_on(self.base_, Xq.iloc[members], task, classes,
                                      self.prior_, rows)
        self.last_stats_ = {"n_groups": int(len(sizes)),
                            "mean_context": float(np.mean(sizes)) if sizes else 0.0,
                            "max_context": int(max(sizes)) if sizes else 0,
                            "min_context": int(min(sizes)) if sizes else 0,
                            "context_rows": int(sum(sizes)),
                            "weight_seconds": round(float(self.weight_seconds_), 4)}
        logger.debug("[Scale] RetrievalContext: %s", self.last_stats_)
        return out
