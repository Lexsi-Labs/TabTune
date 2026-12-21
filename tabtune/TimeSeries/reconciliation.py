"""Forecast reconciliation for hierarchical / grouped time series.

Every linear reconciliation method maps the ``(n_nodes, h)`` base forecasts
``y_hat`` of *all* nodes to coherent forecasts ``y_tilde = S G y_hat`` where
``S`` is the ``(n_nodes, n_bottom)`` summing matrix and ``G`` the
``(n_bottom, n_nodes)`` mapping chosen by the method (Hyndman et al., 2011;
Hyndman & Athanasopoulos, *FPP3*, ch. 11):

==============  =============================================================
``bottom_up``   ``G = [0 | I]``: keep the bottom-level base forecasts.
``top_down``    ``G = p e_top'``: split the top forecast by historical average
                proportions (Gross & Sohl, 1990, method "proportions of the
                historical averages").
``ols``         ``W = I``.
``wls_struct``  ``W = diag(S 1)`` (structural scaling; Athanasopoulos et al., 2017).
``wls_var``     ``W = diag(residual variances)``.
``mint_sample`` ``W = sample covariance of in-sample one-step residuals``.
``mint_shrink`` ``W = Schafer-Strimmer shrinkage of that covariance``.
==============  =============================================================

For the trace-minimisation (MinT) family ``G = (S' W^{-1} S)^{-1} S' W^{-1}``
(Wickramasuriya, Athanasopoulos & Hyndman, 2019, JASA 114(526), Eq. (9)).
Shrinkage follows Schafer & Strimmer (2005), Eq. (Table 1, target D), as used
by Wickramasuriya et al. (Sec. 4) and the R ``hts::shrink.estim``. Because
``G S = I`` for all MinT-family methods, base forecasts that are already
coherent are returned unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["summing_matrix", "shrink_covariance", "Reconciler", "reconcile", "is_coherent",
           "METHODS"]

METHODS = ("bottom_up", "top_down", "ols", "wls_struct", "wls_var", "mint_sample",
           "mint_shrink")


def _from_mapping(spec: Mapping[Any, Sequence[Any]]) -> pd.DataFrame:
    children = {p: list(c) for p, c in spec.items()}
    all_children = {c for cs in children.values() for c in cs}
    roots = [p for p in children if p not in all_children]
    if len(roots) != 1:
        raise ValueError(f"hierarchy must have exactly one root, found {roots}")
    order: list[Any] = []
    queue = [roots[0]]
    seen: set[Any] = set()
    while queue:  # breadth-first: top level first, bottom level last
        node = queue.pop(0)
        if node in seen:
            raise ValueError(f"node {node!r} appears twice; the hierarchy must be a tree")
        seen.add(node)
        order.append(node)
        queue.extend(children.get(node, []))
    bottom = [n for n in order if not children.get(n)]
    col = {b: j for j, b in enumerate(bottom)}

    def leaves(node) -> list[Any]:
        kids = children.get(node, [])
        return [node] if not kids else [x for k in kids for x in leaves(k)]

    S = np.zeros((len(order), len(bottom)))
    for i, node in enumerate(order):
        for leaf in leaves(node):
            S[i, col[leaf]] = 1.0
    return pd.DataFrame(S, index=order, columns=bottom)


def _from_levels(levels: pd.DataFrame, root: str, sep: str) -> pd.DataFrame:
    cols = list(levels.columns)
    paths = levels[cols].astype(str).drop_duplicates().reset_index(drop=True)
    bottom = [sep.join(r) for r in paths.itertuples(index=False)]
    nodes: list[str] = [root]
    rows: list[np.ndarray] = [np.ones(len(bottom))]
    for depth in range(1, len(cols) + 1):
        prefixes = paths[cols[:depth]].apply(lambda r: sep.join(r), axis=1)
        for name in dict.fromkeys(prefixes):
            nodes.append(name)
            rows.append((prefixes == name).to_numpy(dtype=float))
    return pd.DataFrame(np.vstack(rows), index=nodes, columns=bottom)


def summing_matrix(hierarchy: Mapping[Any, Sequence[Any]] | pd.DataFrame, *,
                   root: str = "Total", sep: str = "/") -> pd.DataFrame:
    """Build the summing matrix ``S``.

    Args:
        hierarchy: Either ``{parent: [children, ...]}`` (a tree; nodes without
            an entry are bottom series), or a DataFrame whose columns are the
            levels from top to bottom, one row per bottom series (e.g.
            ``country, state, store``); rows may repeat.
        root: Name of the total node (DataFrame input only).
        sep: Separator of node names built from level paths (DataFrame input).

    Returns:
        ``(n_nodes, n_bottom)`` 0/1 DataFrame, index = all nodes (top level
        first), columns = bottom series.
    """
    if isinstance(hierarchy, pd.DataFrame):
        if hierarchy.shape[1] == 0:
            raise ValueError("levels frame needs at least one column")
        return _from_levels(hierarchy, root, sep)
    if not isinstance(hierarchy, Mapping) or not hierarchy:
        raise TypeError("hierarchy must be a non-empty mapping or a DataFrame of levels")
    return _from_mapping(hierarchy)


def shrink_covariance(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of a residual covariance towards its diagonal.

    Args:
        residuals: ``(n_nodes, T)`` in-sample one-step forecast errors (rows
            are series). Treated as zero-mean, as in ``hts::shrink.estim``.

    Returns:
        ``(W, lambda)``: shrunk ``(n_nodes, n_nodes)`` covariance and the
        shrinkage intensity in ``[0, 1]``.
    """
    x = np.asarray(residuals, dtype=float).T  # (T, N)
    x = x[np.all(np.isfinite(x), axis=1)]
    n = x.shape[0]
    if n < 3:
        raise ValueError("need at least 3 finite residual time points for shrinkage")
    cov = x.T @ x / n
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    target = np.diag(np.diag(cov))
    corm = cov / np.outer(sd, sd)
    xs = x / sd
    v = (1.0 / (n * (n - 1.0))) * (xs.T ** 2 @ xs ** 2 - (xs.T @ xs) ** 2 / n)
    np.fill_diagonal(v, 0.0)
    d = (corm - np.eye(len(sd))) ** 2
    lam = float(v.sum() / d.sum()) if d.sum() > 0 else 1.0
    lam = min(max(lam, 0.0), 1.0)
    return lam * target + (1.0 - lam) * cov, lam


def is_coherent(S: np.ndarray | pd.DataFrame, forecasts: np.ndarray, atol: float = 1e-8) -> bool:
    """Whether ``forecasts (n_nodes, h)`` satisfy ``y = S y_bottom``."""
    S = np.asarray(S, dtype=float)
    F = np.asarray(forecasts, dtype=float)
    bottom_rows = _bottom_rows(S)
    return bool(np.allclose(S @ F[bottom_rows], F, atol=atol))


def _bottom_rows(S: np.ndarray) -> np.ndarray:
    rows = []
    for j in range(S.shape[1]):
        e = np.zeros(S.shape[1])
        e[j] = 1.0
        match = np.where(np.all(np.isclose(S, e), axis=1))[0]
        if match.size == 0:
            raise ValueError(f"S has no identity row for bottom series {j}")
        rows.append(match[0])
    return np.asarray(rows)


class Reconciler:
    """Linear forecast reconciliation ``y_tilde = S G y_hat``.

    Args:
        S: Summing matrix (``(n_nodes, n_bottom)`` array or the DataFrame from
            :func:`summing_matrix`).
        method: One of :data:`METHODS`.
        residuals: ``(n_nodes, T)`` in-sample one-step residuals (needed by
            ``wls_var``, ``mint_sample`` and ``mint_shrink``); may also be
            passed to :meth:`fit`.

    Attributes (after :meth:`fit`): ``G_`` ``(n_bottom, n_nodes)``,
    ``P_ = S G`` ``(n_nodes, n_nodes)``, ``W_`` (MinT family), ``lambda_``
    (shrinkage intensity), ``proportions_`` (top-down).
    """

    def __init__(self, S: np.ndarray | pd.DataFrame, method: str = "mint_shrink",
                 residuals: np.ndarray | None = None) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        self.S = S
        self.method = method
        self.residuals = residuals
        self.nodes = list(S.index) if isinstance(S, pd.DataFrame) else None
        self._S = np.asarray(S, dtype=float)
        if self._S.ndim != 2 or self._S.shape[0] < self._S.shape[1]:
            raise ValueError(f"S must be (n_nodes, n_bottom) with n_nodes >= n_bottom, "
                             f"got {self._S.shape}")

    def fit(self, residuals: np.ndarray | None = None, history: np.ndarray | None = None
            ) -> Reconciler:
        """Compute ``G``.

        Args:
            residuals: ``(n_nodes, T)`` one-step residuals (MinT/WLS-var).
            history: ``(n_nodes, T)`` observed history (``top_down`` proportions).
        """
        S = self._S
        n, m = S.shape
        res = residuals if residuals is not None else self.residuals
        self.W_ = None
        self.lambda_ = None
        self.proportions_ = None
        if self.method == "bottom_up":
            G = np.zeros((m, n))
            G[np.arange(m), _bottom_rows(S)] = 1.0
        elif self.method == "top_down":
            if history is None:
                raise ValueError("top_down needs history=(n_nodes, T) to estimate proportions")
            H = np.asarray(history, dtype=float)
            if H.shape[0] != n:
                raise ValueError(f"history must have {n} rows, got {H.shape[0]}")
            top = int(np.where(np.all(np.isclose(S, 1.0), axis=1))[0][0])
            bottom = H[_bottom_rows(S)]
            total = np.nanmean(H[top])
            if not np.isfinite(total) or total == 0:
                raise ValueError("top-level history mean is zero or missing")
            p = np.nanmean(bottom, axis=1) / total
            G = np.zeros((m, n))
            G[:, top] = p
            self.proportions_ = p
        else:
            if self.method == "ols":
                W = np.eye(n)
            elif self.method == "wls_struct":
                W = np.diag(S.sum(axis=1))
            else:
                if res is None:
                    raise ValueError(f"method {self.method!r} needs residuals=(n_nodes, T)")
                R = np.asarray(res, dtype=float)
                if R.shape[0] != n:
                    raise ValueError(f"residuals must have {n} rows, got {R.shape[0]}")
                if self.method == "wls_var":
                    W = np.diag(np.clip(np.nanmean(R ** 2, axis=1), 1e-12, None))
                elif self.method == "mint_sample":
                    R = R[:, np.all(np.isfinite(R), axis=0)]
                    W = R @ R.T / R.shape[1]
                else:
                    W, self.lambda_ = shrink_covariance(R)
            Winv = np.linalg.pinv(W)
            G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)  # Eq. (9), Wickramasuriya 2019
            self.W_ = W
        self.G_ = G
        self.P_ = S @ G
        logger.debug("[Reconciliation] fitted %s (n_nodes=%d, n_bottom=%d)", self.method, n, m)
        return self

    def reconcile(self, base_forecasts: np.ndarray | pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Reconcile ``(n_nodes, h)`` base forecasts (a DataFrame keeps its labels)."""
        if not hasattr(self, "G_"):
            self.fit()
        frame = isinstance(base_forecasts, pd.DataFrame)
        F = np.asarray(base_forecasts, dtype=float)
        squeeze = F.ndim == 1
        if squeeze:
            F = F[:, None]
        if F.shape[0] != self._S.shape[0]:
            raise ValueError(f"base forecasts need {self._S.shape[0]} rows, got {F.shape[0]}")
        out = self.P_ @ F
        if frame:
            return pd.DataFrame(out, index=base_forecasts.index, columns=base_forecasts.columns)
        return out[:, 0] if squeeze else out


def reconcile(base_forecasts: np.ndarray, S: np.ndarray | pd.DataFrame,
              method: str = "mint_shrink", residuals: np.ndarray | None = None,
              history: np.ndarray | None = None) -> np.ndarray:
    """One-call form of :class:`Reconciler`."""
    return Reconciler(S, method, residuals).fit(history=history).reconcile(base_forecasts)
