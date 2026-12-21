"""Pairwise Shapley interactions (SII and 2-SII).

Shapley Interaction Index of a pair (Grabisch & Roubens, 1999)::

    I_ij = sum_{S ⊆ N\\{i,j}} |S|!(d-|S|-2)!/(d-1)! * Δ_ij(S),
    Δ_ij(S) = v(S ∪ {i,j}) - v(S ∪ {i}) - v(S ∪ {j}) + v(S).

k-SII of order 2 (Bordt & von Luxburg, 2023, Eq. (5); Bernoulli numbers
``B_0 = 1, B_1 = -1/2``) keeps pairs as SII and corrects singletons::

    Φ_ij = I_ij,      Φ_i = φ_i - 1/2 sum_{j≠i} I_ij,

so ``sum_i Φ_i + sum_{i<j} Φ_ij = v(N) - v(∅)`` (efficiency).

``exact`` enumerates the ``2^d`` coalitions (default for ``d <= 8``).
``montecarlo`` uses the merged-player representation: ``I_ij`` is the
Shapley value of the merged player ``{i,j}`` in a ``d-1`` player game whose
marginal contribution is ``Δ_ij`` (Grabisch & Roubens, 1999, Prop. 4), so
with a uniformly random ordering ``π`` and ``S`` = the predecessors of ``i``
in ``π`` (``j`` ignored), ``E[Δ_ij(S)] = I_ij``. Both orientations are
averaged and all rows share the orderings (one coalition evaluation per batch).

The value function is the same game used by
:class:`~tabtune.explain.ICLExplainer` (``recontext`` or ``impute`` removal).
An optional ``backend='shapiq'`` delegates to the shapiq package
(Muschalik et al., 2024) when installed.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._core import masks_from_ints
from .shapley import ICLExplainer, shapley_from_table

__all__ = ["ShapleyInteractions", "InteractionExplanation", "exact_interactions",
           "montecarlo_interactions"]

logger = logging.getLogger(__name__)

_EXACT_MAX_D = 8


def exact_interactions(V: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact SII from a full value table.

    Args:
        V: ``(2^d, n)`` values indexed by coalition bitmask.
        d: Number of players.

    Returns:
        ``sii (n, d, d)`` (zero diagonal, symmetric) and Shapley values ``(n, d)``.
    """
    if d < 2:
        raise ValueError("interactions need at least two features")
    ints = np.arange(2 ** d, dtype=np.int64)
    sizes = np.array([bin(i).count("1") for i in range(2 ** d)])
    w = np.array([math.factorial(s) * math.factorial(d - s - 2) / math.factorial(d - 1)
                  if s <= d - 2 else 0.0 for s in range(d + 1)])
    n = V.shape[1]
    sii = np.zeros((n, d, d), dtype=float)
    for i in range(d):
        bi = np.int64(1) << i
        for j in range(i + 1, d):
            bj = np.int64(1) << j
            S = ints[((ints & bi) == 0) & ((ints & bj) == 0)]
            delta = V[S | bi | bj] - V[S | bi] - V[S | bj] + V[S]  # (|S|, n)
            val = np.sum(w[sizes[S]][:, None] * delta, axis=0)
            sii[:, i, j] = sii[:, j, i] = val
    phi = shapley_from_table(V, d).T  # (n, d)
    return sii, phi


def montecarlo_interactions(game_values, d: int, n_rows: int, n_permutations: int,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Monte-Carlo SII via random orderings (merged-player representation).

    Args:
        game_values: Callable ``masks (c, d) -> (c, n)``.
        d: Number of players.
        n_rows: Number of query rows ``n``.
        n_permutations: Number of random orderings.
        rng: Random generator.

    Returns:
        ``sii (n, d, d)`` and permutation-estimated Shapley values ``(n, d)``.
    """
    P = max(1, int(n_permutations))
    perms = np.stack([rng.permutation(d) for _ in range(P)])
    pos = np.argsort(perms, axis=1)  # pos[p, f] = position of feature f
    # before[p, i, k]: feature k precedes feature i in ordering p
    before = pos[:, None, :] < pos[:, :, None]  # (P, d, d)
    eye = np.eye(d, dtype=bool)
    pairs = [(i, j) for i in range(d) for j in range(d) if i != j]
    blocks = []
    for i, j in pairs:
        S = before[:, i, :].copy()
        S[:, j] = False
        Si = S | eye[i]
        Sj = S | eye[j]
        Sij = Si | eye[j]
        blocks.append(np.stack([Sij, Si, Sj, S], axis=1))  # (P, 4, d)
    # Shapley marginals along the same orderings: pred(i), pred(i) ∪ {i}
    pre = before.reshape(P * d, d)
    pre_i = pre | np.tile(eye, (P, 1))
    all_masks = np.concatenate([np.concatenate(blocks, axis=0).reshape(-1, d), pre, pre_i])
    uniq, inverse = np.unique(all_masks, axis=0, return_inverse=True)
    Vu = game_values(uniq)  # (u, n)
    V = Vu[inverse.reshape(-1)]
    n_pair = len(pairs) * P * 4
    Vp = V[:n_pair].reshape(len(pairs), P, 4, n_rows)
    delta = Vp[:, :, 0] - Vp[:, :, 1] - Vp[:, :, 2] + Vp[:, :, 3]  # (pairs, P, n)
    est = delta.mean(axis=1)
    sii = np.zeros((n_rows, d, d), dtype=float)
    for k, (i, j) in enumerate(pairs):
        sii[:, i, j] += 0.5 * est[k]
        sii[:, j, i] += 0.5 * est[k]
    Vpre = V[n_pair:n_pair + P * d].reshape(P, d, n_rows)
    Vpre_i = V[n_pair + P * d:].reshape(P, d, n_rows)
    phi = (Vpre_i - Vpre).mean(axis=0).T  # (n, d)
    return sii, phi


@dataclass
class InteractionExplanation:
    """Pairwise interaction values for a batch of rows.

    Attributes:
        values: ``(n, d, d)`` symmetric matrices. Off-diagonal: pair
            interactions ``I_ij``; diagonal: Shapley values (``index='SII'``)
            or 2-SII singleton values (``index='k-SII'``, then
            ``diag.sum() + triu.sum() = prediction - base_value``).
        shapley_values: ``(n, d)`` first-order Shapley values.
        feature_names / data / base_value / prediction / index / method / removal.
        output_name: The explained output (class label or ``'prediction'``)
            per row.
    """

    values: np.ndarray
    shapley_values: np.ndarray
    feature_names: list[str]
    data: pd.DataFrame
    base_value: float = 0.0
    prediction: np.ndarray | None = None
    index: str = "k-SII"
    method: str = ""
    removal: str = ""
    output_name: list[Any] = field(default_factory=list)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    def __len__(self) -> int:
        return self.values.shape[0]

    def interaction_matrix(self) -> pd.DataFrame:
        """Mean ``|I_ij|`` over rows (diagonal: mean ``|main effect|``)."""
        m = np.abs(self.values).mean(axis=0)
        return pd.DataFrame(m, index=self.feature_names, columns=self.feature_names)

    def top_pairs(self, k: int = 5) -> pd.DataFrame:
        """Pairs ranked by mean ``|I_ij|``: columns ``feature_i, feature_j, mean_abs, mean``."""
        d = len(self.feature_names)
        mabs = np.abs(self.values).mean(axis=0)
        mean = self.values.mean(axis=0)
        rec = [{"feature_i": self.feature_names[i], "feature_j": self.feature_names[j],
                "mean_abs": float(mabs[i, j]), "mean": float(mean[i, j])}
               for i in range(d) for j in range(i + 1, d)]
        df = pd.DataFrame.from_records(rec, columns=["feature_i", "feature_j", "mean_abs",
                                                     "mean"])
        return df.sort_values("mean_abs", ascending=False).head(k).reset_index(drop=True)

    def efficiency_gap(self) -> float:
        """For ``index='k-SII'``: ``max |diag + upper triangle + base - prediction|``."""
        if self.prediction is None or self.index != "k-SII":
            return float("nan")
        d = self.values.shape[1]
        iu = np.triu_indices(d, 1)
        total = (np.trace(self.values, axis1=1, axis2=2) + self.values[:, iu[0], iu[1]].sum(1)
                 + self.base_value)
        return float(np.max(np.abs(total - self.prediction)))


class ShapleyInteractions:
    """Pairwise Shapley interactions for any TabTune-compatible model.

    Args:
        model: Anything :func:`tabtune.adapters.as_adapter` accepts.
        background: As in :class:`~tabtune.explain.ICLExplainer`.
        index: ``'k-SII'`` (efficient, default) or ``'SII'``.
        method: ``'auto'`` (exact for ``d <= 8``), ``'exact'`` or ``'montecarlo'``.
        removal: ``'auto'``, ``'recontext'`` or ``'impute'``.
        n_permutations: Orderings for ``'montecarlo'``.
        backend: ``'tabtune'`` (built in) or ``'shapiq'`` (optional dependency).
        output / class_index: Which scalar output is explained. For several
            classes and ``class_index=None``: the positive class for binary
            problems, otherwise each row's predicted class.
        random_state / max_background / task_type: As in ``ICLExplainer``.
    """

    def __init__(self, model: Any, background: Any = None, *, index: str = "k-SII",
                 method: str = "auto", removal: str = "auto", n_permutations: int = 32,
                 backend: str = "tabtune", output: str = "proba", class_index: Any = None,
                 random_state: int | None = 0, max_background: int = 50,
                 task_type: str | None = None, budget: int = 2048) -> None:
        if index not in ("k-SII", "SII"):
            raise ValueError("index must be 'k-SII' or 'SII'")
        if method not in ("auto", "exact", "montecarlo"):
            raise ValueError("method must be 'auto', 'exact' or 'montecarlo'")
        if backend not in ("tabtune", "shapiq"):
            raise ValueError("backend must be 'tabtune' or 'shapiq'")
        self.index = index
        self.method = method
        self.backend = backend
        self.n_permutations = int(n_permutations)
        self.random_state = random_state
        self.class_index = class_index
        self.budget = int(budget)
        self.explainer = ICLExplainer(model, background, removal=removal, output=output,
                                      class_index=None, random_state=random_state,
                                      max_background=max_background, task_type=task_type)

    def fit(self, X_context: Any, y_context: Any = None) -> ShapleyInteractions:
        """Set the context / background (fits an unfitted model)."""
        self.explainer.fit(X_context, y_context)
        return self

    def _single_output(self, game) -> tuple[Any, np.ndarray, list[Any]]:
        """Callable ``masks -> (c, n)`` selecting one output column per row."""
        spec = game.spec
        m = spec.n_outputs
        if m == 1:
            cols = np.zeros(game.n_rows, dtype=int)
        elif self.class_index is not None:
            cols = np.full(game.n_rows, spec.class_position(self.class_index))
        elif m == 2:
            cols = np.ones(game.n_rows, dtype=int)
        else:
            cols = np.argmax(game.full_value, axis=1)
        rows = np.arange(game.n_rows)

        def values(masks: np.ndarray) -> np.ndarray:
            return game.values(masks)[:, rows, cols]

        names = [spec.names[c] for c in cols]
        return values, cols, names

    def explain(self, X: Any) -> InteractionExplanation:
        """Pairwise interactions for every row of ``X``: ``values (n, d, d)``."""
        game = self.explainer.game(X)
        d, n = game.n_players, game.n_rows
        if d < 2:
            raise ValueError("interactions need at least two features")
        values, _, names = self._single_output(game)
        method = self.method
        if method == "auto":
            method = "exact" if d <= _EXACT_MAX_D else "montecarlo"
        empty = values(np.zeros((1, d), dtype=bool))[0]
        full = values(np.ones((1, d), dtype=bool))[0]
        if self.backend == "shapiq":
            sii, phi = self._shapiq(values, d, n)
            method = "shapiq"
        elif method == "exact":
            if d > 16:
                raise ValueError(f"exact interactions over d={d} features is infeasible")
            V = values(masks_from_ints(np.arange(2 ** d, dtype=np.int64), d))
            sii, phi = exact_interactions(V, d)
        else:
            rng = np.random.default_rng(self.random_state)
            sii, phi = montecarlo_interactions(values, d, n, self.n_permutations, rng)
        out = sii.copy()
        diag = np.arange(d)
        if self.index == "SII":
            out[:, diag, diag] = phi
        else:
            out[:, diag, diag] = phi - 0.5 * sii.sum(axis=2)  # Bordt & von Luxburg (2023)
        logger.debug("[Explain] %s interactions (%s): %d rows x %d features", self.index,
                     method, n, d)
        return InteractionExplanation(
            values=out, shapley_values=phi, feature_names=[str(c) for c in game.X.columns],
            data=game.X, base_value=float(np.mean(empty)), prediction=full, index=self.index,
            method=method, removal=self.explainer.resolved_removal(), output_name=names)

    def _shapiq(self, values, d: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        try:
            import shapiq
        except ImportError as exc:
            raise ImportError("backend='shapiq' needs shapiq: pip install 'tabtune[explain]'"
                              ) from exc
        sii = np.zeros((n, d, d))
        phi = np.zeros((n, d))
        for r in range(n):
            def game_fn(coalitions: np.ndarray, _r: int = r) -> np.ndarray:
                return values(np.asarray(coalitions, dtype=bool))[:, _r]

            if d <= _EXACT_MAX_D:
                computer = shapiq.ExactComputer(d, game_fn)
                iv2 = computer(index="SII", order=2)
                iv1 = computer(index="SV", order=1)
            else:
                iv2 = shapiq.SHAPIQ(n=d, max_order=2, index="SII",
                                    random_state=self.random_state).approximate(self.budget,
                                                                                game_fn)
                iv1 = shapiq.KernelSHAP(n=d, random_state=self.random_state).approximate(
                    self.budget, game_fn)
            sii[r] = iv2.get_n_order_values(2)
            phi[r] = iv1.get_n_order_values(1)
        sii = 0.5 * (sii + np.transpose(sii, (0, 2, 1)))
        sii[:, np.arange(d), np.arange(d)] = 0.0
        return sii, phi
