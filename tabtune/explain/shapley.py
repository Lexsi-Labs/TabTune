"""Shapley-value explanations for in-context tabular models.

:class:`ICLExplainer` explains any model :func:`tabtune.adapters.as_adapter`
accepts (registry models, ``TabularPipeline``, ``TabTuneClassifier``,
scikit-learn estimators, plugins) with Shapley values of a cooperative game
whose players are the ``d`` features.

Feature removal (the value function ``v``):

* ``'recontext'`` - remove-and-recontextualise (Rundel et al., 2024,
  *Interpretable Machine Learning for TabPFN*, arXiv:2403.10923; shapiq's
  ``TabPFNExplainer``): ``v(S)`` is the prediction of the model re-conditioned
  on the context restricted to the features in ``S``. Natural for in-context
  learners because "fitting" is a forward pass; one refit per coalition.
* ``'impute'`` - interventional / marginal removal: absent features are
  replaced by background rows and predictions averaged (Lundberg & Lee, 2017;
  Janzing et al., 2020).

Estimators of ``phi``:

* ``'exact'`` - full enumeration of the ``2^d`` coalitions,
  ``phi_j = sum_{S ⊆ N\\{j}} |S|!(d-|S|-1)!/d! [v(S ∪ j) - v(S)]``
  (Shapley, 1953). Efficiency holds to floating-point precision.
* ``'permutation'`` - Monte-Carlo average of marginal contributions along
  random feature orderings with antithetic (reversed) pairs (Castro et al.,
  2009; Mitchell et al., 2022). Efficiency holds exactly for every ordering.
* ``'kernel'`` - KernelSHAP: Shapley-kernel weighted least squares with the
  efficiency constraint solved in closed form (Lundberg & Lee, 2017, Thm. 2;
  Covert & Lee, 2021, Eq. (7)) and paired (antithetic) coalition sampling.
  Enumerates all coalitions, and is then exact, when ``2^d - 2 <= n_samples``.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._core import (
    ImputeGame,
    OutputSpec,
    RecontextGame,
    discover_context,
    ensure_fitted,
    is_fitted,
    masks_from_ints,
    resolve_adapter,
    task_of,
)

__all__ = [
    "Explanation",
    "ICLExplainer",
    "exact_shapley",
    "permutation_shapley",
    "kernel_shapley",
    "shapley_from_table",
]

logger = logging.getLogger(__name__)

_EXACT_MAX_D = 10
_ENUM_MAX_D = 20


# =========================================================================== estimators
def _all_masks(d: int) -> np.ndarray:
    if d > _ENUM_MAX_D:
        raise ValueError(f"exact enumeration over {d} features (2^{d} coalitions) is "
                         "infeasible; use method='permutation' or 'kernel'")
    return masks_from_ints(np.arange(2 ** d, dtype=np.int64), d)


def shapley_from_table(V: np.ndarray, d: int) -> np.ndarray:
    """Exact Shapley values from a full value table.

    Args:
        V: ``(2^d, ...)`` values indexed by coalition bitmask (bit ``j`` = feature ``j``).
        d: Number of players.

    Returns:
        ``(d, ...)`` Shapley values.
    """
    ints = np.arange(2 ** d, dtype=np.int64)
    sizes = np.array([bin(i).count("1") for i in range(2 ** d)])
    w = np.array([math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d)
                  if s < d else 0.0 for s in range(d + 1)])
    phi = np.zeros((d,) + V.shape[1:], dtype=float)
    for j in range(d):
        bit = np.int64(1) << j
        S = ints[(ints & bit) == 0]
        ws = w[sizes[S]].reshape((-1,) + (1,) * (V.ndim - 1))
        phi[j] = np.sum(ws * (V[S | bit] - V[S]), axis=0)
    return phi


def exact_shapley(game) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Shapley values by enumerating all coalitions.

    Returns:
        ``phi (n, d, m)``, ``v(∅) (n, m)``, ``v(N) (n, m)``.
    """
    d = game.n_players
    V = game.values(_all_masks(d))  # (2^d, n, m)
    phi = shapley_from_table(V, d)  # (d, n, m)
    return np.moveaxis(phi, 0, 1), V[0], V[-1]


def permutation_shapley(game, n_permutations: int = 64,
                        rng: np.random.Generator | None = None,
                        antithetic: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permutation-sampling Shapley estimator with antithetic orderings.

    All query rows share the sampled orderings so each coalition is evaluated
    (one refit for ``'recontext'``) once for the whole batch.

    Returns:
        ``phi (n, d, m)``, ``v(∅) (n, m)``, ``v(N) (n, m)``.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    d = game.n_players
    n_permutations = max(1, int(n_permutations))
    perms = []
    n_base = (n_permutations + 1) // 2 if antithetic else n_permutations
    for _ in range(n_base):
        p = rng.permutation(d)
        perms.append(p)
        if antithetic:
            perms.append(p[::-1].copy())
    perms = np.asarray(perms[:max(n_permutations, 1)])
    P = len(perms)
    # prefix masks: masks[p, t] = first t features of ordering p present
    masks = np.zeros((P, d + 1, d), dtype=bool)
    for t in range(1, d + 1):
        masks[:, t] = masks[:, t - 1]
        masks[np.arange(P), t, perms[:, t - 1]] = True
    flat = masks.reshape(-1, d)
    uniq, inverse = np.unique(flat, axis=0, return_inverse=True)
    Vu = game.values(uniq)
    V = Vu[inverse.reshape(-1)].reshape((P, d + 1) + Vu.shape[1:])
    marg = V[:, 1:] - V[:, :-1]  # (P, d, n, m): contribution of feature perms[p, t]
    phi = np.zeros((d,) + V.shape[2:], dtype=float)
    for p in range(P):
        phi[perms[p]] += marg[p]
    phi /= P
    return np.moveaxis(phi, 0, 1), V[0, 0], V[0, -1]


def _kernel_size_probs(d: int) -> np.ndarray:
    s = np.arange(1, d)
    p = (d - 1) / (s * (d - s))
    return p / p.sum()


def kernel_shapley(game, n_samples: int = 2048, rng: np.random.Generator | None = None,
                   paired: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KernelSHAP with the efficiency constraint (Lundberg & Lee, 2017).

    Solves ``min_phi E_{S~p}[(v(S) - v(∅) - 1_S^T phi)^2]`` subject to
    ``1^T phi = v(N) - v(∅)``, ``p(S) ∝ (d-1) / (C(d,|S|) |S| (d-|S|))``,
    in closed form (Covert & Lee, 2021, Eq. (7))::

        phi = A^{-1} (b - 1 (1^T A^{-1} b - (v(N) - v(∅))) / (1^T A^{-1} 1))

    with ``A = E[z z^T]``, ``b = E[z (v(z) - v(∅))]``. When ``2^d - 2 <=
    n_samples`` all coalitions are enumerated with their exact kernel weights,
    which recovers the exact Shapley values.

    Returns:
        ``phi (n, d, m)``, ``v(∅) (n, m)``, ``v(N) (n, m)``.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    d = game.n_players
    if d == 1:
        v0, vN = game.empty_value, game.full_value
        return (vN - v0)[:, None, :], v0, vN
    if d <= _ENUM_MAX_D and 2 ** d - 2 <= n_samples:
        ints = np.arange(1, 2 ** d - 1, dtype=np.int64)
        masks = masks_from_ints(ints, d)
        sizes = masks.sum(axis=1)
        weights = np.array([(d - 1) / (math.comb(d, s) * s * (d - s)) for s in sizes])
    else:
        n_draw = max(1, int(n_samples) // (2 if paired else 1))
        sizes = rng.choice(np.arange(1, d), size=n_draw, p=_kernel_size_probs(d))
        masks = np.zeros((n_draw, d), dtype=bool)
        for i, s in enumerate(sizes):
            masks[i, rng.choice(d, size=s, replace=False)] = True
        if paired:
            masks = np.concatenate([masks, ~masks], axis=0)
        masks, counts = np.unique(masks, axis=0, return_counts=True)
        weights = counts.astype(float)
    weights = weights / weights.sum()
    v0, vN = game.empty_value, game.full_value  # (n, m)
    V = game.values(masks)  # (c, n, m)
    Z = masks.astype(float)
    A = (Z * weights[:, None]).T @ Z  # (d, d)
    Y = (V - v0[None]).reshape(len(masks), -1)  # (c, n*m)
    b = (Z * weights[:, None]).T @ Y  # (d, n*m)
    ones = np.ones(d)
    try:
        A_inv_b = np.linalg.solve(A, b)
        A_inv_1 = np.linalg.solve(A, ones)
    except np.linalg.LinAlgError:  # too few coalitions to identify every feature
        A_pinv = np.linalg.pinv(A)
        A_inv_b, A_inv_1 = A_pinv @ b, A_pinv @ ones
    delta = (vN - v0).reshape(-1)
    lam = (ones @ A_inv_b - delta) / (ones @ A_inv_1)
    phi = A_inv_b - A_inv_1[:, None] * lam[None, :]  # (d, n*m)
    phi = phi.reshape((d,) + v0.shape)
    return np.moveaxis(phi, 0, 1), v0, vN


# =========================================================================== explanation
@dataclass
class Explanation:
    """Feature attributions for a batch of rows.

    Attributes:
        values: ``(n, d)`` Shapley values, or ``(n, d, K)`` when several
            outputs (classes) are explained.
        base_value: ``v(∅)``; a float, or ``(K,)`` for several outputs.
        feature_names: The ``d`` feature names.
        data: ``(n, d)`` explained rows.
        output_names: Labels of the explained outputs (class labels, or
            ``['prediction']`` for regression).
        prediction: ``v(N)``, the model output being explained, ``(n,)`` or ``(n, K)``.
            ``base_value + values.sum(axis=1) == prediction`` (efficiency).
        method / removal / task_type: How the values were computed.
        meta: Extra info (number of coalitions evaluated, ...).
    """

    values: np.ndarray
    base_value: Any
    feature_names: list[str]
    data: pd.DataFrame
    output_names: list[Any] = field(default_factory=list)
    prediction: np.ndarray | None = None
    method: str = ""
    removal: str = ""
    task_type: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim not in (2, 3):
            raise ValueError("values must have shape (n, d) or (n, d, K)")
        if self.values.shape[1] != len(self.feature_names):
            raise ValueError("values.shape[1] must equal len(feature_names)")

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return self.values.shape[0]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    def __getitem__(self, rows) -> Explanation:
        idx = np.arange(len(self))[rows]
        idx = np.atleast_1d(idx)
        return Explanation(
            values=self.values[idx], base_value=self.base_value,
            feature_names=list(self.feature_names), data=self.data.iloc[idx],
            output_names=list(self.output_names),
            prediction=None if self.prediction is None else np.asarray(self.prediction)[idx],
            method=self.method, removal=self.removal, task_type=self.task_type,
            meta=dict(self.meta))

    def efficiency_gap(self) -> float:
        """``max |base + sum_j phi_j - prediction|`` (0 up to rounding for exact/permutation)."""
        if self.prediction is None:
            return float("nan")
        total = np.asarray(self.base_value) + self.values.sum(axis=1)
        return float(np.max(np.abs(total - np.asarray(self.prediction))))

    def _output_position(self, class_index: Any) -> int:
        labels = list(self.output_names)
        if class_index in labels:
            return labels.index(class_index)
        if str(class_index) in [str(c) for c in labels]:
            return [str(c) for c in labels].index(str(class_index))
        if isinstance(class_index, (int, np.integer)) and 0 <= int(class_index) < len(labels):
            return int(class_index)
        raise ValueError(f"unknown class_index {class_index!r}; outputs are {labels}")

    def output_matrix(self, class_index: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Single-output view ``(phi (n, d), base (n,))``.

        For several outputs: ``class_index`` (label or position) selects one;
        ``None`` picks the positive class for binary problems and each row's
        predicted class otherwise.
        """
        if self.values.ndim == 2:
            base = np.broadcast_to(np.asarray(self.base_value, dtype=float).reshape(-1)[0],
                                   (len(self),))
            return self.values, np.array(base)
        K = self.values.shape[2]
        base_vec = np.asarray(self.base_value, dtype=float).reshape(-1)
        if class_index is not None:
            k = self._output_position(class_index)
            cols = np.full(len(self), k)
        elif K == 2:
            cols = np.full(len(self), 1)
        elif self.prediction is not None:
            cols = np.argmax(np.asarray(self.prediction), axis=1)
        else:
            cols = np.full(len(self), K - 1)
        rows = np.arange(len(self))
        return self.values[rows, :, cols], base_vec[cols]

    # ------------------------------------------------------------------ views
    def to_frame(self, class_index: Any = None) -> pd.DataFrame:
        """Wide ``(n, d)`` DataFrame of attributions, indexed like ``data``."""
        phi, _ = self.output_matrix(class_index)
        return pd.DataFrame(phi, index=self.data.index, columns=list(self.feature_names))

    def top_k(self, k: int = 5, class_index: Any = None) -> pd.DataFrame:
        """Long DataFrame of the ``k`` largest ``|phi|`` features per row.

        Columns: ``row, rank, feature, value, contribution``.
        """
        phi, _ = self.output_matrix(class_index)
        k = max(1, min(int(k), phi.shape[1]))
        records = []
        for r in range(phi.shape[0]):
            order = np.argsort(-np.abs(phi[r]), kind="stable")[:k]
            for rank, j in enumerate(order, start=1):
                records.append({"row": self.data.index[r], "rank": rank,
                                "feature": self.feature_names[j],
                                "value": self.data.iloc[r, j],
                                "contribution": float(phi[r, j])})
        return pd.DataFrame.from_records(records,
                                         columns=["row", "rank", "feature", "value",
                                                  "contribution"])

    def global_importance(self, class_index: Any = None) -> pd.Series:
        """Mean ``|phi|`` per feature, sorted descending.

        With several outputs and ``class_index=None`` the mean runs over rows
        *and* outputs.
        """
        if self.values.ndim == 3 and class_index is None:
            imp = np.abs(self.values).mean(axis=(0, 2))
        else:
            phi, _ = self.output_matrix(class_index)
            imp = np.abs(phi).mean(axis=0)
        s = pd.Series(imp, index=list(self.feature_names), name="mean_abs_shap")
        return s.sort_values(ascending=False)

    def plot_bar(self, k: int = 10, ax: Any = None, class_index: Any = None):
        """Horizontal bar chart of :meth:`global_importance` (matplotlib).

        Uses an off-screen ``matplotlib.figure.Figure`` when ``ax`` is None, so
        it works without a display (Agg). Returns the axes.
        """
        try:
            from matplotlib.figure import Figure
        except ImportError as exc:  # pragma: no cover - optional
            raise ImportError("plot_bar needs matplotlib: pip install matplotlib") from exc
        imp = self.global_importance(class_index).head(k)[::-1]
        if ax is None:
            fig = Figure(figsize=(6, 0.4 * len(imp) + 1.2))
            ax = fig.add_subplot(111)
        ax.barh([str(i) for i in imp.index], imp.to_numpy(), color="#3b6ea8")
        ax.set_xlabel("mean |Shapley value|")
        ax.set_title(f"Global feature importance ({self.removal or 'shapley'})")
        return ax


# =========================================================================== explainer
_METHODS = ("auto", "exact", "permutation", "kernel")
_REMOVALS = ("auto", "recontext", "impute")


class ICLExplainer:
    """Shapley explanations for any TabTune-compatible model.

    Args:
        model: Anything :func:`tabtune.adapters.as_adapter` accepts. An unfitted
            model is fitted by :meth:`fit` on the context.
        background: Rows used to impute absent features (``removal='impute'``),
            a DataFrame/array, or a ``(X, y)`` tuple which is then also the
            context. Defaults to the context given to :meth:`fit`.
        method: ``'auto'`` (exact for ``d <= 10``, else permutation),
            ``'exact'``, ``'permutation'`` or ``'kernel'``.
        removal: ``'auto'`` (``'recontext'`` when the adapter reports
            ``capabilities.cheap_feature_subset`` and a labelled context is
            known, else ``'impute'``), ``'recontext'`` or ``'impute'``.
        n_permutations: Orderings for ``method='permutation'`` (antithetic pairs).
        n_samples: Coalition budget for ``method='kernel'``.
        random_state: Seed for sampling (background subsample, orderings).
        output: ``'proba'``, ``'log_odds'`` or ``'predict'`` (see
            :class:`~tabtune.explain._core.OutputSpec`). Regression always
            explains the prediction.
        class_index: Explain a single class (label or position).
        max_background: Background rows kept for imputation (random subsample).
        task_type: Overrides the adapter's task (for string model names).
        cache_size: Fitted coalition predictors kept for ``'recontext'``.

    Example::

        ex = ICLExplainer(TabularPipeline("XRFM"), method="exact")
        ex.fit(X_train, y_train)
        e = ex.explain(X_test.head(5))
        e.top_k(3); e.global_importance()
    """

    def __init__(self, model: Any, background: Any = None, *, method: str = "auto",
                 removal: str = "auto", n_permutations: int = 64, n_samples: int = 2048,
                 random_state: int | None = 0, output: str = "proba", class_index: Any = None,
                 max_background: int = 100, task_type: str | None = None,
                 cache_size: int = 4096) -> None:
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}")
        if removal not in _REMOVALS:
            raise ValueError(f"removal must be one of {_REMOVALS}")
        if output not in ("proba", "predict", "log_odds"):
            raise ValueError("output must be 'proba', 'predict' or 'log_odds'")
        self.model = model
        self.adapter = resolve_adapter(model, task_type)
        self.background = background
        self.method = method
        self.removal = removal
        self.n_permutations = int(n_permutations)
        self.n_samples = int(n_samples)
        self.random_state = random_state
        self.output = output
        self.class_index = class_index
        self.max_background = int(max_background)
        self.cache_size = int(cache_size)
        self.context_: tuple[pd.DataFrame, pd.Series | None] | None = None
        self._predictor_cache: OrderedDict = OrderedDict()
        self.last_game_ = None

    # ------------------------------------------------------------------ setup
    def fit(self, X_context: Any, y_context: Any = None) -> ICLExplainer:
        """Set the context (and default background); fit the model if unfitted.

        A model that is already fitted is not refitted: ``(X_context, y_context)``
        only become the context of ``'recontext'`` coalitions and the default
        imputation background.
        """
        from ..adapters import to_pandas, to_series

        X = to_pandas(X_context)
        y = to_series(y_context) if y_context is not None else None
        if y is not None and len(y) != len(X):
            raise ValueError("X_context and y_context have different lengths")
        ensure_fitted(self.adapter, X, y)
        self.context_ = (X, y)
        self._predictor_cache.clear()
        logger.debug("[Explain] context set: %d rows x %d features", X.shape[0], X.shape[1])
        return self

    def _lazy_fit(self) -> None:
        if self.context_ is not None:
            return
        if isinstance(self.background, tuple) and len(self.background) == 2:
            self.fit(*self.background)
            return
        Xc, yc = discover_context(self.adapter)
        if Xc is not None:
            self.context_ = (Xc, yc)
        if not is_fitted(self.adapter):
            raise RuntimeError("[Explain] the model is not fitted; call fit(X_context, "
                               "y_context) first")

    @property
    def task_type(self) -> str:
        return task_of(self.adapter)

    def _spec(self) -> OutputSpec:
        return OutputSpec(self.task_type, getattr(self.adapter, "classes_", None),
                          self.output, self.class_index)

    def resolved_removal(self) -> str:
        """The removal actually used (resolves ``'auto'``)."""
        self._lazy_fit()
        has_ctx = self.context_ is not None and self.context_[1] is not None
        if self.removal == "recontext":
            if not has_ctx:
                raise RuntimeError("[Explain] removal='recontext' needs a labelled context; "
                                   "call fit(X_context, y_context)")
            return "recontext"
        if self.removal == "impute":
            return "impute"
        try:
            cheap = bool(self.adapter.capabilities.cheap_feature_subset)
        except Exception:  # pragma: no cover - defensive
            cheap = False
        if cheap and hasattr(self.adapter, "project") and has_ctx:
            return "recontext"
        return "impute"

    def resolved_method(self, d: int) -> str:
        if self.method != "auto":
            return self.method
        return "exact" if d <= _EXACT_MAX_D else "permutation"

    def background_frame(self, columns: list[str] | None = None) -> pd.DataFrame:
        """The (sub-sampled) imputation background."""
        from ..adapters import to_pandas

        self._lazy_fit()
        bg = self.background
        if isinstance(bg, tuple):
            bg = bg[0]
        if bg is None and self.context_ is not None:
            bg = self.context_[0]
        if bg is None:
            raise RuntimeError("[Explain] removal='impute' needs a background: pass "
                               "background=... or call fit(X_context, y_context)")
        bg = to_pandas(bg, columns)
        if columns is not None:
            missing = [c for c in columns if c not in bg.columns]
            if missing:
                raise ValueError(f"background lacks columns {missing}")
            bg = bg[columns]
        if len(bg) > self.max_background:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(len(bg), size=self.max_background, replace=False))
            bg = bg.iloc[idx]
        return bg

    def _query(self, X: Any) -> pd.DataFrame:
        from ..adapters import to_pandas

        cols = None
        if self.context_ is not None:
            cols = list(self.context_[0].columns)
        elif isinstance(self.background, pd.DataFrame):
            cols = list(self.background.columns)
        Xq = to_pandas(X, cols)
        if cols is not None and list(Xq.columns) != cols:
            missing = [c for c in cols if c not in Xq.columns]
            if missing:
                raise ValueError(f"X lacks columns {missing}")
            Xq = Xq[cols]
        if len(Xq) == 0:
            raise ValueError("X has no rows")
        return Xq

    def game(self, X: Any):
        """The cooperative game (cached value function) for rows ``X``."""
        self._lazy_fit()
        Xq = self._query(X)
        spec = self._spec()
        if self.resolved_removal() == "recontext":
            Xc, yc = self.context_
            return RecontextGame(self.adapter, Xq, Xc, yc, spec,
                                 predictor_cache=self._predictor_cache,
                                 cache_size=self.cache_size)
        return ImputeGame(self.adapter, Xq, self.background_frame(list(Xq.columns)), spec)

    def predict_output(self, X: Any) -> np.ndarray:
        """The explained model output ``f(X)``: ``(n,)`` or ``(n, K)``."""
        self._lazy_fit()
        out = self._spec()(self.adapter, self._query(X))
        return out[:, 0] if out.shape[1] == 1 else out

    # ------------------------------------------------------------------ explain
    def explain(self, X: Any) -> Explanation:
        """Shapley values for every row of ``X``.

        Returns:
            :class:`Explanation` with ``values`` ``(n, d)`` (single output) or
            ``(n, d, K)`` (all classes).
        """
        game = self.game(X)
        self.last_game_ = game
        d = game.n_players
        method = self.resolved_method(d)
        rng = np.random.default_rng(self.random_state)
        if method == "exact":
            if d > _ENUM_MAX_D:
                raise ValueError(f"method='exact' with d={d} is infeasible; use 'permutation'")
            phi, v0, vN = exact_shapley(game)
        elif method == "permutation":
            phi, v0, vN = permutation_shapley(game, self.n_permutations, rng)
        else:
            phi, v0, vN = kernel_shapley(game, self.n_samples, rng)
        spec = game.spec
        single = spec.n_outputs == 1
        base = v0[0]  # v(∅) is row independent for both removals
        logger.debug("[Explain] %s Shapley (%s removal): %d rows x %d features, %d coalitions",
                    method, self.resolved_removal(), game.n_rows, d, game.n_evaluations)
        return Explanation(
            values=phi[..., 0] if single else phi,
            base_value=float(base[0]) if single else base.copy(),
            feature_names=[str(c) for c in game.X.columns],
            data=game.X,
            output_names=list(spec.names),
            prediction=vN[:, 0] if single else vN,
            method=method,
            removal=self.resolved_removal(),
            task_type=self.task_type,
            meta={"n_coalitions": game.n_evaluations, "output": self.output,
                  "n_background": len(game.background) if hasattr(game, "background")
                  else None},
        )

    def __repr__(self) -> str:
        return (f"ICLExplainer(adapter={self.adapter!r}, method={self.method!r}, "
                f"removal={self.removal!r})")
