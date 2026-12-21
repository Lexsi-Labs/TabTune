"""Many-class classification for class-capped models via output codes.

Most in-context TFMs have a fixed classification head (TabPFN: 10 classes).
``ECOCClassifier`` reduces a ``K``-class problem to several sub-problems of
at most ``G = max_classes`` classes each:

* ``'ecoc'``: a random dense error-correcting output code. Column ``j`` is a
  random partition of the ``K`` classes into ``G`` non-empty groups; the
  codebook is re-drawn until all codewords are distinct (and the best of a
  few draws by minimum Hamming distance is kept). Dietterich & Bakiri,
  "Solving Multiclass Learning Problems via Error-Correcting Output Codes",
  JAIR 1995 (dense random codes, Sec. 3.2), generalised to G-ary columns.
* ``'mixed_radix'``: class ``c`` is written in base ``G`` with
  ``D = ceil(log_G K)`` digits; one sub-problem per digit (minimal code).
* ``'ovr'``: one-vs-rest binary columns.
* ``'auto'``: no coding when ``K <= G``, else ``'ecoc'``.

Decoding sums the log-probabilities of each class's group across columns
(``score_c = sum_j log p_j(code[c, j] | x)``, i.e. a product-of-experts /
loss-based decoding, Allwein et al., JMLR 2000) and normalises with a
softmax over the ``K`` valid codewords.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from ..adapters._frames import to_pandas, to_series
from ..adapters.protocol import AdapterCapabilities
from ..scale._base import fresh_copy, full_classes, predict_on, resolve_adapter

__all__ = ["ECOCClassifier", "make_codebook"]

logger = logging.getLogger(__name__)

_DEFAULT_MAX_CLASSES = 10
_EPS = 1e-12


def _random_partition(K: int, G: int, rng: np.random.Generator) -> np.ndarray:
    """Assign ``K`` classes to ``G`` non-empty groups uniformly at random."""
    perm = rng.permutation(K)
    col = np.empty(K, dtype=int)
    col[perm[:G]] = np.arange(G)  # guarantees every group is non-empty
    col[perm[G:]] = rng.integers(0, G, size=K - G)
    return col


def make_codebook(K: int, G: int, code: str = "ecoc", code_size: int | None = None,
                  random_state: int = 0, n_draws: int = 20) -> np.ndarray:
    """Return a ``(K, L)`` integer codebook with entries in ``[0, G)``.

    Args:
        K: Number of classes.
        G: Maximum classes per sub-problem (``>= 2``).
        code: ``'ecoc'`` | ``'mixed_radix'`` | ``'ovr'`` | ``'direct'``.
        code_size: Columns for ``'ecoc'`` (default
            ``max(8, 3 * ceil(log_G K))``).
        random_state: Seed.
        n_draws: Random codebooks drawn for ``'ecoc'``; the one with the
            largest minimum pairwise Hamming distance wins.
    """
    if K < 2:
        raise ValueError("need at least two classes")
    if G < 2:
        raise ValueError("max_classes must be >= 2")
    if code == "direct" or (code == "ecoc" and K <= G):
        return np.arange(K)[:, None]
    if code == "ovr":
        return np.eye(K, dtype=int)
    D = max(1, math.ceil(math.log(K) / math.log(G) - 1e-12))
    if code == "mixed_radix":
        digits = np.zeros((K, D), dtype=int)
        for c in range(K):
            v = c
            for d in range(D):
                digits[c, d] = v % G
                v //= G
        return digits
    if code != "ecoc":
        raise ValueError("code must be 'auto', 'ecoc', 'mixed_radix' or 'ovr'")
    L = code_size or max(8, 3 * D)
    rng = np.random.default_rng(random_state)
    best, best_d = None, -1
    for _ in range(max(1, n_draws)):
        cb = np.stack([_random_partition(K, min(G, K), rng) for _ in range(L)], axis=1)
        if len({tuple(r) for r in cb}) < K:
            continue
        ham = (cb[:, None, :] != cb[None, :, :]).sum(-1)
        dmin = int(ham[~np.eye(K, dtype=bool)].min())
        if dmin > best_d:
            best, best_d = cb, dmin
    if best is None:
        raise RuntimeError(f"could not draw a codebook with distinct codewords (K={K}, G={G}, "
                           f"L={L}); increase code_size")
    return best


class ECOCClassifier(ClassifierMixin, BaseEstimator):
    """Output-code reduction of many-class problems to capped sub-problems.

    Works with any base model (registry name, pipeline, sklearn estimator,
    adapter). Also implements the ``TabularAdapter`` protocol and ``wrap``.

    Args:
        base: Model to drive (``None`` → TabICLv2).
        code: ``'auto'`` | ``'ecoc'`` | ``'mixed_radix'`` | ``'ovr'``.
        max_classes: Classes per sub-problem. Default: the base adapter's
            ``capabilities.max_classes``, else the registry envelope of its
            model, else 10.
        code_size: Number of ECOC columns.
        random_state: Seed.

    Attributes:
        codebook_: ``(K, L)`` group index of each class in each column.
        classes_: The ``K`` labels.
    """

    def __init__(self, base: Any = None, code: str = "auto", max_classes: int | None = None,
                 code_size: int | None = None, random_state: int = 0) -> None:
        self.base = base
        self.code = code
        self.max_classes = max_classes
        self.code_size = code_size
        self.random_state = random_state

    # ----------------------------------------------------------- config side
    def wrap(self, adapter) -> ECOCClassifier:
        params = self.get_params(deep=False)
        params["base"] = adapter
        return type(self)(**params)

    def spawn(self) -> ECOCClassifier:
        params = self.get_params(deep=False)
        base = params.get("base")
        if base is not None and hasattr(base, "fit_context") and hasattr(base, "spawn"):
            params["base"] = base.spawn()
        return type(self)(**params)

    @property
    def capabilities(self) -> AdapterCapabilities:
        base = getattr(self, "base_", None)
        caps = base.capabilities if base is not None else AdapterCapabilities()
        extra = dict(caps.extra)
        extra["strategy"] = "ECOCClassifier"
        return AdapterCapabilities(task_type="classification",
                                   cheap_context_swap=caps.cheap_context_swap,
                                   max_rows=caps.max_rows, max_features=caps.max_features,
                                   max_classes=None, native_nan=caps.native_nan, extra=extra)

    def _resolve_max_classes(self, adapter) -> int:
        if self.max_classes is not None:
            return int(self.max_classes)
        caps = adapter.capabilities
        if caps.max_classes:
            return int(caps.max_classes)
        name = caps.extra.get("model_name")
        if name:
            try:
                from ..registry import get_model_spec

                mc = get_model_spec(name).envelope.max_classes
                if mc:
                    return int(mc)
            except Exception:
                pass
        return _DEFAULT_MAX_CLASSES

    # ----------------------------------------------------------------- fit
    def fit(self, X, y) -> ECOCClassifier:
        """Fit one base sub-model per code column."""
        X = to_pandas(X).reset_index(drop=True)
        y = to_series(y).reset_index(drop=True)
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        self.columns_ = list(X.columns)
        self.n_features_in_ = X.shape[1]
        self.base_ = resolve_adapter(self.base, "classification")
        self.classes_ = full_classes(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("ECOCClassifier needs at least two classes")
        G = self._resolve_max_classes(self.base_)
        self.max_classes_ = G
        code = self.code
        if code == "auto":
            code = "direct" if K <= G else "ecoc"
        if code not in ("direct", "ecoc", "mixed_radix", "ovr"):
            raise ValueError("code must be 'auto', 'ecoc', 'mixed_radix' or 'ovr'")
        self.code_ = code
        self.codebook_ = make_codebook(K, G, code, self.code_size, self.random_state)
        index = {str(c): i for i, c in enumerate(self.classes_.tolist())}
        y_idx = np.asarray([index[str(v)] for v in y.tolist()], dtype=int)
        L = self.codebook_.shape[1]
        self.n_groups_ = [int(self.codebook_[:, j].max()) + 1 for j in range(L)]
        # One slot per column; slot targets differ, so keep a frame per column.
        self._targets = [pd.Series(self.codebook_[y_idx, j], name="group") for j in range(L)]
        self._X = X
        self._models: list[Any] = []
        self._lazy = False
        for j in range(L):
            if j == 0:
                adapter = self.base_
            else:
                adapter = fresh_copy(self.base_)  # base_ already fitted on column 0
                if adapter is None:  # in-place context swaps: refit lazily per column
                    self._lazy = True
                    break
            try:
                adapter.classes_ = np.arange(self.n_groups_[j])
            except Exception:  # pragma: no cover - read-only attribute
                pass
            adapter.fit_context(X, self._targets[j])
            self._models.append(adapter)
        self._current = 0
        logger.info("[Tasks] ECOCClassifier: K=%d classes, max_classes=%d, code=%s, %d columns",
                    K, G, code, L)
        return self

    fit_context = fit

    def _column_proba(self, j: int, X: pd.DataFrame) -> np.ndarray:
        groups = np.arange(self.n_groups_[j])
        if not self._lazy:
            return predict_on(self._models[j], X, "classification", groups)
        if self._current != j:
            self.base_.fit_context(self._X, self._targets[j])
            self._current = j
        return predict_on(self.base_, X, "classification", groups)

    def decision_function(self, X) -> np.ndarray:
        """``(n, K)`` summed log-probabilities of each class's codeword."""
        if not hasattr(self, "codebook_"):
            raise RuntimeError("call fit() before predicting")
        X = to_pandas(X, self.columns_)[self.columns_].reset_index(drop=True)
        scores = np.zeros((len(X), len(self.classes_)))
        for j in range(self.codebook_.shape[1]):
            P = np.clip(self._column_proba(j, X), _EPS, 1.0)
            scores += np.log(P[:, self.codebook_[:, j]])
        return scores

    def predict_proba(self, X) -> np.ndarray:
        """``(n, K)`` probabilities (softmax over decoded codeword scores)."""
        s = self.decision_function(X)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

