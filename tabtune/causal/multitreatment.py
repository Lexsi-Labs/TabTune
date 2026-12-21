"""Heterogeneous effects for multi-level (categorical) treatments.

:class:`MultiTreatmentTLearner` generalises the T-learner (Kunzel et al.,
2019, "Metalearners for estimating heterogeneous treatment effects using
machine learning", PNAS) to ``K >= 2`` treatment arms: one outcome model
``mu_k(x) = E[Y | X = x, T = k]`` is fit per arm and

    CATE_{k vs c}(x) = mu_k(x) - mu_c(x).

Any model accepted by :func:`tabtune.tasks.base.make_base` (registry name,
TabTune estimator, adapter or sklearn regressor / classifier) can serve as the
outcome model, so tabular foundation models act as per-arm in-context
learners. Identification assumes unconfoundedness and overlap.

:class:`PFNCausalBackend` is a thin, import-guarded wrapper around the
``causalpfn`` package (Balazadeh et al., 2025, "CausalPFN: Amortized Causal
Effect Estimation via In-Context Learning") for binary treatments.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

__all__ = ["MultiTreatmentTLearner", "PFNCausalBackend"]


def _frame(X, columns=None) -> pd.DataFrame:
    from ..adapters._frames import to_pandas

    df = to_pandas(X, columns)
    if columns is not None and list(df.columns) != list(columns):
        df = df[list(columns)] if set(columns) <= set(df.columns) else df.set_axis(columns, axis=1)
    return df


class MultiTreatmentTLearner(BaseEstimator):
    """T-learner over a categorical treatment with any number of arms.

    Args:
        outcome_model: base model for every arm (see :func:`make_base`).
        treatment_levels: the arms (``None``: sorted observed levels).
        control: the reference arm (``None``: the first level).
        outcome_type: ``'regression'`` or ``'classification'`` (binary outcome;
            effects are differences of ``P(Y = 1)``).

    Attributes:
        levels_: the arms; ``control_``: reference arm;
        models_: ``{level: fitted outcome model}``.

    Example::

        tl = MultiTreatmentTLearner(GradientBoostingRegressor()).fit(X, t, y)
        tl.effect(X, treatment="B")          # CATE of B vs control per row
        tl.ate()                             # {level: ATE vs control}
    """

    def __init__(self, outcome_model: Any = None, treatment_levels: Sequence | None = None,
                 control: Any = None, outcome_type: str = "regression") -> None:
        self.outcome_model = outcome_model
        self.treatment_levels = treatment_levels
        self.control = control
        self.outcome_type = outcome_type

    def fit(self, X, treatment, y) -> MultiTreatmentTLearner:
        """Fit one outcome model per arm.

        Args:
            X: covariates (n, d).
            treatment: (n,) arm labels.
            y: (n,) outcomes.
        """
        from ..tasks.base import make_base

        if self.outcome_type not in ("regression", "classification"):
            raise ValueError("outcome_type must be 'regression' or 'classification'")
        Xd = _frame(X).reset_index(drop=True)
        t = np.asarray(treatment).ravel()
        yv = np.asarray(y).ravel()
        if not (len(Xd) == len(t) == len(yv)):
            raise ValueError("X, treatment and y must have the same length")
        levels = list(self.treatment_levels) if self.treatment_levels is not None \
            else sorted(pd.unique(t).tolist())
        if len(levels) < 2:
            raise ValueError("need at least two treatment levels")
        control = levels[0] if self.control is None else self.control
        if control not in levels:
            raise ValueError(f"control {control!r} not among levels {levels}")
        self.levels_ = levels
        self.control_ = control
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.models_: dict[Any, Any] = {}
        self.arm_sizes_: dict[Any, int] = {}
        for lvl in levels:
            mask = t == lvl
            if mask.sum() < 2:
                raise ValueError(f"treatment level {lvl!r} has fewer than 2 rows")
            model = make_base(self.outcome_model, self.outcome_type)
            model.fit(Xd.loc[mask].reset_index(drop=True), yv[mask])
            self.models_[lvl] = model
            self.arm_sizes_[lvl] = int(mask.sum())
        self._X_fit = Xd
        logger.info("[Tasks] MultiTreatmentTLearner fitted %d arms (control=%r): %s",
                    len(levels), control, self.arm_sizes_)
        return self

    def predict_outcome(self, X, level) -> np.ndarray:
        """``mu_level(x)``, shape (n,)."""
        check_is_fitted(self, "models_")
        if level not in self.models_:
            raise KeyError(f"unknown treatment level {level!r}; levels: {self.levels_}")
        Xd = _frame(X, list(self.feature_names_in_))
        model = self.models_[level]
        if self.outcome_type == "classification":
            proba = np.asarray(model.predict_proba(Xd), dtype=float)
            return proba[:, -1]
        return np.asarray(model.predict(Xd), dtype=float).ravel()

    def predict_outcomes(self, X) -> pd.DataFrame:
        """Potential outcomes for every arm, DataFrame (n, K)."""
        return pd.DataFrame({lvl: self.predict_outcome(X, lvl) for lvl in self.levels_})

    def effect(self, X, treatment, control=None) -> np.ndarray:
        """CATE ``mu_treatment(x) - mu_control(x)`` per row.

        Args:
            X: covariates (n, d).
            treatment: a level, or (n,) levels (one per row).
            control: reference level (defaults to ``control_``).
        """
        check_is_fitted(self, "models_")
        ctrl = self.control_ if control is None else control
        mu = self.predict_outcomes(X)
        base = mu[ctrl].to_numpy()
        if np.ndim(treatment) == 0:
            return mu[treatment].to_numpy() - base
        tr = np.asarray(treatment).ravel()
        if len(tr) != len(mu):
            raise ValueError("per-row treatment must have one entry per row of X")
        unknown = set(tr.tolist()) - set(self.levels_)
        if unknown:
            raise KeyError(f"unknown treatment levels {sorted(unknown, key=str)}")
        col = {lvl: i for i, lvl in enumerate(self.levels_)}
        M = mu.to_numpy()
        return M[np.arange(len(M)), [col[v] for v in tr]] - base

    def effects(self, X) -> pd.DataFrame:
        """CATE of every non-control arm vs control, DataFrame (n, K - 1)."""
        mu = self.predict_outcomes(X)
        return pd.DataFrame({lvl: mu[lvl] - mu[self.control_] for lvl in self.levels_
                             if lvl != self.control_})

    def ate(self, treatment=None, control=None, X=None):
        """Average treatment effect(s) over ``X`` (default: the training covariates).

        Returns:
            float for a given ``treatment``, else ``{level: ATE}`` for every
            non-control level.
        """
        check_is_fitted(self, "models_")
        Xe = self._X_fit if X is None else X
        ctrl = self.control_ if control is None else control
        if treatment is not None:
            return float(np.mean(self.effect(Xe, treatment, ctrl)))
        return {lvl: float(np.mean(self.effect(Xe, lvl, ctrl))) for lvl in self.levels_
                if lvl != ctrl}


class PFNCausalBackend(BaseEstimator):
    """Import-guarded wrapper around ``causalpfn`` (binary treatment).

    Args:
        device: torch device passed to CausalPFN.
        **kwargs: forwarded to ``causalpfn.CATEEstimator`` / ``ATEEstimator``.

    Raises:
        ImportError: at :meth:`fit` time if ``causalpfn`` is not installed.
    """

    def __init__(self, device: str = "cpu", estimator_kwargs: dict | None = None) -> None:
        self.device = device
        self.estimator_kwargs = estimator_kwargs

    @staticmethod
    def _import():
        try:
            import causalpfn
        except ImportError as exc:
            raise ImportError("PFNCausalBackend needs CausalPFN: pip install causalpfn") from exc
        return causalpfn

    def fit(self, X, treatment, y) -> PFNCausalBackend:
        """Condition CausalPFN on ``(X, treatment, y)``."""
        cp = self._import()
        Xa = _frame(X).to_numpy(dtype=np.float32)
        t = np.asarray(treatment, dtype=np.float32).ravel()
        yv = np.asarray(y, dtype=np.float32).ravel()
        if set(np.unique(t).tolist()) - {0.0, 1.0}:
            raise ValueError("PFNCausalBackend supports binary 0/1 treatments only")
        kw = dict(self.estimator_kwargs or {})
        self.cate_estimator_ = cp.CATEEstimator(device=self.device, **kw)
        self.cate_estimator_.fit(Xa, t, yv)
        self._data = (Xa, t, yv)
        return self

    def effect(self, X) -> np.ndarray:
        """CATE per row, shape (n,)."""
        check_is_fitted(self, "cate_estimator_")
        Xa = _frame(X).to_numpy(dtype=np.float32)
        return np.asarray(self.cate_estimator_.estimate_cate(Xa), dtype=float).ravel()

    def ate(self) -> float:
        """ATE (CausalPFN ``ATEEstimator`` when available, else the mean CATE)."""
        check_is_fitted(self, "cate_estimator_")
        cp = self._import()
        Xa, t, yv = self._data
        if hasattr(cp, "ATEEstimator"):
            est = cp.ATEEstimator(device=self.device, **dict(self.estimator_kwargs or {}))
            est.fit(Xa, t, yv)
            return float(est.estimate_ate())
        return float(np.mean(self.effect(Xa)))
