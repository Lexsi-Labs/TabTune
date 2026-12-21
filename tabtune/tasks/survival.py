"""Discrete-time survival analysis as a reduction to binary classification.

Right-censored data ``(x_i, T_i, delta_i)`` are expanded to the classical
*person-period* format (Allison, 1982; Singer & Willett, 1993): the time axis
is cut into intervals ``(e_j, e_{j+1}]`` and every subject contributes one row
per interval in which it is at risk, labelled 1 only in the interval where the
event happens. A classifier fit on these rows (with the interval index and
midpoint as extra features) estimates the discrete hazard

    h_j(x) = P(T in (e_j, e_{j+1}] | T > e_j, x)

and the survival function follows as ``S(e_{j+1} | x) = prod_{k<=j} (1 - h_k(x))``.
This is the reduction used in "Tabular Foundation Models Can Do Survival
Analysis" (arXiv:2601.22259) to power survival models with in-context
learners.

Metrics (pure numpy, no scikit-survival needed) follow the definitions of
scikit-survival so results coincide on the same inputs:

* :func:`concordance_index` - Harrell's C (Harrell et al., 1982), ties in the
  risk score count 0.5.
* :func:`brier_score_at` / :func:`integrated_brier_score` - IPCW Brier score
  (Graf et al., 1999) with a Kaplan-Meier censoring distribution.
* :func:`time_dependent_auc` - cumulative/dynamic AUC with IPCW
  (Uno et al., 2007; Hung & Chiang, 2010).
* :func:`kaplan_meier` - the Kaplan-Meier product-limit estimator.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ._common import as_frame, fit_binary, positive_proba
from .base import TaskWrapper

logger = logging.getLogger(__name__)

__all__ = [
    "DiscreteTimeSurvival",
    "expand_person_period",
    "survival_target",
    "kaplan_meier",
    "concordance_index",
    "brier_score_at",
    "integrated_brier_score",
    "time_dependent_auc",
]

INTERVAL_COL = "__interval"
MIDPOINT_COL = "__interval_mid"


# ----------------------------------------------------------------------------- targets
def survival_target(time: Any, event: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Normalise survival targets to ``(time float (n,), event bool (n,))``.

    Accepts ``(time, event)`` arrays, or ``time`` alone as a structured array
    (e.g. scikit-survival's ``Surv``: one bool field and one float field), a
    DataFrame with columns ``time`` and ``event`` (or exactly two columns,
    time first) or an (n, 2) array ``[time, event]``.
    """
    if event is None:
        y = time
        if isinstance(y, np.ndarray) and y.dtype.names is not None:
            names = y.dtype.names
            if len(names) != 2:
                raise ValueError("structured survival target must have two fields")
            ev_name = next((n for n in names if y.dtype[n] == np.bool_), names[0])
            t_name = next(n for n in names if n != ev_name)
            time, event = y[t_name], y[ev_name]
        elif isinstance(y, pd.DataFrame):
            cols = {str(c).lower(): c for c in y.columns}
            if "time" in cols and "event" in cols:
                time, event = y[cols["time"]].to_numpy(), y[cols["event"]].to_numpy()
            elif y.shape[1] == 2:
                time, event = y.iloc[:, 0].to_numpy(), y.iloc[:, 1].to_numpy()
            else:
                raise ValueError("survival DataFrame needs columns 'time' and 'event'")
        else:
            arr = np.asarray(y)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("pass (time, event) or a structured/2-column survival target")
            time, event = arr[:, 0], arr[:, 1]
    t = np.asarray(time, dtype=float).ravel()
    e = np.asarray(event).ravel().astype(bool)
    if t.shape != e.shape:
        raise ValueError(f"time {t.shape} and event {e.shape} differ in length")
    if not np.isfinite(t).all():
        raise ValueError("survival times must be finite")
    return t, e


# ----------------------------------------------------------------------------- KM
def _counts(time: np.ndarray, event: np.ndarray):
    uniq, inv = np.unique(time, return_inverse=True)
    n_events = np.bincount(inv, weights=event.astype(float), minlength=len(uniq))
    n_total = np.bincount(inv, minlength=len(uniq)).astype(float)
    n_censored = n_total - n_events
    n_at_risk = n_total[::-1].cumsum()[::-1]
    return uniq, n_events, n_at_risk, n_censored


def kaplan_meier(time, event, reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier product-limit estimate.

    Args:
        time: (n,) observed times.
        event: (n,) event indicators (True = event, False = censored).
        reverse: estimate the *censoring* distribution ``G`` instead (events
            at a tied time are removed from the risk set first).

    Returns:
        ``(unique_times, prob)`` where ``prob[k] = S(unique_times[k])``
        (right-continuous step function).
    """
    t, e = survival_target(time, event)
    uniq, n_events, n_at_risk, n_censored = _counts(t, e)
    if reverse:
        n_at_risk = n_at_risk - n_events
        n_events = n_censored
    ratio = np.divide(n_events, n_at_risk, out=np.zeros_like(n_events), where=n_events != 0)
    return uniq, np.cumprod(1.0 - ratio)


def _step_eval(grid: np.ndarray, values: np.ndarray, t, before: float = 1.0) -> np.ndarray:
    """Evaluate a right-continuous step function at ``t``."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    idx = np.searchsorted(grid, t, side="right") - 1
    out = np.where(idx >= 0, values[np.clip(idx, 0, len(values) - 1)], before)
    return out


def _censoring_survival(time: np.ndarray, event: np.ndarray, survival_train=None):
    """Return a callable ``G(t)`` (Kaplan-Meier of the censoring times)."""
    if survival_train is not None:
        tt, et = survival_target(*survival_train) if isinstance(survival_train, tuple) \
            else survival_target(survival_train)
    else:
        tt, et = time, event
    if et.all():
        return lambda t: np.ones_like(np.atleast_1d(np.asarray(t, dtype=float)))
    grid, prob = kaplan_meier(tt, et, reverse=True)
    return lambda t: _step_eval(grid, prob, t)


# ----------------------------------------------------------------------------- C-index
def concordance_index(time, event, risk, tied_tol: float = 1e-8) -> float:
    """Harrell's concordance index.

    A pair ``(i, j)`` is comparable when ``i`` had an event and either
    ``T_i < T_j``, or ``T_i == T_j`` and ``j`` is censored. It is concordant
    when ``risk_i > risk_j``; risk ties (``|diff| <= tied_tol``) count 0.5.
    Higher ``risk`` must mean shorter survival.

    Args:
        time: (n,) observed times.
        event: (n,) event indicators.
        risk: (n,) predicted risk scores.

    Returns:
        C-index in [0, 1].

    Raises:
        ValueError: if there is no comparable pair.
    """
    t, e = survival_target(time, event)
    r = np.asarray(risk, dtype=float).ravel()
    if r.shape != t.shape:
        raise ValueError(f"risk has shape {r.shape}, expected {t.shape}")
    num = 0.0
    den = 0.0
    idx = np.flatnonzero(e)
    for start in range(0, len(idx), 512):
        block = idx[start:start + 512]
        ti, ri = t[block][:, None], r[block][:, None]
        comparable = (t[None, :] > ti) | ((t[None, :] == ti) & ~e[None, :])
        diff = ri - r[None, :]
        ties = np.abs(diff) <= tied_tol
        num += float(np.sum(comparable & (diff > 0) & ~ties) + 0.5 * np.sum(comparable & ties))
        den += float(comparable.sum())
    if den == 0:
        raise ValueError("no comparable pairs; cannot compute the concordance index")
    return num / den


# ----------------------------------------------------------------------------- Brier
def brier_score_at(time, event, surv_prob_at_t, t: float, censoring: str = "km",
                   survival_train=None) -> float:
    """IPCW Brier score at time ``t`` (Graf et al., 1999).

    ``BS(t) = mean_i [ 1(T_i <= t, delta_i) S_i(t)^2 / G(T_i)
                       + 1(T_i > t) (1 - S_i(t))^2 / G(t) ]``

    Args:
        time, event: (n,) test outcomes.
        surv_prob_at_t: (n,) predicted ``S_i(t)``.
        t: evaluation time.
        censoring: ``'km'`` (Kaplan-Meier IPCW) or ``'none'`` (``G = 1``).
        survival_train: optional ``(time, event)`` to estimate ``G`` from
            (defaults to the test outcomes; scikit-survival uses the training
            outcomes).
    """
    tt, e = survival_target(time, event)
    s = np.asarray(surv_prob_at_t, dtype=float).ravel()
    if s.shape != tt.shape:
        raise ValueError(f"surv_prob_at_t has shape {s.shape}, expected {tt.shape}")
    if censoring == "km":
        G = _censoring_survival(tt, e, survival_train)
    elif censoring == "none":
        def G(x):
            return np.ones_like(np.atleast_1d(np.asarray(x, dtype=float)))
    else:
        raise ValueError("censoring must be 'km' or 'none'")
    g_t = float(G(t)[0])
    g_y = G(tt)
    w_t = 0.0 if g_t == 0 else 1.0 / g_t
    w_y = np.divide(1.0, g_y, out=np.zeros_like(g_y), where=g_y > 0)
    case = (tt <= t) & e
    control = tt > t
    return float(np.mean(np.square(s) * case * w_y + np.square(1.0 - s) * control * w_t))


def _surv_at(surv, times: np.ndarray, n: int) -> np.ndarray:
    """Evaluate predicted survival curves at ``times`` → (n, len(times))."""
    if isinstance(surv, pd.DataFrame):
        grid = np.asarray(surv.columns, dtype=float)
        vals = surv.to_numpy(dtype=float)
        if grid.shape == times.shape and np.allclose(grid, times):
            return vals
        order = np.argsort(grid)
        grid, vals = grid[order], vals[:, order]
        idx = np.searchsorted(grid, times, side="right") - 1
        out = np.ones((vals.shape[0], len(times)))
        ok = idx >= 0
        out[:, ok] = vals[:, idx[ok]]
        return out
    arr = np.asarray(surv, dtype=float)
    if arr.shape != (n, len(times)):
        raise ValueError(f"survival array has shape {arr.shape}, expected {(n, len(times))}")
    return arr


def integrated_brier_score(time, event, surv_df, times, survival_train=None) -> float:
    """Integrated Brier score over ``times`` (trapezoid rule, normalised by range).

    Args:
        time, event: (n,) test outcomes.
        surv_df: predicted survival curves: a DataFrame with numeric time
            columns (evaluated as right-continuous steps, e.g. the output of
            :meth:`DiscreteTimeSurvival.predict_survival_function`) or an
            array (n, len(times)) already evaluated at ``times``.
        times: (m >= 2,) increasing evaluation times.
        survival_train: optional ``(time, event)`` for the censoring KM.
    """
    tt, e = survival_target(time, event)
    grid = np.asarray(times, dtype=float).ravel()
    if grid.size < 2:
        raise ValueError("at least two time points are required")
    S = _surv_at(surv_df, grid, len(tt))
    scores = np.array([brier_score_at(tt, e, S[:, k], grid[k], survival_train=survival_train)
                       for k in range(grid.size)])
    return float(np.trapezoid(scores, grid) / (grid[-1] - grid[0]))


# ----------------------------------------------------------------------------- td-AUC
def time_dependent_auc(time, event, risk, t, survival_train=None, tied_tol: float = 1e-8):
    """Cumulative/dynamic AUC at time(s) ``t`` with IPCW (Uno et al., 2007).

    Cases are subjects with an event by ``t`` (weighted ``1 / G(T_i)``);
    controls are subjects still event-free after ``t``.

    Args:
        time, event: (n,) outcomes.
        risk: (n,) risk scores, or (n, m) time-dependent scores for m times.
        t: scalar or (m,) evaluation times.
        survival_train: optional ``(time, event)`` for the censoring KM.

    Returns:
        float for scalar ``t``, else an (m,) array.
    """
    tt, e = survival_target(time, event)
    scalar = np.ndim(t) == 0
    grid = np.atleast_1d(np.asarray(t, dtype=float))
    r = np.asarray(risk, dtype=float)
    if r.ndim == 1:
        r = np.repeat(r[:, None], grid.size, axis=1)
    if r.shape != (len(tt), grid.size):
        raise ValueError(f"risk has shape {r.shape}, expected {(len(tt), grid.size)}")
    G = _censoring_survival(tt, e, survival_train)
    g = G(tt)
    w = np.divide(1.0, g, out=np.zeros_like(g), where=g > 0)
    out = np.empty(grid.size)
    for k, tk in enumerate(grid):
        case = (tt <= tk) & e
        ctrl = tt > tk
        if not case.any() or not ctrl.any():
            out[k] = np.nan
            continue
        rc, rn, wc = r[case, k][:, None], r[ctrl, k][None, :], w[case]
        diff = rc - rn
        ties = np.abs(diff) <= tied_tol
        score = ((diff > 0) & ~ties) + 0.5 * ties
        out[k] = float((wc[:, None] * score).sum() / (wc.sum() * ctrl.sum()))
    return float(out[0]) if scalar else out


# ----------------------------------------------------------------------------- reduction
def _interval_index(time: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Interval j such that ``time`` lies in ``(edges[j], edges[j+1]]`` (clipped)."""
    j = np.searchsorted(edges, time, side="left") - 1
    return np.clip(j, 0, len(edges) - 2)


def expand_person_period(X: pd.DataFrame, time, event, edges) -> tuple[pd.DataFrame, np.ndarray,
                                                                      np.ndarray]:
    """Expand subjects to person-period rows.

    Subject ``i`` whose time falls in interval ``b_i`` contributes rows for
    intervals ``0..b_i`` (it is at risk at the start of each); the label is 1
    only in interval ``b_i`` and only if ``event_i``. Times beyond the last
    edge are administratively censored there. Censored subjects are kept in
    their censoring interval with label 0.

    Args:
        X: (n, d) features.
        time, event: (n,) outcomes.
        edges: (B + 1,) increasing interval edges.

    Returns:
        ``(rows, labels, subject)``: rows (sum_i (b_i + 1), d + 2) with the
        added ``__interval`` and ``__interval_mid`` columns, 0/1 labels and the
        subject index of each row.
    """
    t, e = survival_target(time, event)
    edges = np.asarray(edges, dtype=float)
    X = as_frame(X)
    if len(X) != len(t):
        raise ValueError(f"X has {len(X)} rows but {len(t)} survival targets")
    b = _interval_index(t, edges)
    e = e & (t <= edges[-1])
    counts = b + 1
    subject = np.repeat(np.arange(len(t)), counts)
    starts = np.cumsum(counts) - counts
    interval = np.arange(counts.sum()) - np.repeat(starts, counts)
    labels = ((interval == b[subject]) & e[subject]).astype(int)
    rows = X.iloc[subject].reset_index(drop=True).copy()
    mids = 0.5 * (edges[:-1] + edges[1:])
    rows[INTERVAL_COL] = interval.astype(float)
    rows[MIDPOINT_COL] = mids[interval]
    return rows, labels, subject


class DiscreteTimeSurvival(TaskWrapper):
    """Discrete-time hazard model for right-censored data.

    Args:
        base: base binary classifier for the hazard (see :func:`make_base`).
        n_bins: number of time intervals (quantile binning may merge ties).
        binning: ``'quantile'`` (quantiles of the event times) or ``'uniform'``.
        max_time: horizon; later times are censored at the horizon.

    Attributes:
        edges_: (B + 1,) interval edges; ``time_grid_ = edges_[1:]``.
        estimator_: the fitted hazard classifier.
        n_person_period_rows_: number of expanded training rows.

    Example::

        model = DiscreteTimeSurvival(base="TabICLv2", n_bins=15).fit(X, time, event)
        S = model.predict_survival_function(X_test)   # DataFrame (n, B)
        concordance_index(t_test, e_test, model.predict_risk(X_test))
    """

    task_name: ClassVar[str] = "survival"
    base_task: ClassVar[str] = "classification"

    def __init__(self, base: Any = None, n_bins: int = 20, binning: str = "quantile",
                 max_time: float | None = None) -> None:
        self.base = base
        self.n_bins = n_bins
        self.binning = binning
        self.max_time = max_time

    def _make_edges(self, t: np.ndarray, e: np.ndarray) -> np.ndarray:
        if int(self.n_bins) < 1:
            raise ValueError("n_bins must be >= 1")
        t_max = float(self.max_time) if self.max_time is not None else float(t.max())
        lower = min(0.0, float(t.min()))
        if t_max <= lower:
            raise ValueError("max_time must exceed the smallest time")
        if self.binning == "uniform":
            return np.linspace(lower, t_max, int(self.n_bins) + 1)
        if self.binning != "quantile":
            raise ValueError("binning must be 'quantile' or 'uniform'")
        src = t[e & (t <= t_max)]
        if src.size == 0:
            src = t[t <= t_max]
        qs = np.quantile(src, np.linspace(0, 1, int(self.n_bins) + 1)[1:-1]) if src.size else []
        inner = [q for q in np.unique(qs) if lower < q < t_max]
        return np.unique(np.r_[lower, inner, t_max])

    def fit(self, X, time=None, event=None) -> DiscreteTimeSurvival:
        """Fit the hazard classifier on the person-period expansion.

        Args:
            X: features (n, d).
            time: (n,) times, or a structured / DataFrame survival target when
                ``event`` is ``None``.
            event: (n,) event indicators.
        """
        Xd = as_frame(X)
        t, e = survival_target(time, event)
        if len(Xd) != len(t):
            raise ValueError(f"X has {len(Xd)} rows but {len(t)} survival targets")
        self.feature_names_in_ = np.asarray(Xd.columns, dtype=object)
        self.n_features_in_ = Xd.shape[1]
        self.edges_ = self._make_edges(t, e)
        self.time_grid_ = self.edges_[1:]
        rows, labels, _ = expand_person_period(Xd, t, e, self.edges_)
        self.n_person_period_rows_ = len(rows)
        self.estimator_ = fit_binary(self._make_base, rows, labels)
        self.event_rate_ = float(labels.mean()) if len(labels) else 0.0
        logger.info("[Tasks] DiscreteTimeSurvival: %d subjects -> %d person-period rows, %d bins",
                    len(t), len(rows), len(self.time_grid_))
        return self

    # ------------------------------------------------------------------ predictions
    def predict_hazard(self, X) -> np.ndarray:
        """Discrete hazards ``h_j(x)``, shape (n, B)."""
        check_is_fitted(self, "estimator_")
        Xd = as_frame(X, list(self.feature_names_in_))
        B = len(self.time_grid_)
        n = len(Xd)
        rows = Xd.iloc[np.repeat(np.arange(n), B)].reset_index(drop=True).copy()
        interval = np.tile(np.arange(B), n)
        mids = 0.5 * (self.edges_[:-1] + self.edges_[1:])
        rows[INTERVAL_COL] = interval.astype(float)
        rows[MIDPOINT_COL] = mids[interval]
        h = positive_proba(self.estimator_, rows).reshape(n, B)
        return np.clip(h, 0.0, 1.0 - 1e-9)

    def predict_survival_function(self, X) -> pd.DataFrame:
        """``S(t | x)`` at the interval right edges, DataFrame (n, B)."""
        h = self.predict_hazard(X)
        S = np.cumprod(1.0 - h, axis=1)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(S, columns=self.time_grid_, index=index)

    def predict_cumulative_hazard(self, X) -> pd.DataFrame:
        """Cumulative hazard ``H(t | x) = -sum log(1 - h_j)``, DataFrame (n, B)."""
        h = self.predict_hazard(X)
        H = np.cumsum(-np.log1p(-h), axis=1)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(H, columns=self.time_grid_, index=index)

    def predict_expected_time(self, X) -> np.ndarray:
        """Restricted mean survival time up to the horizon (trapezoid), shape (n,)."""
        S = self.predict_survival_function(X).to_numpy()
        S_prev = np.column_stack([np.ones(len(S)), S[:, :-1]])
        widths = np.diff(self.edges_)
        return ((S_prev + S) * 0.5 * widths[None, :]).sum(axis=1)

    def predict_risk(self, X, method: str = "cumulative_hazard") -> np.ndarray:
        """Risk score (higher = earlier event), shape (n,).

        Args:
            method: ``'cumulative_hazard'`` (``H`` at the horizon) or
                ``'expected_time'`` (negative restricted mean survival time).
        """
        if method == "cumulative_hazard":
            return self.predict_cumulative_hazard(X).to_numpy()[:, -1]
        if method == "expected_time":
            return -self.predict_expected_time(X)
        raise ValueError("method must be 'cumulative_hazard' or 'expected_time'")

    def predict_median(self, X) -> np.ndarray:
        """First grid time where ``S <= 0.5`` (``inf`` if never reached), shape (n,)."""
        S = self.predict_survival_function(X).to_numpy()
        below = S <= 0.5
        first = np.argmax(below, axis=1)
        out = self.time_grid_[first].astype(float)
        out[~below.any(axis=1)] = np.inf
        return out

    def predict(self, X) -> np.ndarray:
        """Alias of :meth:`predict_risk`."""
        return self.predict_risk(X)

    def score(self, X, time=None, event=None) -> float:
        """Harrell's C-index of :meth:`predict_risk`."""
        t, e = survival_target(time, event)
        return concordance_index(t, e, self.predict_risk(X))
