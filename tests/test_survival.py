"""Tests for the discrete-time survival reduction and survival metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

pytestmark = pytest.mark.survival


def _surv_data(n=200, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["f0", "f1", "f2"])
    T = rng.exponential(1.0 / np.exp(0.9 * X.f0 - 0.4 * X.f1))
    C = rng.exponential(1.5, n)
    t = np.minimum(T, C)
    if ties:
        t = np.round(t, 1) + 0.1
    return X, t, T <= C


# ----------------------------------------------------------------- targets / KM
def test_survival_target_formats():
    from tabtune.tasks import survival_target

    t, e = np.array([1.0, 2.0]), np.array([True, False])
    rec = np.array([(True, 1.0), (False, 2.0)], dtype=[("status", "?"), ("days", "<f8")])
    for y in (rec, pd.DataFrame({"time": t, "event": e}), np.column_stack([t, e])):
        tt, ee = survival_target(y)
        np.testing.assert_array_equal(tt, t)
        np.testing.assert_array_equal(ee, e)
    with pytest.raises(ValueError):
        survival_target([1.0, 2.0], [1])


def test_kaplan_meier_hand_case():
    from tabtune.tasks import kaplan_meier

    times, S = kaplan_meier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    np.testing.assert_allclose(times, [1, 2, 3, 4])
    np.testing.assert_allclose(S, [0.8, 0.6, 0.3, 0.3])


def test_kaplan_meier_matches_sksurv():
    nonparam = pytest.importorskip("sksurv.nonparametric")
    from tabtune.tasks import kaplan_meier

    _, t, e = _surv_data(ties=True)
    for reverse in (False, True):
        ut, s = kaplan_meier(t, e, reverse=reverse)
        rt, rs = nonparam.kaplan_meier_estimator(e, t, reverse=reverse)
        np.testing.assert_allclose(ut, rt)
        np.testing.assert_allclose(s, rs, atol=1e-12)


# ----------------------------------------------------------------- C-index
def test_concordance_hand_cases():
    from tabtune.tasks import concordance_index

    t, e = [1.0, 2.0, 3.0], [1, 1, 1]
    assert concordance_index(t, e, [3, 2, 1]) == 1.0
    assert concordance_index(t, e, [1, 2, 3]) == 0.0
    assert concordance_index(t, e, [1, 1, 1]) == 0.5
    # an event tied in time with a censored subject is comparable
    assert concordance_index([1.0, 1.0], [1, 0], [2.0, 1.0]) == 1.0
    # tied event times are not comparable: pairs (0,2) concordant, (1,2) discordant
    assert concordance_index([1.0, 1.0, 2.0], [1, 1, 0], [3.0, 0.0, 2.0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        concordance_index([1.0, 2.0], [0, 0], [1, 2])


def test_concordance_matches_sksurv():
    metrics = pytest.importorskip("sksurv.metrics")
    from tabtune.tasks import concordance_index

    rng = np.random.default_rng(1)
    _, t, e = _surv_data(ties=True)
    risk = np.round(rng.normal(size=len(t)), 1)  # ties in the risk too
    ref = metrics.concordance_index_censored(e, t, risk)[0]
    assert concordance_index(t, e, risk) == pytest.approx(ref, abs=1e-6)


# ----------------------------------------------------------------- Brier / AUC
def test_brier_hand_case_without_censoring():
    from tabtune.tasks import brier_score_at

    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.ones(4, bool)
    s = np.array([0.1, 0.4, 0.7, 0.9])
    expected = np.mean([0.1**2, 0.4**2, 0.3**2, 0.1**2])  # T<=2.5: S^2, else (1-S)^2
    assert brier_score_at(t, e, s, 2.5) == pytest.approx(expected)
    assert brier_score_at(t, e, s, 2.5, censoring="none") == pytest.approx(expected)


def test_ipcw_metrics_match_sksurv():
    metrics = pytest.importorskip("sksurv.metrics")
    from sksurv.util import Surv

    from tabtune.tasks import brier_score_at, integrated_brier_score, time_dependent_auc

    rng = np.random.default_rng(2)
    _, t, e = _surv_data(n=180, seed=3, ties=True)
    y = Surv.from_arrays(e, t)
    times = np.quantile(t[e], [0.1, 0.3, 0.5, 0.7])
    S = np.sort(rng.uniform(size=(len(t), len(times))), axis=1)[:, ::-1]
    _, ref_bs = metrics.brier_score(y, y, S, times)
    for k, tk in enumerate(times):
        assert brier_score_at(t, e, S[:, k], tk) == pytest.approx(ref_bs[k], abs=1e-6)
    ref_ibs = metrics.integrated_brier_score(y, y, S, times)
    assert integrated_brier_score(t, e, S, times) == pytest.approx(ref_ibs, abs=1e-6)
    risk = rng.normal(size=len(t))
    ref_auc, _ = metrics.cumulative_dynamic_auc(y, y, risk, times)
    np.testing.assert_allclose(time_dependent_auc(t, e, risk, times), ref_auc, atol=1e-6)
    assert isinstance(time_dependent_auc(t, e, risk, float(times[1])), float)
    # separate training data for the censoring distribution
    _, t2, e2 = _surv_data(n=150, seed=9, ties=True)
    y2 = Surv.from_arrays(e2, t2)
    ref = metrics.integrated_brier_score(y2, y, S, times)
    assert integrated_brier_score(t, e, S, times, survival_train=(t2, e2)) == \
        pytest.approx(ref, abs=1e-6)


def test_ibs_accepts_dataframe_step_curves():
    from tabtune.tasks import integrated_brier_score

    _, t, e = _surv_data(n=100)
    grid = np.array([0.2, 0.5, 1.0])
    df = pd.DataFrame(np.tile([0.9, 0.6, 0.3], (100, 1)), columns=grid)
    arr_ibs = integrated_brier_score(t, e, df.to_numpy(), grid)
    assert integrated_brier_score(t, e, df, grid) == pytest.approx(arr_ibs)


# ----------------------------------------------------------------- reduction
def test_person_period_round_trip():
    from tabtune.tasks import expand_person_period

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    t = np.array([0.5, 1.5, 2.0, 9.0])
    e = np.array([True, False, True, True])
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    rows, labels, subject = expand_person_period(X, t, e, edges)
    # intervals (0,1],(1,2],(2,3]: bins at risk = 1, 2, 2, 3 (time 9 censored at horizon)
    assert len(rows) == 1 + 2 + 2 + 3
    np.testing.assert_array_equal(subject, [0, 1, 1, 2, 2, 3, 3, 3])
    np.testing.assert_array_equal(rows["__interval"], [0, 0, 1, 0, 1, 0, 1, 2])
    np.testing.assert_array_equal(labels, [1, 0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(rows["__interval_mid"].iloc[:3], [0.5, 0.5, 1.5])
    np.testing.assert_array_equal(rows["a"], X.a.to_numpy()[subject])


def test_discrete_time_survival_end_to_end():
    from tabtune.tasks import DiscreteTimeSurvival, concordance_index

    X, t, e = _surv_data()
    m = DiscreteTimeSurvival(LogisticRegression(), n_bins=10).fit(X, t, e)
    b = np.clip(np.searchsorted(m.edges_, t, side="left") - 1, 0, len(m.time_grid_) - 1)
    assert m.n_person_period_rows_ == int((b + 1).sum())
    S = m.predict_survival_function(X)
    assert S.shape == (len(X), len(m.time_grid_))
    assert np.all(np.diff(S.to_numpy(), axis=1) <= 1e-12)
    assert S.to_numpy().min() >= 0 and S.to_numpy().max() <= 1
    risk = m.predict_risk(X)
    assert concordance_index(t, e, risk) > 0.68
    assert m.score(X, t, e) == pytest.approx(concordance_index(t, e, risk))
    assert concordance_index(t, e, m.predict_risk(X, method="expected_time")) > 0.68
    med = m.predict_median(X)
    assert med.shape == (len(X),) and np.all(med > 0)
    H = m.predict_cumulative_hazard(X).to_numpy()
    np.testing.assert_allclose(np.exp(-H), S.to_numpy(), atol=1e-9)


def test_discrete_time_survival_structured_target_and_options():
    from tabtune.tasks import DiscreteTimeSurvival

    X, t, e = _surv_data(n=120)
    a = DiscreteTimeSurvival(LogisticRegression(), n_bins=6).fit(X, t, e)
    b = DiscreteTimeSurvival(LogisticRegression(), n_bins=6).fit(
        X, pd.DataFrame({"time": t, "event": e}))
    np.testing.assert_allclose(a.predict_risk(X), b.predict_risk(X))
    u = DiscreteTimeSurvival(LogisticRegression(), n_bins=5, binning="uniform",
                             max_time=2.0).fit(X, t, e)
    np.testing.assert_allclose(u.edges_, np.linspace(0, 2.0, 6))
    assert clone(u).get_params()["max_time"] == 2.0
    with pytest.raises(ValueError):
        DiscreteTimeSurvival(LogisticRegression(), binning="bogus").fit(X, t, e)


@pytest.mark.integration
def test_discrete_time_survival_with_xrfm():
    from tabtune.tasks import DiscreteTimeSurvival

    X, t, e = _surv_data(n=120, seed=4)
    m = DiscreteTimeSurvival("XRFM", n_bins=5).fit(X, t, e)
    assert m.score(X, t, e) > 0.6
