"""Tests for the 0.2.5 uncertainty additions and fixes.

Every new option is off by default; each test below exercises one option on a small
synthetic problem with fixed seeds, or pins a bug fix with a case that failed before it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from tabtune.uncertainty import (
    ConformalClassifier,
    ConformalRegressor,
    CVPlusRegressor,
    MondrianConformalClassifier,
    OnlineConformal,
    RAPSClassifier,
    Recalibrator,
    SelectiveClassifier,
    WeightedConformalRegressor,
    uncertainty_report,
)
from tabtune.uncertainty import metrics as M

pytestmark = pytest.mark.unit


class _Lookup:
    """Stand-in classifier: returns stored probabilities for the frame's index."""

    def __init__(self, P: np.ndarray) -> None:
        self.P = np.asarray(P, dtype=float)
        self.classes_ = np.arange(self.P.shape[1])

    def predict_proba(self, X):
        return self.P[np.asarray(X.index)]


class _GaussQuantiles:
    """Stand-in regressor with exact Gaussian quantiles, mean ``x0``, sd ``0.5 + |x1|``."""

    def predict(self, X):
        return np.asarray(X)[:, 0]

    def predict_quantiles(self, X, quantiles=None):
        from scipy.stats import norm

        A = np.asarray(X)
        mu, sd = A[:, 0], 0.5 + np.abs(A[:, 1])
        return {float(q): mu + sd * norm.ppf(q) for q in quantiles}


def _hetero(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = X[:, 0] + (0.5 + np.abs(X[:, 1])) * rng.normal(size=n)
    return X, y


def _frame(n):
    return pd.DataFrame(index=range(n))


# ------------------------------------------------------------------ bug fixes


def test_lac_includes_labels_tied_with_the_threshold():
    """Probabilities with few distinct values: 1 - (1 - p) != p rounding used to drop the
    tied true label and coverage fell to 0 (pre-fix)."""
    p = 61 / 300  # a double with 1 - (1 - p) > p
    assert 1 - (1 - p) != p
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)
    ptrue = np.where(rng.random(n) < 0.95, p, 0.05)
    P = np.zeros((n, 2))
    P[np.arange(n), y] = ptrue
    P[np.arange(n), 1 - y] = 1 - ptrue
    X = _frame(n)
    cp = ConformalClassifier(_Lookup(P), "lac", 0.1).calibrate(X.iloc[:2000], y[:2000])
    assert cp.coverage(X.iloc[2000:], y[2000:])["coverage"] >= 0.9


def test_raps_deterministic_includes_labels_tied_with_the_threshold():
    """Calibration score and set rule now use the same arithmetic (cum + penalty)."""
    rng = np.random.default_rng(1)
    n, K = 3000, 4
    base = np.array([0.4, 0.3, 0.2, 0.1])
    P = np.tile(base, (n, 1))
    y = rng.choice(K, size=n, p=base)
    X = _frame(n)
    raps = RAPSClassifier(_Lookup(P), 0.1, k_reg=1, lam=0.01).calibrate(X.iloc[:1500], y[:1500])
    sets = raps.predict_set(X.iloc[1500:])
    cov = sets[np.arange(1500), y[1500:]].mean()
    assert cov >= 0.88
    # the calibration point achieving q_hat must be inside its own set
    s = raps._true_scores(P[:1500], y[:1500], 1, 0.01, None)
    k = np.argmin(np.abs(s - raps.q_hat_))
    assert raps._sets(P[[k]], raps.q_hat_, 1, 0.01, False)[0, y[k]]


def test_weighted_conformal_accepts_missing_values():
    X, y = make_regression(600, 4, noise=5.0, random_state=0)
    X = pd.DataFrame(X, columns=list("abcd"))
    X.loc[::7, "a"] = np.nan
    model = LinearRegression().fit(X.iloc[:200].fillna(0), y[:200])

    class Filled:
        def predict(self, Z):
            return model.predict(Z.fillna(0))

    wc = WeightedConformalRegressor(Filled(), 0.1).calibrate(X.iloc[200:400], y[200:400])
    lo, hi = wc.predict_interval(X.iloc[400:])
    assert np.all(np.isfinite(lo)) and np.all(hi >= lo)


def test_conformal_regressor_absolute_and_cqr_unchanged_by_refactor():
    X, y = _hetero(1500, 2)
    for method in ("absolute", "cqr"):
        cp = ConformalRegressor(_GaussQuantiles(), method, 0.1).calibrate(X[:700], y[:700])
        lo, hi = cp.predict_interval(X[700:])
        if method == "absolute":
            ref = X[700:, 0]
            np.testing.assert_array_equal(lo, ref - cp.q_hat_)
            np.testing.assert_array_equal(hi, ref + cp.q_hat_)
        else:
            b = _GaussQuantiles().predict_quantiles(X[700:], [0.05, 0.95])
            np.testing.assert_array_equal(lo, b[0.05] - cp.q_hat_)
            np.testing.assert_array_equal(hi, b[0.95] + cp.q_hat_)


def test_aps_binary_degenerates_to_full_sets_when_error_exceeds_alpha():
    """Documented behaviour (not a bug): deterministic APS on a binary task whose error
    rate is above alpha returns both labels for every row."""
    rng = np.random.default_rng(3)
    n = 2000
    p1 = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    X = _frame(n)
    cp = ConformalClassifier(_Lookup(P), "aps", 0.1).calibrate(X.iloc[:1000], y[:1000])
    assert cp.set_sizes(X.iloc[1000:]).mean() == pytest.approx(2.0)


# ------------------------------------------------------------------ Mondrian with user-supplied difficulty


def test_mondrian_difficulty_classifier_covers_every_bin():
    rng = np.random.default_rng(0)
    n = 6000
    p1 = rng.uniform(0, 1, n)
    y = (rng.random(n) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    X = _frame(n)
    d = -np.abs(p1 - 0.5)  # a caller-supplied difficulty score
    mcp = MondrianConformalClassifier(_Lookup(P), "lac", 0.1, condition="difficulty", n_bins=4)
    mcp.calibrate(X.iloc[:3000], y[:3000], difficulty=d[:3000])
    res = mcp.coverage(X.iloc[3000:], y[3000:], difficulty=d[3000:])
    assert len(res["per_stratum"]) == 4
    assert min(v["coverage"] for v in res["per_stratum"].values()) >= 0.86
    assert mcp.predict_set(X.iloc[3000:], difficulty=d[3000:]).shape == (3000, 2)


def test_mondrian_difficulty_requires_a_difficulty_array_and_logs_notice(caplog):
    import logging

    rng = np.random.default_rng(1)
    p1 = rng.uniform(0, 1, 400)
    y = (rng.random(400) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    mcp = MondrianConformalClassifier(_Lookup(P), "lac", 0.1, condition="difficulty")
    with pytest.raises(ValueError, match="difficulty="):
        mcp.calibrate(_frame(400), y)
    with pytest.raises(TypeError):
        MondrianConformalClassifier(_Lookup(P), condition="difficulty", difficulty="entropy")
    with caplog.at_level(logging.INFO):
        mcp.calibrate(_frame(400), y, difficulty=rng.random(400))
    assert any("[uncertainty] experimental: MondrianConformalClassifier" in r.getMessage()
               for r in caplog.records)


# ------------------------------------------------------------------ extra calibrators


def _distorted(n, seed, power, k=3):
    X, y = make_classification(n, 8, n_informative=5, n_classes=k, n_clusters_per_class=1,
                               flip_y=0.1, random_state=seed)
    lr = LogisticRegression(max_iter=1000).fit(X[: n // 3], y[: n // 3])

    class Sharp:
        classes_ = lr.classes_

        def predict_proba(self, Z):
            p = lr.predict_proba(Z) ** power
            return p / p.sum(1, keepdims=True)

    return Sharp(), X[n // 3:], y[n // 3:]


@pytest.mark.parametrize("method", ["vector", "beta", "quadratic"])
def test_new_calibrators_fix_overconfidence(method):
    k = 3 if method == "vector" else 2
    model, X, y = _distorted(3000, 0, 3.0, k=k)
    h = len(y) // 2
    rc = Recalibrator(model, method).fit(X[:h], y[:h])
    P0, P1 = model.predict_proba(X[h:]), rc.predict_proba(X[h:])
    nll = lambda P: -np.mean(np.log(np.clip(P[np.arange(len(P)), y[h:]], 1e-12, 1)))  # noqa: E731
    assert nll(P1) < nll(P0)
    np.testing.assert_allclose(P1.sum(1), 1.0)


@pytest.mark.parametrize("method", ["venn_abers", "auto"])
def test_rejected_calibrators_are_not_available(method):
    model, X, y = _distorted(300, 0, 2.0, k=2)
    with pytest.raises(ValueError):
        Recalibrator(model, method)


def test_extra_calibrators_log_an_experimental_notice(caplog):
    import logging

    model, X, y = _distorted(600, 0, 2.0, k=2)
    with caplog.at_level(logging.INFO):
        Recalibrator(model, "beta").fit(X, y)
    assert any("[uncertainty] experimental: Recalibrator(method='beta')" in r.getMessage()
               for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        Recalibrator(model).fit(X, y)
    assert not any("experimental" in r.getMessage() for r in caplog.records)


def test_binary_only_calibrators_reject_multiclass():
    model, X, y = _distorted(900, 1, 2.0, k=3)
    with pytest.raises(ValueError, match="binary-only"):
        Recalibrator(model, "beta").fit(X, y)


def test_default_recalibrator_is_unchanged():
    model, X, y = _distorted(1500, 3, 2.0, k=3)
    a = Recalibrator(model).fit(X[:500], y[:500])
    from tabtune.uncertainty._scaling import apply_temperature, fit_temperature

    T, _ = fit_temperature(model.predict_proba(X[:500]), y[:500])
    np.testing.assert_array_equal(a.predict_proba(X[500:]),
                                  apply_temperature(model.predict_proba(X[500:]), T))


# ------------------------------------------------------------------ online conformal


def test_aci_tracks_nominal_coverage_under_drift_where_split_drifts():
    rng = np.random.default_rng(0)
    n_cal, n = 1000, 4000
    X = np.column_stack([np.zeros(n_cal + n), np.r_[np.zeros(n_cal), np.linspace(0, 3, n)]])
    noise = 0.5 + X[:, 1]  # spread grows along the stream
    y = rng.normal(0, noise)

    class Zero:
        def predict(self, Z):
            return np.zeros(len(Z))

    split = ConformalRegressor(Zero(), "absolute", 0.1).calibrate(X[:n_cal], y[:n_cal])
    split_cov = split.coverage(X[n_cal:], y[n_cal:])["coverage"]
    for method in ("aci", "qt"):
        oc = OnlineConformal(ConformalRegressor(Zero(), "absolute", 0.1), method=method,
                             gamma=0.01, lr=0.05).calibrate(X[:n_cal], y[:n_cal])
        out = oc.run(X[n_cal:], y[n_cal:])
        assert abs(out["covered"].mean() - 0.9) < 0.02
        assert out["covered"][-1000:].mean() > 0.85
    assert split_cov < 0.7


def test_online_conformal_classifier_sets_and_window():
    rng = np.random.default_rng(2)
    n = 3000
    p1 = rng.uniform(0, 1, n)
    y = (rng.random(n) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    X = _frame(n)
    oc = OnlineConformal(ConformalClassifier(_Lookup(P), "lac", 0.1), window=300)
    out = oc.calibrate(X.iloc[:1000], y[:1000]).run(X.iloc[1000:], y[1000:])
    assert out["sets"].shape == (2000, 2)
    np.testing.assert_array_equal(out["covered"], out["sets"][np.arange(2000), y[1000:]])
    assert abs(out["covered"].mean() - 0.9) < 0.03
    with pytest.raises(ValueError):
        OnlineConformal(ConformalClassifier(_Lookup(P), "aps", randomized=True))
    with pytest.raises(ValueError):
        OnlineConformal(ConformalClassifier(_Lookup(P)), method="pid")


# ------------------------------------------------------------------ selective prediction


def test_ltt_selective_risk_bound_holds_over_resplits():
    rng = np.random.default_rng(0)
    n = 6000
    p1 = rng.uniform(0, 1, n)
    y = (rng.random(n) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    X = _frame(n)
    eps = 0.1
    # population selective risk at threshold t is known here: E[min(p1, 1 - p1) | max >= t]
    viol = 0
    for r in range(40):
        perm = np.random.default_rng(r).permutation(n)
        cal = perm[:500]
        sc = SelectiveClassifier(_Lookup(P), eps, 0.1).calibrate(X.iloc[cal], y[cal])
        conf = np.maximum(p1, 1 - p1)
        acc = conf >= sc.threshold_
        if acc.any():
            viol += (1 - conf[acc]).mean() > eps
    assert viol / 40 <= 0.1


def test_selective_rejected_options_and_notice(caplog):
    import logging

    P = np.full((300, 2), 0.5)
    with pytest.raises(TypeError):
        SelectiveClassifier(_Lookup(P), 0.1, method="naive")
    with pytest.raises(TypeError):
        SelectiveClassifier(_Lookup(P), 0.1, score="margin")
    y = np.random.default_rng(0).integers(0, 2, 300)
    with caplog.at_level(logging.INFO):
        SelectiveClassifier(_Lookup(P), 0.1).calibrate(_frame(300), y)
    assert any("[uncertainty] experimental: SelectiveClassifier" in r.getMessage()
               for r in caplog.records)


def test_selective_abstains_on_everything_when_the_risk_is_unattainable():
    rng = np.random.default_rng(1)
    P = np.full((300, 2), 0.5)
    y = rng.integers(0, 2, 300)
    sc = SelectiveClassifier(_Lookup(P), 0.01, 0.1).calibrate(_frame(300), y)
    assert sc.threshold_ == np.inf
    assert sc.evaluate(_frame(300), y)["coverage"] == 0.0
    with pytest.raises(ValueError):
        SelectiveClassifier(_Lookup(P), 0.0)


def test_selective_label_free_start_survives_an_early_error():
    # 1,000 calibration rows; the 20 most confident include 2 errors, then every 12th row
    # is wrong (8%). Starting at the zero-error count (11 rows at risk 0.2) stops at once;
    # the default start (5% = 50 rows) gets past the early errors.
    n = 1000
    conf = np.linspace(0.99, 0.6, n)
    y = np.zeros(n, dtype=int)
    wrong = np.zeros(n, dtype=bool)
    wrong[[0, 3]] = True
    wrong[20::12] = True
    pred = np.where(wrong, 1, 0)
    P = np.where(pred[:, None] == np.arange(2)[None, :], conf[:, None], 1 - conf[:, None])
    X = _frame(n)
    early = SelectiveClassifier(_Lookup(P), 0.2, 0.1, min_accepted=1).calibrate(X, y)
    default = SelectiveClassifier(_Lookup(P), 0.2, 0.1).calibrate(X, y)
    assert early.threshold_ == np.inf
    assert default.cal_coverage_ > 0.5
    for bad in (0, 1.5, -0.1, True):
        with pytest.raises(ValueError):
            SelectiveClassifier(_Lookup(P), 0.2, min_accepted=bad)


# ------------------------------------------------------------------ CV+ batched fit


def test_cv_plus_batched_fit_equals_fit_then_predict():
    X, y = make_regression(400, 5, noise=10.0, random_state=0)
    a = CVPlusRegressor(Ridge(), alpha=0.1).fit(X[:250], y[:250]).predict_interval(X[250:])
    b = CVPlusRegressor(Ridge(), alpha=0.1).fit_predict_interval(X[:250], y[:250], X[250:])
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1])
    with pytest.raises(TypeError):
        CVPlusRegressor(Ridge(), aggregation="full")


# ------------------------------------------------------------------ extended metrics / report


def test_augrc_and_aurc_match_brute_force():
    rng = np.random.default_rng(0)
    conf = rng.random(50)
    correct = (rng.random(50) < conf).astype(float)
    order = np.argsort(-conf)
    e = 1 - correct[order]
    gr = [e[:k].sum() / 50 for k in range(1, 51)]
    sr = [e[:k].mean() for k in range(1, 51)]
    assert M.augrc(conf, correct) == pytest.approx(np.mean(gr))
    assert M.aurc(conf, correct) == pytest.approx(np.mean(sr))
    assert M.augrc_rows(conf, correct).sum() == pytest.approx(M.augrc(conf, correct))


def test_classwise_ece_and_smooth_ece_reference_values():
    rng = np.random.default_rng(0)
    f = rng.random(20000)
    y = (rng.random(20000) < f).astype(float)
    assert M.smooth_ece(f, y) < 0.02
    g = np.clip(f + 0.15, 0, 1)  # shifted: miscalibrated by about 0.15 where not clipped
    assert 0.09 < M.smooth_ece(g, y) < 0.16
    P = np.column_stack([1 - f, f])
    yi = y.astype(int)
    assert M.classwise_ece(P, yi) < 0.02
    assert M.spiegelhalter_z(f, y) == pytest.approx(0.0, abs=3.0)


def test_calibration_refinement_split():
    model, X, y = _distorted(3000, 4, 3.0, k=3)
    P = model.predict_proba(X)
    split = M.calibration_refinement(P, y)
    assert split["calibration_loss"] > 0.01
    assert split["log_loss"] == pytest.approx(split["refinement_loss"] + split["calibration_loss"])


def test_regression_metrics():
    from scipy.stats import norm

    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    levels = np.linspace(0.01, 0.99, 99)
    Q = np.tile(norm.ppf(levels), (5000, 1))
    assert M.pit_ks(M.pit_values(Q, levels, y)) < 0.03
    assert M.pit_ks(M.pit_values(Q * 0.5, levels, y)) > 0.1
    qs = M.quantile_score(Q, levels, y)
    assert qs == pytest.approx(1 / np.sqrt(np.pi), rel=0.08)  # CRPS of N(0,1) vs itself
    lo, hi = -np.ones(3), np.ones(3)
    assert M.interval_score(lo, hi, np.array([0.0, 2.0, -3.0]), 0.1) == pytest.approx(
        (2 + (2 + 20) + (2 + 40)) / 3)



def test_quantile_score_is_the_uniform_crps_of_the_time_series_module():
    from tabtune.TimeSeries.probabilistic import crps_from_quantiles

    rng = np.random.default_rng(3)
    levels = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    Q = np.sort(rng.normal(size=(200, 5)), axis=1)
    y = rng.normal(size=200)
    tau = levels[None, :]
    d = y[:, None] - Q
    inline = 2.0 * np.mean(np.maximum(tau * d, (tau - 1.0) * d))
    assert M.quantile_score(Q, levels, y) == pytest.approx(inline, rel=1e-12)
    assert M.quantile_score(Q, levels, y) == crps_from_quantiles(y, Q, levels,
                                                                 weighting="uniform")


def test_quantile_cdf_interpolates_and_clips():
    Q = np.array([[0.0, 1.0, 2.0]])
    levels = np.array([0.25, 0.5, 0.75])
    assert M.quantile_cdf(Q, levels, np.array([1.5]))[0] == pytest.approx(0.625)
    assert M.quantile_cdf(Q, levels, np.array([-5.0]))[0] == 0.0
    assert M.quantile_cdf(Q, levels, np.array([-1.0]), clip=False)[0] == pytest.approx(0.0)


def test_binned_smooth_ece_matches_the_unbinned_kernel():
    rng = np.random.default_rng(4)
    f = rng.uniform(0.3, 1.0, 800)
    y = (rng.random(800) < np.clip(f - 0.1, 0, 1)).astype(float)

    def unbinned(sigma):
        t = (np.arange(512) + 0.5) / 512
        d = t[:, None]
        k = (np.exp(-0.5 * ((d - f) / sigma) ** 2) + np.exp(-0.5 * ((d + f) / sigma) ** 2)
             + np.exp(-0.5 * ((d - 2.0 + f) / sigma) ** 2)) / (sigma * np.sqrt(2 * np.pi))
        return np.mean(np.abs((k * (y - f)).sum(axis=1) / len(f)))

    lo, hi = 1e-4, 1.0
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if unbinned(mid) > mid else (lo, mid)
    assert M.smooth_ece(f, y) == pytest.approx(unbinned(hi), abs=2e-3)


def test_online_conformal_logs_an_experimental_notice(caplog):
    import logging

    rng = np.random.default_rng(5)
    p1 = rng.uniform(0, 1, 600)
    y = (rng.random(600) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    oc = OnlineConformal(ConformalClassifier(_Lookup(P), "lac", 0.1))
    oc.calibrate(_frame(600).iloc[:300], y[:300])
    with caplog.at_level(logging.INFO):
        oc.run(_frame(600).iloc[300:], y[300:])
    assert any("[uncertainty] experimental: OnlineConformal(method='aci')" in r.getMessage()
               for r in caplog.records)


def test_rejected_uncertainty_classes_are_gone():
    import tabtune.uncertainty as U

    for name in ("FullConformalClassifier", "LabelShiftAdapter", "MondrianConformalRegressor",
                 "difficulty_score"):
        assert not hasattr(U, name)
    with pytest.raises(TypeError):
        ConformalRegressor(_GaussQuantiles(), "absolute", quantile_levels=[0.1, 0.9])
    with pytest.raises(ValueError):
        ConformalRegressor(_GaussQuantiles(), "dcp")

def test_uncertainty_report_extended_block_is_opt_in():
    rng = np.random.default_rng(0)
    n = 1200
    p1 = rng.uniform(0, 1, n)
    y = (rng.random(n) < p1).astype(int)
    P = np.column_stack([1 - p1, p1])
    X = _frame(n)
    base = uncertainty_report(_Lookup(P), X.iloc[600:], y[600:], X_cal=X.iloc[:600],
                              y_cal=y[:600])
    ext = uncertainty_report(_Lookup(P), X.iloc[600:], y[600:], X_cal=X.iloc[:600],
                             y_cal=y[:600], extended=True)
    assert set(base) == {"ece", "mce", "brier", "coverage", "avg_set_size", "sscs", "alpha"}
    assert {"log_loss", "refinement_loss", "calibration_loss", "smooth_ece", "classwise_ece",
            "aurc", "augrc", "spiegelhalter_z"} <= set(ext)
    for k in base:
        assert ext[k] == base[k]
    Xr, yr = _hetero(800, 0)
    reg = uncertainty_report(_GaussQuantiles(), Xr[400:], yr[400:], X_cal=Xr[:400],
                             y_cal=yr[:400], extended=True)
    assert reg["pit_ks"] < 0.1 and np.isfinite(reg["quantile_score"])
    assert np.isfinite(reg["interval_score"])


# ------------------------------------------------------------------ further checks


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_mondrian_min_stratum_size_falls_back_to_marginal(method):
    rng = np.random.default_rng(0)
    n = 1000
    P = rng.dirichlet(np.ones(3), n)
    y = np.array([rng.choice(3, p=p) for p in P])
    y[:5] = 2  # make sure class 2 exists
    keep = (y != 2) | (np.arange(n) < 5)  # class 2 has only 5 calibration rows
    X = _frame(n)
    idx = np.flatnonzero(keep)
    m = MondrianConformalClassifier(_Lookup(P), method, 0.1, min_stratum_size=20)
    m.calibrate(X.iloc[idx], y[idx])
    assert m.q_hat_by_stratum_[2] == m.q_hat_
    m0 = MondrianConformalClassifier(_Lookup(P), method, 0.1)
    m0.calibrate(X.iloc[idx], y[idx])
    assert m0.q_hat_by_stratum_[2] == np.inf


def test_conformal_quantile_index_on_many_sizes():
    """k = ceil((n + 1)(1 - alpha)) for every n up to 400 (exact rational check)."""
    import math
    from fractions import Fraction

    from tabtune.uncertainty.conformal import _conformal_quantile

    for alpha in (0.1, 0.05, 0.2):
        for n in range(1, 401):
            k = math.ceil((n + 1) * (1 - Fraction(alpha).limit_denominator(100)))
            q = _conformal_quantile(np.arange(1, n + 1, dtype=float), alpha)
            assert q == (np.inf if k > n else float(k))


def test_randomized_aps_and_raps_cover_on_average():
    covs = {"aps": [], "raps": []}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 3000
        P = rng.dirichlet(np.ones(4) * 0.7, n)
        y = np.array([rng.choice(4, p=p) for p in P])
        X = _frame(n)
        a = ConformalClassifier(_Lookup(P), "aps", 0.1, randomized=True, random_state=seed)
        covs["aps"].append(a.calibrate(X.iloc[:1000], y[:1000]).coverage(X.iloc[1000:], y[1000:])["coverage"])
        r = RAPSClassifier(_Lookup(P), 0.1, randomized=True, random_state=seed)
        covs["raps"].append(r.calibrate(X.iloc[:1000], y[:1000]).coverage(X.iloc[1000:], y[1000:])["coverage"])
    assert np.mean(covs["aps"]) >= 0.89 and np.mean(covs["raps"]) >= 0.89
