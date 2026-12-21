"""Tests for the conformal additions: Mondrian, RAPS, CV+/jackknife+, weighted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.calibration

ALPHA = 0.1
SEEDS = range(5)


def _clf_data(n, seed, k=4, flip=0.15):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=n, n_features=6, n_informative=4, n_redundant=0,
                               n_classes=k, n_clusters_per_class=1, flip_y=flip,
                               weights=[0.5, 0.25, 0.15, 0.10][:k], random_state=seed)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), pd.Series(y)


def _split(X, y, sizes, seed):
    idx = np.random.default_rng(seed).permutation(len(X))
    out, start = [], 0
    for s in sizes:
        part = idx[start:start + s]
        out.append((X.iloc[part].reset_index(drop=True), y.iloc[part].reset_index(drop=True)))
        start += s
    return out


def _fitted_lr(X, y):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=500).fit(X, y)


def _reg_data(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X[:, 0] += shift
    noise = np.exp(0.5 * X[:, 0]) * rng.normal(size=n)  # heteroscedastic
    y = 1.5 * X[:, 0] - X[:, 1] + noise
    return pd.DataFrame(X, columns=["a", "b", "c"]), pd.Series(y)


# ------------------------------------------------------------------- Mondrian
def test_mondrian_class_conditional_coverage_per_class():
    from tabtune.uncertainty import MondrianConformalClassifier

    X, y = _clf_data(4000, 0)
    (Xtr, ytr), (Xc, yc), (Xt, yt) = _split(X, y, [1000, 1500, 1500], 0)
    clf = _fitted_lr(Xtr, ytr)
    for method in ("lac", "aps"):
        mcp = MondrianConformalClassifier(clf, method=method, alpha=ALPHA).calibrate(Xc, yc)
        cov = mcp.coverage(Xt, yt)
        assert set(cov["per_stratum"]) == {0, 1, 2, 3}
        for stats in cov["per_stratum"].values():
            assert stats["coverage"] >= 1 - ALPHA - 0.05
        assert mcp.predict_set(Xt).shape == (len(Xt), 4)


def test_mondrian_group_conditional_and_unseen_group():
    from tabtune.uncertainty import MondrianConformalClassifier

    X, y = _clf_data(3000, 1, k=3)
    groups = np.where(X["f5"] > 0.5, "A", "B")
    idx = np.arange(3000)
    tr, cal, te = idx[:800], idx[800:1900], idx[1900:]
    clf = _fitted_lr(X.iloc[tr], y.iloc[tr])
    mcp = MondrianConformalClassifier(clf, alpha=ALPHA, condition="group")
    with pytest.raises(ValueError, match="groups"):
        mcp.calibrate(X.iloc[cal], y.iloc[cal])
    mcp.calibrate(X.iloc[cal], y.iloc[cal], groups=groups[cal])
    cov = mcp.coverage(X.iloc[te], y.iloc[te], groups=groups[te])
    for stats in cov["per_stratum"].values():
        assert stats["coverage"] >= 1 - ALPHA - 0.05
    sets = mcp.predict_set(X.iloc[te[:5]], groups=["Z"] * 5)  # unseen -> marginal
    assert sets.shape == (5, 3)


# ----------------------------------------------------------------------- RAPS
@pytest.mark.parametrize("randomized", [False, True])
def test_raps_coverage_near_nominal(randomized):
    from tabtune.uncertainty import RAPSClassifier

    covs = []
    for seed in SEEDS:
        X, y = _clf_data(3000, seed)
        (Xtr, ytr), (Xc, yc), (Xt, yt) = _split(X, y, [1000, 1000, 1000], seed)
        raps = RAPSClassifier(_fitted_lr(Xtr, ytr), alpha=ALPHA, randomized=randomized,
                              random_state=seed).calibrate(Xc, yc)
        covs.append(raps.coverage(Xt, yt)["coverage"])
        assert raps.k_reg_ >= 0 and raps.lam_ >= 0
    assert abs(np.mean(covs) - (1 - ALPHA)) <= 0.03


def test_raps_penalty_shrinks_sets():
    from tabtune.uncertainty import RAPSClassifier

    X, y = _clf_data(3000, 3, flip=0.4)
    (Xtr, ytr), (Xc, yc), (Xt, yt) = _split(X, y, [1000, 1000, 1000], 3)
    clf = _fitted_lr(Xtr, ytr)
    loose = RAPSClassifier(clf, alpha=ALPHA, k_reg=0, lam=0.0).calibrate(Xc, yc)
    tight = RAPSClassifier(clf, alpha=ALPHA, k_reg=1, lam=0.5).calibrate(Xc, yc)
    assert tight.set_sizes(Xt).std() <= loose.set_sizes(Xt).std() + 1e-9
    assert tight.coverage(Xt, yt)["coverage"] >= 1 - ALPHA - 0.05


def test_raps_small_tuning_split_does_not_warn_per_lambda(caplog):
    import logging

    from tabtune.uncertainty import RAPSClassifier

    X, y = _clf_data(600, 1)
    (Xtr, ytr), (Xc, yc) = _split(X, y, [400, 45], 1)
    with caplog.at_level(logging.INFO, logger="tabtune"):
        raps = RAPSClassifier(_fitted_lr(Xtr, ytr), alpha=ALPHA, random_state=0).calibrate(Xc, yc)
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not warnings, [r.getMessage() for r in warnings]
    assert raps.lam_ == 0.0 and any("too few to tune lambda" in r.getMessage() for r in caplog.records)


def test_raps_requires_calibration():
    from tabtune.uncertainty import RAPSClassifier

    X, y = _clf_data(200, 0)
    with pytest.raises(RuntimeError):
        RAPSClassifier(_fitted_lr(X, y)).predict_set(X)


# --------------------------------------------------------------- CV+ / J+
def test_cv_plus_coverage_near_nominal():
    from sklearn.linear_model import LinearRegression

    from tabtune.uncertainty import CVPlusRegressor

    covs = []
    for seed in SEEDS:
        X, y = _reg_data(2000, seed)
        (Xtr, ytr), (Xt, yt) = _split(X, y, [1000, 1000], seed)
        cvp = CVPlusRegressor(LinearRegression(), n_folds=5, alpha=ALPHA,
                              random_state=seed).fit(Xtr, ytr)
        covs.append(cvp.coverage(Xt, yt)["coverage"])
    assert abs(np.mean(covs) - (1 - ALPHA)) <= 0.03


def test_jackknife_plus_with_factory_and_adapter():
    from sklearn.linear_model import LinearRegression

    from tabtune.adapters import as_adapter
    from tabtune.uncertainty import JackknifePlusRegressor

    X, y = _reg_data(400, 7)
    Xtr, ytr, Xt, yt = X.iloc[:150], y.iloc[:150], X.iloc[150:], y.iloc[150:]
    jp = JackknifePlusRegressor(LinearRegression, alpha=ALPHA).fit(Xtr, ytr)
    assert len(jp.fold_models_) == 150
    lo, hi = jp.predict_interval(Xt)
    assert np.all(hi >= lo)
    assert jp.coverage(Xt, yt)["coverage"] >= 0.8
    jp2 = JackknifePlusRegressor(as_adapter(LinearRegression()), alpha=ALPHA).fit(Xtr, ytr)
    np.testing.assert_allclose(jp2.predict_interval(Xt)[1], hi)
    with pytest.raises(ValueError, match="max_n"):
        JackknifePlusRegressor(LinearRegression(), max_n=10).fit(Xtr, ytr)


# ---------------------------------------------------------------- weighted
def test_weighted_conformal_restores_coverage_under_shift():
    from sklearn.linear_model import LinearRegression

    from tabtune.uncertainty import ConformalRegressor, WeightedConformalRegressor

    w_covs, s_covs = [], []
    for seed in SEEDS:
        Xtr, ytr = _reg_data(1000, seed)
        Xc, yc = _reg_data(1000, seed + 100)
        Xt, yt = _reg_data(1000, seed + 200, shift=1.0)
        model = LinearRegression().fit(Xtr, ytr)
        wc = WeightedConformalRegressor(model, alpha=ALPHA).calibrate(Xc, yc)
        w_covs.append(wc.coverage(Xt, yt)["coverage"])
        assert wc.effective_sample_size_ < len(Xc)
        s_covs.append(ConformalRegressor(model, alpha=ALPHA).calibrate(Xc, yc)
                      .coverage(Xt, yt)["coverage"])
    assert abs(np.mean(w_covs) - (1 - ALPHA)) <= 0.03
    assert np.mean(s_covs) < np.mean(w_covs)  # unweighted under-covers under shift


def test_weighted_conformal_no_shift_matches_nominal():
    from sklearn.linear_model import LinearRegression

    from tabtune.uncertainty import WeightedConformalRegressor

    Xtr, ytr = _reg_data(800, 1)
    Xc, yc = _reg_data(800, 2)
    Xt, yt = _reg_data(800, 3)
    wc = WeightedConformalRegressor(LinearRegression().fit(Xtr, ytr), alpha=ALPHA)
    wc.calibrate(Xc, yc).fit_shift(Xt)
    w = wc.likelihood_ratio(Xt)
    assert 0.5 < np.median(w) < 2.0
    assert abs(wc.coverage(Xt, yt)["coverage"] - 0.9) < 0.05
