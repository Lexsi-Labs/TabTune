"""Tests for the context selection side of tabtune.scale: the forced budget of the
retrieval warm-up, absent-class smoothing of retrieved contexts, the experimental
label-aware retrieval space, and the experimental class-balanced coreset."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg

pytestmark = pytest.mark.scale


@pytest.fixture(scope="module")
def data():
    X, y = make_clf(n=600, d=5, k=3, seed=0)
    return X.iloc[:500], y.iloc[:500], X.iloc[500:], y.iloc[500:]


def _retr(**kw):
    from tabtune.scale import RetrievalContext

    args = dict(base=knn_clf(), k=50, group_size=8, max_context=60)
    args.update(kw)
    return RetrievalContext(**args)


def _experimental_lines(caplog):
    return [r.getMessage() for r in caplog.records if "[scale] experimental:" in r.getMessage()]


def test_retrieval_options_off_are_the_defaults(data, caplog):
    Xtr, ytr, Xte, _ = data
    with caplog.at_level(logging.INFO):
        r = _retr().fit_context(Xtr, ytr)
    assert not _experimental_lines(caplog)
    assert r.weights_ is None
    same = _retr(feature_weights=None).fit_context(Xtr, ytr)
    np.testing.assert_array_equal(r.predict_proba(Xte), same.predict_proba(Xte))
    np.testing.assert_array_equal(r.neighbors(Xte), same.neighbors(Xte))


def test_retrieval_smoothing_is_off_with_zero_pseudocount_and_only_touches_absent(data):
    Xtr, ytr, Xte, _ = data
    sm = _retr(k=10, group_size=1, max_context=10).fit_context(Xtr, ytr)
    raw = _retr(k=10, group_size=1, max_context=10, absent_class_pseudocount=0.0
                ).fit_context(Xtr, ytr)
    ps, pr = sm.predict_proba(Xte), raw.predict_proba(Xte)
    nb = raw.neighbors(Xte)
    absent = np.array([[k not in set(ytr.iloc[row]) for k in range(3)] for row in nb])
    assert absent.any()                                 # some 10-row contexts lack a class
    assert (pr[absent] == 0).all() and (ps[absent] > 0).all()
    np.testing.assert_allclose(ps.sum(axis=1), 1.0)
    full = ~absent.any(axis=1)                          # all classes retrieved: unchanged
    np.testing.assert_array_equal(ps[full], pr[full])


def test_retrieval_warm_up_respects_forced_budget(data):
    from tabtune.adapters import as_adapter

    Xtr, ytr, Xte, _ = data
    seen = []

    class Spy(type(as_adapter(knn_clf()))):
        def fit_context(self, X, y):
            seen.append(len(X))
            return super().fit_context(X, y)

        def spawn(self):
            return self

    spy = Spy(knn_clf(), task_type="classification")
    _retr(base=spy, max_context=60).fit_context(Xtr, ytr).predict_proba(Xte)
    assert max(seen) <= 60 and seen[0] == 60  # the warm-up no longer gets all 500 rows


def test_label_feature_weights_find_the_informative_feature(caplog):
    from tabtune.scale import RetrievalContext
    from tabtune.scale.retrieval import _feature_columns, label_feature_weights

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(800, 4)), columns=list("abcd"))
    X["flag"] = rng.random(800) < 0.4  # bool columns are one-hot encoded by FeatureSpace
    y = pd.Series((X["a"] > 0).astype(int) + 2 * X["flag"].astype(int))
    r = RetrievalContext(base=knn_clf(), k=40, max_context=80, feature_weights="importance")
    with caplog.at_level(logging.INFO):
        r.fit_context(X.iloc[:600], y.iloc[:600])
    lines = _experimental_lines(caplog)
    assert len(lines) == 1 and "feature_weights='importance'" in lines[0]
    w = r.weights_
    groups = _feature_columns(r.feature_space_)
    assert w.shape == (6,) and [len(g) for g in groups] == [1, 1, 1, 1, 2]
    assert w[0] > 3 * max(w[1:4]) and w[4] == w[5] > 3 * max(w[1:4])
    assert w.min() >= 0.1 - 1e-9 and r.weight_seconds_ > 0
    plain = RetrievalContext(base=knn_clf(), k=40, max_context=80).fit_context(X.iloc[:600], y.iloc[:600])
    acc = lambda m: (m.predict(X.iloc[600:]) == y.iloc[600:].to_numpy()).mean()  # noqa: E731
    assert acc(r) >= acc(plain)
    assert r.last_stats_["weight_seconds"] > 0
    Xr, yr = make_reg(n=300)
    wr = label_feature_weights(Xr.to_numpy(), yr.to_numpy(), [np.array([j]) for j in range(5)],
                               "regression")
    assert int(np.argmax(wr)) == 0
    explicit = RetrievalContext(base=knn_clf(), k=40, feature_weights=np.ones(6))
    explicit.fit_context(X.iloc[:600], y.iloc[:600])
    with pytest.raises(ValueError):
        RetrievalContext(base=knn_clf(), k=40, feature_weights=np.ones(3)).fit_context(
            X.iloc[:600], y.iloc[:600])
    for bad in ("nope", "mutual_info"):
        with pytest.raises(ValueError):
            RetrievalContext(base=knn_clf(), k=40, feature_weights=bad).fit_context(
                X.iloc[:600], y.iloc[:600])


def test_class_balanced_coreset_and_prior_correction(caplog):
    from tabtune.scale import ContextDistiller, select_coreset
    from tabtune.scale.coreset import _balanced_alloc

    counts = np.array([15682, 18, 60, 3102, 1130, 2, 6])
    full = _balanced_alloc(counts, 1000, 1.0)
    assert full.sum() == 1000 and (full <= counts).all()
    assert full[[1, 2, 5, 6]].tolist() == [18, 60, 2, 6] and np.ptp(full[[0, 3, 4]]) <= 1
    half = _balanced_alloc(counts, 1000, 0.5)
    assert half.sum() == 1000 and half[0] > half[3] > half[4] and half[0] < 784
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(2000, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + 0.5 * rng.normal(size=2000) > 1.3).astype(int))  # ~12% positives
    prop = select_coreset(X, y, 200, "stratified")
    np.testing.assert_array_equal(prop, select_coreset(X, y, 200, "stratified", class_balance=0.0))
    for method in ("stratified", "kmeans"):
        idx = select_coreset(X, y, 200, method, class_balance=1.0)
        assert len(np.unique(idx)) == 200 and y.iloc[idx].sum() == 100
    with pytest.raises(ValueError):
        select_coreset(X, y, 200, "stratified", class_balance=2.0)
    Xq = X.iloc[:300]
    with caplog.at_level(logging.INFO):
        default = ContextDistiller(base=knn_clf(15), size=200, method="stratified").fit_context(X, y)
    assert not _experimental_lines(caplog)
    np.testing.assert_array_equal(default.coreset_indices_, prop)
    raw = ContextDistiller(base=knn_clf(15), size=200, method="stratified",
                           class_balance=1.0).fit_context(X, y)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        cor = ContextDistiller(base=knn_clf(15), size=200, method="stratified", class_balance=1.0,
                               prior_correction=True).fit_context(X, y)
    assert len(_experimental_lines(caplog)) == 1
    np.testing.assert_array_equal(raw.coreset_indices_, cor.coreset_indices_)
    p_raw, p_cor = raw.predict_proba(Xq), cor.predict_proba(Xq)
    np.testing.assert_allclose(p_cor.sum(axis=1), 1.0)
    prior = y.mean()
    assert abs(p_cor[:, 1].mean() - prior) < abs(p_raw[:, 1].mean() - prior)
    ratio = np.array([(1 - prior) / 0.5, prior / 0.5])
    exp = p_raw * ratio
    np.testing.assert_allclose(p_cor, exp / exp.sum(axis=1, keepdims=True), atol=1e-12)
    # the correction is the identity when the coreset keeps the class proportions (table fits)
    fits = ContextDistiller(base=knn_clf(15), size=5000, class_balance=1.0,
                            prior_correction=True).fit_context(X, y)
    ref = ContextDistiller(base=knn_clf(15), size=5000).fit_context(X, y)
    np.testing.assert_allclose(fits.predict_proba(Xq), ref.predict_proba(Xq), atol=1e-12)
    Xr, yr = make_reg(n=200)  # regression ignores class_balance
    np.testing.assert_array_equal(select_coreset(Xr, yr, 40, "stratified", task_type="regression"),
                                  select_coreset(Xr, yr, 40, "stratified", task_type="regression",
                                                 class_balance=1.0))


def test_coreset_smooths_a_class_it_dropped():
    from tabtune.scale import ContextDistiller

    X, y = make_clf(n=400, d=4, k=3, seed=2)
    y = y.copy()
    y.iloc[0] = 3                                       # rarest class: a 3-row coreset drops it
    d = ContextDistiller(base=knn_clf(1), size=3, method="stratified").fit_context(X, y)
    assert 0 not in set(d.coreset_indices_.tolist())
    p = d.predict_proba(X.iloc[100:])
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[:, 3], (1 / 400) / 4)
    off = ContextDistiller(base=knn_clf(1), size=3, method="stratified",
                           absent_class_pseudocount=0.0).fit_context(X, y)
    assert (off.predict_proba(X.iloc[100:])[:, 3] == 0).all()


def test_new_options_through_the_plan(data):
    from tabtune.scale import Hardware, ScaledModel, ScalePlan

    Xtr, ytr, Xte, _ = data
    cpu = Hardware.cpu(memory_gb=16)
    plan = ScalePlan.auto(knn_clf(), Xtr, "classification", cpu, y=ytr, max_context_rows=60,
                          strategy="retrieval", feature_weights="importance", group_size=8)
    assert plan.strategy_params["feature_weights"] == "importance"
    m = ScaledModel(knn_clf(), plan=plan, task="classification").fit(Xtr, ytr)
    assert m.predict_proba(Xte).shape == (len(Xte), 3)
    assert m.adapter_.weights_ is not None
    plan = ScalePlan.auto(knn_clf(), Xtr, "classification", cpu, y=ytr, max_context_rows=60,
                          strategy="coreset", method="stratified", class_balance=1.0,
                          prior_correction=True)
    m = ScaledModel(knn_clf(), plan=plan, task="classification").fit(Xtr, ytr)
    assert m.predict_proba(Xte).shape == (len(Xte), 3)
    X, y = make_reg(n=300)
    plan = ScalePlan.auto(knn_reg(), X[:200], "regression", cpu, y=y[:200], max_context_rows=60,
                          strategy="retrieval", feature_weights="importance")
    m = ScaledModel(knn_reg(), plan=plan, task="regression").fit(X[:200], y[:200])
    assert np.isfinite(m.predict(X[200:])).all()


def test_proportional_quota_uses_largest_remainder():
    """0.2.5 fix: the proportional coreset quota gave the whole rounding remainder to
    one class (65/17/8 for shares 65.25/17.85/6.9); it now shares the balanced
    quota's largest-remainder rule and returns exactly ``size`` rows."""
    from tabtune.scale.coreset import _allocate, _balanced_alloc

    strata = np.repeat([0, 1, 2], [725, 198, 77])  # shares 72.5 / 19.8 / 7.7 of 100
    shares = np.array([725, 198, 77]) / 1000 * 90
    alloc = _allocate(strata, 90)
    assert sum(alloc.values()) == 90
    assert all(abs(alloc[k] - shares[k]) < 1.0 for k in range(3))
    assert alloc == dict(enumerate(_balanced_alloc(np.array([725, 198, 77]), 90, 0.0).tolist()))
    rng = np.random.default_rng(0)
    for _ in range(200):
        counts = rng.integers(1, 400, size=rng.integers(2, 9))
        size = int(rng.integers(1, counts.sum() + 1))
        a = np.array(list(_allocate(np.repeat(np.arange(len(counts)), counts), size).values()))
        assert a.sum() == size and (a <= counts).all()
        quota = counts / counts.sum() * size
        if (quota >= 1).all():  # no one-row minimum involved: plain largest remainder
            assert np.all(np.abs(a - quota) < 1.0)
    assert sum(_allocate(np.repeat(np.arange(4), [50, 30, 15, 5]), 3).values()) == 3


def test_feature_space_accepts_non_string_column_names():
    from tabtune.scale import select_coreset
    from tabtune.scale._space import FeatureSpace

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)))  # integer column names 0, 1, 2
    X.iloc[:5, 0] = np.nan
    Z = FeatureSpace().fit_transform(X)
    assert Z.shape == (300, 3) and np.isfinite(Z).all()
    y = pd.Series(rng.integers(0, 3, 300))
    assert len(select_coreset(X, y, 40, "kmeans")) == 40
    # a real column called "<c>__median" no longer collides with the imputation value
    X2 = pd.DataFrame({"a": [1.0, np.nan, 3.0], "a__median": [10.0, 20.0, 30.0]})
    Z2 = FeatureSpace(standardize=False).fit_transform(X2)
    assert Z2[1, 0] == 2.0 and Z2[1, 1] == 20.0


def test_distiller_prior_correction_is_bit_identical_to_the_inline_rule():
    from tabtune.scale import ContextDistiller

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(1500, 3)), columns=list("abc"))
    y = pd.Series(np.where(X["a"] > 1.0, 1, 0))
    kw = dict(base=knn_clf(15), size=150, method="stratified", class_balance=1.0)
    raw = ContextDistiller(**kw).fit_context(X, y)
    cor = ContextDistiller(prior_correction=True, **kw).fit_context(X, y)
    full, core = cor.class_counts_
    ratio = (full / full.sum()) / (core / core.sum())
    p = raw.predict_proba(X.iloc[:200]) * ratio
    tot = p.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(cor.predict_proba(X.iloc[:200]), p / tot)
