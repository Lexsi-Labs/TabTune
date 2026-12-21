"""Tests for the aggregation side of tabtune.scale: pooling and post-pool temperature of
SubsampleBagging, absent-class smoothing of single contexts, the stratified draw's
one-row minimum and the router's stratified truncation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg

pytestmark = pytest.mark.scale


@pytest.fixture(scope="module")
def clf_data():
    X, y = make_clf(n=400, d=5, k=3, seed=0)
    return X.iloc[:320], y.iloc[:320], X.iloc[320:], y.iloc[320:]


def _members(seed=0, B=6, n=300, K=3, sharp=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, size=n)
    logits = rng.normal(size=(B, n, K))
    logits[:, np.arange(n), y] += sharp
    p = np.exp(logits)
    return p / p.sum(axis=2, keepdims=True), y


def _experimental_lines(caplog):
    return [r.getMessage() for r in caplog.records if "[scale] experimental:" in r.getMessage()]


# ------------------------------------------------------------------ pure helpers
def test_pool_arithmetic_geometric_mask_and_weights():
    from tabtune.scale._aggregate import pool

    p, _ = _members()
    arith, covered = pool(p)
    np.testing.assert_allclose(arith, p.mean(axis=0))
    assert covered.all()
    geo, _ = pool(p, pooling="geometric")
    ref = np.exp(np.log(p).mean(axis=0))
    np.testing.assert_allclose(geo, ref / ref.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(geo.sum(axis=1), 1.0)
    w = np.array([1.0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(pool(p, w)[0], p[0])
    mask = np.ones(p.shape[:2], dtype=bool)
    mask[0, :10] = False          # member 0 saw rows 0..9
    mask[:, 20] = False           # row 20 is in every bag
    out, covered = pool(p, None, mask)
    np.testing.assert_allclose(out[:10], p[1:, :10].mean(axis=0))
    assert not covered[20] and covered.sum() == p.shape[1] - 1
    np.testing.assert_allclose(out[20], p[:, 20].mean(axis=0))
    r = np.arange(12.0).reshape(3, 4)
    np.testing.assert_allclose(pool(r)[0], r.mean(axis=0))
    with pytest.raises(ValueError):
        pool(r, pooling="geometric")
    with pytest.raises(ValueError):
        pool(p, pooling="median")


def test_geometric_pool_survives_a_zero_probability():
    from tabtune.scale._aggregate import pool

    p = np.array([[[1.0, 0.0]], [[0.5, 0.5]]])
    out = pool(p, pooling="geometric")[0]
    assert np.isfinite(out).all() and out[0, 1] > 0 and abs(out.sum() - 1) < 1e-12


def test_temperature_recovers_a_known_distortion():
    from tabtune.scale._aggregate import apply_temperature, fit_temperature, row_loss

    rng = np.random.default_rng(0)
    n, K = 4000, 3
    logits = rng.normal(size=(n, K)) * 2
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(K, p=row) for row in p])
    sharp = apply_temperature(p, 0.5)              # over-confident version
    T = fit_temperature(sharp, y)
    assert 1.7 < T < 2.4
    assert row_loss(apply_temperature(sharp, T), y).mean() < row_loss(sharp, y).mean()
    assert apply_temperature(p, 1.0) is p


def test_smooth_absent_classes():
    from tabtune.scale._aggregate import smooth_absent_classes

    p = np.array([[0.7, 0.3, 0.0], [0.2, 0.8, 0.0]])
    prior = np.array([0.5, 0.4, 0.1])
    out = smooth_absent_classes(p, np.array([True, True, False]), prior, n_context=99,
                                pseudo_count=1.0)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    np.testing.assert_allclose(out[:, 2], 0.1 / 100)
    np.testing.assert_allclose(out[:, 0] / out[:, 1], p[:, 0] / p[:, 1])
    assert smooth_absent_classes(p, np.array([True, True, True]), prior, 99) is p
    assert smooth_absent_classes(p, np.array([True, True, False]), prior, 99, 0.0) is p
    # a row with no mass on the present classes gets the prior over them
    z = smooth_absent_classes(np.array([[0.0, 0.0, 1.0]]), np.array([True, True, False]),
                              prior, 99)
    np.testing.assert_allclose(z.sum(axis=1), 1.0)
    np.testing.assert_allclose(z[0, 0] / z[0, 1], 0.5 / 0.4)


def test_class_prior_and_predict_on_smooth_only_absent_classes():
    from tabtune.adapters import as_adapter
    from tabtune.scale._base import ClassPrior, predict_on

    y = pd.Series(["a"] * 60 + ["b"] * 30 + ["c"] * 10)
    prior = ClassPrior(y, np.array(["a", "b", "c"]))
    np.testing.assert_allclose(prior.prior, [0.6, 0.3, 0.1])
    rows = np.arange(90)                               # classes a and b only
    assert prior.present(rows).tolist() == [True, True, False]
    X = pd.DataFrame({"f": np.r_[np.zeros(60), np.ones(30), 2 * np.ones(10)]})
    ad = as_adapter(knn_clf(3), task_type="classification").fit_context(X.iloc[rows], y.iloc[rows])
    Xq = X.iloc[[0, 70, 95]]
    raw = predict_on(ad, Xq, "classification", np.array(["a", "b", "c"]))
    assert (raw[:, 2] == 0).all()
    sm = predict_on(ad, Xq, "classification", np.array(["a", "b", "c"]), prior, rows)
    np.testing.assert_allclose(sm[:, 2], 0.1 * 1.0 / 91.0)
    np.testing.assert_allclose(sm.sum(axis=1), 1.0)
    # every class present: unchanged, bitwise
    full = np.arange(100)
    ad.fit_context(X, y)
    np.testing.assert_array_equal(
        predict_on(ad, Xq, "classification", np.array(["a", "b", "c"]), prior, full),
        predict_on(ad, Xq, "classification", np.array(["a", "b", "c"])))
    off = ClassPrior(y, np.array(["a", "b", "c"]), pseudocount=0.0)
    assert off.smooth(raw, rows) is raw
    with pytest.raises(ValueError):
        ClassPrior(y, np.array(["a", "b", "c"]), pseudocount=-1.0)


# ------------------------------------------------------------------ stratified draw
def _old_alloc(counts, size):
    """The 0.2.4 allocation (min-1 excess taken from the largest excess, any class)."""
    n = counts.sum()
    quota = counts / n * size
    alloc = np.maximum(np.floor(quota).astype(int), np.minimum(1, counts))
    while alloc.sum() > size:
        alloc[int(np.argmax(alloc - quota))] -= 1
    rem = size - alloc.sum()
    for j in np.argsort(-(quota - alloc)):
        if rem == 0:
            break
        if alloc[j] < counts[j]:
            alloc[j] += 1
            rem -= 1
    return alloc


def _new_alloc(counts, size, seed=0):
    from tabtune.scale._base import stratified_indices

    y = np.repeat(np.arange(len(counts)), counts)
    idx = stratified_indices(y, size, np.random.default_rng(seed))
    assert len(idx) == min(size, len(y)) and len(np.unique(idx)) == len(idx)
    return np.bincount(y[idx], minlength=len(counts))


@pytest.mark.parametrize("counts", [
    np.array([990] + [1] * 10),                         # one big class, ten one-row classes
    np.array([45586, 50, 171, 8903, 3267, 10, 13]),     # shuttle-like
])
@pytest.mark.parametrize("size", [5, 7, 11, 12, 20, 50, 100, 1000])
def test_stratified_indices_keeps_every_class_it_can(counts, size):
    new = _new_alloc(counts, size)
    old = _old_alloc(counts, size)
    K = len(counts)
    assert new.sum() == min(size, counts.sum()) and (new <= counts).all()
    assert (new > 0).sum() == min(K, size)              # the bug: old could drop classes here
    assert new[np.argmax(counts)] > 0                   # the largest class is always kept
    if (old > 0).sum() == min(K, size):                 # old kept every class it could
        np.testing.assert_array_equal(new, old)         # -> the allocation is unchanged


def test_stratified_indices_fix_on_the_reported_case():
    counts = np.array([990] + [1] * 10)
    assert (_old_alloc(counts, 11) > 0).sum() < 11      # 0.2.4 dropped one-row classes
    np.testing.assert_array_equal(_new_alloc(counts, 11), [1] + [1] * 10)
    np.testing.assert_array_equal(_new_alloc(counts, 20), [10] + [1] * 10)


# ------------------------------------------------------------------ bagging
def test_bagging_defaults_are_unchanged(clf_data, caplog):
    from tabtune.scale import SubsampleBagging

    Xtr, ytr, Xte, _ = clf_data
    with caplog.at_level(logging.INFO):
        b = SubsampleBagging(base=knn_clf(), n_bags=5, max_rows=60, random_state=3
                             ).fit_context(Xtr, ytr)
    assert not _experimental_lines(caplog)
    ref = np.mean([b.slots_.predict(i, Xte) for i in range(5)], axis=0)
    np.testing.assert_array_equal(b.predict_proba(Xte), ref)
    assert b.temperature_ == 1.0
    # the calibration sample does not change which rows the random bags hold
    o = SubsampleBagging(base=knn_clf(), n_bags=5, max_rows=60, random_state=3, calibrate=True,
                         oob_rows=100).fit_context(Xtr, ytr)
    for (i1, _), (i2, _) in zip(b.bags_, o.bags_, strict=True):
        np.testing.assert_array_equal(i1, i2)


def test_bagging_calibrate_and_geometric(clf_data, caplog):
    from tabtune.scale import SubsampleBagging

    Xtr, ytr, Xte, yte = clf_data
    with caplog.at_level(logging.INFO):
        b = SubsampleBagging(base=knn_clf(), n_bags=5, max_rows=60, calibrate=True,
                             pool="geometric", oob_rows=150).fit_context(Xtr, ytr)
    lines = _experimental_lines(caplog)
    assert len(lines) == 2 and any("pool='geometric'" in s for s in lines)
    assert any("calibrate" in s for s in lines)
    assert 0.25 <= b.temperature_ <= 4.0
    p = b.predict_proba(Xte)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert (p.argmax(axis=1) == yte.to_numpy()).mean() > 0.5
    with pytest.raises(ValueError):
        SubsampleBagging(base=knn_clf(), pool="median").fit_context(Xtr, ytr)


def test_bagging_regression_rejects_classification_options(clf_data):
    from tabtune.scale import SubsampleBagging

    X, y = make_reg(n=300)
    for kw in (dict(calibrate=True), dict(pool="geometric")):
        with pytest.raises(ValueError):
            SubsampleBagging(base=knn_reg(), n_bags=4, max_rows=60, **kw
                             ).fit_context(X[:240], y[:240])
    Xtr, ytr, Xte, _ = clf_data
    one = SubsampleBagging(base=knn_clf(), n_bags=4, calibrate=True).fit_context(Xtr, ytr)
    assert one.n_bags_ == 1 and one.temperature_ == 1.0   # context fits: one bag, nothing to fit
    assert one.predict_proba(Xte).shape == (len(Xte), 3)


def test_bagging_smooths_a_class_missing_from_a_bag():
    from tabtune.scale import SubsampleBagging

    X, y = make_clf(n=400, d=4, k=3, seed=1)
    y = y.copy()
    y.iloc[:2] = 3                                      # a two-row class
    kw = dict(base=knn_clf(), n_bags=6, max_rows=40, stratify=False, random_state=0)
    raw = SubsampleBagging(absent_class_pseudocount=0.0, **kw).fit_context(X, y)
    sm = SubsampleBagging(**kw).fit_context(X, y)
    Xq = X.iloc[200:]
    missing = [i for i, (rows, _) in enumerate(sm.bags_) if not (y.iloc[rows] == 3).any()]
    assert missing
    for i in missing:
        pr, ps = raw.slots_.predict(i, Xq), sm.slots_.predict(i, Xq)
        assert (pr[:, 3] == 0).all() and (ps[:, 3] > 0).all()
        np.testing.assert_allclose(ps.sum(axis=1), 1.0)
    pr, ps = raw.predict_proba(Xq), sm.predict_proba(Xq)
    assert (ps[:, 3] > 0).all()


# ------------------------------------------------------------------ router
def _ring_data(seed=0):
    """One blob whose core is class 0 and whose rim is class 1, plus a far small blob of
    class 2: nearest-centroid truncation of the big cluster drops class 1 entirely."""
    rng = np.random.default_rng(seed)
    core = rng.normal(scale=0.3, size=(300, 2))
    ang = rng.uniform(0, 2 * np.pi, size=200)
    rim = np.c_[np.cos(ang), np.sin(ang)] * rng.uniform(1.5, 2.0, size=(200, 1))
    far = rng.normal(scale=0.3, size=(60, 2)) + [30.0, 30.0]
    X = pd.DataFrame(np.vstack([core, rim, far]), columns=["a", "b"])
    y = pd.Series([0] * 300 + [1] * 200 + [2] * 60)
    q = pd.DataFrame(np.c_[np.cos(ang[:50]), np.sin(ang[:50])] * 1.8, columns=["a", "b"])
    return X, y, q


def test_router_nearest_truncation_zeroes_a_class_and_stratified_fixes_it(caplog):
    from tabtune.scale import ContextRouter

    X, y, q = _ring_data()
    kw = dict(n_clusters=2, max_rows=120, standardize=False, random_state=0)
    old = ContextRouter(base=knn_clf(), absent_class_pseudocount=0.0, **kw).fit_context(X, y)
    p_old = old.predict_proba(q)                     # rim queries: true class 1
    assert (p_old[:, 1] == 0).all()                  # the reported failure
    with caplog.at_level(logging.INFO):
        fixed = ContextRouter(base=knn_clf(), truncate="stratified", **kw).fit_context(X, y)
    assert len(_experimental_lines(caplog)) == 1
    assert max(fixed.cluster_sizes_) == 120
    big = int(np.argmax(fixed.cluster_sizes_))
    assert fixed.slots_.prior.present(fixed.slots_.slots[big][0]).tolist() == [True, True, False]
    assert (fixed.predict_proba(q).argmax(axis=1) == 1).mean() > 0.9
    # the default smoothing keeps the nearest-truncated contexts but removes exact zeros
    sm = ContextRouter(base=knn_clf(), **kw).fit_context(X, y)
    for (r1, _), (r2, _) in zip(old.slots_.slots, sm.slots_.slots, strict=True):
        np.testing.assert_array_equal(r1, r2)
    p_sm = sm.predict_proba(q)
    np.testing.assert_allclose(p_sm.sum(axis=1), 1.0)
    np.testing.assert_allclose(p_sm[:, 1], (200 / 560) * 1.0 / 121.0)
    with pytest.raises(ValueError):
        ContextRouter(base=knn_clf(), truncate="random").fit_context(X, y)


def test_router_options_off_match_defaults_when_no_class_is_missing(clf_data):
    from tabtune.scale import ContextRouter

    Xtr, ytr, Xte, _ = clf_data
    r = ContextRouter(base=knn_clf(), n_clusters=2, max_rows=150).fit_context(Xtr, ytr)
    assert all(r.slots_.prior.present(rows).all() for rows, _ in r.slots_.slots)
    off = ContextRouter(base=knn_clf(), n_clusters=2, max_rows=150, absent_class_pseudocount=0.0,
                        truncate="nearest").fit_context(Xtr, ytr)
    np.testing.assert_array_equal(r.predict_proba(Xte), off.predict_proba(Xte))
    X, y = make_reg(n=200)
    reg = ContextRouter(base=knn_reg(), n_clusters=3, truncate="stratified",
                        max_rows=50).fit_context(X[:160], y[:160])
    assert np.corrcoef(reg.predict(X[160:]), y[160:])[0, 1] > 0.5
