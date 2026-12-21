"""Tests for tabtune.scale: plans, context strategies, memory probe, OOM ladder,
context caching, sharded and streaming prediction, sklearn / CLI integration,
time series scaling (ScaledForecaster), the strategy race and the probe disk cache."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg, tiny_tabiclv2_pipeline, xrfm_pipeline

pytestmark = pytest.mark.scale


@pytest.fixture(autouse=True, scope="module")
def _isolated_probe_disk_cache(tmp_path_factory):
    """Keep probe results of this module out of the user's ~/.cache."""
    import os

    old = os.environ.get("TABTUNE_SCALE_CACHE")
    os.environ["TABTUNE_SCALE_CACHE"] = str(tmp_path_factory.mktemp("probe-cache"))
    yield
    if old is None:
        os.environ.pop("TABTUNE_SCALE_CACHE", None)
    else:
        os.environ["TABTUNE_SCALE_CACHE"] = old


@pytest.fixture(scope="module")
def clf_data():
    X, y = make_clf(n=200, d=5, k=3, seed=0)
    return X.iloc[:150], y.iloc[:150], X.iloc[150:], y.iloc[150:]


@pytest.fixture(scope="module")
def cpu():
    from tabtune.scale import Hardware

    return Hardware.cpu(memory_gb=16)


def _assert_proba(p, n, k=3, atol=1e-8):
    assert p.shape == (n, k)
    assert np.all(p >= -1e-12)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=atol)


# ===================================================================== plan
@pytest.mark.parametrize("n, strategy", [
    (10_000, "full"), (10_001, "subsample"), (12_500, "subsample"), (12_501, "bagging"),
    (40_000, "bagging"), (40_001, "retrieval"), (500_000, "retrieval"), (500_001, "router"),
])
def test_plan_row_boundaries(cpu, n, strategy):
    from tabtune.scale import ScalePlan

    plan = ScalePlan.auto("TabPFN", (n, 20), "classification", cpu, n_classes=3)
    assert plan.strategy == strategy
    assert plan.limits["row_budget"] == 10_000
    if strategy != "full":
        assert "max_rows" in plan.explain() and "triggered by R=10,000" in plan.explain()
    if strategy == "bagging":
        assert plan.strategy_params["max_rows"] == 10_000 and 2 <= plan.strategy_params["n_bags"] <= 4
    if strategy == "router":
        assert plan.strategy_params["n_clusters"] == 51 and "MixturePFN" in plan.explain()


def test_plan_budgets_features_classes_and_overrides(cpu):
    from tabtune.scale import ScalePlan

    auto = ScalePlan.auto
    # a tight budget follows the n/R rules (coreset only on request); unlimited non-ICL -> full;
    # ICL without a limit -> 50k budget
    tight = auto("TabPFN", (50_000, 10), hardware=cpu, max_context_rows=1_000)
    assert tight.strategy == "retrieval" and "coreset" not in tight.explain()
    asked = auto("TabPFN", (50_000, 10), hardware=cpu, max_context_rows=1_000, strategy="coreset")
    assert asked.strategy == "coreset" and asked.strategy_params["size"] == 1_000
    assert auto("XRFM", (3_000_000, 10), hardware=cpu).strategy == "full"
    icl = auto("OrionMSP", (60_000, 10), hardware=cpu)
    assert icl.strategy == "subsample" and icl.limits["row_budget"] == 50_000
    # cell budget: TabPFNv3 trades rows for features
    v3 = auto("TabPFNv3", (300_000, 1_200), "regression", cpu)
    assert v3.limits["row_budget"] == 200_000_000 // 1_200 and v3.strategy == "bagging"
    assert "max_cells" in v3.explain()
    # features: d <= F all; F < d <= 4F subspace bagging; d > 4F select
    assert auto("TabPFN", (1_000, 500), hardware=cpu).features == "all"
    sub = auto("TabPFN", (1_000, 1_000), hardware=cpu)
    assert sub.features == "subspace" and sub.strategy == "bagging"
    assert sub.strategy_params["feature_fraction"] == pytest.approx(0.5)
    assert sub.strategy_params["n_bags"] == 4 and sub.strategy_params["max_rows"] == 1_000
    sel = auto("TabPFN", (1_000, 2_001), hardware=cpu)
    assert sel.features == "select" and sel.feature_params["k"] == 500
    assert auto("TabPFN", (300_000, 600), hardware=cpu).features == "select"  # retrieval + wide
    # classes beyond the head -> ECOC
    many = auto("TabPFN", (1_000, 5), "classification", cpu, n_classes=11)
    assert many.classes == "ecoc" and many.class_params["max_classes"] == 10
    # every planned piece is really built: FeatureSelect(ECOC(RetrievalContext(base)))
    from tabtune.adapters import as_adapter

    Xw, yw = make_clf(n=300, d=8, k=6)
    built = auto(knn_clf(), Xw, hardware=cpu, y=yw, max_context_rows=100, max_features=4,
                 max_classes=3, strategy="retrieval", k=30)
    assert auto(knn_clf(), Xw, hardware=cpu, max_context_rows=100).strategy == "bagging"
    assert (built.strategy, built.features, built.classes) == ("retrieval", "select", "ecoc")
    model = built.build(as_adapter(knn_clf())).fit_context(Xw, yw)
    assert [type(m).__name__ for m in (model, model.base, model.base.base)] == \
        ["FeatureSelect", "ECOCClassifier", "RetrievalContext"]
    _assert_proba(model.predict_proba(Xw.iloc[:20]), 20, 6)
    # determinism, overrides, strategy params, validation
    assert auto("TabPFN", (300_000, 20), hardware=cpu) == auto("TabPFN", (300_000, 20), hardware=cpu)
    o = auto("TabPFN", (300_000, 20), hardware=cpu, strategy="router", n_clusters=4,
             chunk_size=128, precision="bf16")
    assert (o.strategy, o.strategy_params["n_clusters"], o.chunk_size, o.precision) == \
        ("router", 4, 128, "bf16")
    assert "requested" in o.explain()
    with pytest.raises(TypeError, match="unknown argument"):
        auto("TabPFN", (300_000, 20), hardware=cpu, bogus=1)
    with pytest.raises(ValueError):
        ScalePlan(strategy="nope")
    with pytest.raises(TypeError):
        o.strategy_params["k"] = 1  # frozen
    assert o.replace(chunk_size=64).chunk_size == 64
    import pickle

    assert pickle.loads(pickle.dumps(o)) == o
    json.dumps(o.to_dict())


def test_plan_devices_precision_and_cache(cpu):
    from tabtune.scale import DeviceInfo, Hardware, ScalePlan

    gpus = Hardware((DeviceInfo("cuda:0", "cuda", 80 << 30, True, "A100"),
                     DeviceInfo("cuda:1", "cuda", 80 << 30, True, "A100")), 32, 256 << 30)
    p = ScalePlan.auto("TabICLv2", (1_000, 10), hardware=gpus)
    assert p.devices == ("cuda:0", "cuda:1") and p.precision == "bf16"
    assert p.context_cache and "kv_cache" in p.explain()
    old = Hardware((DeviceInfo("cuda:0", "cuda", 16 << 30, False, "V100"),), 8, 64 << 30)
    assert ScalePlan.auto("TabICLv2", (1_000, 10), hardware=old).precision == "fp16"
    # plain estimators stay on the CPU, fp32, fixed chunks
    k = ScalePlan.auto(knn_clf(), (10**6, 10), hardware=gpus)
    assert (k.devices, k.precision, k.chunk_size, k.context_cache) == (("cpu",), "fp32", 8192, False)
    # caches only with one live context
    assert not ScalePlan.auto("TabICLv2", (2_000_000, 10), hardware=cpu).context_cache
    assert ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu).chunk_size == "probe"
    emu = ScalePlan.auto("TabICLv2", (1_000, 10), hardware=Hardware.cpu(3))
    assert emu.devices == ("cpu:0", "cpu:1", "cpu:2")


# ===================================================================== strategies
def test_retrieval_k_ge_n_and_exact_mode(clf_data):
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

    from tabtune.adapters import align_proba, as_adapter
    from tabtune.scale import RetrievalContext

    Xtr, ytr, Xte, _ = clf_data
    ref = as_adapter(knn_clf()).fit_context(Xtr, ytr).predict_proba(Xte)
    for k in (len(Xtr), 10_000):
        got = RetrievalContext(base=knn_clf(), k=k).fit_context(Xtr, ytr).predict_proba(Xte)
        np.testing.assert_array_equal(got, ref)
    k = 25
    # pseudo-count 0: the exact per-query model, absent classes at 0 (the default smooths them)
    r = RetrievalContext(base=knn_clf(5), k=k, group_queries=False,
                         absent_class_pseudocount=0).fit_context(Xtr, ytr)
    got = r.predict_proba(Xte.iloc[:6])
    smoothed = RetrievalContext(base=knn_clf(5), k=k, group_queries=False).fit_context(
        Xtr, ytr).predict_proba(Xte.iloc[:6])
    mu, sd = Xtr.mean().to_numpy(), Xtr.std(ddof=0).to_numpy()
    nbrs = NearestNeighbors().fit((Xtr.to_numpy() - mu) / sd).kneighbors(
        (Xte.iloc[:6].to_numpy() - mu) / sd, n_neighbors=k, return_distance=False)
    for i in range(6):
        rows = np.sort(nbrs[i])
        m = KNeighborsClassifier(5).fit(Xtr.iloc[rows], ytr.iloc[rows])
        exp = align_proba(m.predict_proba(Xte.iloc[[i]]), m.classes_, [0, 1, 2])
        np.testing.assert_allclose(got[i], exp[0], atol=1e-6)
        absent = ~np.isin([0, 1, 2], ytr.iloc[rows].to_numpy())
        assert (smoothed[i][absent] > 0).all() and smoothed[i].sum() == pytest.approx(1.0)
        if not absent.any():
            np.testing.assert_array_equal(smoothed[i], got[i])
    np.testing.assert_array_equal(np.sort(r.neighbors(Xte.iloc[:6]), axis=1), np.sort(nbrs, axis=1))
    grouped = RetrievalContext(base=knn_clf(3), k=10, group_size=8).fit_context(Xtr, ytr)
    _assert_proba(grouped.predict_proba(Xte), len(Xte))
    assert grouped.last_stats_["n_groups"] >= 2 and grouped.last_stats_["max_context"] <= 40


def test_retrieval_regression_embed_fallback_and_index():
    from tabtune.scale import NeighborIndex, RetrievalContext

    X, y = make_reg(n=150)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = RetrievalContext(base=knn_reg(), k=30, space="embed").fit_context(X[:100], y[:100])
    assert any("embed" in str(w.message) for w in rec) and r.space_used_ == "raw"
    assert np.isfinite(r.predict(X[100:])).all()
    Z = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    idx = NeighborIndex(index="sklearn").fit(Z)
    assert idx.query(Z[:2], 5).shape == (2, 5) and idx.query(Z[:2], 5)[0, 0] == 0


@pytest.mark.parametrize("assign", ["nearest", "soft"])
def test_router(clf_data, assign):
    from tabtune.scale import ContextRouter

    Xtr, ytr, Xte, yte = clf_data
    r = ContextRouter(base=knn_clf(), n_clusters=4, assign=assign).fit_context(Xtr, ytr)
    _assert_proba(r.predict_proba(Xte), len(Xte))
    assert r.n_clusters_ <= 4 and min(r.cluster_sizes_) >= 20
    assert (r.predict(Xte) == yte.to_numpy()).mean() > 0.4
    np.testing.assert_allclose(r.route(Xte)[1].sum(axis=1), 1.0)


def test_bagging_subsample_and_regression(clf_data):
    from tabtune.scale import ContextRouter, SubsampleBagging

    Xtr, ytr, Xte, _ = clf_data
    b = SubsampleBagging(base=knn_clf(), n_bags=5, max_rows=60, feature_fraction=0.6
                         ).fit_context(Xtr, ytr)
    assert b.n_bags_ == 5 and b.rows_per_bag_ == 60
    for idx, cols in b.bags_:
        assert len(idx) == 60 and len(cols) == 3 and set(ytr.iloc[idx]) == {0, 1, 2}
    _assert_proba(b.predict_proba(Xte), len(Xte))
    assert SubsampleBagging(base=knn_clf(), n_bags=5).fit_context(Xtr, ytr).n_bags_ == 1
    X, y = make_reg(n=160)
    for s in (ContextRouter(base=knn_reg(), n_clusters=3, assign="soft"),
              SubsampleBagging(base=knn_reg(), n_bags=4, max_rows=60)):
        pred = s.fit_context(X[:120], y[:120]).predict(X[120:])
        assert np.corrcoef(pred, y[120:])[0, 1] > 0.5


@pytest.mark.parametrize("method", ["kmeans", "herding", "stratified"])
def test_coreset(clf_data, method):
    from tabtune.scale import ContextDistiller

    Xtr, ytr, Xte, yte = clf_data
    d = ContextDistiller(base=knn_clf(3), size=30, method=method).fit_context(Xtr, ytr)
    Xc, yc = d.coreset_
    assert len(Xc) == 30 and set(yc) == {0, 1, 2} and len(np.unique(d.coreset_indices_)) == 30
    assert (d.predict(Xte) == yte.to_numpy()).mean() > 0.45


def test_coreset_scales_to_large_strata_and_regression():
    from tabtune.scale import select_coreset

    X, y = make_clf(n=6_000, d=4, k=2)
    idx = select_coreset(X, y, 40, "kmeans")  # 50 x 20 candidates per class, not 3,000
    assert len(idx) == 40 and len(np.unique(idx)) == 40 and idx.max() < 6_000
    Xr, yr = make_reg(n=120)
    assert len(np.unique(select_coreset(Xr, yr, 20, "herding", task_type="regression"))) == 20


@pytest.mark.parametrize("mode", ["recent", "weighted_sample"])
def test_temporal(clf_data, mode):
    from tabtune.scale import TemporalContext

    Xtr, ytr, Xte, _ = clf_data
    Xt = Xtr.assign(t=pd.date_range("2020-01-01", periods=len(Xtr), freq="D"))
    tc = TemporalContext(base=knn_clf(), time_column="t", max_rows=80, mode=mode).fit_context(Xt, ytr)
    assert len(tc.selected_indices_) == 80 and "t" not in list(tc.base_._fitted.feature_names_in_)
    if mode == "recent":
        np.testing.assert_array_equal(tc.selected_indices_, np.arange(70, 150))
    _assert_proba(tc.predict_proba(Xte.assign(t=pd.Timestamp("2021-01-01"))), len(Xte))


def test_feature_select_and_composition(clf_data):
    from tabtune.adapters import TabularAdapter
    from tabtune.scale import FeatureSelect, RetrievalContext, SubsampleBagging

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["f0", "f1", "f2"])
    y = pd.Series((X.sum(axis=1) > 0).astype(int))
    noise = pd.DataFrame(rng.normal(size=(300, 12)), columns=[f"n{i}" for i in range(12)])
    Xw = pd.concat([noise.iloc[:, :6], X, noise.iloc[:, 6:]], axis=1)
    fs = FeatureSelect(base=knn_clf(), k=3).fit_context(Xw, y)
    assert set(fs.selected_) == {"f0", "f1", "f2"}
    _assert_proba(fs.predict_proba(Xw), 300, 2)
    Xtr, ytr, Xte, _ = clf_data
    outer = RetrievalContext(base=SubsampleBagging(base=knn_clf(), n_bags=3, max_rows=40), k=80)
    outer.fit_context(Xtr, ytr)
    assert isinstance(outer, TabularAdapter) and outer.capabilities.extra["strategy"] == "RetrievalContext"
    _assert_proba(outer.predict_proba(Xte), len(Xte))


# ===================================================================== OOM ladder
class _FakeOOM:
    """CUDA-style OOM above ``limits[(device, precision)]`` rows."""

    def __init__(self, limits, device="cuda", precision="fp32"):
        self.limits, self.device, self.precision = limits, device, precision
        self.calls: list[tuple[str, str, int]] = []

    def __call__(self, X):
        n = len(X)
        self.calls.append((self.device, self.precision, n))
        if n > self.limits.get((self.device, self.precision), 10**9):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return np.asarray(X)[:, 0] * 2.0


def test_oom_ladder_halves_then_lowers_precision_then_falls_back(caplog):
    from tabtune.scale import ResourcePolicy, predict_with_policy

    X = np.arange(256, dtype=float).reshape(-1, 1)
    # halving alone suffices
    fake = _FakeOOM({("cuda", "fp32"): 50})
    out = predict_with_policy(fake, X, ResourcePolicy(chunk_rows=200, min_chunk_rows=8))
    np.testing.assert_allclose(out, X[:, 0] * 2)
    assert [n for *_, n in fake.calls][:3] == [200, 100, 50]
    # min chunk fails in fp32, bf16 works; then nothing fits on cuda -> cpu
    fake = _FakeOOM({("cuda", "fp32"): 0, ("cuda", "bf16"): 64})
    policy = ResourcePolicy(chunk_rows=128, min_chunk_rows=32, precision_fallback=("bf16",),
                            device_fallback=("cuda", "cpu"))

    def set_precision(p):
        fake.precision = p

    with caplog.at_level(logging.WARNING, logger="tabtune.scale.oom"):
        out = predict_with_policy(fake, X, policy, set_precision=set_precision,
                                  to_device=lambda d: setattr(fake, "device", d),
                                  current_device="cuda")
    np.testing.assert_allclose(out, X[:, 0] * 2)
    seq = [(d, p, n) for d, p, n in fake.calls]
    assert seq[:4] == [("cuda", "fp32", 128), ("cuda", "fp32", 64), ("cuda", "fp32", 32),
                       ("cuda", "bf16", 128)]
    assert fake.device == "cuda" and "retrying in bf16" in caplog.text
    fake = _FakeOOM({("cuda", "fp32"): 0, ("cuda", "bf16"): 0})
    predict_with_policy(fake, X, policy, set_precision=set_precision,
                        to_device=lambda d: setattr(fake, "device", d), current_device="cuda")
    assert fake.device == "cpu" and fake.calls[-1][0] == "cpu"
    assert fake.calls[-1][2] == 128  # chunk restored on the new device


def test_oom_ladder_exhaustion_and_non_oom_errors():
    from tabtune.scale import ResourcePolicy, is_oom_error, predict_with_policy

    X = np.ones((64, 1))
    with pytest.raises(RuntimeError, match="out of memory"):
        predict_with_policy(_FakeOOM({("cuda", "fp32"): 0, ("cpu", "fp32"): 0}), X,
                            ResourcePolicy(chunk_rows=64, min_chunk_rows=16))
    raiser = _FakeOOM({("cuda", "fp32"): 0})
    with pytest.raises(RuntimeError):
        predict_with_policy(raiser, X, ResourcePolicy(oom="raise"))
    assert len(raiser.calls) == 1
    retries = _FakeOOM({("cuda", "fp32"): 0, ("cpu", "fp32"): 0})
    with pytest.raises(RuntimeError):
        predict_with_policy(retries, X, ResourcePolicy(chunk_rows=64, min_chunk_rows=1, max_retries=2))
    assert len(retries.calls) == 3
    calls = []

    def bad(Z):
        calls.append(len(Z))
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        predict_with_policy(bad, np.ones((10, 2)))
    assert calls == [10]
    assert is_oom_error(MemoryError()) and is_oom_error(RuntimeError("MPS backend out of memory"))
    assert not is_oom_error(RuntimeError("shape mismatch"))
    with pytest.raises(ValueError):
        ResourcePolicy(precision_fallback=("int4",))


def test_scaled_model_oom_injection_falls_back_through_executor(clf_data):
    """A model that OOMs above 20 rows in fp32: ScaledModel still predicts every row."""
    from sklearn.neighbors import KNeighborsClassifier

    from tabtune.scale import ScaledModel

    class Fragile(KNeighborsClassifier):
        def predict_proba(self, X):
            if len(X) > 20:
                raise MemoryError("simulated out of memory")
            return super().predict_proba(X)

    Xtr, ytr, Xte, _ = clf_data
    m = ScaledModel(Fragile(), plan={"chunk_size": 50}).fit(Xtr, ytr)
    ref = KNeighborsClassifier().fit(Xtr, ytr).predict_proba(Xte)
    np.testing.assert_array_equal(m.predict_proba(Xte), ref)
    assert m._executors[0].policy.min_chunk_rows == 16  # the ladder halved 50 -> 25 -> 16


# ===================================================================== ScaledModel
def test_chunked_predict_equals_unchunked_exactly(clf_data, tmp_path):
    from tabtune.scale import ScaledModel

    Xtr, ytr, Xte, _ = clf_data
    ref = knn_clf().fit(Xtr, ytr)
    m = ScaledModel(knn_clf(), plan={"chunk_size": 7}).fit(Xtr, ytr)
    np.testing.assert_array_equal(m.predict_proba(Xte), ref.predict_proba(Xte))
    np.testing.assert_array_equal(m.predict(Xte), ref.predict(Xte))
    Xr, yr = make_reg(n=120)
    r = ScaledModel(knn_reg(), plan={"chunk_size": 5}).fit(Xr[:80], yr[:80])
    np.testing.assert_array_equal(r.predict(Xr[80:]), knn_reg().fit(Xr[:80], yr[:80]).predict(Xr[80:]))
    # a real in-context transformer (tiny random TabICLv2), no context cache
    pipe = tiny_tabiclv2_pipeline(tmp_path)
    full = tiny_tabiclv2_pipeline(tmp_path).fit(Xtr, ytr).predict_proba(Xte)
    t = ScaledModel(pipe, plan={"chunk_size": 9, "context_cache": False}).fit(Xtr, ytr)
    np.testing.assert_array_equal(t.predict_proba(Xte), full)


def test_wrapping_a_fitted_model_builds_its_context_cache(clf_data, tmp_path):
    from tabtune.scale import ScaledModel

    Xtr, ytr, Xte, _ = clf_data
    pipe = tiny_tabiclv2_pipeline(tmp_path).fit(Xtr, ytr)
    uncached = pipe.predict_proba(Xte)
    assert pipe.model.model_kv_cache_ is None
    t = ScaledModel(pipe, plan={"chunk_size": 16})
    np.testing.assert_allclose(t.predict_proba(Xte), uncached, atol=1e-6)
    assert t.cache_mode_ == "kv_cache=True" and pipe.model.model_kv_cache_ is not None
    off = ScaledModel(tiny_tabiclv2_pipeline(tmp_path).fit(Xtr, ytr),
                      plan={"chunk_size": 16, "context_cache": False})
    off.predict_proba(Xte[:5])
    assert off.cache_mode_ is None and off.model.model.model_kv_cache_ is None


def test_context_cache_equals_refit_and_hook(clf_data, tmp_path):
    from sklearn.neighbors import KNeighborsClassifier

    from tabtune.scale import ScaledModel, enable_context_cache, supports_context_cache

    Xtr, ytr, Xte, _ = clf_data
    t = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan={"chunk_size": 16}).fit(Xtr, ytr)
    assert t.plan_.context_cache and t.cache_mode_ == "kv_cache=True"
    assert t.adapter_.pipeline.model.model_kv_cache_ is not None
    assert t.probe_ is None and t.chunk_size_ == 16
    refit = tiny_tabiclv2_pipeline(tmp_path).fit(Xtr, ytr).predict_proba(Xte)
    np.testing.assert_allclose(t.predict_proba(Xte), refit, atol=1e-6)
    np.testing.assert_allclose(t.predict_proba(Xte), refit, atol=1e-6)  # predict-many

    class Hooked(KNeighborsClassifier):
        tabtune_context_cache = ("weights", "distance")

    class Method(KNeighborsClassifier):
        def tabtune_context_cache(self):
            self.n_neighbors = 3
            return True

    class OptOut(Hooked):
        tabtune_context_cache = None

    h = Hooked()
    assert supports_context_cache(h) == ("weights", "distance")
    assert enable_context_cache(h) == "weights='distance'" and h.weights == "distance"
    m = Method()
    assert supports_context_cache(m) == "method" and enable_context_cache(m) and m.n_neighbors == 3
    assert supports_context_cache(OptOut()) is None and supports_context_cache(knn_clf()) is None
    s = ScaledModel(Hooked(), plan={"context_cache": True}).fit(Xtr, ytr)
    assert s.cache_mode_ == "weights='distance'"


def test_sharded_multi_device_cpu_emulation(clf_data, tmp_path):
    from tabtune.scale import Hardware, ScaledModel, sharded_predict

    Xtr, ytr, Xte, _ = clf_data
    seen = []
    barrier = threading.Barrier(3, timeout=30)  # only passes if the 3 shards run concurrently

    def member(i):
        def fn(Z):
            barrier.wait()
            seen.append((i, len(Z)))
            return np.asarray(Z)[:, 0]
        return fn

    out = sharded_predict([member(i) for i in range(3)], Xte)
    np.testing.assert_array_equal(out, Xte.to_numpy()[:, 0])  # original row order
    assert sorted(seen) == [(0, 17), (1, 16), (2, 17)]
    devices = ("cpu:0", "cpu:1", "cpu:2")
    m = ScaledModel(knn_clf(), plan={"devices": devices, "chunk_size": 6}).fit(Xtr, ytr)
    assert [e.device for e in m._executors] == list(devices)
    assert len({id(e.model) for e in m._executors}) == 3  # one replica per device
    np.testing.assert_array_equal(m.predict_proba(Xte), knn_clf().fit(Xtr, ytr).predict_proba(Xte))
    # the mover rewrites device attributes and moves torch state (cpu -> cpu here)
    import torch

    from tabtune.scale import move_to_device

    class Holder:
        def __init__(self):
            self.device, self.model_ = "cuda:1", torch.nn.Linear(2, 2)
            self.cache = {"kv": torch.ones(2)}

    h = move_to_device(Holder(), "cpu:1")
    assert h.device == "cpu" and h.model_.weight.device.type == "cpu"
    assert h.cache["kv"].device.type == "cpu"
    # real torch model, devices from an emulated 2-device host (no explicit device configured)
    pipe = tiny_tabiclv2_pipeline(tmp_path)
    del pipe.model_params["device"]
    t = ScaledModel(pipe, hardware=Hardware.cpu(2), plan={"chunk_size": 8,
                                                          "context_cache": False}).fit(Xtr, ytr)
    assert t.plan_.devices == ("cpu:0", "cpu:1")
    ref = tiny_tabiclv2_pipeline(tmp_path).fit(Xtr, ytr).predict_proba(Xte)
    np.testing.assert_allclose(t.predict_proba(Xte), ref, atol=1e-6)


def test_streaming_csv_parquet_and_iterables(clf_data, tmp_path):
    from tabtune.scale import ScaledModel, iter_frames, predict_stream

    Xtr, ytr, Xte, _ = clf_data
    m = ScaledModel(knn_clf(), plan={"chunk_size": 11}).fit(Xtr, ytr)
    Q = pd.concat([Xte] * 4, ignore_index=True).assign(id=np.arange(200))
    csv, pq = tmp_path / "q.csv", tmp_path / "q.parquet"
    Q.to_csv(csv, index=False)
    Q.to_parquet(pq, index=False)
    expect = m.predict_proba(Q[Xtr.columns])
    for src in (csv, pq):
        assert sum(len(f) for f in iter_frames(src, 37)) == 200
        for out in (tmp_path / "p.parquet", tmp_path / "p.csv"):
            rep = m.predict_stream(str(src), str(out), method="predict_proba", batch_rows=37,
                                   keep_columns=["id"])
            back = pd.read_parquet(out) if out.suffix == ".parquet" else pd.read_csv(out)
            assert rep.rows == 200 and rep.batches == 6 and rep.rows_per_second > 0
            assert list(back.columns) == ["id", "proba_0", "proba_1", "proba_2"]
            np.testing.assert_array_equal(back["id"], np.arange(200))
            np.testing.assert_allclose(back[["proba_0", "proba_1", "proba_2"]], expect, atol=1e-12)
    rep = predict_stream(m, (Q.iloc[i:i + 30] for i in range(0, 200, 30)), batch_rows=64,
                         columns=list(Xtr.columns))
    assert rep.batches == 4 and len(rep.predictions) == 200
    np.testing.assert_array_equal(rep.predictions["prediction"], m.predict(Q[Xtr.columns]))


def test_memory_probe_linear_fit_monotone_and_safe():
    from tabtune.scale import MemoryProbe, clear_probe_cache

    clear_probe_cache()
    calls = []

    def fake_predict(X):
        calls.append(len(X))
        return np.zeros(len(X))

    # exact line through an injected measurement: 1 MiB fixed + 4 KiB/row
    probe = MemoryProbe(sizes=(100, 400), safety=0.5, min_chunk=8, max_chunk=10**6,
                        measure=lambda fn, dev: (fn(), (1 << 20) + 4096 * calls[-1])[1])
    X = pd.DataFrame({"a": np.arange(1000.0)})
    res = probe.probe(fake_predict, X, key=("fake", 1000, 1, "cpu", "fp32"))
    assert res.bytes_per_row == pytest.approx(4096) and res.fixed_bytes == pytest.approx(1 << 20)
    sizes = [probe.chunk_size(res, "cpu", available_bytes=a) for a in (1 << 24, 1 << 26, 1 << 28)]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]  # monotone in free memory
    for a, c in zip((1 << 24, 1 << 26, 1 << 28), sizes, strict=True):
        assert res.predict(c) <= 0.5 * a < res.predict(c + 1)  # largest chunk under the margin
    assert probe.chunk_size(res, "cpu", available_bytes=1 << 20) == 8  # cannot fit: min chunk
    n_calls = len(calls)
    assert probe.probe(fake_predict, X, key=("fake", 1000, 1, "cpu", "fp32")) is res  # cached
    assert len(calls) == n_calls
    # real CPU measurement: a model that allocates 64 KiB per query row
    per_row = 64 * 1024

    def hungry(Z):
        buf = np.ones((len(Z), per_row // 8))
        return buf[:, 0]

    real = MemoryProbe(sizes=(64, 512)).probe(hungry, pd.DataFrame({"a": np.zeros(512)}))
    assert 0.7 * per_row < real.bytes_per_row < 1.5 * per_row, real.describe()
    heavier = MemoryProbe(sizes=(64, 512)).probe(
        lambda Z: np.ones((len(Z), per_row // 2))[:, 0], pd.DataFrame({"a": np.zeros(512)}))
    assert heavier.max_rows(1 << 30) < real.max_rows(1 << 30)  # monotone in per-row cost


def test_scaled_model_probe_pickle_and_predict_only(clf_data, tmp_path):
    import pickle

    from tabtune.scale import ScaledModel

    Xtr, ytr, Xte, _ = clf_data
    t = ScaledModel(tiny_tabiclv2_pipeline(tmp_path)).fit(Xtr, ytr)
    assert t.plan_.chunk_size == "probe" and t.probe_ is not None
    assert t.probe_.bytes_per_row > 0 and 16 <= t.chunk_size_ <= 65_536
    again = pickle.loads(pickle.dumps(t))
    np.testing.assert_allclose(again.predict_proba(Xte), t.predict_proba(Xte), atol=1e-6)
    fitted = knn_clf().fit(Xtr, ytr)
    p = ScaledModel(fitted, plan={"chunk_size": 13})
    np.testing.assert_array_equal(p.predict_proba(Xte), fitted.predict_proba(Xte))
    assert list(p.classes_) == [0, 1, 2] and p.score(Xte, clf_data[3]) > 0.5


@pytest.mark.integration
def test_scaled_model_with_tabular_pipeline_xrfm(clf_data):
    from tabtune.scale import ScaledModel

    Xtr, ytr, Xte, _ = clf_data
    # Chunked against unchunked prediction of one fitted pipeline: two separate xRFM fits
    # agree on CPU but not on CUDA, where kernel training is not bit-reproducible.
    fitted = xrfm_pipeline().fit(Xtr, ytr)
    ref = fitted.predict_proba(Xte)
    chunked = ScaledModel(fitted, plan={"chunk_size": 10})
    np.testing.assert_allclose(chunked.predict_proba(Xte), ref, atol=1e-4)  # float32 batch effects
    m = ScaledModel(xrfm_pipeline(), plan={"chunk_size": 10}).fit(Xtr, ytr)
    _assert_proba(m.predict_proba(Xte), len(Xte), atol=1e-6)
    r = ScaledModel(xrfm_pipeline(), plan={"strategy": "router", "n_clusters": 2}).fit(Xtr, ytr)
    _assert_proba(r.predict_proba(Xte), len(Xte), atol=1e-6)  # float32 model


# ===================================================================== sklearn / CLI
def test_sklearn_scale_param(clf_data):
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    from tabtune.scale import RetrievalContext, ScalePlan
    from tabtune.sklearn import TabTuneClassifier

    Xtr, ytr, Xte, yte = clf_data
    plain = TabTuneClassifier(model=knn_clf()).fit(Xtr, ytr)
    assert type(plain.adapter_).__name__ == "EstimatorAdapter"  # scale=None: unchanged
    clf = TabTuneClassifier(model=knn_clf(), scale={"strategy": "retrieval", "k": 50})
    c2 = clone(clf)
    assert c2.scale == clf.scale and c2.scale is not clf.scale
    c2.fit(Xtr, ytr)
    assert type(c2.adapter_.adapter_).__name__ == "RetrievalContext"
    assert c2.adapter_.plan_.strategy_params["k"] == 50 and list(c2.classes_) == [0, 1, 2]
    _assert_proba(c2.predict_proba(Xte), len(Xte))
    assert cross_val_score(clf, Xtr, ytr, cv=3).mean() > 0.5
    obj = TabTuneClassifier(model=knn_clf(), scale=RetrievalContext(k=40)).fit(Xtr, ytr)
    assert type(obj.adapter_.adapter_).__name__ == "RetrievalContext"
    pinned = TabTuneClassifier(model=knn_clf(), scale=ScalePlan(chunk_size=9)).fit(Xtr, ytr)
    np.testing.assert_array_equal(pinned.predict_proba(Xte), plain.predict_proba(Xte))
    auto = TabTuneClassifier(model=knn_clf(), scale="auto").fit(Xtr, ytr)
    assert auto.adapter_.plan_.strategy == "full"
    np.testing.assert_array_equal(auto.predict(Xte), plain.predict(Xte))


def test_cli_plan_predict_stream_and_doctor(clf_data, tmp_path, capsys):
    import joblib

    from tabtune.commands.tabular import main
    from tabtune.sklearn import TabTuneClassifier

    Xtr, ytr, Xte, _ = clf_data
    data = tmp_path / "train.csv"
    big = pd.concat([Xtr.assign(y=ytr)] * 100, ignore_index=True)  # 15,000 rows
    big.to_csv(data, index=False)
    assert main(["plan", "--model", "TabPFN", "--data", str(data), "--target", "y"]) == 0
    out = capsys.readouterr().out
    assert "ScalePlan for TabPFN" in out and "context       bagging(" in out
    assert main(["plan", "--model", "TabPFN", "--data", str(data), "--target", "y", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n_rows"] == 15_000
    est = TabTuneClassifier(model=knn_clf()).fit(Xtr, ytr)
    joblib.dump(est, tmp_path / "m.joblib")
    q = tmp_path / "q.parquet"
    Xte.assign(id=np.arange(len(Xte))).to_parquet(q, index=False)
    out_path = tmp_path / "pred.parquet"
    assert main(["predict", "--model", str(tmp_path / "m.joblib"), "--data", str(q), "--proba",
                 "--scale", "auto", "--chunk-size", "20", "--keep", "id",
                 "--output", str(out_path)]) == 0
    assert "rows/s" in capsys.readouterr().err
    back = pd.read_parquet(out_path)
    np.testing.assert_allclose(back.filter(like="proba_").to_numpy(), est.predict_proba(Xte))
    assert main(["predict", "--model", str(tmp_path / "m.joblib"), "--data", str(q),
                 "--scale", '{"chunk_size": 7}']) == 0
    assert len(pd.read_csv(__import__("io").StringIO(capsys.readouterr().out))) == len(Xte)
    assert main(["doctor", "--json"]) == 0 and "torch" in json.loads(capsys.readouterr().out)


def test_doctor_and_lazy_exports(capsys):
    import importlib

    import tabtune
    import tabtune.scale as scale

    report = scale.doctor()
    for key in ("python", "platform", "cpu_count", "torch", "extras", "hf_cache", "known_issues"):
        assert key in report
    json.dumps(report)
    scale.print_doctor(report, use_rich=False)
    assert "TabTune" in capsys.readouterr().out
    for sub in ("diagnostics", "plan", "scaled", "memory", "oom", "cache", "parallel", "stream",
                "hardware", "features"):
        importlib.import_module(f"tabtune.scale.{sub}")
    for name in scale.__all__:
        assert not isinstance(getattr(scale, name), type(scale)), name
    assert tabtune.ScaledModel is scale.ScaledModel and tabtune.ScalePlan is scale.ScalePlan
    assert "scale" in tabtune.__all__ and "context" not in tabtune.__all__
    assert "systems" not in tabtune.__all__
    code = ("import sys, tabtune.scale, tabtune.manyclass\n"
            "from tabtune.scale import RetrievalContext, ScalePlan\n"
            "ScalePlan.auto('TabPFN', (50_000, 10), hardware=tabtune.scale.Hardware.cpu())\n"
            "assert 'torch' not in sys.modules, 'torch imported eagerly'\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]


# ===================================================================== memory model v2
def test_memory_probe_quadratic_fit_and_disk_cache(tmp_path, monkeypatch):
    from tabtune.scale import MemoryProbe, clear_probe_cache, fit_memory_curve, probe_cache_path

    clear_probe_cache()
    # superlinear growth: the 3-point NNLS keeps the quadratic term and max_rows solves for n
    quad = lambda n: (2 << 20) + 512 * n + 40 * n * n  # noqa: E731
    calls = []

    def fake_predict(X):
        calls.append(len(X))
        return np.zeros(len(X))

    probe = MemoryProbe(sizes=(64, 128, 256), min_chunk=1, max_chunk=10**7,
                        measure=lambda fn, dev: (fn(), quad(calls[-1]))[1])
    X = pd.DataFrame({"a": np.zeros(256)})
    monkeypatch.setenv("TABTUNE_SCALE_CACHE", str(tmp_path / "cache"))
    res = probe.probe(fake_predict, X, key=("quad", 10, 3, "cpu", "fp32"))
    assert res.fit == "quadratic" and res.sizes == (64, 128, 256)
    assert res.bytes_per_row_sq == pytest.approx(40, rel=1e-6)
    assert res.predict(10_000) == pytest.approx(quad(10_000), rel=1e-6)
    n = res.max_rows(1 << 32, safety=0.5, max_chunk=10**7)
    assert res.predict(n) <= 0.5 * 2**32 < res.predict(n + 1)
    a, b, c, *_ = fit_memory_curve((64, 128, 256), [1e6 + 4096 * s for s in (64, 128, 256)])
    assert c == 0 and b == pytest.approx(4096) and a == pytest.approx(1e6)  # linear stays linear
    a, b, c, *_ = fit_memory_curve((64, 128, 256), [1e6 + 4096 * s * (1 + e) for s, e in
                                                    ((64, 0.01), (128, -0.01), (256, 0.005))])
    assert c == 0  # noise below curvature_tol keeps the line
    # disk cache: a fresh process (memory cleared) reuses the probe without measuring
    path = probe_cache_path()
    assert path == tmp_path / "cache" / "probes.json" and path.exists()
    stored = json.loads(path.read_text())
    import tabtune

    assert any(tabtune.__version__ in k for k in stored["entries"])  # version-keyed
    clear_probe_cache()
    n_calls = len(calls)
    again = probe.probe(fake_predict, X, key=("quad", 10, 3, "cpu", "fp32"))
    assert again == res and len(calls) == n_calls
    path.write_text("{not json")  # corrupt: tolerated, rewritten
    clear_probe_cache()
    probe.probe(fake_predict, X, key=("quad", 10, 3, "cpu", "fp32"))
    assert len(calls) > n_calls and json.loads(path.read_text())["format"] == 1
    clear_probe_cache(disk=True)
    assert not path.exists()
    monkeypatch.setenv("TABTUNE_SCALE_CACHE", "off")
    assert probe_cache_path() is None
    probe.probe(fake_predict, X, key=("quad", 11, 3, "cpu", "fp32"))
    assert not path.exists()
    clear_probe_cache()


# ===================================================================== pipelined stream
def test_stream_pipelined_overlap_order_and_errors():
    import time

    from tabtune.scale import predict_stream

    def source(n=8, fail_at=None):
        for i in range(n):
            if i == fail_at:
                raise OSError("disk gone")
            time.sleep(0.02)  # slow read / parse
            yield pd.DataFrame({"x": np.arange(i * 50, (i + 1) * 50, dtype=float)})

    def model(X):
        time.sleep(0.02)  # sleeps release the GIL like torch kernels
        return X["x"].to_numpy() * 2

    seq = predict_stream(model, source(), None, batch_rows=50, prefetch=0)
    par = predict_stream(model, source(), None, batch_rows=50, prefetch=2)
    for rep in (seq, par):
        np.testing.assert_array_equal(rep.predictions["prediction"], np.arange(400) * 2.0)
        assert rep.rows == 400 and rep.batches == 8 and rep.compute_seconds >= 0.15
    assert seq.overlap == pytest.approx(0, abs=0.05) and par.overlap > 0.25
    assert par.seconds < seq.seconds and "overlapped" in str(par)
    names = {"tabtune-stream-reader", "tabtune-stream-writer"}

    class Sink:
        def write(self, text):
            raise RuntimeError("sink full")

    for kwargs, exc in (({"source": source(fail_at=3)}, OSError),
                        ({"source": source(), "output": Sink()}, RuntimeError),
                        ({"source": source(), "fn": lambda X: 1 / 0}, ZeroDivisionError)):
        fn = kwargs.pop("fn", model)
        with pytest.raises(exc):
            predict_stream(fn, kwargs["source"], kwargs.get("output"), batch_rows=50, prefetch=2)
        assert not names & {t.name for t in threading.enumerate()}  # threads joined


# ===================================================================== time series
def _ts_panel(n_items=40, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i, length in enumerate(rng.integers(20, 90, size=n_items)):
        t = pd.date_range("2024-01-01", periods=int(length), freq="D")
        y = 10 + 3 * np.sin(np.arange(length) * 2 * np.pi / 7) + rng.normal(size=length)
        frames.append(pd.DataFrame({"item": f"s{i:03d}", "ts": t, "y": y}))
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed)


def _ts_pipe(model="SeasonalNaive", **forecast):
    from tabtune.TimeSeries import TimeSeriesPipeline

    params = {"prediction_length": 7, "quantile_levels": [0.1, 0.5, 0.9], **forecast}
    return TimeSeriesPipeline(model, forecast_params=params, tuning_params={"device": "cpu"})


def test_scaled_forecaster_equals_unbatched_shards_and_streams(tmp_path, cpu):
    from tabtune.scale import ScaledForecaster, ScalePlan
    from tabtune.TimeSeries import TimeSeriesSchema

    warnings.filterwarnings("ignore")
    df = _ts_panel()
    schema = TimeSeriesSchema(target="y", timestamp="ts", item_id="item")
    # context_length=30: the plan trims histories exactly as the pipeline cuts its panel
    ref = _ts_pipe(context_length=30).fit(df, schema).predict()
    for plan in ({"item_batch": 6}, {"item_batch": 5, "devices": ("cpu:0", "cpu:1", "cpu:2")}):
        fc = ScaledForecaster(_ts_pipe(context_length=30), plan=plan, schema=schema,
                              hardware=cpu).fit(df)
        got = fc.predict()
        assert fc.plan_.context_length == 30 and fc.plan_.trim
        assert len(fc.history_.frame) == df.groupby("item").size().clip(upper=30).sum()
        assert got.item_ids == ref.item_ids and got.metadata["scale"]["batches"] >= 7
        for name in ("point", "quantiles", "timestamps"):
            np.testing.assert_array_equal(getattr(got, name), getattr(ref, name))
    assert fc.stats_["devices"] == ["cpu:0", "cpu:1", "cpu:2"] and "last predict" in fc.explain()
    # new frame, by model name, policy item batch
    by_name = ScaledForecaster("SeasonalNaive", horizon=7, schema=schema,
                               forecast_params={"quantile_levels": [0.1, 0.5, 0.9]},
                               pipeline_params={"tuning_params": {"device": "cpu"}}).fit(df)
    assert isinstance(by_name.plan_.item_batch, int) and by_name.plan_.weight_free
    np.testing.assert_array_equal(by_name.predict(df).point,
                                  _ts_pipe().fit(df, schema).predict().point)
    # streams: items split across read batches are carried over; CSV and Parquet
    grouped = df.sort_values("item", kind="mergesort")
    csv, pq = tmp_path / "h.csv", tmp_path / "h.parquet"
    grouped.to_csv(csv, index=False)
    grouped.to_parquet(pq, index=False)
    expect = ref.to_pandas()
    for src, out in ((csv, tmp_path / "f.parquet"), (pq, tmp_path / "f.csv")):
        rep = fc.forecast_stream(str(src), str(out), batch_rows=97)
        back = pd.read_parquet(out) if out.suffix == ".parquet" else pd.read_csv(out)
        assert rep.items == 40 and rep.rows == len(df) and rep.forecast_rows == 40 * 7
        np.testing.assert_array_equal(back["item"], expect["item"])
        np.testing.assert_allclose(back[["point", "0.1", "0.9"]], expect[["point", "0.1", "0.9"]])
    with pytest.raises(ValueError, match="grouped by"):
        fc.forecast_stream(df, None, batch_rows=50)  # shuffled source
    # the plan reads the spec's context window without loading weights
    big = ScalePlan.for_forecast("Chronos2", (10_000, 50_000), horizon=24, hardware=cpu)
    assert (big.context_length, big.trim, big.item_batch) == (8_192, True, "probe")
    assert "8,192" in big.explain()


def test_scaled_forecaster_oom_ladder_precision_and_cpu_fallback(isolated_ts_registry):
    from tabtune.config.schemas import ForecastConfig
    from tabtune.models.TimeSeries.base import AdapterOutput, TSFMAdapter
    from tabtune.registry import TimeSeriesModelSpec, register_time_series_model
    from tabtune.scale import ScaledForecaster
    from tabtune.TimeSeries import TimeSeriesSchema

    class Fragile(TSFMAdapter):
        """OOMs above ``LIMIT[dtype]`` items, and always on a 'cuda' device."""

        supported_dtypes = ("float32", "bfloat16")
        LIMIT = {"float32": 3, "bfloat16": 10**9}
        seen: list = []

        def __init__(self, spec, **kw):
            super().__init__(spec, **kw)
            self.dtype = self.model_params.get("dtype", "float32")

        def load(self):
            self._model = "weights"

        def forecast(self, panel, config: ForecastConfig):
            type(self).seen.append((self.device, self.dtype, len(panel)))
            if self.device.startswith("cuda") or len(panel) > self.LIMIT[self.dtype]:
                raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
            last = np.array([v[~np.isnan(v)][-1] for v in panel.values])
            return AdapterOutput(point=np.repeat(last[:, None], config.prediction_length, 1))

    register_time_series_model(TimeSeriesModelSpec(name="Fragile", family="test", adapter=Fragile,
                                                   default_checkpoint="x", checkpoints=("x",)))
    df = _ts_panel(n_items=12)
    schema = TimeSeriesSchema(target="y", timestamp="ts", item_id="item")
    fc = ScaledForecaster(_ts_pipe("Fragile", quantile_levels=[]), plan={"item_batch": 8},
                          schema=schema).fit(df)
    Fragile.seen = []
    got = fc.predict()  # halves 8 -> 4 -> 2 (fits in fp32)
    sizes = [n for _, _, n in Fragile.seen]
    assert sizes[:3] == [8, 4, 2] and max(sizes[2:]) <= 3 and sum(sizes[2:]) == 12
    assert fc.stats_["oom_recoveries"] >= 2 and fc.stats_["final_item_batch"]["cpu"] == 2
    last = df.sort_values(["item", "ts"]).groupby("item")["y"].last().to_numpy()
    np.testing.assert_array_equal(got.point[:, 0], last)
    # fp32 never fits -> the ladder switches the adapter to bfloat16 and restarts at 8
    Fragile.LIMIT = {"float32": 0, "bfloat16": 10**9}
    fc2 = ScaledForecaster(_ts_pipe("Fragile", quantile_levels=[]),
                           plan={"item_batch": 8}, schema=schema).fit(df)
    np.testing.assert_array_equal(fc2.predict().point[:, 0], last)
    assert fc2.pipeline_.adapter_.dtype == "bfloat16"
    # on a (pretend) GPU that always OOMs: falls back to the CPU and finishes
    Fragile.LIMIT = {"float32": 10**9, "bfloat16": 10**9}
    fc3 = ScaledForecaster(_ts_pipe("Fragile", quantile_levels=[]),
                           plan={"item_batch": 6, "devices": ("cuda:0",)}, schema=schema).fit(df)
    fc3.pipeline_.adapter_.device = "cuda:0"
    np.testing.assert_array_equal(fc3.predict().point[:, 0], last)
    assert fc3.pipeline_.adapter_.device == "cpu" and fc3._executors[0].device == "cpu"


# ===================================================================== strategy race
def test_plan_strategy_race(cpu):
    import pickle

    from tabtune.scale import ScaledModel, ScalePlan

    X, y = make_clf(n=1_500, d=5, k=3, seed=1)
    kw = dict(hardware=cpu, y=y, max_context_rows=200)
    plain = ScalePlan.auto(knn_clf(), X, **kw)
    assert plain.race == () and "race" not in plain.explain()
    tuned = ScalePlan.auto(knn_clf(), X, tune=True, budget_s=30, **kw)
    rows = list(tuned.race)
    raced = {r["strategy"] for r in rows if r["rung"] is not None}
    assert {"retrieval", "coreset", "router"} <= raced and "full" not in raced  # n > R
    winners = [r for r in rows if r["status"] == "winner"]
    assert len(winners) == 1 and winners[0]["strategy"] in (tuned.strategy, "bagging")
    assert tuned.race_info["metric"] == "log_loss" and not tuned.race_info["stopped_early"]
    assert min(r["rows"] for r in rows if r["rung"] == 1) > max(r["rows"] for r in rows
                                                                if r["rung"] == 0)
    text = tuned.explain()
    assert "strategy race" in text and "successive halving" in text and "winner" in text
    assert pickle.loads(pickle.dumps(tuned)) == tuned and json.dumps(tuned.to_dict())
    again = ScalePlan.auto(knn_clf(), X, tune=True, budget_s=30, **kw)  # deterministic
    assert [(r["strategy"], r["score"]) for r in again.race] == \
        [(r["strategy"], r["score"]) for r in rows]
    # the budget stops the race early but still returns a plan
    rushed = ScalePlan.auto(knn_clf(), X, tune=True, budget_s=1e-6, **kw)
    assert rushed.race_info["stopped_early"] and rushed.strategy in ("bagging", "retrieval",
                                                                     "coreset", "router")
    # regression: RMSE; full is admissible when n <= R; ScaledModel accepts {'tune': True}
    Xr, yr = make_reg(n=600)
    reg = ScaledModel(knn_reg(), plan={"tune": True, "budget_s": 20}, hardware=cpu).fit(Xr, yr)
    assert reg.plan_.race_info["metric"] == "rmse"
    assert "full" in {r["strategy"] for r in reg.plan_.race if r["rung"] is not None}
    assert np.isfinite(reg.predict(Xr.iloc[:10])).all()
    with pytest.raises(ValueError, match="y="):
        ScalePlan.auto(knn_clf(), X, hardware=cpu, tune=True)
