"""Planner, chunk and precision tests of the Scale Engine (no model weights)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, make_clf, tiny_tabiclv2_checkpoint, tiny_tabiclv2_pipeline

pytestmark = pytest.mark.scale

GOLDEN = Path(__file__).parent / "data" / "scale_plans_golden.json"


@pytest.fixture(scope="module")
def cpu():
    from tabtune.scale import Hardware

    return Hardware.cpu(memory_gb=16)


# ===================================================================== default plans
def _classic_ratio_rule(ratio: float) -> str:
    """The classic n/R rows of the rule table (without the removed tight-budget branch)."""
    if ratio <= 1.25:
        return "subsample"
    if ratio <= 4:
        return "bagging"
    return "retrieval" if ratio <= 50 else "router"


def test_default_plans_equal_the_previous_planner_except_the_coreset_branch(cpu):
    """Every registry model's default plan equals the 0.2.4 planner's (golden file), except
    where 0.2.4 planned ``coreset`` for a tight budget (R < 2,048): that now follows n/R."""
    import sys

    sys.path.insert(0, str(GOLDEN.parent))
    try:
        from make_scale_plans_golden import dump
    finally:
        sys.path.pop(0)
    old = json.loads(GOLDEN.read_text())
    new = dump()
    assert set(new) == set(old)
    changed = []
    for key, was in old.items():
        now = new[key]
        if now == was:
            continue
        changed.append(key)
        budget = was[-1]
        n = int(key.split("|")[2])
        assert was[0] == "coreset" and budget < 2_048, (key, was, now)
        assert now[0] == _classic_ratio_rule(n / budget), (key, now)
        # features, classes, chunk, precision and devices are untouched; the context cache
        # follows the strategy (one live context or many)
        assert now[2:9] == was[2:9] and now[-1] == budget, (key, was, now)
    assert changed, "the coreset branch should have changed some plans"


def test_tight_budget_no_longer_plans_coreset(cpu):
    from tabtune.scale import ScalePlan

    plan = ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, max_context_rows=1_000)
    assert plan.strategy == "retrieval" and "coreset" not in plan.explain()
    assert "4R < n <= 50R" in plan.explain()
    asked = ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, max_context_rows=1_000,
                           strategy="coreset")
    assert asked.strategy == "coreset" and asked.strategy_params == {"size": 1_000,
                                                                     "method": "kmeans"}
    assert ScalePlan.auto("TabICLv2", (1_100, 10), hardware=cpu,
                          max_context_rows=1_000).strategy == "subsample"


# ===================================================================== limit metadata
@pytest.mark.parametrize("model, n, strategy, budget", [
    # documented operating limits (row_limit='runs'): whole table up to that limit
    ("TabPFNv3", 1_000_000, "full", 1_000_000),
    ("TabPFNv35", 1_000_000, "full", 1_000_000),
    ("TabPFNv35Fast", 1_000_000, "full", 1_000_000),
    ("TabICLv2", 1_000_000, "full", 1_000_000),
    ("TabICL", 500_000, "full", 500_000),
    ("KumoTabular", 200_000, "full", 200_000),
    ("TabPFNv26", 50_000, "full", 50_000),
    ("EXAONETabular", 100_000, "full", 100_000),
    # models that reduce their own context get every row
    ("TabDPT", 1_000_000, "full", None),
    ("LightPFN", 1_000_000, "full", None),
    ("FirePFN", 5_000_000, "full", None),
    # beyond the documented limit a context strategy takes over
    ("TabPFNv35", 1_000_001, "subsample", 1_000_000),
    ("TabICLv2", 2_000_000, "bagging", 1_000_000),
    ("TabICL", 1_000_000, "bagging", 500_000),
    ("TabPFNv26", 100_000, "bagging", 50_000),
    ("TabPFN", 30_000, "bagging", 10_000),
    ("Nori", 50_000, "full", 50_000),
    ("Nori", 100_000, "bagging", 50_000),
    # no documented limit: the practical budget stays
    ("Causilo15", 100_000, "bagging", 50_000),
    ("TabLDM", 100_000, "bagging", 50_000),
])
def test_row_limit_runs_follows_documented_operating_limits(cpu, model, n, strategy, budget):
    from tabtune.scale import ScalePlan

    plan = ScalePlan.auto(model, (n, 20), hardware=cpu, row_limit="runs")
    assert (plan.strategy, plan.limits["row_budget"]) == (strategy, budget), plan.explain()
    assert plan.limits["row_limit"] == "runs"


@pytest.mark.parametrize("model, n, strategy, budget", [
    # the default (validated) limits are the 0.2.4 ones
    ("TabICLv2", 1_000_000, "bagging", 500_000),
    ("TabPFNv35", 1_000_000, "retrieval", 50_000),
    ("TabICL", 500_000, "retrieval", 50_000),
    ("TabPFNv26", 50_000, "retrieval", 10_000),
    ("KumoTabular", 200_000, "bagging", 50_000),
    ("TabDPT", 1_000_000, "retrieval", 50_000),
    ("LightPFN", 1_000_000, "retrieval", 50_000),
    ("Nori", 100_000, "bagging", 50_000),
])
def test_raised_limits_are_opt_in(cpu, model, n, strategy, budget):
    from tabtune.scale import ScalePlan

    plan = ScalePlan.auto(model, (n, 20), hardware=cpu)
    assert (plan.strategy, plan.limits["row_budget"]) == (strategy, budget), plan.explain()
    assert plan.limits["row_limit"] == "validated"
    assert ScalePlan.auto(model, (n, 20), hardware=cpu, row_limit="validated") == plan


def test_limit_metadata_is_reported(cpu):
    from tabtune.registry import get_model_spec
    from tabtune.scale import ScalePlan

    env = get_model_spec("TabICLv2").envelope
    assert (env.max_rows, env.run_rows, env.pretrained_rows, env.manages_context) == \
        (500_000, 1_000_000, 48_000, False)
    assert env.check(n_rows=200_000, n_features=20) == []      # pretrained_rows is never a violation
    assert get_model_spec("TabDPT").envelope.manages_context
    v35 = get_model_spec("TabPFNv35").envelope
    assert (v35.max_rows, v35.max_features, v35.run_rows) == (None, None, 1_000_000)
    envelope = get_model_spec("TabICLv2").to_dict()["envelope"]
    assert envelope["pretrained_rows"] == 48_000 and envelope["run_rows"] == 1_000_000

    plan = ScalePlan.auto("TabICLv2", (200_000, 20), hardware=cpu)
    text = plan.explain()
    assert plan.strategy == "full" and "pretrained / validated" in text
    assert "pretrained_rows=48,000, run_rows=1,000,000 (row_limit='validated')" in text
    assert plan.limits["pretrained_rows"] == 48_000 and plan.limits["run_rows"] == 1_000_000
    small = ScalePlan.auto("TabICLv2", (40_000, 20), hardware=cpu)
    assert small.strategy == "full" and "pretrained / validated" not in small.explain()

    strict = ScalePlan.auto("TabICLv2", (200_000, 20), hardware=cpu, row_limit="pretrained")
    assert strict.strategy != "full" and strict.limits["row_budget"] == 48_000
    assert "pretrained_rows" in strict.explain()
    assert ScalePlan.auto("Mitra", (20_000, 20), hardware=cpu,
                          row_limit="pretrained").limits["row_budget"] == 10_000
    lp = ScalePlan.auto("LightPFN", (200_000, 20), hardware=cpu, row_limit="pretrained")
    assert lp.limits["row_budget"] == 60_000 and lp.strategy != "full"
    # manages_context: an explain line by default, every row only with row_limit='runs'
    dpt = ScalePlan.auto("TabDPT", (300_000, 20), hardware=cpu)
    assert dpt.strategy == "retrieval" and "row_limit='runs' gives it every row" in dpt.explain()
    assert "reduces an oversized context itself" in ScalePlan.auto(
        "TabDPT", (300_000, 20), hardware=cpu, row_limit="runs").explain()
    # an explicit budget always wins
    forced = ScalePlan.auto("TabDPT", (300_000, 20), hardware=cpu, max_context_rows=10_000,
                            row_limit="runs")
    assert forced.strategy != "full" and forced.limits["row_budget"] == 10_000
    with pytest.raises(ValueError, match="row_limit"):
        ScalePlan.auto("TabICLv2", (10, 2), hardware=cpu, row_limit="hard")


# ===================================================================== n_jobs
@pytest.mark.parametrize("n_jobs, expected", [(None, None), (1, 1), (2, 2), (10_000, "cores"),
                                              (-1, "cores")])
def test_tabicl_n_jobs_caps_threads(tmp_path, monkeypatch, n_jobs, expected):
    """``n_jobs=k`` means k threads (it meant all cores: ``max`` instead of ``min``)."""
    import multiprocessing as mp
    import warnings

    import torch

    X, y = make_clf(n=80, d=4, k=2, seed=0)
    from tabtune import TabularPipeline

    params = {"model_path": tiny_tabiclv2_checkpoint(tmp_path), "allow_auto_download": False,
              "n_estimators": 1, "device": "cpu"}
    if n_jobs is not None:
        params["n_jobs"] = n_jobs
    pipe = TabularPipeline("TabICLv2", task_type="classification", tuning_strategy="inference",
                           model_params=params)
    pipe.fit(X.iloc[:60], y.iloc[:60])
    assert pipe.model.n_jobs == n_jobs          # the pipeline no longer forces n_jobs=1
    calls: list[int] = []
    real = torch.set_num_threads
    monkeypatch.setattr(torch, "set_num_threads", lambda n: (calls.append(n), real(n))[1])
    before = torch.get_num_threads()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.predict_proba(X.iloc[60:])
    assert torch.get_num_threads() == before
    if expected is None:
        assert calls == []                      # None: torch's own thread count is left alone
    else:
        want = mp.cpu_count() if expected == "cores" else min(expected, mp.cpu_count())
        assert calls and calls[0] == want


# ===================================================================== throughput chunk
class _Clock:
    """A fake timer: every ``predict`` call advances it by ``cost(rows)`` seconds."""

    def __init__(self, cost):
        self.t, self.cost, self.calls = 0.0, cost, []

    def predict(self, chunk):
        self.calls.append(len(chunk))
        self.t += self.cost(len(chunk))

    def __call__(self):
        return self.t


def test_probe_throughput_keeps_largest_unless_smaller_pays():
    from tabtune.scale.memory import probe_throughput, throughput_candidates

    assert throughput_candidates(2048) == (256, 512, 1024, 2048)
    assert throughput_candidates(100) == (100,)
    assert throughput_candidates(300, floor=64) == (75, 150, 300)
    X = pd.DataFrame({"a": np.arange(2048.0)})
    # superlinear cost per call: small chunks are much faster per row -> smaller chunk chosen
    quad = _Clock(lambda n: 1e-3 + 1e-6 * n * n)
    res = probe_throughput(quad.predict, X, (256, 512, 1024, 2048), repeats=3, timer=quad)
    assert res.chosen == 256 and res.gain > 0.5 and res.rows == 2048 and res.repeats == 3
    assert sum(quad.calls) == 3 * 4 * 2048          # every candidate predicts the same rows
    # linear cost with a fixed overhead per call: the largest chunk is fastest and is kept
    lin = _Clock(lambda n: 1e-2 + 1e-5 * n)
    res = probe_throughput(lin.predict, X, (256, 512, 1024, 2048), timer=lin)
    assert res.chosen == 2048 and res.gain == 0.0
    # a gain below min_gain does not move the chunk (noise guard): 5% faster at 1024
    near = _Clock(lambda n: 1e-5 * n * (1.0 if n > 1024 else 0.95))
    assert probe_throughput(near.predict, X, (1024, 2048), timer=near).chosen == 2048
    assert probe_throughput(near.predict, X, (1024, 2048), timer=near, min_gain=0.02).chosen == 1024
    assert "ms/row" in res.describe()
    with pytest.raises(ValueError, match="query rows"):
        probe_throughput(lin.predict, X.iloc[:100], (256,), timer=lin)


def test_chunk_size_probe_time_plan_and_model(tmp_path, cpu, caplog):
    from tabtune.scale import MemoryProbe, ScaledModel, ScalePlan

    plan = ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu, chunk_size="probe-time")
    assert plan.chunk_size == "probe-time" and "probe-time" in plan.explain()
    assert ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu).chunk_size == "probe"  # default
    with pytest.raises(ValueError, match="chunk_size"):
        ScalePlan(chunk_size="fastest")
    X, y = make_clf(n=300, d=4, k=2, seed=0)
    probe = MemoryProbe(sizes=(16, 32), max_chunk=256, persist=False)
    with caplog.at_level(logging.INFO, logger="tabtune.scale"):
        m = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan={"chunk_size": "probe-time"},
                        hardware=cpu, probe=probe).fit(X, y)
    notices = [r for r in caplog.records if "[scale] experimental: chunk_size" in r.getMessage()]
    assert len(notices) == 1
    assert m.throughput_ is not None and m.throughput_.sizes == (64, 128, 256)
    assert m.chunk_size_ in (64, 128, 256) and "throughput probe" in m.summary()["throughput"]
    assert m.predict_proba(X.iloc[:20]).shape == (20, 2)
    plain = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan={"chunk_size": "probe"},
                        hardware=cpu, probe=probe).fit(X, y)
    assert plain.throughput_ is None and plain.summary()["throughput"] is None


def test_probe_time_never_returns_the_untimed_memory_chunk(monkeypatch):
    """Bug fix: when the largest timed size wins, the timed size is used, not the (larger,
    never timed) memory-probe chunk."""
    import tabtune.scale.memory as memory
    from tabtune.scale.scaled import _TIME_PROBE_ROWS, ScaledModel

    def fastest_is_largest(fn, X, sizes, **kw):
        sizes = tuple(sorted(sizes))
        return memory.ThroughputResult(sizes, tuple(1.0 for _ in sizes),
                                       tuple((1.0, 1.0) for _ in sizes), sizes[-1], 1,
                                       sizes[-1], 0.0, 0.1)

    monkeypatch.setattr(memory, "probe_throughput", fastest_is_largest)
    model = ScaledModel.__new__(ScaledModel)
    X = pd.DataFrame({"a": np.arange(5_000.0)})
    chunk = model._time_chunk(lambda part: None, X, 50_000)     # memory probe: 50,000 rows
    assert chunk == _TIME_PROBE_ROWS and chunk in model.throughput_.sizes
    assert model._time_chunk(lambda part: None, X, 100) == 100  # one candidate: the chunk itself


# ===================================================================== precision probe
def test_compare_precisions_tolerances():
    from tabtune.scale.precision import compare_precisions

    rng = np.random.default_rng(0)
    X = np.zeros((200, 3))
    p = rng.dirichlet(np.ones(3), size=200)

    def ref(_):
        return p

    def noisy(scale):
        q = p + scale * rng.normal(size=p.shape)
        q = np.clip(q, 1e-9, None)
        return lambda _: q / q.sum(axis=1, keepdims=True)

    ok = compare_precisions(ref, noisy(1e-5), X, task="classification")
    assert ok.ok and ok.max_abs_gap < 1e-3 and ok.argmax_agreement == 1.0 and ok.rel_error is None
    bad = compare_precisions(ref, noisy(0.05), X, task="classification")
    assert not bad.ok and "probability gap" in bad.reason
    # small gap but flipped classes: refused on argmax agreement
    flat = np.full((200, 2), 0.5)
    flat[:, 0] += 1e-4
    flip = flat[:, ::-1]
    res = compare_precisions(lambda _: flat, lambda _: flip, X, task="classification")
    assert not res.ok and res.argmax_agreement == 0.0 and "argmax" in res.reason
    assert not compare_precisions(ref, lambda _: np.full_like(p, np.nan), X,
                                  task="classification").ok
    yhat = rng.normal(10.0, 2.0, size=200)
    good = compare_precisions(lambda _: yhat, lambda _: yhat + 1e-4, X, task="regression")
    assert good.ok and good.argmax_agreement is None and good.rel_error < 1e-3
    worse = compare_precisions(lambda _: yhat, lambda _: yhat + 0.5, X, task="regression")
    assert not worse.ok and worse.rel_error > 0.1 and worse.to_dict()["precision"] == "bf16"
    assert compare_precisions(lambda _: yhat, lambda _: yhat + 0.5, X, task="regression",
                              rel_error_tol=1.0).ok


def test_precision_check_is_opt_in_and_probes_query_rows(tmp_path, cpu, monkeypatch):
    import tabtune.scale.precision as prec
    from tabtune.scale import ScaledModel, ScalePlan

    plain = ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu)
    assert plain.precision_check is False and "checked" not in plain.explain()
    with pytest.raises(ValueError, match="precision"):  # no 'auto-checked' alias
        ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu, precision="auto-checked")
    asked = ScalePlan.auto("TabICLv2", (1_000, 10), hardware=cpu, precision="bf16",
                           precision_check=True)
    assert asked.precision == "bf16" and "checked against fp32" in asked.explain()
    assert asked.to_dict()["precision_check"] is True

    X, y = make_clf(n=200, d=4, k=2, seed=0)
    Xq, _ = make_clf(n=50, d=4, k=2, seed=7)
    kw = {"chunk_size": 64, "precision": "bf16"}
    # no check: bf16 is used as planned, the ladder may lower precision
    m0 = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan=dict(kw), hardware=cpu).fit(X, y)
    assert m0.precision_check_ is None and m0.plan_.precision == "bf16"
    assert m0.summary()["precision_check"] is None
    # tolerant check: accepted on the first query batch (not the context rows), bf16 kept
    monkeypatch.setattr(prec, "PROBA_GAP_TOL", 1.0)
    monkeypatch.setattr(prec, "ARGMAX_AGREEMENT_TOL", 0.0)
    seen: list[pd.DataFrame] = []
    real = prec.compare_precisions

    def spy(ref, low, Xp, **kw):
        seen.append(Xp)
        return real(ref, low, Xp, **kw)

    monkeypatch.setattr(prec, "compare_precisions", spy)
    m1 = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan=dict(kw, precision_check=True),
                     hardware=cpu).fit(X, y)
    assert m1.precision_check_ is None and not seen         # nothing probed at fit
    m1.predict_proba(Xq)
    assert m1.precision_check_.ok and m1.plan_.precision == "bf16"
    assert m1.precision_check_.rows == 50 and len(seen) == 1
    np.testing.assert_array_equal(seen[0].to_numpy(), Xq.to_numpy())
    assert m1._executors[0].policy.precision_fallback == ()     # no unchecked lowering
    m1.predict_proba(Xq)
    assert len(seen) == 1                                       # once per fit
    # impossible tolerance: refused, fp32 used and explained
    monkeypatch.setattr(prec, "PROBA_GAP_TOL", -1.0)
    m2 = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan=dict(kw, precision_check=True),
                     hardware=cpu).fit(X, y)
    got = m2.predict_proba(Xq.iloc[:30])
    assert not m2.precision_check_.ok and m2.plan_.precision == "fp32"
    assert "refused by the probe" in m2.plan_.explain()
    assert m2._executors[0].precision == "fp32"
    assert m2.summary()["precision_check"]["ok"] is False
    ref = ScaledModel(tiny_tabiclv2_pipeline(tmp_path), plan={"chunk_size": 64, "precision": "fp32"},
                      hardware=cpu).fit(X, y)
    np.testing.assert_allclose(got, ref.predict_proba(Xq.iloc[:30]), atol=1e-6)


# ===================================================================== measured rule table
def test_classic_rules_stay_the_default(cpu, caplog):
    from tabtune.scale import ScalePlan
    from tabtune.scale.plan import DEFAULT_ROW_LIMIT, DEFAULT_RULES

    assert DEFAULT_RULES == "classic" and DEFAULT_ROW_LIMIT == "validated"
    with caplog.at_level(logging.INFO, logger="tabtune.scale"):
        classic = ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, max_context_rows=1_000)
    assert not any("experimental" in r.getMessage() for r in caplog.records)
    assert "rules='measured'" not in classic.explain()
    with pytest.raises(ValueError, match="rules='measured'"):
        ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, max_context_rows=1_000, prefer="speed")
    with pytest.raises(ValueError, match="rules must be"):
        ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, rules="best")
    with pytest.raises(ValueError, match="prefer must be"):
        ScalePlan.auto("TabICLv2", (20_000, 10), hardware=cpu, rules="measured", prefer="cheap")


@pytest.mark.parametrize("n, R, kw, strategy", [
    (900, 1_000, {}, "full"),
    (1_250, 1_000, {}, "bagging"),              # two bags beat one subsample at 1.25 R
    (1_800, 1_000, {}, "bagging"),
    (1_250, 1_000, {"prefer": "balanced"}, "bagging"),
    (2_000, 1_000, {}, "retrieval"),
    (20_000, 1_000, {}, "retrieval"),
    (200_000, 1_000, {}, "retrieval"),          # the classic table says router (n > 50 R)
    (100_000, 10_000, {}, "retrieval"),
    (20_000, 1_000, {"prefer": "speed"}, "subsample"),
    (20_000, 1_000, {"prefer": "balanced"}, "bagging"),                    # n_query unknown
    (20_000, 1_000, {"prefer": "balanced", "n_query": 2_000}, "retrieval"),  # 65k vs 48k rows
    (20_000, 1_000, {"prefer": "balanced", "n_query": 200_000}, "bagging"),
    (500_000, 50_000, {"prefer": "balanced", "n_query": 200}, "retrieval"),
    (500_000, 50_000, {"prefer": "balanced", "n_query": 2_000}, "bagging"),      # 4.0x
    (500_000, 50_000, {"prefer": "balanced", "n_query": 100_000}, "bagging"),
    (500_000, 50_000, {"prefer": "accuracy", "n_query": 100_000}, "retrieval"),
])
def test_measured_rule_table(cpu, caplog, n, R, kw, strategy):
    from tabtune.scale import ScalePlan

    with caplog.at_level(logging.INFO, logger="tabtune.scale"):
        plan = ScalePlan.auto("TabICLv2", (n, 10), hardware=cpu, max_context_rows=R,
                              rules="measured", **kw)
    assert plan.strategy == strategy, plan.explain()
    assert sum("[scale] experimental: rules='measured'" in r.getMessage()
               for r in caplog.records) == 1
    text = plan.explain()
    if strategy != "full":
        assert "rules='measured' (experimental): " in text and "n/R" in text
    if "n_query" in kw:
        assert "Forward rows for" in text
    # an explicit strategy still wins
    forced = ScalePlan.auto("TabICLv2", (n, 10), hardware=cpu, max_context_rows=R,
                            rules="measured", strategy="router", **kw)
    assert forced.strategy == "router"


def test_forward_rows_model_matches_the_harness_counts():
    from tabtune.scale.plan import forward_rows

    # baseline grid, R=1000, n=20000, 2,000 queries: bagging 16 x (1000 + 2000), retrieval
    # 63 groups x 1000 + 2000, one subsample 1000 + 2000
    assert forward_rows("bagging", 20_000, 1_000, 2_000) == 48_000
    assert forward_rows("retrieval", 20_000, 1_000, 2_000) == 65_000
    assert forward_rows("subsample", 20_000, 1_000, 2_000) == 3_000
    # large budgets: a retrieval context is the union of 32 x 1,024 neighbours at most
    assert forward_rows("retrieval", 500_000, 50_000, 3_200) == 100 * 32_768 + 3_200
    assert math.ceil(3_200 / 32) == 100
    with pytest.raises(ValueError):
        forward_rows("router", 10, 5, 1)


def test_race_log_loss_is_clipped_at_1e7():
    from tabtune.scale.race import _resolve_metric

    _, score, higher = _resolve_metric("log_loss", "classification", True)
    labels = np.array([0, 1])
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert not higher
    # one true-class zero costs -log(1e-7) / 2 rows, not -log(1e-15) / 2
    assert score(np.array([1, 1]), proba, labels) == pytest.approx(-np.log(1e-7) / 2, rel=1e-6)


def test_race_still_runs_end_to_end(cpu):
    from tabtune.scale import ScalePlan

    X, y = make_clf(n=1_500, d=5, k=3, seed=1)
    plan = ScalePlan.auto(knn_clf(), X, hardware=cpu, y=y, max_context_rows=200, tune=True,
                          budget_s=30)
    assert plan.race_info["winner"] in ("bagging", "subsample", "retrieval", "coreset", "router")
    assert "gate_n_se" not in plan.race_info
