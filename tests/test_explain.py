"""Tests for tabtune.explain (Shapley, interactions, global, counterfactuals,
reason codes, data valuation)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg, xrfm_pipeline

pytestmark = pytest.mark.explain


# --------------------------------------------------------------------------- stubs
class FuncModel:
    """Deterministic regression stub ``y = fn(X)`` (``fit`` is a no-op)."""

    def __init__(self, fn):
        self.fn = fn

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(self.fn(np.asarray(X, dtype=float)), dtype=float)


def _rng_frame(n=80, d=5, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, d)), columns=[f"f{i}" for i in range(d)])


def _flipped_context(seed=0):
    X, y = make_clf(n=200, d=5, k=2, seed=seed)
    Xc, yc = X.iloc[:120], y.iloc[:120].copy()
    Xv, yv = X.iloc[120:], y.iloc[120:]
    flip = np.random.default_rng(seed).choice(120, 12, replace=False)
    yc.iloc[flip] = 1 - yc.iloc[flip]
    label = np.zeros(120)
    label[flip] = 1
    return Xc, yc, Xv, yv, label


# --------------------------------------------------------------------------- import
def test_lazy_import_does_not_load_torch():
    code = ("import sys, tabtune.explain as e; "
            "assert 'torch' not in sys.modules, 'torch imported'; "
            "e.ICLExplainer; assert 'torch' not in sys.modules; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]


# --------------------------------------------------------------------------- shapley axioms
@pytest.mark.parametrize("removal", ["recontext", "impute"])
def test_exact_efficiency_knn(removal):
    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=160, d=5)
    ex = ICLExplainer(knn_clf(), method="exact", removal=removal).fit(X, y)
    e = ex.explain(X.iloc[:8])
    assert e.values.shape == (8, 5, 3) and e.removal == removal
    total = np.asarray(e.base_value) + e.values.sum(axis=1)
    np.testing.assert_allclose(total, e.prediction, atol=1e-6)
    # f(x) is the model's own prediction (v(N) of both games)
    np.testing.assert_allclose(e.prediction, ex.adapter.predict_proba(X.iloc[:8]), atol=1e-6)
    if removal == "recontext":  # v(∅) = class prior of the context
        np.testing.assert_allclose(e.base_value, y.value_counts(normalize=True).sort_index(),
                                   atol=1e-12)


def test_recontext_regression_efficiency_and_prior():
    from tabtune.explain import ICLExplainer

    X, y = make_reg(n=120, d=4)
    ex = ICLExplainer(knn_reg(), method="exact").fit(X, y)
    e = ex.explain(X.iloc[:5])
    assert e.removal == "recontext" and e.values.shape == (5, 4)
    assert e.base_value == pytest.approx(float(y.mean()))
    np.testing.assert_allclose(e.base_value + e.values.sum(1), ex.predict_output(X.iloc[:5]),
                               atol=1e-6)


def test_symmetry_identical_features():
    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=150, d=3, k=2)
    X["f0_copy"] = X["f0"]
    # recontext with a KNN: the two copies are interchangeable in every coalition
    e = ICLExplainer(knn_clf(), method="exact", removal="recontext").fit(X, y).explain(
        X.iloc[:6])
    np.testing.assert_allclose(e.values[:, 0], e.values[:, 3], atol=1e-10)
    # impute with a symmetric function of two identical columns
    Xs = _rng_frame(60, 4)
    Xs["f1"] = Xs["f0"]
    model = FuncModel(lambda A: np.tanh(A[:, 0] + A[:, 1]) + A[:, 2] * A[:, 3])
    e = ICLExplainer(model, background=Xs, method="exact", removal="impute").fit(
        Xs, Xs.f2).explain(Xs.iloc[:6])
    np.testing.assert_allclose(e.values[:, 0], e.values[:, 1], atol=1e-10)


@pytest.mark.parametrize("method", ["exact", "permutation", "kernel"])
def test_dummy_feature_gets_zero(method):
    from tabtune.explain import ICLExplainer

    X = _rng_frame(60, 5)
    model = FuncModel(lambda A: A[:, 0] * A[:, 1] + np.sin(A[:, 2]) + A[:, 4] ** 2)
    ex = ICLExplainer(model, background=X, method=method, removal="impute",
                      n_permutations=16, n_samples=64).fit(X, X.f0)
    e = ex.explain(X.iloc[:5])
    np.testing.assert_allclose(e.values[:, 3], 0.0, atol=1e-10)
    np.testing.assert_allclose(e.base_value + e.values.sum(1), e.prediction, atol=1e-6)


@pytest.mark.parametrize("method", ["exact", "permutation", "kernel"])
def test_linear_closed_form(method):
    from sklearn.linear_model import LinearRegression

    from tabtune.explain import ICLExplainer

    X, y = make_reg(n=150, d=5)
    lr = LinearRegression().fit(X, y)
    bg = X.iloc[:60]
    e = ICLExplainer(lr, background=bg, method=method, removal="impute",
                     n_permutations=8).explain(X.iloc[100:110])
    expected = lr.coef_ * (X.iloc[100:110].to_numpy() - bg.to_numpy().mean(axis=0))
    np.testing.assert_allclose(e.values, expected, atol=1e-6)
    assert e.base_value == pytest.approx(float(lr.predict(bg).mean()), abs=1e-9)


def test_permutation_approximates_exact_d6():
    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=160, d=6)
    exact = ICLExplainer(knn_clf(), method="exact").fit(X, y).explain(X.iloc[:10])
    perm = ICLExplainer(knn_clf(), method="permutation", n_permutations=64,
                        random_state=1).fit(X, y).explain(X.iloc[:10])
    r = np.corrcoef(exact.values.ravel(), perm.values.ravel())[0, 1]
    assert r > 0.95
    assert perm.efficiency_gap() < 1e-9  # efficiency holds for every ordering


def test_kernel_enumerated_is_exact_and_sampled_is_close():
    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=160, d=6)
    exact = ICLExplainer(knn_clf(), method="exact").fit(X, y).explain(X.iloc[:10])
    kern = ICLExplainer(knn_clf(), method="kernel").fit(X, y).explain(X.iloc[:10])
    np.testing.assert_allclose(kern.values, exact.values, atol=1e-8)
    sampled = ICLExplainer(knn_clf(), method="kernel", n_samples=40).fit(X, y).explain(
        X.iloc[:10])
    assert np.corrcoef(exact.values.ravel(), sampled.values.ravel())[0, 1] > 0.9
    assert sampled.efficiency_gap() < 1e-9


def test_auto_resolution_and_caching():
    from sklearn.linear_model import LinearRegression

    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=120, d=4)
    ex = ICLExplainer(knn_clf()).fit(X, y)
    assert ex.resolved_removal() == "recontext" and ex.resolved_method(4) == "exact"
    assert ex.resolved_method(12) == "permutation"
    ex.explain(X.iloc[:3])
    assert len(ex._predictor_cache) == 2 ** 4 - 1  # one refit per non-empty coalition
    ex.explain(X.iloc[3:6])  # reuses the fitted coalition predictors
    assert len(ex._predictor_cache) == 2 ** 4 - 1
    # a fitted regressor without a labelled context falls back to impute
    Xr, yr = make_reg(n=80, d=3)
    ex2 = ICLExplainer(LinearRegression().fit(Xr, yr), background=Xr)
    assert ex2.resolved_removal() == "impute"
    with pytest.raises(ValueError):
        ICLExplainer(knn_clf(), method="bogus")


def test_unfitted_model_without_context_raises():
    from tabtune.explain import ICLExplainer

    X, _ = make_clf(n=50, d=3)
    with pytest.raises(RuntimeError):
        ICLExplainer(knn_clf()).explain(X.iloc[:2])


def test_explanation_api_and_outputs():
    import matplotlib

    matplotlib.use("Agg")
    from tabtune.explain import Explanation, ICLExplainer

    X, y = make_clf(n=160, d=5)
    e = ICLExplainer(knn_clf(), method="exact").fit(X, y).explain(X.iloc[:6])
    assert isinstance(e, Explanation) and len(e) == 6
    frame = e.to_frame(class_index=2)
    assert frame.shape == (6, 5) and list(frame.columns) == list(X.columns)
    top = e.top_k(2)
    assert len(top) == 12 and set(top.columns) == {"row", "rank", "feature", "value",
                                                   "contribution"}
    gi = e.global_importance()
    assert gi.is_monotonic_decreasing and set(gi.index) == set(X.columns)
    ax = e.plot_bar(k=3)
    assert len(ax.patches) == 3
    sub = e[:2]
    assert len(sub) == 2 and sub.efficiency_gap() < 1e-9
    # single class / log-odds output
    e1 = ICLExplainer(knn_clf(), method="exact", class_index=1, output="log_odds").fit(
        X, y).explain(X.iloc[:4])
    assert e1.values.shape == (4, 5) and np.isscalar(e1.base_value)
    assert e1.efficiency_gap() < 1e-9
    # one-hot "vote" game
    ev = ICLExplainer(knn_clf(), method="exact", output="predict").fit(X, y).explain(
        X.iloc[:4])
    assert ev.efficiency_gap() < 1e-9 and np.allclose(ev.prediction.sum(1), 1.0)


@pytest.mark.integration
def test_recontext_with_xrfm_efficiency():
    from tabtune.explain import ICLExplainer

    X, y = make_clf(n=100, d=3)
    ex = ICLExplainer(xrfm_pipeline(), method="exact").fit(X, y)
    assert ex.adapter.capabilities.cheap_feature_subset
    e = ex.explain(X.iloc[:3])
    assert e.removal == "recontext"
    np.testing.assert_allclose(np.asarray(e.base_value) + e.values.sum(1), e.prediction,
                               atol=1e-6)
    np.testing.assert_allclose(e.prediction, ex.adapter.predict_proba(X.iloc[:3]), atol=1e-6)


# --------------------------------------------------------------------------- interactions
def test_interactions_product_dominates_and_matches_closed_form():
    from tabtune.explain import ShapleyInteractions

    X = _rng_frame(80, 5)
    model = FuncModel(lambda A: A[:, 0] * A[:, 1] + 0.5 * A[:, 2])
    si = ShapleyInteractions(model, removal="impute", index="SII").fit(X, X.f0)
    e = si.explain(X.iloc[:6])
    V = np.asarray(e)
    assert V.shape == (6, 5, 5)
    np.testing.assert_allclose(V, np.transpose(V, (0, 2, 1)), atol=1e-12)
    off = np.abs(V).mean(0) * (1 - np.eye(5))
    assert np.unravel_index(np.argmax(off), off.shape) in ((0, 1), (1, 0))
    # interventional SII of x0*x1: (x0 - m0)(x1 - m1) + cov_bg(x0, x1)
    bg = si.explainer.background_frame(list(X.columns)).to_numpy()
    m = bg.mean(0)
    cov = np.mean((bg[:, 0] - m[0]) * (bg[:, 1] - m[1]))
    xq = X.iloc[:6].to_numpy()
    np.testing.assert_allclose(V[:, 0, 1], (xq[:, 0] - m[0]) * (xq[:, 1] - m[1]) + cov,
                               atol=1e-9)
    np.testing.assert_allclose(V[:, 2, 3], 0.0, atol=1e-12)
    top = e.top_pairs(1)
    assert set(top.loc[0, ["feature_i", "feature_j"]]) == {"f0", "f1"}


def test_ksii_efficiency_and_montecarlo_close_to_exact():
    from tabtune.explain import ShapleyInteractions

    X, y = make_clf(n=150, d=6, k=2)
    exact = ShapleyInteractions(knn_clf(), method="exact").fit(X, y).explain(X.iloc[:5])
    assert exact.index == "k-SII" and exact.efficiency_gap() < 1e-9
    mc = ShapleyInteractions(knn_clf(), method="montecarlo", n_permutations=200,
                             random_state=3).fit(X, y).explain(X.iloc[:5])
    iu = np.triu_indices(6, 1)
    a, b = exact.values[:, iu[0], iu[1]].ravel(), mc.values[:, iu[0], iu[1]].ravel()
    assert np.corrcoef(a, b)[0, 1] > 0.8
    np.testing.assert_allclose(mc.values, np.transpose(mc.values, (0, 2, 1)), atol=1e-12)


@pytest.mark.optional_extra
def test_shapiq_backend_requires_package():
    from tabtune.explain import ShapleyInteractions

    pytest.importorskip("shapiq", reason="optional shapiq backend not installed")
    X, y = make_clf(n=80, d=4, k=2)
    e = ShapleyInteractions(knn_clf(), backend="shapiq").fit(X, y).explain(X.iloc[:2])
    assert e.values.shape == (2, 4, 4)


# --------------------------------------------------------------------------- global
def test_permutation_importance_and_pdp():
    from sklearn.linear_model import LogisticRegression

    from tabtune.explain import feature_effects_report, partial_dependence, permutation_importance

    X, y = make_clf(n=160, d=5, k=2)
    lr = LogisticRegression().fit(X, y)
    pi = permutation_importance(lr, X, y, n_repeats=3)
    assert pi.index[0] == X.columns[int(np.argmax(np.abs(lr.coef_[0])))]
    assert {"importance_mean", "importance_std"} <= set(pi.columns)
    pdp = partial_dependence(lr, X, "f0", grid=10, kind="individual", class_index=1)
    assert pdp.individual.shape == (160, len(pdp.grid)) and pdp.average.shape == (len(pdp.grid),)
    np.testing.assert_allclose(pdp.individual.mean(0), pdp.average)
    sign = np.sign(lr.coef_[0][0])
    assert np.all(sign * np.diff(pdp.average) >= -1e-12)  # logistic PDP is monotone
    rep = feature_effects_report(lr, X, y, n_repeats=2, class_index=1)
    assert rep.loc["f0", "direction"] == ("increasing" if sign > 0 else "decreasing")


def test_pdp_categorical_and_regression():
    from sklearn.compose import make_column_transformer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    from tabtune.explain import partial_dependence

    X, y = make_reg(n=100, d=3)
    X["color"] = np.where(X.f0 > 0, "red", "blue")
    model = make_pipeline(make_column_transformer((OneHotEncoder(), ["color"]),
                                                  remainder="passthrough"),
                          LinearRegression()).fit(X, y)
    pdp = partial_dependence(model, X, "color")
    assert set(pdp.grid) == {"red", "blue"} and pdp.to_frame().shape == (2, 2)


# --------------------------------------------------------------------------- counterfactuals
@pytest.mark.parametrize("model_kind", ["logreg", "knn"])
def test_counterfactual_flips_with_few_changes(model_kind):
    from sklearn.linear_model import LogisticRegression

    from tabtune.explain import CounterfactualSearch

    X, y = make_clf(n=160, d=5, k=2)
    model = (LogisticRegression() if model_kind == "logreg" else knn_clf()).fit(X, y)
    cf = CounterfactualSearch(model, X, immutable=["f0"], random_state=0)
    for i in range(4):
        x = X.iloc[[i]]
        pred = model.predict(x)[0]
        res = cf.find(x, desired_class=1 - pred, max_changes=3)
        best = res.iloc[0]
        assert bool(best["valid"]) and best["n_changes"] <= 3
        assert (res["f0"] == x["f0"].iloc[0]).all()
        assert model.predict(res.loc[[0], list(X.columns)])[0] == 1 - pred
        assert "f0" not in best["changed_features"].split(",")


def test_counterfactual_categorical_and_regression():
    from sklearn.compose import make_column_transformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    from tabtune.explain import CounterfactualSearch

    X, y = make_clf(n=160, d=3, k=2)
    X["segment"] = np.where(y == 1, "a", "b")
    model = make_pipeline(make_column_transformer((OneHotEncoder(), ["segment"]),
                                                  remainder="passthrough"),
                          LogisticRegression()).fit(X, y)
    res = CounterfactualSearch(model, X).find(X.iloc[[0]], desired_class=1 - y.iloc[0])
    assert bool(res.iloc[0]["valid"]) and res.iloc[0]["n_changes"] <= 3
    Xr, yr = make_reg(n=120, d=3)
    reg = knn_reg().fit(Xr, yr)
    res = CounterfactualSearch(reg, Xr).find(Xr.iloc[[0]], target_range=(2.0, 3.0))
    assert bool(res.iloc[0]["valid"]) and 2.0 <= res.iloc[0]["prediction"] <= 3.0
    with pytest.raises(ValueError):
        CounterfactualSearch(reg, Xr).find(Xr.iloc[[0]])


# --------------------------------------------------------------------------- reason codes
@pytest.fixture(scope="module")
def credit():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)),
                     columns=["debt_ratio", "income", "age", "tenure"])
    score = -2.5 * X.debt_ratio + 0.4 * X.income + 0.3 * rng.normal(size=200)
    y = pd.Series(np.where(score > 0, "approved", "denied"))
    lr = LogisticRegression().fit(X, y)
    denied = X[lr.predict(X) == "denied"].head(12)
    return lr, X, y, denied


def test_reason_codes_cite_the_driver(credit, tmp_path):
    from tabtune.explain import ICLExplainer, ReasonCode, ReasonCodeGenerator

    lr, X, y, denied = credit
    ex = ICLExplainer(lr, removal="impute").fit(X, y)
    mapping = {"debt_ratio": {"code": "R07", "text": "{feature} too high ({value})"}}
    gen = ReasonCodeGenerator(ex, mapping=mapping, adverse_class="denied", top_k=3)
    codes = gen.reason_codes(denied)
    assert len(codes) == len(denied)
    for lst in codes:
        assert isinstance(lst[0], ReasonCode) and lst[0].feature == "debt_ratio"
        assert lst[0].code == "R07" and lst[0].contribution > 0
        assert lst[0].text.startswith("debt_ratio too high (")
        assert all(c.contribution > 0 for c in lst)  # adverse direction only
        assert [c.rank for c in lst] == list(range(1, len(lst) + 1))
    # YAML mapping + 'both' direction on a precomputed explanation
    path = tmp_path / "reasons.yaml"
    path.write_text("reasons:\n  debt_ratio:\n    code: R07\n    text: DTI too high\n"
                    "  income: 'Income {direction} than typical'\n")
    gen2 = ReasonCodeGenerator(ex.explain(denied), mapping=str(path), direction="both",
                               adverse_class="denied", model=lr, background=X)
    frame = gen2.to_frame()
    assert set(frame.columns) >= {"row", "rank", "feature", "code", "text"}
    assert frame[frame.feature == "debt_ratio"].text.eq("DTI too high").all()


def test_reason_code_faithfulness(credit):
    from tabtune.explain import ICLExplainer, ReasonCodeGenerator

    lr, X, y, denied = credit
    gen = ReasonCodeGenerator(ICLExplainer(lr, removal="impute").fit(X, y),
                              adverse_class="denied")
    res = gen.faithfulness(denied, k=1, n_random=20)
    assert res.passed and res.mean_drop_top_k > res.mean_drop_random_k
    assert res.win_rate >= 0.75
    assert set(res.per_row.columns) >= {"drop_top_k", "drop_random_k", "top_features"}


# --------------------------------------------------------------------------- valuation
def test_valuation_detects_flipped_labels():
    from sklearn.metrics import roc_auc_score

    from tabtune.explain import knn_shapley, loo_values

    Xc, yc, Xv, yv, label = _flipped_context(0)
    loo = loo_values(knn_clf(), Xc, yc, Xv, yv, metric="log_loss")
    ks = knn_shapley(Xc, yc, Xv, yv, k=5)
    assert list(loo.index) == list(Xc.index) and list(ks.index) == list(Xc.index)
    assert roc_auc_score(label, -loo) > 0.8
    assert roc_auc_score(label, -ks) > 0.8


def test_knn_shapley_efficiency():
    from tabtune.explain import knn_shapley

    X, y = make_clf(n=60, d=3, k=2)
    Xc, yc, Xv, yv = X.iloc[:40], y.iloc[:40], X.iloc[40:], y.iloc[40:]
    k = 3
    vals = knn_shapley(Xc, yc, Xv, yv, k=k, standardize=False)
    # Σ_i s_i = U(D) - U(∅) = mean over val points of (#correct among k NN) / k
    d2 = ((Xv.to_numpy()[:, None, :] - Xc.to_numpy()[None]) ** 2).sum(-1)
    nn = np.argsort(d2, axis=1, kind="stable")[:, :k]
    util = (yc.to_numpy()[nn] == yv.to_numpy()[:, None]).mean(1).mean()
    assert vals.sum() == pytest.approx(util, abs=1e-10)


def test_context_valuator_prune_and_tmc():
    from tabtune.explain import ContextValuator, tmc_shapley

    Xc, yc, Xv, yv, label = _flipped_context(1)
    val = ContextValuator(knn_clf(), method="all").fit(Xc, yc, Xv, yv)
    assert {"loo", "knn_shapley", "consensus"} <= set(val.table_.columns)
    Xp, yp = val.prune(fraction=0.1)
    assert len(Xp) == 108
    dropped = ~Xc.index.isin(Xp.index)
    assert label[dropped].mean() >= 0.5  # most pruned rows were mislabelled
    tmc = tmc_shapley(knn_clf(), Xc.iloc[:30], yc.iloc[:30], Xv, yv, n_permutations=3)
    assert tmc.shape == (30,) and np.isfinite(tmc).all()
