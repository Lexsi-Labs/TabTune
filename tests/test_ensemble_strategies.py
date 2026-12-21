"""Unit tests for every ensemble strategy, the shipped options and the 0.2.5 fixes."""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from tabtune.ensemble import (
    CascadeStackingEnsemble,
    GreedyEnsembleSelection,
    QuantileAveraging,
    RandomInitEnsemble,
    StackingEnsemble,
    TabularEnsemble,
    TemperatureScaledBlending,
    WeightedAveraging,
    ensemble_diagnostics,
    get_strategy,
)
from tabtune.ensemble.strategies import SimplexStacker, _greedy_loss_counts
from tabtune.scale._aggregate import pool
from tabtune.uncertainty._scaling import apply_temperature, fit_temperature

pytestmark = pytest.mark.unit


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@pytest.fixture
def clf_problem():
    """Three-class problem with a good, a weak and a noise member."""
    rng = np.random.default_rng(0)
    n, k = 600, 3
    y = rng.integers(0, k, n)
    signal = np.eye(k)[y] * 2.0
    good = _softmax(signal + rng.normal(0, 1.0, (n, k)))
    weak = _softmax(0.5 * signal + rng.normal(0, 1.0, (n, k)))
    noise = rng.dirichlet(np.ones(k), n)
    return {"good": good, "weak": weak, "noise": noise}, y


@pytest.fixture
def reg_problem():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.normal(0, 1, n)
    return {
        "a": y + rng.normal(0, 0.3, n),
        "b": y + rng.normal(0, 0.6, n),
        "bad": rng.normal(0, 1, n),
    }, y


def _nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def _experimental_lines(caplog):
    return [r.getMessage() for r in caplog.records if "[ensemble] experimental:" in r.getMessage()]


def _geo(outputs, w=None):
    P = np.stack(list(outputs.values()))
    return pool(P, weights=w, pooling="geometric", floor=1e-7)[0]


# --------------------------------------------------------------------- weighted averaging
class TestWeightedAveraging:
    def test_uniform(self, clf_problem):
        outputs, y = clf_problem
        wa = WeightedAveraging(weight_scheme="uniform").fit(outputs, y)
        assert all(w == pytest.approx(1 / 3) for w in wa.weights_.values())
        np.testing.assert_allclose(wa.predict_proba(outputs).sum(axis=1), 1.0)

    def test_performance_orders_by_accuracy(self, clf_problem):
        outputs, y = clf_problem
        wa = WeightedAveraging().fit(outputs, y, metric="accuracy")
        w = wa.weights_
        assert w["good"] > w["weak"] > w["noise"]
        assert sum(w.values()) == pytest.approx(1.0)

    def test_inverse_error(self, clf_problem):
        outputs, y = clf_problem
        wa = WeightedAveraging(weight_scheme="inverse_error").fit(outputs, y)
        assert wa.weights_["good"] == max(wa.weights_.values())

    def test_manual_weights_normalised(self, clf_problem):
        outputs, y = clf_problem
        wa = WeightedAveraging().fit(outputs, y, weights={"good": 2, "weak": 1, "noise": 1})
        assert wa.weights_["good"] == pytest.approx(0.5)
        with pytest.raises(ValueError, match="missing"):
            WeightedAveraging().fit(outputs, y, weights={"good": 1})

    def test_log_loss_metric_scores_probabilities(self, clf_problem):
        # Regression test: log_loss used to be computed on argmax labels, which
        # failed for every member and silently gave (non-normalised) uniform weights.
        outputs, y = clf_problem
        wa = WeightedAveraging().fit(outputs, y, metric="log_loss")
        assert wa.weights_["good"] > wa.weights_["weak"] > wa.weights_["noise"]
        assert sum(wa.weights_.values()) == pytest.approx(1.0)

    def test_negative_r2_gets_zero_weight(self):
        y = np.arange(10.0)
        outputs = {"good": y + 0.1, "bad": -y}
        wa = WeightedAveraging(task_type="regression").fit(outputs, y, metric="r2")
        assert wa.weights_["bad"] == 0.0
        assert wa.weights_["good"] == pytest.approx(1.0)
        np.testing.assert_allclose(wa.predict(outputs), y + 0.1)

    def test_unscorable_member_gets_zero_weight(self, clf_problem):
        # Regression test: a member that cannot be scored got score 0.0, the
        # *best* score for a loss, and so the largest weight.
        outputs, y = clf_problem
        outputs2 = dict(outputs, broken=np.full((len(y), 2), 0.5))  # wrong width: log_loss raises
        wa = WeightedAveraging().fit(outputs2, y, metric="log_loss")
        assert wa.weights_["broken"] == 0.0
        assert sum(wa.weights_.values()) == pytest.approx(1.0)

    def test_nan_member_is_dropped(self, clf_problem):
        outputs, y = clf_problem
        bad = outputs["good"].copy()
        bad[0, 0] = np.nan
        wa = WeightedAveraging().fit(dict(outputs, nan=bad), y, metric="log_loss")
        assert "nan" not in wa.weights_
        with pytest.raises(ValueError, match="NaN"):
            WeightedAveraging().fit({"nan": bad}, y)

    def test_geometric_pooling_uniform_with_temperature(self, clf_problem, caplog):
        outputs, y = clf_problem
        with caplog.at_level(logging.INFO):
            wa = WeightedAveraging(weight_scheme="uniform", pooling="geometric").fit(outputs, y)
        assert len(_experimental_lines(caplog)) == 1
        pooled = _geo(outputs)
        T, _ = fit_temperature(pooled, y)
        assert wa.temperature_ == pytest.approx(T)
        np.testing.assert_allclose(wa.predict_proba(outputs), apply_temperature(pooled, T))
        np.testing.assert_allclose(wa.predict_proba(outputs).sum(axis=1), 1.0)
        assert _nll(wa.predict_proba(outputs), y) <= _nll(pooled, y) + 1e-12

    def test_geometric_pooling_needs_uniform_classification(self):
        with pytest.raises(ValueError, match="uniform"):
            WeightedAveraging(pooling="geometric")
        with pytest.raises(ValueError, match="uniform"):
            WeightedAveraging("regression", "uniform", pooling="geometric")
        with pytest.raises(ValueError):
            WeightedAveraging(pooling="harmonic")

    def test_geometric_pool_floors_exact_zeros(self):
        # A member's exact zero is floored at 1e-7 in log space, so a small
        # weight on it cannot dominate the pooled logit.
        a = np.array([[0.9, 0.1]])
        b0 = np.array([[1.0, 0.0]])
        b7 = np.array([[1.0 - 1e-7, 1e-7]])
        w = np.array([0.98, 0.02])
        np.testing.assert_allclose(_geo({"a": a, "b": b0}, w), _geo({"a": a, "b": b7}, w),
                                   rtol=1e-6)

    def test_default_scheme_logs_no_experimental_notice(self, clf_problem, caplog):
        outputs, y = clf_problem
        with caplog.at_level(logging.INFO):
            WeightedAveraging().fit(outputs, y)
            GreedyEnsembleSelection(ensemble_size=5).fit(outputs, y)
            StackingEnsemble().fit(outputs, y)
            TemperatureScaledBlending().fit(outputs, y)
        assert not _experimental_lines(caplog)

    def test_unfitted_raises(self, clf_problem):
        with pytest.raises(RuntimeError):
            WeightedAveraging().predict_proba(clf_problem[0])


# --------------------------------------------------------------------- greedy
class TestGreedy:
    def test_default_accuracy_selection(self, clf_problem):
        outputs, y = clf_problem
        g = GreedyEnsembleSelection(ensemble_size=10).fit(outputs, y)
        assert g.weights_["good"] == max(g.weights_.values())
        assert sum(g.weights_.values()) == pytest.approx(1.0)
        assert len(g.selection_history_) == 10

    def test_log_loss_metric_multiclass(self, clf_problem):
        # Regression test: used to raise ZeroDivisionError on multiclass problems.
        outputs, y = clf_problem
        g = GreedyEnsembleSelection(ensemble_size=20, metric="log_loss").fit(outputs, y)
        assert sum(g.weights_.values()) == pytest.approx(1.0)
        assert g.weights_["good"] >= 0.5
        assert _nll(g.predict_proba(outputs), y) <= _nll(outputs["good"], y) + 1e-12

    def test_log_loss_matches_bruteforce(self, clf_problem):
        outputs, y = clf_problem
        names = list(outputs)
        P = np.stack([outputs[n] for n in names])
        counts = _greedy_loss_counts(P, y, "log_loss", ensemble_size=8)
        # Brute force: same procedure through explicit averages.
        run, sel = np.zeros_like(P[0]), []
        for step in range(8):
            losses = [_nll((run + P[m]) / (step + 1), y) for m in range(len(names))]
            j = int(np.argmin(losses))
            sel.append(j)
            run = run + P[j]
        np.testing.assert_array_equal(counts, np.bincount(sel, minlength=len(names)))

    def test_without_replacement(self, clf_problem):
        outputs, y = clf_problem
        g = GreedyEnsembleSelection(ensemble_size=5, with_replacement=False).fit(outputs, y)
        assert all(w == pytest.approx(1 / 3) or w == 0 for w in g.weights_.values())

    def test_nan_member_cannot_win_the_argmin(self, clf_problem):
        # Regression test: a NaN member's loss compared as the smallest.
        outputs, y = clf_problem
        nan = np.full_like(outputs["good"], np.nan)
        part = outputs["noise"].copy()
        part[:5] = np.nan
        for metric in ("log_loss", "accuracy"):
            g = GreedyEnsembleSelection(ensemble_size=10, metric=metric).fit(
                dict(outputs, nan=nan, part=part), y)
            assert "nan" not in g.weights_ and "part" not in g.weights_
            assert np.isfinite(g.predict_proba(outputs)).all()
        P = np.stack([outputs["good"], nan])
        assert _greedy_loss_counts(P, y, "log_loss", 5).tolist() == [5, 0]

    def test_rejected_options_are_gone(self):
        for kw in ({"init": "best"}, {"n_bags": 5}, {"shrinkage": "auto"},
                   {"pooling": "geometric"}, {"post_temperature": True}):
            with pytest.raises(TypeError):
                GreedyEnsembleSelection(**kw)
        with pytest.raises(ValueError):
            GreedyEnsembleSelection(metric="brier").fit(
                {"a": np.full((4, 2), 0.5)}, np.array([0, 1, 0, 1]))

    def test_invalid_options(self):
        with pytest.raises(ValueError):
            GreedyEnsembleSelection(ensemble_size=0)
        with pytest.raises(ValueError):
            GreedyEnsembleSelection(task_type="ranking")


# --------------------------------------------------------------------- stacking
class TestStacking:
    @pytest.mark.parametrize("meta", ["lr", "gbdt", "mlp"])
    def test_classification_meta_learners(self, clf_problem, meta):
        outputs, y = clf_problem
        s = StackingEnsemble(meta_learner=meta).fit(outputs, y)
        p = s.predict_proba(outputs)
        assert p.shape == (len(y), 3)
        assert (s.predict(outputs) == y).mean() > 0.6

    def test_regression_lr(self, reg_problem):
        outputs, y = reg_problem
        s = StackingEnsemble(meta_learner="lr", task_type="regression").fit(outputs, y)
        assert np.mean((s.predict(outputs) - y) ** 2) < np.mean((outputs["a"] - y) ** 2)

    def test_original_features(self, clf_problem):
        outputs, y = clf_problem
        X = np.random.default_rng(0).normal(size=(len(y), 2))
        s = StackingEnsemble(use_original_features=True).fit(outputs, y, X_original=X)
        assert s.predict_proba(outputs, X_original=X).shape == (len(y), 3)

    def test_simplex_recovers_log_linear_mixture(self):
        rng = np.random.default_rng(5)
        n, k = 4000, 3
        logits = [rng.normal(0, 1.5, (n, k)) for _ in range(3)]
        members = [_softmax(z) for z in logits]
        true_v = np.array([0.9, 0.3, 0.0])
        p_true = _softmax(sum(v * np.log(m) for v, m in zip(true_v, members, strict=True)))
        y = np.array([rng.choice(k, p=p) for p in p_true])
        outputs = dict(zip(["m0", "m1", "m2"], members, strict=True))
        s = StackingEnsemble(meta_learner="simplex").fit(outputs, y)
        mm = s.meta_model_
        assert isinstance(mm, SimplexStacker)
        np.testing.assert_allclose(mm.coef_, true_v, atol=0.1)
        assert mm.weights_.sum() == pytest.approx(1.0)
        assert mm.temperature_ == pytest.approx(1 / mm.coef_.sum())
        np.testing.assert_allclose(s.predict_proba(outputs).sum(axis=1), 1.0)

    def test_simplex_regression_weights_on_simplex(self, reg_problem):
        outputs, y = reg_problem
        s = StackingEnsemble(meta_learner="simplex", task_type="regression").fit(outputs, y)
        w = s.meta_model_.weights_
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()
        assert w[2] < 0.05  # the unrelated member
        best = min(np.mean((v - y) ** 2) for v in outputs.values())
        assert np.mean((s.predict(outputs) - y) ** 2) <= best + 1e-9

    def test_simplex_rejects_original_features(self):
        with pytest.raises(ValueError, match="simplex"):
            StackingEnsemble(meta_learner="simplex", use_original_features=True)

    def test_simplex_logs_experimental_and_guards_nan(self, clf_problem, caplog):
        outputs, y = clf_problem
        bad = outputs["noise"].copy()
        bad[3] = np.nan
        with caplog.at_level(logging.INFO):
            s = StackingEnsemble(meta_learner="simplex").fit(dict(outputs, bad=bad), y)
        assert len(_experimental_lines(caplog)) == 1
        assert s.model_names_ == ["good", "weak", "noise"]  # NaN member dropped
        assert np.isfinite(s.predict_proba(outputs)).all()
        X = np.hstack([outputs["good"], bad])
        with pytest.raises(ValueError, match="NaN"):
            SimplexStacker(2).fit(X, y)

    @pytest.mark.parametrize("meta", ["lr", "simplex"])
    def test_absent_class_keeps_columns_aligned(self, clf_problem, meta):
        # Regression test: with a class missing from y_val, the logistic
        # meta-learner returned fewer columns than the members (misaligned).
        outputs, y = clf_problem
        y2 = np.where(y == 1, 0, y)  # classes {0, 2}
        s = StackingEnsemble(meta_learner=meta).fit(outputs, y2)
        p = s.predict_proba(outputs)
        assert p.shape == (len(y), 3)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        if meta == "lr":  # the simplex stacker has no class bias by design
            assert p[:, 1].max() < 0.05
            assert set(np.unique(p.argmax(axis=1))) <= {0, 2}

    def test_invalid_meta_learner(self):
        with pytest.raises(ValueError):
            StackingEnsemble(meta_learner="svm")


# --------------------------------------------------------------------- temperature scaling
class TestTemperature:
    def test_per_model_handles_absent_class(self, clf_problem):
        # Regression test: log_loss without labels= raised, and T fell back to 1.0.
        outputs, y = clf_problem
        y2 = np.where(y == 2, 0, y)
        ts = TemperatureScaledBlending().fit({"good": outputs["good"]}, y2)
        assert ts.temperatures_["good"] != 1.0

    def test_per_model_default(self, clf_problem):
        outputs, y = clf_problem
        ts = TemperatureScaledBlending().fit(outputs, y)
        assert set(ts.temperatures_) == set(outputs)
        assert ts.temperature_ == 1.0
        np.testing.assert_allclose(ts.predict_proba(outputs).sum(axis=1), 1.0)

    def test_pool_then_calibrate(self, clf_problem, caplog):
        outputs, y = clf_problem
        with caplog.at_level(logging.INFO):
            ts = TemperatureScaledBlending(mode="pool_then_calibrate").fit(outputs, y)
        assert len(_experimental_lines(caplog)) == 1
        assert all(t == 1.0 for t in ts.temperatures_.values())
        pooled = sum(v / 3 for v in outputs.values())
        assert ts.temperature_ == pytest.approx(fit_temperature(pooled, y)[0])
        np.testing.assert_allclose(
            ts.predict_proba(outputs), apply_temperature(pooled, ts.temperature_)
        )
        assert _nll(ts.predict_proba(outputs), y) <= _nll(pooled, y) + 1e-12

    def test_regression_falls_back_to_weighted_average(self, reg_problem):
        outputs, y = reg_problem
        ts = TemperatureScaledBlending(task_type="regression").fit(outputs, y)
        assert ts.predict(outputs).shape == y.shape

    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            TemperatureScaledBlending(mode="both")


# --------------------------------------------------------------------- cascade / random init
def test_cascade_greedy_over_levels(clf_problem):
    outputs, y = clf_problem
    levels = [{"good": outputs["good"], "noise": outputs["noise"]}, {"weak": outputs["weak"]}]
    c = CascadeStackingEnsemble(ges_size=10).fit(levels, y)
    assert set(c.weights_) == {"L1_good", "L1_noise", "L2_weak"}
    flat = {"L1_good": outputs["good"], "L1_noise": outputs["noise"], "L2_weak": outputs["weak"]}
    assert c.predict_proba(flat).shape == (len(y), 3)
    labels = np.array(["a", "b", "c"])
    c2 = CascadeStackingEnsemble(ges_size=10).fit(levels, labels[y], classes=labels)
    assert c2.weights_ == c.weights_
    with pytest.raises(ValueError):
        CascadeStackingEnsemble().fit(levels, labels[y])


def test_cascade_final_ges_honours_metric(clf_problem):
    # Regression test: the final GES always selected on accuracy.
    outputs, y = clf_problem
    sharp = _softmax(np.log(np.clip(outputs["good"], 1e-12, 1)) * 6.0)  # same argmax, overconfident
    levels = [{"sharp": sharp}, {"good": outputs["good"]}]
    acc = CascadeStackingEnsemble(ges_size=1).fit(levels, y)
    assert acc.weights_ == {"L1_sharp": 1.0, "L2_good": 0.0}  # tie on accuracy: first wins
    ll = CascadeStackingEnsemble(ges_size=1, metric="log_loss").fit(levels, y)
    assert ll.weights_ == {"L1_sharp": 0.0, "L2_good": 1.0}
    assert CascadeStackingEnsemble(metric="accuracy").fit(levels, y).weights_ == \
        CascadeStackingEnsemble().fit(levels, y).weights_
    with pytest.raises(ValueError):
        CascadeStackingEnsemble(metric="r2")


def test_random_init_averages_and_reports_uncertainty(clf_problem):
    outputs, y = clf_problem
    per_seed = {"m": [outputs["good"], outputs["weak"]], "n": [outputs["noise"]]}
    r = RandomInitEnsemble(n_seeds=2).fit(per_seed, y)
    p = r.predict_proba(per_seed)
    assert p.shape == (len(y), 3)
    assert r.uncertainty_.shape == (len(y),)
    assert r.weights_["m"] > r.weights_["n"]


def test_get_strategy():
    assert isinstance(get_strategy("stacking", meta_learner="simplex"), StackingEnsemble)
    with pytest.raises(ValueError, match="Unknown strategy"):
        get_strategy("voting")
    with pytest.raises(ValueError, match="Invalid kwargs"):
        get_strategy("greedy_selection", n_levels=2)
    with pytest.raises(ValueError, match="Unknown strategy"):
        get_strategy("auto")


# --------------------------------------------------------------------- diagnostics
def test_diagnostics_identities_classification(clf_problem):
    outputs, y = clf_problem
    w = {"good": 0.5, "weak": 0.3, "noise": 0.2}
    d = ensemble_diagnostics(outputs, y, weights=w)
    for loss in ("log_loss", "brier"):
        assert abs(d[loss]["residual"]) < 1e-10
        assert d[loss]["diversity"] >= 0
    names = list(outputs)
    wv = np.array([w[n] for n in names])
    q = _geo(outputs, wv)
    assert d["log_loss"]["ensemble_loss"] == pytest.approx(_nll(q, y))
    assert 0 <= d["disagreement_rate"] <= 1


def test_diagnostics_identity_regression(reg_problem):
    outputs, y = reg_problem
    d = ensemble_diagnostics(outputs, y, task_type="regression")
    se = d["squared_error"]
    assert abs(se["residual"]) < 1e-10
    fbar = np.mean(list(outputs.values()), axis=0)
    assert se["ensemble_loss"] == pytest.approx(np.mean((fbar - y) ** 2))


# --------------------------------------------------------------------- quantile averaging
def test_quantile_averaging_lp_weights(caplog):
    rng = np.random.default_rng(3)
    n, levels = 600, np.array([0.1, 0.5, 0.9])
    y = rng.normal(size=n)
    z = np.array([-1.2816, 0.0, 1.2816])
    good = y[:, None] * 0.9 + rng.normal(0, 0.3, (n, 1)) + 0.5 * z
    bad = rng.normal(size=(n, 1)) + 2.0 * z
    with caplog.at_level(logging.INFO):
        qa = QuantileAveraging().fit({"good": good, "bad": bad}, y, levels)
    assert len(_experimental_lines(caplog)) == 1
    assert qa.weights_["good"] > 0.8 and sum(qa.weights_.values()) == pytest.approx(1.0)
    out = qa.predict({"good": good, "bad": bad})
    assert out.shape == (n, 3) and np.all(np.diff(out, axis=1) >= 0)


def test_quantile_averaging_caps_and_checks():
    rng = np.random.default_rng(4)
    y = rng.normal(size=50)
    q = {"a": np.sort(rng.normal(size=(50, 6)), axis=1), "b": np.sort(rng.normal(size=(50, 6)), axis=1)}
    with pytest.raises(ValueError, match="1..5"):
        QuantileAveraging().fit(q, y, np.linspace(0.1, 0.9, 6))
    q3 = {k: v[:, :3] for k, v in q.items()}
    bad = dict(q3, b=np.where(np.arange(50)[:, None] == 0, np.nan, q3["b"]))
    with pytest.raises(ValueError, match="NaN"):
        QuantileAveraging().fit(bad, y, [0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="levels"):
        QuantileAveraging().fit(q3, y, [0.0, 0.5, 1.0])
    # row cap: a 20-row subsample is used for the LP, deterministically
    a = QuantileAveraging(max_rows=20, random_state=1).fit(q3, y, [0.1, 0.5, 0.9])
    b = QuantileAveraging(max_rows=20, random_state=1).fit(q3, y, [0.1, 0.5, 0.9])
    assert a.weights_ == b.weights_


# --------------------------------------------------------------------- TabularEnsemble wiring
class _Seeded(LogisticRegression):
    """Stand-in member whose output depends on ``random_state``."""

    fits = 0

    def fit(self, X, y):
        type(self).fits += 1
        super().fit(X, y)
        rng = np.random.default_rng(self.random_state)
        self.coef_ = self.coef_ + rng.normal(0, 0.5, self.coef_.shape)
        return self


def _xy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_strategy_params_reach_the_strategy(monkeypatch):
    X, y = _xy()
    ens = TabularEnsemble(
        models=[{"model_name": "a"}, {"model_name": "b", "tuning_strategy": "x"}],
        ensemble_strategy="temperature_scaled",
        strategy_params={"mode": "pool_then_calibrate"},
        verbose=False,
    )
    monkeypatch.setattr(ens, "_build_pipeline", lambda cfg: LogisticRegression())
    ens.fit(X, y)
    assert ens.strategy_.mode == "pool_then_calibrate"
    assert ens.predict_proba(X).shape == (len(y), 2)


def test_strategy_params_that_would_be_ignored_raise():
    models = [{"model_name": "a"}]
    for strat in ("cascade_stacking", "random_init"):
        with pytest.raises(ValueError, match="not used"):
            TabularEnsemble(models, ensemble_strategy=strat, strategy_params={"x": 1})
    with pytest.raises(ValueError, match="TabularEnsemble arguments"):
        TabularEnsemble(models, strategy_params={"metric": "log_loss"})
    with pytest.raises(ValueError, match="TabularEnsemble arguments"):
        TabularEnsemble(models, ensemble_strategy="stacking",
                        strategy_params={"task_type": "regression"})
    with pytest.raises(ValueError, match="not accepted"):
        TabularEnsemble(models, strategy_params={"n_bags": 20})
    with pytest.raises(ValueError):
        TabularEnsemble(models, ensemble_strategy="auto")
    TabularEnsemble(models, ensemble_strategy="weighted_averaging", weight_scheme="uniform",
                    strategy_params={"pooling": "geometric"})


def test_explicit_validation_set_is_not_refitted(monkeypatch):
    X, y = _xy()
    ens = TabularEnsemble(models=[{"model_name": "a"}], verbose=False)
    _Seeded.fits = 0
    monkeypatch.setattr(ens, "_build_pipeline", lambda cfg: _Seeded(random_state=0))
    ens.fit(X[:80], y[:80], X_val=X[80:], y_val=y[80:])
    assert _Seeded.fits == 1
    ens2 = TabularEnsemble(models=[{"model_name": "a"}], verbose=False)
    monkeypatch.setattr(ens2, "_build_pipeline", lambda cfg: _Seeded(random_state=0))
    _Seeded.fits = 0
    ens2.fit(X, y)  # holdout carved -> one fit plus the refit on all rows
    assert _Seeded.fits == 2


def test_random_init_seeds_reach_the_member(monkeypatch):
    X, y = _xy()
    ens = TabularEnsemble(
        models=[{"model_name": "a"}], ensemble_strategy="random_init", n_seeds=3,
        verbose=False,
    )
    monkeypatch.setattr(ens, "_build_pipeline", lambda cfg: _Seeded(random_state=42))
    ens.fit(X, y)
    seeds = sorted(p.random_state for p in ens.pipelines_.values())
    assert seeds == [42, 43, 44]
    outs = [p.predict_proba(X) for p in ens.pipelines_.values()]
    assert not np.allclose(outs[0], outs[1])


def test_member_probabilities_aligned_to_ensemble_classes(monkeypatch):
    X, y = _xy(150)
    y = y + (np.arange(len(y)) % 7 == 0) * 2  # labels {0, 1, 2, 3}
    ens = TabularEnsemble(models=[{"model_name": "a"}], verbose=False)
    ens.fit_called = False

    class _Partial(LogisticRegression):
        def fit(self, X, yy):  # never sees class 3
            keep = yy != 3
            return super().fit(X[keep], np.asarray(yy)[keep])

    monkeypatch.setattr(ens, "_build_pipeline", lambda cfg: _Partial())
    ens.include_gbdt_baselines = False
    from sklearn.preprocessing import LabelEncoder

    ens._y_le_ = LabelEncoder().fit(y)
    member = _Partial().fit(X, y)
    out = ens._get_model_output(member, X, is_tabtune=False)
    assert out.shape == (len(y), 4)
    np.testing.assert_allclose(out[:, 3], 0.0)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


def test_leaderboard_sorted_by_score_whatever_the_metric(monkeypatch):
    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    ens = TabularEnsemble(
        models=[{"model_name": "lin"}, {"model_name": "const"}], task_type="regression",
        metric="mse", verbose=False,
    )
    from sklearn.dummy import DummyRegressor

    monkeypatch.setattr(
        ens, "_build_pipeline",
        lambda cfg: LinearRegression() if cfg["model_name"] == "lin" else DummyRegressor(),
    )
    ens.fit(X, y)
    board = ens.get_leaderboard()
    scores = board["val_score"].to_numpy(dtype=float)
    assert np.all(np.diff(scores) <= 1e-12)


def test_random_init_warns_when_seeds_change_nothing(monkeypatch, caplog):
    X, y = _xy()
    ens = TabularEnsemble(
        models=[{"model_name": "a"}], ensemble_strategy="random_init", n_seeds=2,
        verbose=False,
    )
    monkeypatch.setattr(ens, "_build_pipeline", lambda cfg: LogisticRegression())
    import logging

    with caplog.at_level(logging.WARNING):
        ens.fit(X, y)
    assert any("identical validation outputs" in r.getMessage() for r in caplog.records)


def test_cascade_member_failure_keeps_shapes(monkeypatch):
    # Regression test: a member failing its full-train fit left zero OOF
    # columns on the training side but no column on the validation side.
    X, y = _xy(160)

    class _FailsOnFullFit(LogisticRegression):
        def fit(self, X, yy):
            if len(X) > 100:  # the full-train fit, not the CV folds
                raise RuntimeError("boom")
            return super().fit(X, yy)

    ens = TabularEnsemble(
        models=[{"model_name": "ok"}, {"model_name": "fails"}],
        ensemble_strategy="cascade_stacking", n_cascade_levels=2, cv_folds=2, verbose=False,
    )

    class _Wrap(LogisticRegression):
        def predict_proba(self, X):
            return super().predict_proba(np.asarray(X, dtype=float))

        def fit(self, X, yy):
            return super().fit(np.asarray(X, dtype=float), yy)

    monkeypatch.setattr(
        ens, "_build_pipeline",
        lambda cfg: _Wrap() if cfg["model_name"] == "ok" else _FailsOnFullFit(),
    )
    ens.fit(X[:130], y[:130], X_val=X[130:], y_val=y[130:])
    assert set(ens.strategy_.weights_) == {"L1_ok_inference", "L2_ok_inference"}
    assert ens.predict_proba(X[130:]).shape == (30, 2)


# --------------------------------------------------------------------- frozen default outputs
def _frozen_problems():
    rng = np.random.default_rng(11)
    n, k = 300, 3
    y = rng.integers(0, k, n)
    sig = np.eye(k)[y] * 2.0
    clf = {f"m{i}": _softmax(s * sig + rng.normal(0, 1.0, (n, k)))
           for i, s in enumerate((1.0, 0.7, 0.4))}
    yr = rng.normal(0, 1, n)
    reg = {f"r{i}": yr + rng.normal(0, s, n) for i, s in enumerate((0.3, 0.5, 0.8))}
    return clf, y, reg, yr


def _d(a):
    return hashlib.sha1(np.round(np.asarray(a, dtype=float), 10).tobytes()).hexdigest()[:16]


# Digests of the default-argument outputs of the strategies as shipped before
# 0.2.5, on data where none of the 0.2.5 bug fixes applies (every class present
# in y_val, every member with r2 > 0). Default behaviour must not move.
FROZEN_DEFAULTS = {
    "wa_performance_clf": "f72198f6775f6bfa",
    "wa_performance_reg": "24da03f69a26bedc",
    "wa_uniform_clf": "2abf3aa92c669bba",
    "wa_uniform_reg": "d7a09c87c2792abc",
    "wa_inverse_error_clf": "96d7230a6e11af12",
    "wa_inverse_error_reg": "1768eca9c917c9bf",
    "greedy_clf": "6cca720b6ae34a11",
    "greedy_reg": "5163cf507bd143ad",
    "stack_lr_clf": "cab56df0f4e46b84",
    "stack_lr_reg": "dd66602ea2dc0e3e",
    "temp_clf": "3a87d30423649c42",
    "temp_reg": "6a79adb62e09113a",
    "cascade_clf": "a38b7f42b8dfcd6c",
    "cascade_reg": "f163e82f2522e3d7",
    "random_init_clf": "96372155a4c0c237",
    "random_init_unc": "588f8f0758ff39be",
}


def test_default_strategy_outputs_are_frozen():
    clf, y, reg, yr = _frozen_problems()
    got = {}
    for ws in ("performance", "uniform", "inverse_error"):
        got[f"wa_{ws}_clf"] = _d(WeightedAveraging(weight_scheme=ws).fit(clf, y).predict_proba(clf))
        got[f"wa_{ws}_reg"] = _d(
            WeightedAveraging("regression", ws).fit(reg, yr, metric="r2").predict(reg))
    got["greedy_clf"] = _d(GreedyEnsembleSelection().fit(clf, y).predict_proba(clf))
    got["greedy_reg"] = _d(GreedyEnsembleSelection(task_type="regression").fit(reg, yr).predict(reg))
    got["stack_lr_clf"] = _d(StackingEnsemble().fit(clf, y).predict_proba(clf))
    got["stack_lr_reg"] = _d(StackingEnsemble(task_type="regression").fit(reg, yr).predict(reg))
    got["temp_clf"] = _d(TemperatureScaledBlending().fit(clf, y).predict_proba(clf))
    got["temp_reg"] = _d(TemperatureScaledBlending("regression").fit(reg, yr).predict(reg))
    lv = [{"a": clf["m0"], "b": clf["m2"]}, {"c": clf["m1"]}]
    flat = {"L1_a": clf["m0"], "L1_b": clf["m2"], "L2_c": clf["m1"]}
    got["cascade_clf"] = _d(CascadeStackingEnsemble(ges_size=20).fit(lv, y).predict_proba(flat))
    lvr = [{"a": reg["r0"], "b": reg["r2"]}, {"c": reg["r1"]}]
    flatr = {"L1_a": reg["r0"], "L1_b": reg["r2"], "L2_c": reg["r1"]}
    got["cascade_reg"] = _d(CascadeStackingEnsemble(ges_size=20, task_type="regression")
                            .fit(lvr, yr).predict(flatr))
    per_seed = {"m": [clf["m0"], clf["m1"]], "n": [clf["m2"]]}
    r = RandomInitEnsemble(n_seeds=2).fit(per_seed, y)
    got["random_init_clf"] = _d(r.predict_proba(per_seed))
    got["random_init_unc"] = _d(r.uncertainty_)
    assert got == FROZEN_DEFAULTS
