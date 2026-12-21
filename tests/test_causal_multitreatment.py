"""Tests for the multi-treatment T-learner and the CausalPFN import guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

pytestmark = pytest.mark.tasks


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x0", "x1", "x2"])
    t = rng.choice(["ctrl", "A", "B"], size=n)
    tau = {"ctrl": np.zeros(n), "A": 2.0 * X.x1.to_numpy(), "B": 1.0 + X.x2.to_numpy()}
    y = X.x0.to_numpy() + np.select([t == k for k in tau], [tau[k] for k in tau]) \
        + 0.2 * rng.normal(size=n)
    return X, t, y, tau


@pytest.mark.parametrize("model", [LinearRegression(),
                                   GradientBoostingRegressor(n_estimators=150, max_depth=2,
                                                             random_state=0)])
def test_recovers_heterogeneous_effects(model):
    from tabtune.causal.multitreatment import MultiTreatmentTLearner

    X, t, y, tau = _data()
    tl = MultiTreatmentTLearner(model, control="ctrl").fit(X, t, y)
    assert tl.control_ == "ctrl" and set(tl.levels_) == {"ctrl", "A", "B"}
    for arm in ("A", "B"):
        est = tl.effect(X, arm)
        assert np.corrcoef(est, tau[arm])[0, 1] > 0.8
    ate = tl.ate()
    assert set(ate) == {"A", "B"}
    assert ate["B"] == pytest.approx(1.0 + X.x2.mean(), abs=0.3)
    assert tl.ate("A") == pytest.approx(ate["A"])


def test_per_row_treatment_effects_and_outcomes():
    from tabtune.causal.multitreatment import MultiTreatmentTLearner

    X, t, y, _ = _data(n=200, seed=1)
    tl = MultiTreatmentTLearner(LinearRegression(), control="ctrl").fit(X, t, y)
    rows = np.array(["A", "B"] * 5)
    per_row = tl.effect(X.iloc[:10], rows)
    np.testing.assert_allclose(per_row[::2], tl.effect(X.iloc[:10], "A")[::2])
    np.testing.assert_allclose(per_row[1::2], tl.effect(X.iloc[:10], "B")[1::2])
    # effect relative to another reference arm
    np.testing.assert_allclose(tl.effect(X, "B", control="A"),
                               tl.effect(X, "B") - tl.effect(X, "A"))
    assert tl.predict_outcomes(X).shape == (200, 3)
    assert tl.effects(X).shape == (200, 2)
    assert clone(tl).get_params()["control"] == "ctrl"
    with pytest.raises(KeyError):
        tl.effect(X, "Z")


def test_binary_outcome_and_validation():
    from tabtune.causal import MultiTreatmentTLearner

    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=["a", "b"])
    t = rng.integers(0, 3, 240)
    logits = X.a + (t == 2) * 1.5
    y = (rng.random(240) < 1 / (1 + np.exp(-logits))).astype(int)
    tl = MultiTreatmentTLearner(LogisticRegression(), outcome_type="classification").fit(X, t, y)
    assert tl.control_ == 0
    eff = tl.effect(X, 2)
    assert np.all(np.abs(eff) <= 1) and eff.mean() > 0.15
    with pytest.raises(ValueError):
        MultiTreatmentTLearner(LinearRegression()).fit(X, np.zeros(240), y)
    with pytest.raises(ValueError):
        MultiTreatmentTLearner(LinearRegression(), control=9).fit(X, t, y)


def test_pfn_backend_import_guard():
    try:
        import causalpfn  # noqa: F401
    except ImportError:
        from tabtune.causal.multitreatment import PFNCausalBackend

        X, _, y, _ = _data(n=20)
        with pytest.raises(ImportError, match="causalpfn"):
            PFNCausalBackend().fit(X, np.r_[np.zeros(10), np.ones(10)], y)
    else:  # pragma: no cover
        pytest.skip("causalpfn installed; backend needs weights")
