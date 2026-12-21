"""Tests for the time series extras: probabilistic scores, reconciliation, intermittent demand."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.timeseries_extras, pytest.mark.time_series]

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------- probabilistic


def test_crps_from_99_gaussian_quantiles_matches_closed_form():
    from scipy.stats import norm

    from tabtune.TimeSeries.probabilistic import crps_from_quantiles, crps_gaussian

    rng = np.random.default_rng(0)
    n = 3000
    mu = rng.normal(size=n)
    sigma = rng.uniform(0.5, 2.0, n)
    y = mu + 1.2 * sigma * rng.normal(size=n)
    levels = np.arange(1, 100) / 100
    Q = mu[:, None] + sigma[:, None] * norm.ppf(levels)[None, :]
    exact = crps_gaussian(y, mu, sigma)
    approx = crps_from_quantiles(y, Q, levels)
    assert abs(approx - exact) / exact < 0.02
    uniform = crps_from_quantiles(y, Q, levels, weighting="uniform")
    assert abs(uniform - exact) / exact < 0.02
    as_dict = crps_from_quantiles(y, {lv: Q[:, i] for i, lv in enumerate(levels)})
    assert as_dict == pytest.approx(approx)
    per_obs = crps_from_quantiles(y, Q, levels, reduce="none")
    assert per_obs.shape == (n,) and np.all(per_obs >= 0)


def test_crps_gaussian_known_values_and_errors():
    from tabtune.TimeSeries.probabilistic import crps_from_quantiles, crps_gaussian

    # CRPS(N(0,1), 0) = 2 phi(0) - 1/sqrt(pi)
    expected = 2 / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi)
    assert crps_gaussian(0.0, 0.0, 1.0) == pytest.approx(expected)
    with pytest.raises(ValueError):
        crps_gaussian(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        crps_from_quantiles([1.0, 2.0], np.zeros((2, 3)), [0.1, 0.5])
    with pytest.raises(ValueError):
        crps_from_quantiles([1.0], np.zeros((1, 2)), [0.0, 0.5])


def test_energy_score_reduces_to_crps_in_1d():
    from tabtune.TimeSeries.probabilistic import crps_gaussian, energy_score

    rng = np.random.default_rng(1)
    n, m = 200, 400
    y = rng.normal(size=(n, 1))
    samples = rng.normal(size=(m, n, 1))
    es = energy_score(y, samples)
    assert es == pytest.approx(crps_gaussian(y.ravel(), 0.0, 1.0), rel=0.05)
    # a sharper, correct forecast scores better than a biased one (multivariate)
    y2 = rng.normal(size=(50, 3))
    good = y2[None] + 0.1 * rng.normal(size=(100, 50, 3))
    bad = y2[None] + 2.0 + 0.1 * rng.normal(size=(100, 50, 3))
    assert energy_score(y2, good) < energy_score(y2, bad)
    assert energy_score(y2[0], good[:, 0]) == pytest.approx(
        energy_score(y2[:1], good[:, :1]))


def test_weighted_quantile_loss_matches_metrics_module():
    from tabtune.TimeSeries.metrics import score_forecast
    from tabtune.TimeSeries.probabilistic import weighted_quantile_loss

    rng = np.random.default_rng(2)
    y = rng.uniform(1, 5, 40)
    levels = [0.1, 0.5, 0.9]
    Q = y[:, None] + rng.normal(size=(40, 3))
    rows = pd.DataFrame({"__actual__": y, "point": Q[:, 1], "target": "t",
                         **{str(q): Q[:, i] for i, q in enumerate(levels)}})
    ref = score_forecast(rows, levels)["wql"]
    assert weighted_quantile_loss(y, Q, levels) == pytest.approx(ref)


# ---------------------------------------------------------------- reconciliation

_TREE = {"Total": ["A", "B"], "A": ["A1", "A2"], "B": ["B1", "B2", "B3"]}


def test_summing_matrix_from_dict_and_levels():
    from tabtune.TimeSeries.reconciliation import summing_matrix

    S = summing_matrix(_TREE)
    assert list(S.index) == ["Total", "A", "B", "A1", "A2", "B1", "B2", "B3"]
    assert list(S.columns) == ["A1", "A2", "B1", "B2", "B3"]
    assert S.loc["Total"].sum() == 5 and S.loc["B"].tolist() == [0, 0, 1, 1, 1]
    levels = pd.DataFrame({"country": ["X", "X", "Y"], "store": ["s1", "s2", "s3"]})
    S2 = summing_matrix(levels)
    assert S2.shape == (1 + 2 + 3, 3)
    assert S2.loc["X"].tolist() == [1, 1, 0] and S2.loc["Y/s3"].tolist() == [0, 0, 1]
    with pytest.raises(ValueError):
        summing_matrix({"a": ["b"], "c": ["d"]})


@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls_struct", "wls_var",
                                    "mint_sample", "mint_shrink", "top_down"])
def test_reconciled_forecasts_are_coherent(method):
    from tabtune.TimeSeries.reconciliation import Reconciler, is_coherent, summing_matrix

    rng = np.random.default_rng(3)
    S = summing_matrix(_TREE)
    n, m = S.shape
    bottom_hist = rng.uniform(5, 10, (m, 60))
    history = S.to_numpy() @ bottom_hist
    residuals = rng.normal(size=(n, 60)) * np.linspace(1, 2, n)[:, None]
    base = S.to_numpy() @ rng.uniform(5, 10, (m, 6)) + rng.normal(size=(n, 6))
    rec = Reconciler(S, method, residuals=residuals).fit(history=history)
    out = rec.reconcile(base)
    assert out.shape == (n, 6)
    assert is_coherent(S, out)
    assert not is_coherent(S, base)
    if method == "bottom_up":
        assert np.allclose(out[3:], base[3:])
    if method == "top_down":
        assert np.allclose(out[0], base[0]) and rec.proportions_.sum() == pytest.approx(1.0)
    if method == "mint_shrink":
        assert 0.0 <= rec.lambda_ <= 1.0


@pytest.mark.parametrize("method", ["ols", "wls_struct", "wls_var", "mint_sample",
                                    "mint_shrink", "bottom_up"])
def test_perfect_coherent_base_unchanged(method):
    from tabtune.TimeSeries.reconciliation import reconcile, summing_matrix

    rng = np.random.default_rng(4)
    S = summing_matrix(_TREE)
    base = S.to_numpy() @ rng.uniform(1, 3, (S.shape[1], 8))
    residuals = rng.normal(size=(S.shape[0], 40))
    out = reconcile(base, S, method=method, residuals=residuals)
    assert np.allclose(out, base, atol=1e-8)


def test_reconciler_frame_and_errors():
    from tabtune.TimeSeries.reconciliation import Reconciler, shrink_covariance, summing_matrix

    S = summing_matrix(_TREE)
    frame = pd.DataFrame(np.ones((8, 2)), index=S.index, columns=["h1", "h2"])
    out = Reconciler(S, "ols").reconcile(frame)
    assert isinstance(out, pd.DataFrame) and list(out.index) == list(S.index)
    with pytest.raises(ValueError, match="residuals"):
        Reconciler(S, "mint_shrink").fit()
    with pytest.raises(ValueError, match="history"):
        Reconciler(S, "top_down").fit()
    with pytest.raises(ValueError):
        Reconciler(S, "magic")
    # uncorrelated residuals with many samples -> strong shrinkage to the diagonal
    rng = np.random.default_rng(5)
    W, lam = shrink_covariance(rng.normal(size=(8, 30)))
    assert lam > 0.3 and np.allclose(W, W.T)


# ---------------------------------------------------------------- intermittent


def test_intermittent_formulas_by_hand():
    from tabtune.models.TimeSeries.intermittent import adida, croston, tsb

    x = np.array([0, 0, 3, 0, 0, 0, 6], dtype=float)
    # z: 3 -> 4.5 ; p: 3 -> 3.5
    assert croston(x, 0.5) == pytest.approx(4.5 / 3.5)
    assert croston(x, 0.5, sba=True) == pytest.approx(0.75 * 4.5 / 3.5)
    # tsb: start at first demand t=2 with z=3, pi=2/7; t=3..5 decay, t=6 demand
    pi, z = 2 / 7, 3.0
    for _ in range(3):
        pi *= 0.5
    pi += 0.5 * (1 - pi)
    z += 0.5 * (6 - z)
    assert tsb(x, 0.5, 0.5) == pytest.approx(pi * z)
    # adida, k=2: buckets of the last 6 obs -> [0+3, 0+0, 0+6]; SES(0.5): 3, 1.5, 3.75
    assert adida(x, 0.5, 2) == pytest.approx(3.75 / 2)
    assert croston(np.zeros(5)) == 0.0 and tsb(np.zeros(5)) == 0.0
    assert croston(np.array([np.nan, 0, 2, np.nan, 0, 2])) > 0


def test_intermittent_specs_register_without_collision(isolated_ts_registry):
    from tabtune.registry.TimeSeriesCatalog import INTERMITTENT_SPECS

    reg = isolated_ts_registry
    names = {s.name for s in INTERMITTENT_SPECS}
    assert names == {"Croston", "CrostonSBA", "TSB", "ADIDA"}
    for spec in INTERMITTENT_SPECS:
        assert spec.family == "baseline" and spec.license.commercial_use_ok is True
        assert reg.TS_MODEL_REGISTRY[spec.name] is spec
        del reg.TS_MODEL_REGISTRY[spec.name]
        for key in [k for k, v in reg._TS_ALIASES.items() if v == spec.name]:
            del reg._TS_ALIASES[key]
    for spec in INTERMITTENT_SPECS:
        reg.register_time_series_model(spec)  # no alias collision
    assert reg.resolve_time_series_model_name("syntetos-boylan") == "CrostonSBA"
    assert reg.resolve_time_series_model_name("teunter_syntetos_babai") == "TSB"
    baseline = reg.get_time_series_model_spec("SeasonalNaive")
    for spec in INTERMITTENT_SPECS:
        assert spec.license == baseline.license
        assert spec.native_missing == baseline.native_missing
        assert spec.tasks == baseline.tasks and spec.strategies == baseline.strategies


@pytest.mark.parametrize("model", ["Croston", "CrostonSBA", "TSB", "ADIDA"])
def test_intermittent_pipeline_shape(model):
    from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema, make_panel

    df = make_panel(4, 120, kind="intermittent", freq="D", seed=1)
    df.loc[5, "target"] = np.nan
    schema = TimeSeriesSchema(target="target", item_id="item_id")
    res = TimeSeriesPipeline(model, forecast_params={"prediction_length": 12}).fit(
        df, schema).predict()
    assert res.point.shape == (4, 12)
    assert res.quantiles is not None and res.quantiles.shape[:2] == (4, 12)
    assert np.all(res.quantiles >= 0) and np.all(res.point >= 0)
    assert np.allclose(res.point, res.point[:, :1])  # flat forecast


def test_intermittent_param_validation():
    from tabtune.registry.errors import ConfigError
    from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema, make_panel

    df = make_panel(2, 60, kind="intermittent", freq="D")
    schema = TimeSeriesSchema(target="target", item_id="item_id")
    with pytest.raises(ConfigError):
        TimeSeriesPipeline("TSB", forecast_params={"prediction_length": 3},
                           model_params={"alpha": 1.5}).fit(df, schema)
    out = TimeSeriesPipeline("ADIDA", forecast_params={"prediction_length": 3},
                             model_params={"alpha": 0.3, "aggregation_level": 4}).fit(
        df, schema).predict()
    assert out.point.shape == (2, 3)
