"""Tests for the 0.2.5 time series / view changes of tabtune.scale: length bucketing of
``ScaledForecaster`` item batches (a plan field, on by default, never for cross-learning
adapters), and ``ContextView.spawn`` / ``predict_quantiles``. No weights are downloaded."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.scale


def _panel(lengths, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i, n in enumerate(lengths):
        frames.append(pd.DataFrame({"item": f"s{i:03d}", "y": 10 + rng.normal(size=n),
                                    "ts": pd.date_range("2024-01-01", periods=n, freq="D")}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def mean_model(isolated_ts_registry):
    """A weight-free model forecasting the mean of its context; records batch lengths."""
    from tabtune.config.schemas import ForecastConfig
    from tabtune.models.TimeSeries.base import AdapterOutput, TSFMAdapter
    from tabtune.registry import TimeSeriesModelSpec, register_time_series_model

    class MeanOfContext(TSFMAdapter):
        calls: list = []

        def load(self):
            self._model = "none"

        def forecast(self, panel, config: ForecastConfig):
            lengths = [int(np.sum(~np.isnan(v))) for v in panel.values]
            type(self).calls.append(lengths)
            mean = np.array([np.nanmean(v) for v in panel.values])
            return AdapterOutput(point=np.repeat(mean[:, None], config.prediction_length, 1))

    register_time_series_model(TimeSeriesModelSpec(
        name="MeanOfContext", family="test", adapter=MeanOfContext, default_checkpoint="x",
        checkpoints=("x",)))
    return MeanOfContext


def _pipe(model, h=5):
    from tabtune.TimeSeries import TimeSeriesPipeline

    return TimeSeriesPipeline(model, forecast_params={"prediction_length": h, "quantile_levels": []},
                              tuning_params={"device": "cpu"})


def _spread(calls):
    return max(max(c) - min(c) for c in calls)


def test_forecaster_length_buckets_keep_forecasts_and_item_order(mean_model):
    from tabtune.scale import ScaledForecaster
    from tabtune.TimeSeries import TimeSeriesSchema

    warnings.filterwarnings("ignore")
    schema = TimeSeriesSchema(target="y", timestamp="ts", item_id="item")
    df = _panel([40, 300, 41, 299, 42, 298, 43, 297])
    off = ScaledForecaster(_pipe("MeanOfContext"), plan={"item_batch": 2, "bucket_by_length": False},
                           schema=schema).fit(df)
    assert off.plan_.bucket_by_length is False
    mean_model.calls = []
    a = off.predict()
    spread_off = _spread(mean_model.calls)
    on = ScaledForecaster(_pipe("MeanOfContext"), plan={"item_batch": 2}, schema=schema).fit(df)
    assert on.plan_.bucket_by_length is True                 # the default
    assert on.plan_.explain().count("by history length") >= 1
    mean_model.calls = []
    b = on.predict()
    assert b.item_ids == a.item_ids and spread_off >= 250 and _spread(mean_model.calls) <= 2
    np.testing.assert_array_equal(b.point, a.point)
    np.testing.assert_array_equal(b.timestamps, a.timestamps)
    # cross-learning adapters: batch composition changes forecasts, so no bucketing
    on.pipeline_.adapter_.cross_learning = True
    mean_model.calls = []
    on.predict()
    assert _spread(mean_model.calls) == spread_off


def test_forecast_plan_bucketing_reasons(mean_model):
    from tabtune.scale import ForecastPlan, Hardware

    cpu = Hardware.cpu(memory_gb=16)
    plan = ForecastPlan.auto(_pipe("MeanOfContext"), hardware=cpu)
    assert plan.bucket_by_length is True and "bucketing" in plan.explain()
    assert ForecastPlan.auto(_pipe("MeanOfContext"), hardware=cpu,
                             bucket_by_length=False).bucket_by_length is False
    cross = _pipe("MeanOfContext")
    cross.model_params = {"cross_learning": True}
    plan = ForecastPlan.auto(cross, hardware=cpu)
    assert plan.bucket_by_length is False and "cross_learning" in plan.explain()
    forced = ForecastPlan.auto(cross, hardware=cpu, bucket_by_length=True)
    assert forced.bucket_by_length is False and "ignored" in forced.explain()


# ----------------------------------------------------------------- ContextView
class _FakePipe:
    model_name = "Fake"
    task_type = "regression"
    tuning_strategy = "inference"

    def __init__(self, fitted=False):
        self._is_fitted = fitted
        self.model = "original"

    def fit(self, X, y):
        self._is_fitted = True
        self.X_context_train_, self.y_context_train_ = X.copy(), y.copy()
        return self

    def predict_quantiles(self, X, quantiles=None):
        return {"model": self.model, "n": len(X), "q": quantiles}


def test_context_view_spawn_of_an_unfitted_pipeline_is_independent():
    from tabtune.adapters import ContextView

    made = []

    def factory():
        made.append(_FakePipe())
        return made[-1]

    unfitted = _FakePipe()
    view = ContextView(unfitted, pipeline_factory=factory)
    child = view.spawn()
    assert child.pipeline is not unfitted and child.pipeline is made[0]
    X, y = pd.DataFrame({"a": [1.0, 2.0, 3.0]}), pd.Series([1.0, 2.0, 3.0])
    child.fit_context(X, y)
    assert child.pipeline._is_fitted and not unfitted._is_fitted   # the caller's stays unfitted
    fitted = _FakePipe(fitted=True)
    assert ContextView(fitted).spawn().pipeline is fitted              # a fitted pipeline is shared


def test_context_view_predict_quantiles_uses_the_swapped_context():
    from tabtune.adapters import ContextView

    pipe = _FakePipe(fitted=True)
    view = ContextView(pipe)
    X = pd.DataFrame({"a": [1.0, 2.0]})
    assert view.predict_quantiles(X, [0.1, 0.9]) == {"model": "original", "n": 2, "q": [0.1, 0.9]}
    view._active_model = "swapped"       # what a raw-group swap leaves behind
    assert view.predict_quantiles(X)["model"] == "swapped"
    assert pipe.model == "original"      # the original pipeline is not mutated
    clf = _FakePipe(fitted=True)
    clf.task_type = "classification"
    clf._get_model_class_labels = lambda: [0, 1]
    with pytest.raises(ValueError):
        ContextView(clf).predict_quantiles(X)
