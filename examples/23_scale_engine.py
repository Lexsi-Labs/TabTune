"""Scale Engine: plan + explain, stream 1,000,000 rows, forecast 5,000 series, race strategies.

1. ``ScalePlan.auto`` decides context strategy, feature handling, chunk size,
   precision and devices from a model's capability envelope and the data shape,
   and ``explain()`` says why (no weights are loaded for this).
2. ``ScaledModel`` fits XRFM once on 10k rows, measures its memory per query row
   with a short 3-point probe, and streams 1M query rows from Parquet to Parquet
   in batches (reader and writer threads overlap I/O with compute), logging
   rows/s and the ETA.
3. ``ScaledForecaster`` forecasts a 5,000-item panel in item batches (equal to
   one unbatched ``TimeSeriesPipeline.predict``) and streams a long-format
   Parquet history to forecasts; ``ScalePlan.for_forecast`` plans Chronos-2 on
   a panel longer than its context.
4. ``ScalePlan.auto(..., tune=True)`` races the context strategies on a holdout
   slice by successive halving within a time budget.

``--quick`` streams 100k rows instead of 1M and races a smaller table.
"""
import logging
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from tabtune import TabularPipeline
from tabtune.scale import Hardware, ScaledModel, ScalePlan

warnings.filterwarnings("ignore")
logging.getLogger("tabtune").setLevel(logging.WARNING)
logging.getLogger("tabtune.scale").setLevel(logging.INFO)

QUICK = "--quick" in sys.argv
N_TRAIN, N_QUERY, D = 10_000, (100_000 if QUICK else 1_000_000), 20

# -- 1. plans for models whose envelope the data exceeds --------------------------------------
hw = Hardware.detect()
print(ScalePlan.auto("TabPFN", (300_000, 40), "classification", hw, n_classes=4).explain())
print()
print(ScalePlan.auto("TabPFNv3", (2_000_000, 1_500), "regression", hw).explain())
print()

# -- 2. 1M-row streaming prediction with XRFM ---------------------------------------------------
X, y = make_classification(n_samples=N_TRAIN + N_QUERY, n_features=D, n_informative=10,
                           n_classes=3, random_state=0)
cols = [f"f{i}" for i in range(D)]
train, y_train = pd.DataFrame(X[:N_TRAIN], columns=cols), pd.Series(y[:N_TRAIN])
y_query = y[N_TRAIN:]

with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / "queries.parquet", Path(tmp) / "predictions.parquet"
    pd.DataFrame(X[N_TRAIN:], columns=cols).assign(row_id=np.arange(N_QUERY)).to_parquet(
        src, index=False, row_group_size=100_000)
    del X

    pipe = TabularPipeline("XRFM", task_type="classification",
                           model_params={"random_state": 0, "device": "cpu"})
    model = ScaledModel(pipe, plan="auto").fit(train, y_train)
    print(model.plan_.explain())
    print("probe:", model.summary()["probe"], "| chunk_size:", model.chunk_size_)

    t0 = time.perf_counter()
    report = model.predict_stream(str(src), str(dst), method="predict_proba",
                                  keep_columns=["row_id"], log_every=2.0)
    wall = time.perf_counter() - t0
    out = pd.read_parquet(dst)
    proba = out.filter(like="proba_").to_numpy()
    acc = float((model.classes_[proba.argmax(axis=1)] == y_query[out["row_id"]]).mean())
    print(f"\nstreamed {report.rows:,} rows Parquet -> Parquet in {wall:.1f}s "
          f"= {report.rows / wall:,.0f} rows/s end-to-end ({report.batches} batches), "
          f"accuracy {acc:.3f}")

# -- 3. time series: 5,000 series in item batches, then a long-format stream ---------------------
from tabtune.scale import ScaledForecaster  # noqa: E402
from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema  # noqa: E402

print()
print(ScalePlan.for_forecast("Chronos2", (20_000, 50_000), horizon=48, hardware=hw).explain())
rng = np.random.default_rng(0)
N_ITEMS, T = 5_000, 200
steps = np.arange(T)
panel = pd.DataFrame({
    "item": np.repeat([f"s{i:05d}" for i in range(N_ITEMS)], T),
    "ts": np.tile(pd.date_range("2024-01-01", periods=T, freq="h"), N_ITEMS),
    "y": (np.sin(steps * 2 * np.pi / 24)[None, :] * rng.uniform(1, 5, (N_ITEMS, 1))
          + rng.normal(size=(N_ITEMS, T))).ravel(),
})
schema = TimeSeriesSchema(target="y", timestamp="ts", item_id="item")


def seasonal_naive():
    return TimeSeriesPipeline("SeasonalNaive", tuning_params={"device": "cpu"},
                              forecast_params={"prediction_length": 24,
                                               "quantile_levels": [0.1, 0.5, 0.9]})


t0 = time.perf_counter()
reference = seasonal_naive().fit(panel, schema).predict()
t_ref = time.perf_counter() - t0
forecaster = ScaledForecaster(seasonal_naive(), plan={"item_batch": 500}, schema=schema).fit(panel)
t0 = time.perf_counter()
batched = forecaster.predict()
t_batched = time.perf_counter() - t0
assert np.array_equal(batched.point, reference.point)  # item batches == one unbatched predict
print(forecaster.explain())
print(f"unbatched predict {t_ref:.1f}s, {forecaster.stats_['batches']} item batches "
      f"{t_batched:.1f}s: identical forecasts")
with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / "history.parquet", Path(tmp) / "forecasts.parquet"
    panel.to_parquet(src, index=False, row_group_size=100_000)
    report = forecaster.forecast_stream(str(src), str(dst), batch_rows=150_000, log_every=2.0)
    print(f"forecast_stream: {report}")

# -- 4. strategy race: measure the context strategies instead of applying the rule table -------
n_race = 8_000 if QUICK else 20_000
Xr, yr = make_classification(n_samples=n_race, n_features=D, n_informative=10, n_classes=3,
                             random_state=1)
Xr = pd.DataFrame(Xr, columns=cols)
xrfm = TabularPipeline("XRFM", task_type="classification",
                       model_params={"random_state": 0, "device": "cpu"})
t0 = time.perf_counter()
raced = ScalePlan.auto(xrfm, Xr, "classification", hw, y=pd.Series(yr), tune=True, budget_s=60,
                       race_rows=4_000 if QUICK else 8_000, max_context_rows=1_000)
print()
print(raced.explain())
print(f"race wall time {time.perf_counter() - t0:.1f}s -> {raced.strategy}")
