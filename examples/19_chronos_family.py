"""The Chronos family: four models, one pipeline.

* **Chronos v1** is a T5 language model over tokenised series. It *samples*
  paths, so it needs a seed to be repeatable and its point forecast is the mean
  of those paths. Context 512.
* **Chronos-Bolt** patches the history and reads all nine quantiles off one
  forward pass. Nothing is sampled, so it is deterministic and much faster, with
  a 2048-step context.
* **Chronos-2** reads everything about an item at once: several targets forecast
  jointly, covariates observed over the history, and covariates whose future
  values you already know. Context 8192.
* **Chronos-3** keeps everything Chronos-2 reads, stretches the context to
  32768 steps and the quantile grid to 103 levels, forecasts the *sum, max or
  min over the horizon* with a head of its own, and can be *steered by text*:
  statements you write about what will happen, in the form the model was
  trained on, embedded locally. Upstream ships no fine-tuning for it; TabTune
  fine-tunes it (full or LoRA) with its own training loop.

Swapping between them is a one-word change: the schema, the result type, the
metrics and the cache are identical. So this example runs all four over one
panel and compares them in section 6. Sections 4 and 5 show what Chronos-2 and
Chronos-3 add, and how v1 and Bolt refuse that schema rather than quietly
ignoring it. Sections 7 to 9 are Chronos-3 only: aggregate forecasts,
fine-tuning, and steering with text.

Run:
    python examples/19_chronos_family.py
    python examples/19_chronos_family.py --text   # also section 9; downloads the
                                                  # 1.2GB Qwen3-Embedding-0.6B
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from tabtune import TimeSeriesPipeline
from tabtune.logger import get_logger, log_table, setup_logger
from tabtune.registry import ConfigError, get_time_series_model_spec
from tabtune.TimeSeries import TimeSeriesSchema

setup_logger(use_rich=True)
logger = get_logger("TimeSeries.examples")


def section(title: str) -> None:
    logger.info("\n" + "=" * 80)
    logger.info(title)
    logger.info("=" * 80)


rng = np.random.default_rng(0)
HORIZON = 14
DAYS = 180


dates = pd.date_range("2024-01-01", periods=DAYS + HORIZON, freq="D")
t = np.arange(len(dates))

frames = []
for store, level, trend in (("A", 100.0, 0.0), ("B", 60.0, 0.3)):
    promo = (rng.random(len(t)) < 0.2).astype(float)
    weather = rng.choice(["sun", "rain"], size=len(t), p=[0.7, 0.3])
    footfall = 500 + 50 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 10, len(t))
    sales = (
        level
        + trend * t
        + 15 * np.sin(2 * np.pi * t / 7)
        + 25 * promo
        - 8 * (weather == "rain")
        + 0.02 * footfall
        + rng.normal(0, 3, len(t))
    )
    frames.append(
        pd.DataFrame(
            {
                "store": store,
                "date": dates,
                "sales": sales,
                "traffic": 10 * sales + rng.normal(0, 40, len(t)),
                "footfall": footfall,
                "promo": promo,
                "weather": weather,
            }
        )
    )

data = pd.concat(frames, ignore_index=True)
history = data.groupby("store").head(DAYS)
future = data.groupby("store").tail(HORIZON)

planned = future[["store", "date", "promo", "weather"]]

CHECKPOINTS = {
    "Chronos": "amazon/chronos-t5-tiny",
    "ChronosBolt": "amazon/chronos-bolt-tiny",
    "Chronos2": "amazon/chronos-2",
    # The catalogue default. Sizes: chronos-3-tiny, -mini, -small, -base, -large;
    # every released size is pinned to a reviewed revision.
    "Chronos3": "amazon/chronos-3-small",
}
MODELS = tuple(CHECKPOINTS)

TARGET_ONLY = TimeSeriesSchema(target="sales", timestamp="date", item_id="store")
MULTI = TimeSeriesSchema(
    target=("sales", "traffic"),
    timestamp="date",
    item_id="store",
    known_covariates=("promo", "weather"),
)


def run(model, schema, *, future_df=None, seed=0, **model_params):
    columns = ["store", "date", *schema.target_names, *schema.covariate_names]
    pipe = TimeSeriesPipeline(
        model,
        model_params={"checkpoint": CHECKPOINTS[model], **model_params},
        forecast_params={"prediction_length": HORIZON, "quantile_levels": [0.1, 0.5, 0.9]},

        tuning_params={"seed": seed} if seed is not None else {},
    )
    pipe.fit(history[columns], schema, future_df=future_df)
    started = time.perf_counter()
    forecast = pipe.predict()
    elapsed = time.perf_counter() - started
    return pipe.evaluate(future, forecast=forecast), forecast, elapsed


section("1. Zero-shot: fit only validates the history and loads the weights")

pipe = TimeSeriesPipeline(
    "Chronos",
    model_params={"checkpoint": CHECKPOINTS["Chronos"]},
    forecast_params={"prediction_length": HORIZON, "quantile_levels": [0.1, 0.5, 0.9]},
    tuning_params={"seed": 0},
)
pipe.fit(history[["store", "date", "sales"]], TARGET_ONLY)
logger.info("\n%s", pipe)
logger.info(f"  training occurred: {pipe.training_occurred_}")

result = pipe.predict()
logger.info(f"  point forecast = {result.metadata['point_forecast']} of the sampled paths\n")
frame = result.to_pandas()
log_table(logger, "Forecast (first rows per store)", list((frame.groupby("store").head(3)).columns), (frame.groupby("store").head(3)).itertuples(index=False, name=None))

merged = frame.merge(future, on=["store", "date"])
inside = merged["sales"].between(merged["0.1"], merged["0.9"])
logger.info(f"\n  {inside.mean():.0%} of held-out actuals fall inside the 10-90% band")

section("2. The same univariate panel, all four models")

naive = history.groupby("store")["sales"].last()
naive_mae = (future["sales"] - future["store"].map(naive)).abs().mean()

univariate = {}
logger.info(f"  {'model':<12} {'MAE':>8} {'pinball':>9} {'seconds':>9} {'point':>8} {'context':>8}")
for name in MODELS:
    metrics, forecast, elapsed = run(name, TARGET_ONLY)
    univariate[name] = metrics
    spec = get_time_series_model_spec(name)
    logger.info(
        f"  {name:<12} {metrics['mae']:8.3f} {metrics['mean_pinball_loss']:9.3f} "
        f"{elapsed:9.2f} {forecast.metadata['point_forecast']:>8} {spec.max_context:8}"
    )
logger.info(f"  {'naive':<12} {naive_mae:8.3f} {'-':>9} {'-':>9} {'-':>8} {'-':>8}")

section("3. Sampled or quantile-native: which runs need a seed")

for name in MODELS:
    _, seeded, _ = run(name, TARGET_ONLY, seed=0)
    _, unseeded, _ = run(name, TARGET_ONLY, seed=None)
    identical = np.array_equal(seeded.point, unseeded.point)
    kind = "quantile-native (seed ignored)" if identical else "sampled (seed decides)"
    logger.info(f"  {name:<12} unseeded rerun reproduces the seeded run: {str(identical):<5}  -> {kind}")

logger.info("\n  Only v1 draws sample paths, which is also why only v1 can average them")
logger.info("  into a mean. Bolt, Chronos-2 and Chronos-3 return the 0.5 quantile as their")
logger.info("  point.")

section("4. Covariates: Chronos-2 and Chronos-3 read them")

SCHEMAS = {
    "target only": TARGET_ONLY,
    "+ past covariate": TimeSeriesSchema(
        target="sales", timestamp="date", item_id="store", past_covariates=("footfall",)
    ),
    "+ known future": TimeSeriesSchema(
        target="sales",
        timestamp="date",
        item_id="store",
        past_covariates=("footfall",),
        known_covariates=("promo", "weather"),
    ),
}

logger.info(f"  {'schema':<18} {'model':<9} {'MAE':>8} {'pinball':>9}")
for label, schema in SCHEMAS.items():
    for name in ("Chronos2", "Chronos3"):
        metrics, _, _ = run(name, schema, future_df=planned if schema.known_covariates else None)
        logger.info(
            f"  {label:<18} {name:<9} {metrics['mae']:8.3f} {metrics['mean_pinball_loss']:9.3f}"
        )
logger.info(f"  {'naive':<18} {naive_mae:8.3f} {'-':>9}")
logger.info("\n  'promo' and 'weather' really drive these sales, so telling the model what")
logger.info("  is planned should beat forecasting from the target history alone. Note that")
logger.info("  'weather' is a string column: both encode categories natively.\n")

for name in ("Chronos", "ChronosBolt"):
    try:
        run(name, SCHEMAS["+ known future"], future_df=planned)
        logger.info(f"  {name:<12} read the covariates")
    except ConfigError as exc:
        logger.info(f"  {name:<12} refuses that schema -> {str(exc).splitlines()[0]}")

logger.info("\n  Declared, not discovered: without the capability flags, v1 would have")
logger.info("  returned a plausible forecast that ignored every covariate column.")

section("5. Two targets, forecast jointly by Chronos-2 (and Chronos-3)")

metrics, forecast, _ = run("Chronos2", MULTI, future_df=planned)
logger.info(f"  panel rows (items x targets): {forecast.point.shape[0]}")
logger.info(f"  targets per row: {forecast.targets}")
logger.info("\n  per-target metrics (different scales, so never averaged blindly):")
for name, scores in metrics["per_target"].items():
    logger.info(f"    {name:<10} mae={scores['mae']:9.3f}  rmse={scores['rmse']:9.3f}")

frame = forecast.to_pandas()
logger.info("\n  the long result, one row per (item, target, timestamp):")
log_table(logger, "Store A (first rows)", list((frame.query("store == 'A'").head(6)).columns), (frame.query("store == 'A'").head(6)).itertuples(index=False, name=None))
logger.info(f"\n  {len(frame)} rows = 2 items x 2 targets x {HORIZON} steps")

metrics3, _, _ = run("Chronos3", MULTI, future_df=planned)
logger.info("\n  the same schema on Chronos-3, no other change:")
for name, scores in metrics3["per_target"].items():
    logger.info(f"    {name:<10} mae={scores['mae']:9.3f}  rmse={scores['rmse']:9.3f}")

section("6. The family side by side")

logger.info(
    f"  {'model':<12} {'checkpoint':<24} {'context':>8} {'horizon':>8} "
    f"{'covars':>7} {'multi':>6} {'MAE':>8}"
)
for name in MODELS:
    spec = get_time_series_model_spec(name)
    horizon = "none" if spec.max_horizon is None else str(spec.max_horizon)
    logger.info(
        f"  {name:<12} {CHECKPOINTS[name]:<24} {spec.max_context:>8} {horizon:>8} "
        f"{str(spec.supports_covariates):>7} {str(spec.supports_multivariate):>6} "
        f"{univariate[name]['mae']:8.3f}"
    )
logger.info(f"  {'naive':<12} {'-':<24} {'-':>8} {'-':>8} {'-':>7} {'-':>6} {naive_mae:8.3f}")

logger.info("\n  The MAE column is the univariate panel from section 2, so it compares")
logger.info("  like with like. v1 and Bolt run their smallest checkpoint, Chronos-2 and")
logger.info("  Chronos-3 their default one; the larger ones trade speed for accuracy. Every")
logger.info("  Chronos weight is Apache-2.0, so any of them is usable commercially.")

section("7. Aggregates: the forecast of a total, a peak or a trough (Chronos-3)")

KNOWN = TimeSeriesSchema(
    target="sales",
    timestamp="date",
    item_id="store",
    past_covariates=("footfall",),
    known_covariates=("promo", "weather"),
)
columns = ["store", "date", "sales", "footfall", "promo", "weather"]
pipe = TimeSeriesPipeline(
    "Chronos3",
    model_params={"checkpoint": CHECKPOINTS["Chronos3"]},
    forecast_params={"prediction_length": HORIZON, "quantile_levels": [0.1, 0.5, 0.9]},
).fit(history[columns], KNOWN, future_df=planned)

actual = future.groupby("store")["sales"]
truth = {"sum": actual.sum(), "max": actual.max(), "min": actual.min()}
per_step = pipe.predict().to_pandas().groupby("store")
logger.info(f"  {'store':<6} {'how':<4} {'10%':>8} {'50%':>8} {'90%':>8} {'actual':>8}   summed per-step 10-90%")
for how in ("sum", "max", "min"):
    table = pipe.predict_aggregate(how=how)
    for _, row in table.iterrows():
        store = row["store"]
        naive_band = (
            f"{per_step['0.1'].sum()[store]:8.1f} {per_step['0.9'].sum()[store]:8.1f}"
            if how == "sum"
            else ""
        )
        logger.info(
            f"  {store:<6} {how:<4} {row['0.1']:8.1f} {row['point']:8.1f} {row['0.9']:8.1f} "
            f"{truth[how][store]:8.1f}   {naive_band}"
        )

week = pipe.predict_aggregate(how="sum", steps=range(7))
logger.info(f"\n  first week only (steps 0-6): {week['start'].iloc[0]:%Y-%m-%d} to {week['end'].iloc[0]:%Y-%m-%d}")
logger.info(f"  medians: {dict(zip(week['store'], week['point'].round(1), strict=True))}")
logger.info("\n  Adding up the per-step 10% and 90% quantiles gives a much wider band: the")
logger.info("  steps are not all low (or high) at once. The aggregation head forecasts the")
logger.info("  total itself, from the same covariates. Other models refuse to guess:")
try:
    TimeSeriesPipeline(
        "Chronos2",
        model_params={"checkpoint": CHECKPOINTS["Chronos2"]},
        forecast_params={"prediction_length": HORIZON},
    ).fit(history[["store", "date", "sales"]], TARGET_ONLY).predict_aggregate(how="sum")
except ConfigError as exc:
    logger.info(f"  Chronos2 -> {str(exc).splitlines()[0][:110]}...")

section("8. Fine-tuning Chronos-3, fully or with LoRA")

# A small budget: LoRA trains a few adapters, so it takes a larger learning rate.
budget = {"epochs": 1, "steps_per_epoch": 20, "batch_size": 16, "seed": 0}
TUNING = {
    "finetune": {**budget, "learning_rate": 1e-5},
    "peft": {**budget, "learning_rate": 1e-4},
}
logger.info(f"  {'strategy':<10} {'MAE':>8} {'pinball':>9} {'steps':>6} {'trained params':>15} {'seconds':>8}")
for strategy in ("inference", "finetune", "peft"):
    pipe = TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": CHECKPOINTS["Chronos3"]},
        # The history is 180 days, so a 256-step context loses nothing at predict
        # time and keeps the training windows short (the default is 1024).
        forecast_params={"prediction_length": HORIZON, "quantile_levels": [0.1, 0.5, 0.9], "context_length": 256},
        tuning_strategy=strategy,
        tuning_params=TUNING.get(strategy, {}),
    )
    started = time.perf_counter()
    pipe.fit(history[["store", "date", "sales"]], TARGET_ONLY)
    elapsed = time.perf_counter() - started
    metrics = pipe.evaluate(future)
    report = pipe.training_report_ or {}
    logger.info(
        f"  {strategy:<10} {metrics['mae']:8.3f} {metrics['mean_pinball_loss']:9.3f} "
        f"{report.get('steps_run', 0):6} {report.get('trainable_parameters', 0):15,} {elapsed:8.1f}"
    )
logger.info(f"\n  objective: {report['objective']}")
logger.info("  Twenty steps on two 180-day series shows the API, not a recipe: at this budget")
logger.info("  tuning can as easily hurt as help. Tune on many more series, and hold out the")
logger.info("  last window (validation_split, early_stopping) to keep the best weights.")

section("9. Steering Chronos-3 with text")

if "--text" not in sys.argv:
    logger.info("  Skipped: rerun with --text (downloads Qwen/Qwen3-Embedding-0.6B, about 1.2GB).")
else:
    from tabtune.models.chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    # The statements are written by hand and embedded locally with
    # Qwen3-Embedding; nothing is sent to an LLM. Store A runs a clearance event
    # on the 4th and 5th forecast days.
    texts = ForecastTexts(
        freq="D",
        prediction_length=HORIZON,
        text_version=1,
        items={
            "A": ItemTranslation(
                cutoff=history.query("store == 'A'")["date"].max(),
                statements=(
                    Statement(
                        sentence="A clearance event lifts sales to about 250 on two days.",
                        type="spike",
                        episodes=((3, 4),),
                        value_hints=(250.0,),
                    ),
                ),
            )
        },
    )
    pipe = TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": CHECKPOINTS["Chronos3"]},
        forecast_params={"prediction_length": HORIZON},
    ).fit(history[["store", "date", "sales"]], TARGET_ONLY)
    plain = pipe.predict().to_pandas().query("store == 'A'")
    steered = pipe.predict(text=texts).to_pandas().query("store == 'A'")
    logger.info(f"  {'date':<12} {'plain':>8} {'steered':>8}")
    for date, before, after in zip(
        plain["date"].head(7), plain["point"].head(7), steered["point"].head(7), strict=True
    ):
        logger.info(f"  {date:%Y-%m-%d} {before:8.1f} {after:8.1f}")
    logger.info("\n  Store B has no text, but a text forecast switches Chronos-3's inference")
    logger.info("  adjustments off for every item in it, as upstream does, so B can move too.")
