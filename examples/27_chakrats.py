"""ChakraTS: one decoder for targets, covariates and categories.

ChakraTS-OS-10M (YHat Labs) reads a series as a grid of rows by patches: targets,
past-only covariates and known-future covariates are rows. Time attention reads
a row's own past, and variate attention reads the other rows at the same patch,
so a promotion calendar or a weather label conditions the forecast directly.
Missing values are read natively. This example walks through what that buys:

1. a zero-shot forecast with a numeric past covariate and a categorical
   known-future one;
2. the ``pro`` and ``fast`` presets (multi-scale averaging vs. one patch size);
3. two targets forecast jointly;
4. fine-tuning: full ``finetune`` and LoRA ``peft``, kept through save/load;
5. embeddings for clustering or retrieval;
6. the licence gate: ``license_mode="commercial"`` refuses the weights.

The weights are under the Chakra Non-Commercial Model License, and their first
download needs a one-time acceptance with a yhatlabs.com account. Without a
token this example builds a tiny random ChakraTS locally (no download, no
licence), so it shows the API but its numbers mean nothing. With a token it
uses the released checkpoint:

    python examples/27_chakrats.py                       # offline, tiny random model
    YHAT_MODELS_TOKEN=<token> python examples/27_chakrats.py --released

See docs/models/chakrats.md.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd

from tabtune import TimeSeriesPipeline
from tabtune.logger import get_logger, setup_logger
from tabtune.registry import get_time_series_model_spec
from tabtune.registry.errors import LicenseError
from tabtune.TimeSeries import TimeSeriesSchema

setup_logger(use_rich=True)
logger = get_logger("TimeSeries.examples")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--released", action="store_true", help="use yhatlabs/ChakraTS-OS-10M (needs a licence token)")
args = parser.parse_args()


def section(title: str) -> None:
    logger.info(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


rng = np.random.default_rng(0)
HORIZON = 14
STEPS = 365

dates = pd.date_range("2024-01-01", periods=STEPS + HORIZON, freq="D")
t = np.arange(len(dates))
frames = []
for store, level in (("north", 120.0), ("south", 80.0), ("east", 100.0)):
    weather = rng.choice(["sun", "rain"], len(t), p=[0.7, 0.3])
    temp = 18 + 8 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 1.5, len(t))
    sales = (
        level
        + 15 * np.sin(2 * np.pi * t / 7)
        + 1.5 * temp
        - 20 * (weather == "rain")
        + rng.normal(0, 4, len(t))
    )
    frames.append(pd.DataFrame({"store": store, "date": dates, "sales": sales,
                                "returns": 0.08 * sales + rng.normal(0, 1, len(t)),
                                "temp": temp, "weather": weather}))
data = pd.concat(frames, ignore_index=True)
cutoff = dates[STEPS]
history = data[data["date"] < cutoff].reset_index(drop=True)
actual = data[data["date"] >= cutoff].reset_index(drop=True)
history.loc[history.sample(frac=0.02, random_state=0).index, "sales"] = np.nan  # gaps are read natively
future = actual[["store", "date", "weather"]]

if args.released:
    if not os.environ.get("YHAT_MODELS_TOKEN"):
        raise SystemExit("--released needs YHAT_MODELS_TOKEN (accept the licence once at yhatlabs.com)")
    checkpoint = "yhatlabs/ChakraTS-OS-10M"
else:
    from tabtune.models.chakrats import ChakraTS

    checkpoint = tempfile.mkdtemp(prefix="chakrats-tiny-")
    ChakraTS.from_config(seed=0, device="cpu").save(checkpoint)
    logger.info("No --released: using a tiny random ChakraTS. The numbers below are not meaningful.")

spec = get_time_series_model_spec("ChakraTS")
logger.info(f"{spec.name}: context {spec.max_context:,} steps, licence {spec.license.name}")


def pipe(**kwargs) -> TimeSeriesPipeline:
    model_params = {"checkpoint": checkpoint, "device": "cpu", **kwargs.pop("model_params", {})}
    return TimeSeriesPipeline(
        "ChakraTS",
        model_params=model_params,
        forecast_params={"prediction_length": HORIZON, "quantile_levels": [0.1, 0.5, 0.9],
                         **kwargs.pop("forecast_params", {})},
        **kwargs,
    )


def mae(point: np.ndarray, column: str = "sales") -> float:
    truth = np.stack([actual.loc[actual["store"] == s, column].to_numpy() for s in ("north", "south", "east")])
    return float(np.mean(np.abs(point[: len(truth)] - truth)))


section("1. Zero-shot with a numeric past covariate and a categorical known one")
schema = TimeSeriesSchema(target="sales", item_id="store", timestamp="date",
                          past_covariates=("temp",), known_covariates=("weather",))
plain = TimeSeriesSchema(target="sales", item_id="store", timestamp="date")
with_cov = pipe().fit(history, schema, future_df=future).predict()
without = pipe().fit(history, plain).predict()
logger.info(f"  MAE without covariates {mae(without.point):8.2f}")
logger.info(f"  MAE with covariates    {mae(with_cov.point):8.2f}")
logger.info(f"  quantiles {with_cov.quantiles.shape}  (items, horizon, levels)")

section("2. Presets: 'pro' averages several patch sizes, 'fast' reads one")
for preset in ("pro", "fast"):
    start = time.perf_counter()
    out = pipe(model_params={"preset": preset}).fit(history, schema, future_df=future).predict()
    logger.info(f"  {preset:<5} MAE {mae(out.point):8.2f}   {time.perf_counter() - start:5.2f}s")

section("3. Two targets forecast jointly")
joint = TimeSeriesSchema(target=("sales", "returns"), item_id="store", timestamp="date",
                         past_covariates=("temp",), known_covariates=("weather",))
both = pipe().fit(history, joint, future_df=future).predict()
logger.info(f"  rows: one per (store, target) -> point {both.point.shape}")

section("4. Fine-tuning: finetune and LoRA, kept through save/load")
tuning = {"epochs": 1, "steps_per_epoch": 8, "batch_size": 16, "learning_rate": 1e-3, "seed": 0}
for strategy in ("finetune", "peft"):
    tuned = pipe(tuning_strategy=strategy, tuning_params=tuning).fit(history, plain)
    report = tuned.training_report_
    point = tuned.predict().point
    path = os.path.join(tempfile.mkdtemp(), f"chakrats-{strategy}.joblib")
    tuned.save(path)
    restored = TimeSeriesPipeline.load(path).predict().point
    logger.info(f"  {strategy:<8} steps {report['steps_run']:>3}  final loss {report['final_train_loss']:.4f}  "
                f"MAE {mae(point):8.2f}  restored identical: {np.allclose(point, restored, atol=1e-5)}")

section("5. Embeddings: one vector per series")
emb = TimeSeriesPipeline("ChakraTS", task_type="embedding",
                         model_params={"checkpoint": checkpoint, "device": "cpu"}).fit(history, plain).predict()
logger.info(f"  embeddings {emb.embeddings.shape}")

section("6. Licence gate")
try:
    pipe(license_mode="commercial")
except LicenseError as exc:
    logger.info(f"  license_mode='commercial' refused: {str(exc).splitlines()[0][:110]}")
logger.info(f"  commercial alternatives: {', '.join(spec.commercial_alternatives)}")
