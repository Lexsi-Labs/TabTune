"""ChakraTS adapter on a tiny random checkpoint (patch 8, width 32, four blocks, patch sizes 2/4/8).

The checkpoint is written by the vendored ``ChakraTS.from_config(...).save(...)``
and loads from a local folder, so neither the network nor the yhatlabs.com
licence step is involved. Forecasts are checked against the vendored
``ChakraTS.forecast``, which is upstream's own inference path.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabtune.registry import ConfigError, get_time_series_model_spec
from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema, make_panel

pytestmark = [pytest.mark.unit, pytest.mark.time_series, pytest.mark.model_chakrats]

torch = pytest.importorskip("torch")

SCHEMA = TimeSeriesSchema(target="target", item_id="item_id")
HISTORY = 60


@pytest.fixture(scope="module")
def tiny_chakrats_checkpoint(tmp_path_factory):
    from tabtune.models.chakrats import ChakraTS

    folder = tmp_path_factory.mktemp("chakrats-tiny")
    ChakraTS.from_config(seed=0, device="cpu").save(folder)
    return str(folder)


def _pipe(checkpoint, horizon=6, **kwargs):
    model_params = {"checkpoint": checkpoint, "device": "cpu", **kwargs.pop("model_params", {})}
    return TimeSeriesPipeline(
        "ChakraTS",
        model_params=model_params,
        forecast_params={"prediction_length": horizon, **kwargs.pop("forecast_params", {})},
        **kwargs,
    )


def _upstream(checkpoint):
    from tabtune.models.chakrats import ChakraTS

    return ChakraTS.from_pretrained(checkpoint, device="cpu")


def _frame(*, missing: bool = False) -> pd.DataFrame:
    """Two items, two targets, one numeric and one categorical covariate."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=HISTORY, freq="D")
    frames = []
    for offset, item in enumerate(("a", "b")):
        y = 10 + np.sin(np.arange(HISTORY) / 3) + 0.1 * rng.normal(size=HISTORY) + offset
        if missing and offset == 0:
            y[3:5] = np.nan
        frames.append(
            pd.DataFrame(
                {
                    "s": item,
                    "t": dates,
                    "y": y,
                    "z": rng.normal(100, 1, HISTORY),
                    "temp": rng.normal(20, 1, HISTORY),
                    "weather": rng.choice(["sun", "rain"], HISTORY),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _future(horizon: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(days=HISTORY)
    dates = pd.date_range(start, periods=horizon, freq="D")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "s": item,
                    "t": dates,
                    "temp": rng.normal(20, 1, horizon),
                    "weather": rng.choice(["sun", "rain"], horizon),
                }
            )
            for item in ("a", "b")
        ],
        ignore_index=True,
    )


def test_registry_entry():
    spec = get_time_series_model_spec("ChakraTS-OS-10M")
    assert spec.name == "ChakraTS"
    assert get_time_series_model_spec("chakra").name == "ChakraTS"
    assert spec.default_checkpoint == "yhatlabs/ChakraTS-OS-10M"
    assert spec.native_missing and spec.supports_multivariate
    assert spec.supports_covariates and spec.supports_categorical_covariates
    assert {"embedding", "forecasting"} <= spec.tasks
    assert spec.strategies == {"inference", "finetune", "peft"}
    assert spec.max_context == 32768 and spec.max_horizon is None
    assert spec.license.commercial_use_ok is False
    assert "Chronos2" in spec.commercial_alternatives


def test_commercial_license_mode_refuses_the_weights(tiny_chakrats_checkpoint):
    from tabtune.registry.errors import LicenseError

    with pytest.raises(LicenseError):
        _pipe(tiny_chakrats_checkpoint, license_mode="commercial")


def test_forecast_shapes_and_quantile_order(tiny_chakrats_checkpoint):
    frame = make_panel(3, 80, freq="h", seed=0)
    forecast = _pipe(
        tiny_chakrats_checkpoint, forecast_params={"quantile_levels": [0.1, 0.5, 0.9]}
    ).fit(frame, SCHEMA).predict()
    assert forecast.point.shape == (3, 6) and np.isfinite(forecast.point).all()
    assert forecast.quantiles.shape == (3, 6, 3)
    assert (np.diff(forecast.quantiles, axis=-1) >= -1e-6).all()
    np.testing.assert_allclose(forecast.quantiles[..., 1], forecast.point, atol=1e-6)
    assert forecast.metadata["point_forecast"] == "median"


@pytest.mark.parametrize("preset", ["pro", "fast"])
def test_univariate_forecasts_match_upstream(tiny_chakrats_checkpoint, preset):
    frame = make_panel(3, 90, freq="h", seed=2)
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    forecast = _pipe(
        tiny_chakrats_checkpoint,
        horizon=10,
        model_params={"preset": preset},
        forecast_params={"quantile_levels": levels},
    ).fit(frame, SCHEMA).predict()
    histories = [g["target"].to_numpy() for _, g in frame.groupby("item_id", sort=False)]
    expected = _upstream(tiny_chakrats_checkpoint).forecast(histories, h=10, quantiles=levels, preset=preset)
    np.testing.assert_allclose(forecast.quantiles, np.stack(expected), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cross_series", [True, 2])
def test_cross_series_matches_upstream(tiny_chakrats_checkpoint, cross_series):
    frame = make_panel(4, 70, freq="h", seed=3)
    forecast = _pipe(
        tiny_chakrats_checkpoint, horizon=5, model_params={"cross_series": cross_series}
    ).fit(frame, SCHEMA).predict()
    alone = _pipe(tiny_chakrats_checkpoint, horizon=5).fit(frame, SCHEMA).predict()
    histories = [g["target"].to_numpy() for _, g in frame.groupby("item_id", sort=False)]
    model = _upstream(tiny_chakrats_checkpoint)
    expected = model.forecast(histories, h=5, quantiles=[0.1, 0.5, 0.9], cross_series=cross_series)
    np.testing.assert_allclose(forecast.quantiles, np.stack(expected), rtol=1e-5, atol=1e-5)
    assert not np.allclose(forecast.point, alone.point, atol=1e-7)


def test_multivariate_targets_and_covariates_match_upstream(tiny_chakrats_checkpoint):
    horizon = 5
    schema = TimeSeriesSchema(
        target=("y", "z"), timestamp="t", item_id="s",
        past_covariates=("temp",), known_covariates=("weather",),
    )
    frame = _frame()
    future = _future(horizon)[["s", "t", "weather"]]
    forecast = _pipe(tiny_chakrats_checkpoint, horizon=horizon).fit(frame, schema, future_df=future).predict()
    assert forecast.point.shape == (4, horizon) and np.isfinite(forecast.quantiles).all()

    model = _upstream(tiny_chakrats_checkpoint)
    expected = []
    for item in ("a", "b"):
        hist = frame[frame["s"] == item]
        fut = future[future["s"] == item]
        expected.append(
            model.forecast(
                [hist[["y", "z"]].to_numpy().T],
                h=horizon,
                past=[{"temp": hist["temp"].to_numpy()}],
                known=[{"weather": np.concatenate([hist["weather"].to_numpy(), fut["weather"].to_numpy()])}],
            )[0]
        )
    np.testing.assert_allclose(forecast.quantiles, np.concatenate(expected), rtol=1e-5, atol=1e-5)


def test_missing_values_are_read_natively(tiny_chakrats_checkpoint):
    frame = make_panel(2, 60, freq="h", seed=0)
    frame.loc[[5, 6, 30], "target"] = np.nan
    forecast = _pipe(tiny_chakrats_checkpoint).fit(frame, SCHEMA).predict()
    assert np.isfinite(forecast.point).all()


def test_ragged_batch_matches_single_series(tiny_chakrats_checkpoint):
    frame = make_panel(2, 70, freq="h", seed=0)
    frame = frame[~((frame["item_id"] == "series_1") & (frame.index % 70 < 15))]
    together = _pipe(tiny_chakrats_checkpoint, horizon=7).fit(frame, SCHEMA).predict()
    alone = _pipe(tiny_chakrats_checkpoint, horizon=7).fit(
        frame[frame["item_id"] == "series_1"], SCHEMA
    ).predict()
    np.testing.assert_allclose(alone.point[0], together.point[1], atol=1e-5)


def test_long_horizons_roll_forward(tiny_chakrats_checkpoint):
    """Past one 768-step pass the forecast rolls forward on its own median."""
    frame = make_panel(1, 120, freq="h", seed=0)
    forecast = _pipe(tiny_chakrats_checkpoint, horizon=800, model_params={"preset": "fast"}).fit(
        frame, SCHEMA
    ).predict()
    assert forecast.point.shape == (1, 800) and np.isfinite(forecast.point).all()


@pytest.mark.parametrize(
    "values",
    [[7.0] * 30, [0.0] * 30, [1.0, 2.0, 3.0], list(np.random.default_rng(0).normal(size=40) * 1e12)],
    ids=["constant", "zeros", "short", "huge"],
)
def test_degenerate_series_give_finite_forecasts(tiny_chakrats_checkpoint, values):
    frame = pd.DataFrame(
        {"timestamp": pd.date_range("2024-01-01", periods=len(values), freq="D"), "target": values}
    )
    schema = TimeSeriesSchema(target="target", freq="D")
    assert np.isfinite(_pipe(tiny_chakrats_checkpoint, horizon=5).fit(frame, schema).predict().point).all()


def test_embeddings(tiny_chakrats_checkpoint):
    frame = make_panel(3, 50, freq="h", seed=0)
    pipe = TimeSeriesPipeline(
        "ChakraTS",
        task_type="embedding",
        model_params={"checkpoint": tiny_chakrats_checkpoint, "device": "cpu"},
    )
    result = pipe.fit(frame, SCHEMA).predict()
    assert result.embeddings.shape == (3, 32) and np.isfinite(result.embeddings).all()
    assert not np.allclose(result.embeddings[0], result.embeddings[1])


@pytest.mark.parametrize("strategy", ["peft", "finetune"])
def test_fine_tuning_round_trips_through_save_and_load(tiny_chakrats_checkpoint, tmp_path, strategy):
    frame = make_panel(4, 120, freq="h", seed=1)
    zero_shot = _pipe(tiny_chakrats_checkpoint, horizon=8).fit(frame, SCHEMA).predict().point
    pipe = _pipe(
        tiny_chakrats_checkpoint,
        horizon=8,
        tuning_strategy=strategy,
        tuning_params={"epochs": 1, "steps_per_epoch": 4, "batch_size": 8, "learning_rate": 1e-2, "seed": 0},
    ).fit(frame, SCHEMA)
    report = pipe.training_report_
    assert report["steps_run"] == 4 and np.isfinite(report["final_train_loss"])
    assert "next-patch" in report["objective"]
    tuned = pipe.predict().point
    assert not np.allclose(tuned, zero_shot, atol=1e-6)
    pipe.save(str(tmp_path / "chakrats.joblib"))
    restored = TimeSeriesPipeline.load(str(tmp_path / "chakrats.joblib")).predict().point
    np.testing.assert_allclose(restored, tuned, atol=1e-5)
    again = _pipe(tiny_chakrats_checkpoint, horizon=8).fit(frame, SCHEMA).predict().point
    np.testing.assert_allclose(again, zero_shot, atol=1e-6)


def test_peft_wraps_only_the_transformer_blocks(tiny_chakrats_checkpoint):
    from tabtune._internal.lora import LoRALinear

    frame = make_panel(2, 100, freq="h", seed=0)
    pipe = _pipe(
        tiny_chakrats_checkpoint,
        tuning_strategy="peft",
        tuning_params={"epochs": 1, "steps_per_epoch": 1, "batch_size": 4, "seed": 0},
    ).fit(frame, SCHEMA)
    wrapped = [n for n, m in pipe.adapter_._model.net.named_modules() if isinstance(m, LoRALinear)]
    assert wrapped and all(n.startswith("blocks.") for n in wrapped)


def test_peft_is_reproducible_with_a_seed(tiny_chakrats_checkpoint):
    frame = make_panel(3, 100, freq="h", seed=0)
    runs = []
    for offset in (0, 1):
        torch.manual_seed(100 + offset)
        pipe = _pipe(
            tiny_chakrats_checkpoint,
            horizon=8,
            tuning_strategy="peft",
            tuning_params={"epochs": 1, "steps_per_epoch": 3, "batch_size": 8, "learning_rate": 1e-2, "seed": 0},
        )
        runs.append(pipe.fit(frame, SCHEMA).predict().point)
    np.testing.assert_allclose(runs[0], runs[1], atol=1e-6)


def test_invalid_settings_are_rejected(tiny_chakrats_checkpoint):
    frame = make_panel(1, 40, freq="h", seed=0)
    with pytest.raises(ConfigError, match="dtype"):
        _pipe(tiny_chakrats_checkpoint, model_params={"dtype": "float16"}).fit(frame, SCHEMA)
    with pytest.raises(ConfigError, match="bfloat16 only on CUDA"):
        _pipe(tiny_chakrats_checkpoint, model_params={"dtype": "bfloat16"}).fit(frame, SCHEMA)
    with pytest.raises(ConfigError, match="preset"):
        _pipe(tiny_chakrats_checkpoint, model_params={"preset": "turbo"}).fit(frame, SCHEMA)
    with pytest.raises(ConfigError, match="max_context"):
        _pipe(tiny_chakrats_checkpoint, model_params={"max_context": 0}).fit(frame, SCHEMA)


def test_no_quantiles_requested(tiny_chakrats_checkpoint):
    pipe = _pipe(tiny_chakrats_checkpoint, horizon=4, forecast_params={"quantile_levels": []})
    result = pipe.fit(make_panel(2, 60, freq="h", seed=0), SCHEMA).predict()
    assert result.quantiles is None and result.quantile_levels == ()
    assert result.point.shape == (2, 4)


def test_quantile_range_is_the_native_grid(tiny_chakrats_checkpoint):
    pipe = _pipe(tiny_chakrats_checkpoint).fit(make_panel(1, 40, freq="h", seed=0), SCHEMA)
    assert pipe.adapter_.quantile_range() == (0.01, 0.99)


def test_download_without_a_license_token_is_refused(monkeypatch, tmp_path):
    """The first download of the released weights needs YHat Labs' licence acceptance."""
    from tabtune.models.chakrats import LicenseNotAcceptedError
    from tabtune.models.chakrats.hub import resolve

    _no_licence_yet(monkeypatch)
    monkeypatch.setenv("YHATMODELS_CACHE", str(tmp_path))
    with pytest.raises(LicenseNotAcceptedError, match="license acceptance"):
        resolve("yhatlabs/ChakraTS-OS-10M")


def _no_licence_yet(monkeypatch):
    """No token, no acceptance and no cached weights; never prompt."""
    for name in ("YHAT_MODELS_TOKEN", "YHAT_API_KEY", "YHATMODELS_ACCEPT_LICENSE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YHATMODELS_NONINTERACTIVE", "1")
    monkeypatch.setattr("tabtune.models.chakrats.hub._cached", lambda repo, revision: None)
    monkeypatch.setattr("tabtune.models.chakrats.account._accepted", set())


@pytest.mark.slow
@pytest.mark.weights
@pytest.mark.skipif(
    not (os.environ.get("YHAT_MODELS_TOKEN") or os.environ.get("YHATMODELS_ACCEPT_LICENSE")),
    reason="the ChakraTS-OS-10M download needs YHAT_MODELS_TOKEN (yhatlabs.com licence acceptance)",
)
def test_released_checkpoint_forecasts():
    frame = make_panel(2, 300, freq="h", seed=0)
    pipe = TimeSeriesPipeline(
        "ChakraTS", model_params={"device": "cpu"}, forecast_params={"prediction_length": 24}
    )
    forecast = pipe.fit(frame, SCHEMA).predict()
    assert forecast.point.shape == (2, 24) and np.isfinite(forecast.quantiles).all()


def _released_weights_from(monkeypatch, folder, status="accepted"):
    """Route the released checkpoint's download to ``folder`` and record the token
    sent to YHat Labs' licence check, which answers ``status``."""
    seen = []
    _no_licence_yet(monkeypatch)
    monkeypatch.setattr("tabtune.models.chakrats.account.stored_token", lambda: (None, "file"))
    monkeypatch.setattr(
        "tabtune.models.chakrats.account.check", lambda token, license_id: seen.append(token) or status
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: folder)
    return seen


def _released_pipe(**model_params):
    return TimeSeriesPipeline(
        "ChakraTS",
        model_params={"device": "cpu", **model_params},
        forecast_params={"prediction_length": 4},
    )


def test_yhat_token_argument_is_used_for_the_licence_check(
    tiny_chakrats_checkpoint, monkeypatch, tmp_path, caplog
):
    secret = "yhat-test-token-123"
    seen = _released_weights_from(monkeypatch, tiny_chakrats_checkpoint)
    with caplog.at_level(logging.DEBUG):
        pipe = _released_pipe(yhat_token=secret)
        forecast = pipe.fit(make_panel(2, 50, freq="h", seed=0), SCHEMA).predict()
    # TabTune's check before the download, then the vendored loader's own (unchanged) check.
    assert seen == [secret, secret]
    assert forecast.point.shape == (2, 4)
    # The token is used, never kept where it could leak.
    assert "yhat_token" not in pipe.model_params and "yhat_token" not in pipe.get_params()["model_params"]
    assert secret not in repr(pipe.adapter_.model_params)
    assert secret not in pipe._cache_scope()
    assert secret not in caplog.text
    assert secret.encode() not in pickle.dumps(pipe)
    pipe.save(str(tmp_path / "pipe.joblib"))
    assert secret.encode() not in (tmp_path / "pipe.joblib").read_bytes()


def test_license_token_alias_still_works(tiny_chakrats_checkpoint, monkeypatch):
    seen = _released_weights_from(monkeypatch, tiny_chakrats_checkpoint)
    _released_pipe(license_token="old-name").fit(make_panel(1, 40, freq="h", seed=0), SCHEMA)
    assert set(seen) == {"old-name"}


@pytest.mark.parametrize(
    ("status", "message"),
    [("invalid", "not a valid"), ("not_accepted", "has not accepted")],
)
def test_rejected_yhat_token_fails_without_a_browser(tiny_chakrats_checkpoint, monkeypatch, status, message):
    from tabtune.models.chakrats import LicenseNotAcceptedError

    _released_weights_from(monkeypatch, tiny_chakrats_checkpoint, status=status)
    monkeypatch.setattr(
        "tabtune.models.chakrats.account.obtain_token",
        lambda *a, **k: pytest.fail("the browser flow must not start for a token passed in code"),
    )
    with pytest.raises(LicenseNotAcceptedError, match=message):
        _released_pipe(yhat_token="bad").fit(make_panel(1, 40, freq="h", seed=0), SCHEMA)


@pytest.mark.parametrize("params", [{"yhat_token": ""}, {"yhat_token": 5}, {"yhat_token": "a", "license_token": "b"}])
def test_invalid_yhat_token_values(tiny_chakrats_checkpoint, params):
    with pytest.raises(ConfigError):
        _pipe(tiny_chakrats_checkpoint, model_params=params).fit(make_panel(1, 40, freq="h", seed=0), SCHEMA)


def test_embedding_hidden_states_are_what_upstreams_head_reads(tiny_chakrats_checkpoint):
    """The embedding pools exactly the normalised states the forecast head turns into quantiles."""
    from tabtune.models.TimeSeries.chakrats import _hidden_states

    pipe = _pipe(tiny_chakrats_checkpoint).fit(make_panel(1, 60, freq="h", seed=0), SCHEMA)
    net = pipe.adapter_._model.net
    patch = int(net.cfg.patch)
    values = torch.as_tensor(np.random.default_rng(1).normal(5, 1, (3, 4 * patch)).astype(np.float32))
    values[0, :patch] = float("nan")
    group = torch.tensor([0, 0, 1])  # two rows of one item, one of another
    seen = []
    hook = net.head.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach().clone()))
    try:
        with torch.inference_mode():
            net(values, group, torch.zeros(3, dtype=torch.long))
            ours, observed = _hidden_states(torch, net, values, group, patch)
    finally:
        hook.remove()
    assert torch.allclose(ours, seen[0], atol=1e-6)
    assert observed[0].tolist() == [False, True, True, True]


def test_training_loss_equals_upstream_loss(tiny_chakrats_checkpoint):
    """TabTune's training loss is upstream's ``tune._loss`` on the same windows, gaps and left padding included."""
    from tabtune.models.chakrats.ts.tune import _loss

    pipe = _pipe(tiny_chakrats_checkpoint).fit(make_panel(1, 60, freq="h", seed=0), SCHEMA)
    adapter, net = pipe.adapter_, pipe.adapter_._model.net
    net.eval()  # no negation, so both sides see the same windows
    rng = np.random.default_rng(3)
    context = rng.normal(5, 2, (6, 37)).astype(np.float32)  # 37 + 8 = 45 steps: not a whole number of patches
    context[1, 5:20] = np.nan
    label = rng.normal(5, 2, (6, 8)).astype(np.float32)
    label[2, 3] = np.nan
    ours = adapter._training_loss(torch, context, label)
    joined = np.concatenate([context, label], axis=1)
    padded = np.concatenate([np.full((6, (-joined.shape[1]) % net.cfg.patch), np.nan, np.float32), joined], axis=1)
    theirs = _loss(net, padded, np.arange(6), np.zeros(6, dtype=np.int64), "cpu")
    assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-7)


def test_training_negates_half_the_windows_as_upstream(tiny_chakrats_checkpoint):
    """Upstream trains on mirrored windows too (the forecast averages in the mirrored series); validation does not."""
    pipe = _pipe(tiny_chakrats_checkpoint).fit(make_panel(1, 60, freq="h", seed=0), SCHEMA)
    adapter, net = pipe.adapter_, pipe.adapter_._model.net
    seen = []
    original = net.forward
    net.forward = lambda x, *a, **k: seen.append(x.detach().clone()) or original(x, *a, **k)
    context = np.abs(np.random.default_rng(0).normal(5, 1, (64, 32))).astype(np.float32)
    label = np.full((64, 8), 5.0, dtype=np.float32)
    torch.manual_seed(0)
    net.train()
    adapter._training_loss(torch, context, label)
    net.eval()
    adapter._training_loss(torch, context, label)
    negated = (seen[0][:, -1] < 0).float().mean().item()
    assert 0.2 < negated < 0.8
    assert (seen[1] > 0).all()


def test_vendored_code_differs_from_upstream_only_in_import_paths():
    """The vendored package is upstream's, file for file: only the package path is rewritten."""
    upstream = pytest.importorskip("yhatmodels")
    import tabtune.models.chakrats as vendored

    if upstream.__version__ != vendored.__version__:
        pytest.skip(f"installed yhatmodels {upstream.__version__} is not the vendored {vendored.__version__}")
    up, ours = Path(upstream.__file__).parent, Path(vendored.__file__).parent
    files = sorted(p.relative_to(up) for p in up.rglob("*.py") if "__pycache__" not in p.parts)
    assert files == sorted(p.relative_to(ours) for p in ours.rglob("*.py") if "__pycache__" not in p.parts)
    for rel in files:
        text = (ours / rel).read_text()
        text = text.replace("import tabtune.models.chakrats as yhatmodels", "import yhatmodels")
        assert text.replace("tabtune.models.chakrats", "yhatmodels") == (up / rel).read_text(), rel


def test_verify_yhat_token_skips_local_folders_and_cached_weights(tiny_chakrats_checkpoint, monkeypatch):
    from tabtune.models.TimeSeries.chakrats import verify_yhat_token

    monkeypatch.setattr(
        "tabtune.models.chakrats.account.check", lambda *a: pytest.fail("no network call expected")
    )
    assert verify_yhat_token("t", tiny_chakrats_checkpoint) == "skipped"
    monkeypatch.setattr("tabtune.models.chakrats.hub._cached", lambda repo, revision: "/somewhere")
    assert verify_yhat_token("t") == "skipped"
