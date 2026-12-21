"""Tests for the vendored Chronos-3 code and its TimeSeriesPipeline adapter.

A tiny random checkpoint saved to a temporary directory drives the real path,
registry to quantile head, fine-tuning (full and LoRA) through TabTune's loop
and aggregate forecasts. Text steering runs upstream's own text encoder on a
tiny random Qwen3 model with a character-level tokenizer, so nothing is
downloaded; the statements are written by hand and nothing calls an LLM. The
``weights`` test runs the released ``amazon/chronos-3-tiny``. Parity with
upstream chronos-forecasting 3.0.0 on the released checkpoints is checked by a
separate script (it needs transformers 5), not here.
"""

from __future__ import annotations

import string
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tabtune._internal.deprecation import reset_warning_cache  # noqa: E402
from tabtune.config import ForecastConfig  # noqa: E402
from tabtune.models.chronos import Chronos3Config, Chronos3Model, Chronos3Pipeline  # noqa: E402
from tabtune.models.chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement  # noqa: E402
from tabtune.models.TimeSeries.chronos3 import REVISIONS, Chronos3Adapter  # noqa: E402
from tabtune.registry import (  # noqa: E402
    ConfigError,
    get_time_series_model_spec,
)
from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.time_series, pytest.mark.model_chronos3]

QUANTILES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
HISTORY = 48
EMBED_DIM = 16


@pytest.fixture(autouse=True)
def _fresh_warnings():
    """warn_once de-duplicates per process; reset so this file's assertions see the warning."""
    reset_warning_cache()
    yield
    reset_warning_cache()


@pytest.fixture(scope="module")
def tiny_text_model(tmp_path_factory) -> str:
    """A random Qwen3 embedding model with a character-level fast tokenizer."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

    vocab = {"[PAD]": 0, "[UNK]": 1}
    for char in string.printable:
        vocab.setdefault(char, len(vocab))
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]")
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=EMBED_DIM,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=2048,
    )
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny-qwen3")
    Qwen3Model(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _config(*, text_model: str | None) -> Chronos3Config:
    config = Chronos3Config(
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        use_aggregation_head=True,
        chronos_config={
            "context_length": 256,
            "input_patch_size": 8,
            "input_patch_stride": 8,
            "output_patch_size": 8,
            "max_output_patches": 4,
            "quantiles": QUANTILES,
            "use_reg_token": True,
            "use_arcsinh": True,
        },
        text_config=None
        if text_model is None
        else {
            "embed_dim": EMBED_DIM,
            "embedding_model_id": text_model,
            "text_version": 1,
            "max_series_tokens": 5,
            "max_position_row_tokens": 3,
            "num_row_tags": 11,
            "scale_hint_distance": 10.0,
        },
    )
    config.architectures = ["Chronos3Model"]
    return config


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory, tiny_text_model) -> str:
    """A randomly initialised Chronos-3 text checkpoint in the Hugging Face format."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny-chronos3")
    Chronos3Model(_config(text_model=tiny_text_model)).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def numeric_checkpoint(tmp_path_factory) -> str:
    """The same architecture without a text config."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny-chronos3-numeric")
    Chronos3Model(_config(text_model=None)).save_pretrained(path)
    return str(path)


def _adapter(checkpoint, **model_params) -> Chronos3Adapter:
    adapter = Chronos3Adapter(
        get_time_series_model_spec("Chronos3"),
        checkpoint=checkpoint,
        device="cpu",
        model_params=model_params,
    )
    adapter.load()
    return adapter


def _frame(*, missing: bool = True) -> pd.DataFrame:
    """Two items, two targets, one numeric and one categorical covariate."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=HISTORY, freq="h")
    frames = []
    for offset, item in enumerate(("a", "b")):
        # Not integer-valued: upstream snaps the forecast of an integer series to integers.
        sales = 50.3 + np.arange(HISTORY, dtype=float) + 40 * offset + rng.normal(0, 0.5, HISTORY)
        if missing and offset == 0:
            sales[3:5] = np.nan
        frames.append(
            pd.DataFrame(
                {
                    "s": item,
                    "t": dates,
                    "y": sales,
                    "z": rng.normal(100, 1, HISTORY),
                    "temp": rng.normal(20, 1, HISTORY),
                    "weather": rng.choice(["sun", "rain"], HISTORY),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _future(horizon: int, *, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=HISTORY)
    dates = pd.date_range(start, periods=horizon, freq="h")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "s": item,
                    "t": dates,
                    "temp": rng.normal(20, 1, horizon) + shift,
                    "weather": rng.choice(["sun", "rain"], horizon),
                }
            )
            for item in ("a", "b")
        ],
        ignore_index=True,
    )


UNIVARIATE = TimeSeriesSchema(target="y", timestamp="t", item_id="s")
MULTIVARIATE = TimeSeriesSchema(target=("y", "z"), timestamp="t", item_id="s")
WITH_PAST = TimeSeriesSchema(target="y", timestamp="t", item_id="s", past_covariates=("temp",))
WITH_KNOWN = TimeSeriesSchema(
    target="y", timestamp="t", item_id="s", known_covariates=("temp", "weather")
)
CUTOFF = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=HISTORY - 1)


def _panel(schema=UNIVARIATE, *, horizon: int | None = None, shift: float = 0.0):
    columns = ["s", "t", *schema.target_names, *schema.covariate_names]
    frame = _frame()[columns]
    future = _future(horizon, shift=shift) if schema.known_covariates else None
    return schema.to_panel(frame, native_missing=True, future_df=future, horizon=horizon)


def _texts(horizon: int = 3, **statement) -> ForecastTexts:
    """Hand-written statements: item ``a`` spikes over the first two forecast steps."""
    fields = {
        "sentence": "There is a spike of 200 in the first two steps.",
        "type": "spike",
        "episodes": ((0, 1),),
        "value_hints": (200.0,),
        **statement,
    }
    return ForecastTexts(
        freq="h",
        prediction_length=horizon,
        text_version=1,
        items={"a": ItemTranslation(cutoff=CUTOFF, statements=(Statement(**fields),))},
    )


# --- vendored code ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vendored_model_round_trips_under_this_transformers(numeric_checkpoint):
    """Weights and the non-persistent quantile buffers survive save/load (transformers<5 path)."""
    torch.manual_seed(0)
    reference = Chronos3Model(_config(text_model=None))
    loaded = Chronos3Pipeline.from_pretrained(numeric_checkpoint).model
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    torch.testing.assert_close(loaded.quantiles, torch.tensor(QUANTILES), rtol=0, atol=0)
    assert torch.isfinite(loaded.quantile_increment_scale).all()


@pytest.mark.unit
def test_backported_helpers():
    from tabtune.models.chronos.chronos2.dataset import Chronos2Dataset
    from tabtune.models.chronos.chronos2.preprocess import prepare_inputs
    from tabtune.models.chronos.df_utils import get_series_lengths

    ids = pd.Series(["b", "b", "a", "a", "a"], dtype="category")
    assert get_series_lengths(pd.DataFrame({"item_id": ids})) == [2, 3]

    inputs = [{"target": np.arange(10.0), "past_covariates": {"x": np.ones(10)}}]
    prepared = prepare_inputs(inputs, prediction_length=4)
    dataset = Chronos2Dataset(
        inputs,
        context_length=16,
        prediction_length=4,
        batch_size=1,
        output_patch_size=8,
        mode="test",
    )
    torch.testing.assert_close(prepared[0]["context"], dataset.inputs[0]["context"], equal_nan=True)
    assert prepare_inputs(prepared, prediction_length=4) is prepared


# --- registry ----------------------------------------------------------------------------------


@pytest.mark.unit
def test_spec_matches_the_released_checkpoints():
    spec = get_time_series_model_spec("Chronos-3")
    assert spec.name == "Chronos3"
    assert spec.default_checkpoint == "amazon/chronos-3-small"
    assert spec.checkpoints == tuple(
        f"amazon/chronos-3-{size}" for size in ("tiny", "mini", "small", "base", "large")
    )
    assert (spec.max_context, spec.max_horizon) == (32768, 1024)
    assert spec.strategies == frozenset({"inference", "finetune", "peft"})
    assert "embedding" in spec.tasks
    assert spec.supports_multivariate and spec.supports_covariates
    assert spec.supports_categorical_covariates and spec.supports_text
    assert spec.license.commercial_use_ok is True
    assert spec.to_dict()["supports_text"] is True


@pytest.mark.unit
def test_released_checkpoints_are_pinned(monkeypatch, numeric_checkpoint):
    """A catalogue checkpoint loads at its pinned commit unless a revision is given."""
    from tabtune.models.chronos import chronos3

    assert set(REVISIONS) == set(get_time_series_model_spec("Chronos3").checkpoints)
    assert all(len(sha) == 40 for sha in REVISIONS.values())
    seen = []
    real = chronos3.Chronos3Pipeline.from_pretrained

    def spy(name, **kwargs):
        seen.append(kwargs.get("revision"))
        return real(numeric_checkpoint, dtype=kwargs["dtype"])

    monkeypatch.setattr(chronos3.Chronos3Pipeline, "from_pretrained", spy)
    _adapter("amazon/chronos-3-tiny")
    _adapter("amazon/chronos-3-tiny", revision="main")
    _adapter(numeric_checkpoint)
    assert seen == [REVISIONS["amazon/chronos-3-tiny"], "main", None]


# --- adapter ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_dtype_defaults_to_float16_on_cuda_only():
    spec = get_time_series_model_spec("Chronos3")
    assert Chronos3Adapter(spec, checkpoint="x", device="cuda:0").dtype == "float16"
    assert Chronos3Adapter(spec, checkpoint="x", device="cpu").dtype == "float32"


@pytest.mark.unit
def test_mps_runs_on_cpu_with_a_warning():
    """Upstream computes in float64 on the model's device, which MPS lacks."""
    spec = get_time_series_model_spec("Chronos3")
    with pytest.warns(UserWarning, match="cannot run on MPS"):
        adapter = Chronos3Adapter(spec, checkpoint="x", device="mps")
    assert adapter.device == "cpu"
    assert adapter.dtype == "float32"


@pytest.mark.unit
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_matches_a_from_pretrained_load(numeric_checkpoint, dtype):
    """The adapter loads in float32 (so tuned weights are restored unrounded) and casts
    after; the result is what ``from_pretrained(dtype=...)`` loads, float32 modules included."""
    net = _adapter(numeric_checkpoint, dtype=dtype)._model.model
    reference = Chronos3Pipeline.from_pretrained(numeric_checkpoint, dtype=getattr(torch, dtype)).model
    assert {n: p.dtype for n, p in net.named_parameters()} == {
        n: p.dtype for n, p in reference.named_parameters()
    }
    assert net.dtype == reference.dtype
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(net.state_dict()[name], tensor, rtol=0, atol=0)
    if dtype == "float16":
        for name in ("shared", "input_patch_embedding", "output_patch_embedding"):
            assert all(p.dtype == torch.float32 for p in getattr(net, name).parameters()), name
        assert all(p.dtype == torch.float16 for p in net.encoder.block.parameters())


@pytest.mark.unit
def test_invalid_model_params():
    spec = get_time_series_model_spec("Chronos3")
    with pytest.raises(ConfigError, match="point_forecast='median'"):
        Chronos3Adapter(spec, checkpoint="x", device="cpu", model_params={"point_forecast": "mean"})
    with pytest.raises(ConfigError, match="dtype"):
        Chronos3Adapter(spec, checkpoint="x", device="cpu", model_params={"dtype": "float64"})
    with pytest.raises(ConfigError, match="batch_size"):
        Chronos3Adapter(spec, checkpoint="x", device="cpu", model_params={"batch_size": 0})
    with pytest.raises(ConfigError, match="clip_nonnegative"):
        Chronos3Adapter(
            spec, checkpoint="x", device="cpu", model_params={"clip_nonnegative": "maybe"}
        )
    with pytest.raises(ConfigError, match="text_model_id"):
        Chronos3Adapter(spec, checkpoint="x", device="cpu", model_params={"text_model_id": 3})
    with pytest.warns(UserWarning, match="num_samples"):
        Chronos3Adapter(spec, checkpoint="x", device="cpu", model_params={"num_samples": 20})


@pytest.mark.unit
def test_trend_differencing_follows_the_frequency_unless_set():
    spec = get_time_series_model_spec("Chronos3")
    auto = Chronos3Adapter(spec, checkpoint="x", device="cpu")
    assert auto._trend_differencing("D") and auto._trend_differencing("MS")
    assert not auto._trend_differencing("h")
    forced = Chronos3Adapter(
        spec, checkpoint="x", device="cpu", model_params={"trend_differencing": True}
    )
    assert forced._trend_differencing("h")


@pytest.mark.unit
def test_forecast_shapes_with_missing_history(tiny_checkpoint):
    output = _adapter(tiny_checkpoint).forecast(_panel(), ForecastConfig(prediction_length=5))
    assert output.point.shape == (2, 5)
    assert output.quantiles.shape == (2, 5, 3)
    assert np.isfinite(output.point).all()


@pytest.mark.unit
def test_point_forecast_is_the_median(tiny_checkpoint):
    config = ForecastConfig(prediction_length=4, quantile_levels=[0.1, 0.5, 0.9])
    output = _adapter(tiny_checkpoint).forecast(_panel(), config)
    np.testing.assert_allclose(output.point, output.quantiles[..., 1], rtol=1e-5, atol=1e-5)
    assert (np.diff(output.quantiles, axis=-1) >= 0).all()


@pytest.mark.unit
def test_native_grid_and_monotone_raw_quantiles(tiny_checkpoint):
    """All native levels come out of the non-crossing head in order, before any adjustment."""
    adapter = _adapter(tiny_checkpoint)
    assert adapter.native_levels == tuple(QUANTILES)
    raw = adapter._model.predict(
        [np.sin(np.arange(60.0) / 3)], prediction_length=16, symmetric_averaging=False,
        context_upsampling=False, clip_nonnegative=False, snap_integers=False,
    )[0]
    assert raw.shape == (1, len(QUANTILES), 16)
    assert (raw.diff(dim=1) >= 0).all()


@pytest.mark.unit
def test_median_is_returned_even_when_no_quantiles_are_requested(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    with_levels = adapter.forecast(
        _panel(), ForecastConfig(prediction_length=4, quantile_levels=[0.5])
    )
    without = adapter.forecast(_panel(), ForecastConfig(prediction_length=4, quantile_levels=[]))
    assert without.quantiles is None
    np.testing.assert_allclose(without.point, with_levels.point, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
def test_levels_outside_the_trained_grid_warn(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    assert adapter.quantile_range() == (0.01, 0.99)
    with pytest.warns(UserWarning, match="0.001"):
        adapter.forecast(
            _panel(), ForecastConfig(prediction_length=2, quantile_levels=[0.001, 0.5])
        )


@pytest.mark.unit
def test_forecasts_are_deterministic_without_a_seed(tiny_checkpoint):
    config = ForecastConfig(prediction_length=3)
    first = _adapter(tiny_checkpoint).forecast(_panel(), config)
    second = _adapter(tiny_checkpoint).forecast(_panel(), config)
    np.testing.assert_array_equal(first.point, second.point)


@pytest.mark.unit
def test_batch_size_chunks_do_not_change_or_reorder_forecasts(tiny_checkpoint):
    """Chunking is numerically equivalent, though not bit-identical (matmul order)."""
    config = ForecastConfig(prediction_length=3)
    one_batch = _adapter(tiny_checkpoint).forecast(_panel(), config)
    chunked = _adapter(tiny_checkpoint, batch_size=1).forecast(_panel(), config)
    np.testing.assert_allclose(one_batch.point, chunked.point, rtol=1e-4, atol=1e-4)


@pytest.mark.unit
def test_multivariate_panel_yields_one_row_per_item_and_target(tiny_checkpoint):
    panel = _panel(MULTIVARIATE)
    output = _adapter(tiny_checkpoint).forecast(panel, ForecastConfig(prediction_length=3))
    assert output.point.shape == (4, 3)
    assert panel.target_names == ("y", "z", "y", "z")


@pytest.mark.unit
def test_variates_are_forecast_jointly_not_independently(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    config = ForecastConfig(prediction_length=3)
    joint = adapter.forecast(_panel(MULTIVARIATE), config)
    alone = adapter.forecast(_panel(UNIVARIATE), config)
    assert not np.allclose(joint.point[[0, 2]], alone.point)


@pytest.mark.unit
def test_covariates_reach_the_model_and_change_the_forecast(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    config = ForecastConfig(prediction_length=3)
    plain = adapter.forecast(_panel(UNIVARIATE), config)
    with_past = adapter.forecast(_panel(WITH_PAST), config)
    assert not np.allclose(plain.point, with_past.point)
    known = adapter.forecast(_panel(WITH_KNOWN, horizon=3), config)
    shifted = adapter.forecast(_panel(WITH_KNOWN, horizon=3, shift=25.0), config)
    assert not np.allclose(known.point, shifted.point)


@pytest.mark.unit
def test_embeddings_pool_observed_patches_only(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    panel = _panel()
    vectors = adapter.embed(panel)
    assert vectors.shape == (2, 32)
    assert np.isfinite(vectors).all()
    # Left padding a shorter series must not change its embedding.
    short = replace(panel, values=(panel.values[0][-20:], panel.values[1]))
    alone = replace(
        panel,
        item_ids=("a",),
        values=(panel.values[0][-20:],),
        last_timestamps=panel.last_timestamps[:1],
        target_names=("y",),
        past_covariates=(),
        future_covariates=(),
    )
    np.testing.assert_allclose(
        adapter.embed(short)[0], adapter.embed(alone)[0], rtol=1e-4, atol=1e-4
    )


# --- text ------------------------------------------------------------------------------------


@pytest.mark.unit
def test_text_changes_the_forecast_of_the_items_it_covers(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    config = ForecastConfig(prediction_length=3)
    plain = adapter.forecast(_panel(), config)
    steered = adapter.forecast(replace(_panel(), text=_texts()), config)
    assert not np.allclose(plain.point[0], steered.point[0])


@pytest.mark.unit
def test_text_matches_upstream_predict_df(tiny_checkpoint):
    """The adapter's text path is upstream's: same forecast as ``Chronos3Pipeline.predict_df``."""
    adapter = _adapter(tiny_checkpoint)
    config = ForecastConfig(prediction_length=3, quantile_levels=[0.1, 0.5, 0.9])
    ours = adapter.forecast(replace(_panel(), text=_texts()), config)
    frame = _frame()[["s", "t", "y"]].rename(
        columns={"s": "item_id", "t": "timestamp", "y": "target"}
    )
    theirs = adapter._model.predict_df(
        frame,
        prediction_length=3,
        quantile_levels=[0.1, 0.5, 0.9],
        text=_texts(),
        cross_learning=False,
        trend_differencing=False,
    )
    np.testing.assert_allclose(
        ours.point.ravel(), theirs["predictions"].to_numpy(), rtol=1e-4, atol=1e-4
    )


@pytest.mark.unit
def test_text_bounds_clip_the_forecast(tiny_checkpoint):
    texts = _texts(
        sentence="Sales never go above 10.",
        type="censor",
        episodes=(),
        ceiling=10.0,
        value_hints=(10.0,),
    )
    output = _adapter(tiny_checkpoint).forecast(
        replace(_panel(), text=texts),
        ForecastConfig(prediction_length=3, quantile_levels=[0.1, 0.5, 0.9]),
    )
    assert (output.point[0] <= 10.0).all() and (output.quantiles[0] <= 10.0).all()
    assert (output.point[1] > 10.0).all()


@pytest.mark.unit
def test_text_for_another_window_is_refused(tiny_checkpoint):
    adapter = _adapter(tiny_checkpoint)
    with pytest.raises(ValueError, match="prediction_length"):
        adapter.forecast(
            replace(_panel(), text=_texts(horizon=5)), ForecastConfig(prediction_length=3)
        )
    moved = replace(_texts(), items={"a": ItemTranslation(cutoff=CUTOFF - pd.Timedelta(hours=1))})
    with pytest.raises(ValueError, match="another timestamp"):
        adapter.forecast(replace(_panel(), text=moved), ForecastConfig(prediction_length=3))


@pytest.mark.unit
def test_text_needs_a_text_checkpoint(numeric_checkpoint):
    with pytest.raises(ConfigError, match="not trained with text"):
        _adapter(numeric_checkpoint).forecast(
            replace(_panel(), text=_texts()), ForecastConfig(prediction_length=3)
        )


@pytest.mark.unit
def test_text_must_be_a_forecast_texts(tiny_checkpoint):
    with pytest.raises(ConfigError, match="ForecastTexts"):
        _adapter(tiny_checkpoint).forecast(
            replace(_panel(), text={"a": "a promotion"}), ForecastConfig(prediction_length=3)
        )


@pytest.mark.unit
def test_single_series_takes_the_texts_only_item(tiny_checkpoint):
    schema = TimeSeriesSchema(target="y", timestamp="t")
    frame = _frame().query("s == 'a'")[["t", "y"]]
    panel = schema.to_panel(frame, native_missing=True)
    adapter = _adapter(tiny_checkpoint)
    plain = adapter.forecast(panel, ForecastConfig(prediction_length=3))
    steered = adapter.forecast(replace(panel, text=_texts()), ForecastConfig(prediction_length=3))
    assert not np.allclose(plain.point, steered.point)


# --- pipeline --------------------------------------------------------------------------------


def _pipeline(checkpoint, horizon=3, cache=None, task_type="forecasting", **forecast_params):
    return TimeSeriesPipeline(
        "Chronos3",
        task_type=task_type,
        model_params={"checkpoint": checkpoint},
        forecast_params={"prediction_length": horizon, **forecast_params},
        tuning_params={"device": "cpu"},
        cache=cache,
    )


@pytest.mark.unit
def test_pipeline_end_to_end_with_covariates(tiny_checkpoint, tmp_path):
    schema = TimeSeriesSchema(
        target=("y", "z"),
        timestamp="t",
        item_id="s",
        past_covariates=("temp",),
        known_covariates=("weather",),
    )
    pipe = _pipeline(tiny_checkpoint).fit(
        _frame(), schema, future_df=_future(3).drop(columns="temp")
    )
    assert type(pipe.adapter_) is Chronos3Adapter

    result = pipe.predict()
    assert result.point.shape == (4, 3)
    assert result.targets == ("y", "z", "y", "z")
    assert result.metadata["point_forecast"] == "median"
    assert result.metadata["text_steered"] is False

    path = tmp_path / "chronos3.joblib"
    pipe.save(str(path))
    restored = TimeSeriesPipeline.load(str(path))
    assert not restored.adapter_.is_loaded
    np.testing.assert_array_equal(restored.predict().point, result.point)


@pytest.mark.unit
def test_pipeline_text_from_object_or_file_and_in_the_cache_key(tiny_checkpoint, tmp_path):
    pipe = _pipeline(tiny_checkpoint, cache=True).fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    plain = pipe.predict()
    steered = pipe.predict(text=_texts())
    assert steered.metadata["text_steered"] is True
    assert not np.allclose(plain.point[0], steered.point[0])

    # As upstream, a text forecast switches the adjustments off for every item, text or not.
    unadjusted = TimeSeriesPipeline(
        "Chronos3",
        model_params={
            "checkpoint": tiny_checkpoint,
            "symmetric_averaging": False,
            "context_upsampling": False,
        },
        forecast_params={"prediction_length": 3},
        tuning_params={"device": "cpu"},
    ).fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    np.testing.assert_allclose(
        steered.point[1], unadjusted.predict().point[1], rtol=1e-5, atol=1e-5
    )

    path = tmp_path / "texts.json"
    _texts().save(path)
    np.testing.assert_array_equal(pipe.predict(text=str(path)).point, steered.point)
    # A cache hit must not serve the unsteered forecast for a steered request, or vice versa.
    np.testing.assert_array_equal(pipe.predict().point, plain.point)


@pytest.mark.unit
def test_pipeline_refuses_text_for_other_tasks_and_models(tiny_checkpoint):
    embedder = _pipeline(tiny_checkpoint, task_type="embedding").fit(
        _frame()[["s", "t", "y"]], UNIVARIATE
    )
    with pytest.raises(ConfigError, match="steers forecasts only"):
        embedder.predict(text=_texts())

    naive = TimeSeriesPipeline("SeasonalNaive", forecast_params={"prediction_length": 3})
    naive.fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    with pytest.raises(ConfigError, match="Chronos3"):
        naive.predict(text=_texts())


@pytest.mark.unit
def test_pipeline_embedding_task(tiny_checkpoint):
    result = (
        _pipeline(tiny_checkpoint, task_type="embedding")
        .fit(_frame()[["s", "t", "y"]], UNIVARIATE)
        .predict()
    )
    assert result.embeddings.shape == (2, 32)


# Fine-tuning ---------------------------------------------------------------

TUNING = {"epochs": 1, "steps_per_epoch": 4, "batch_size": 8, "learning_rate": 1e-2, "seed": 0,
          # These tests check the tuned weights themselves, not the pretrained fallback.
          "keep_best": False}


def _long_frame(items: int = 3, length: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    dates = pd.date_range("2024-01-01", periods=length, freq="h")
    steps = np.arange(length, dtype=float)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "s": f"item{k}",
                    "t": dates,
                    "y": 20.3 + 5 * k + 4 * np.sin(2 * np.pi * steps / 24) + rng.normal(0, 0.3, length),
                }
            )
            for k in range(items)
        ],
        ignore_index=True,
    )


def _tuned(checkpoint, strategy=None, horizon=8, **tuning):
    return TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": checkpoint},
        forecast_params={"prediction_length": horizon},
        tuning_strategy=strategy or "inference",
        tuning_params={"device": "cpu", **(TUNING if strategy else {}), **tuning},
    )


@pytest.mark.unit
@pytest.mark.parametrize("strategy", ["peft", "finetune"])
def test_fine_tuning_round_trips_through_save_and_load(numeric_checkpoint, tmp_path, strategy):
    frame = _long_frame()
    zero_shot = _tuned(numeric_checkpoint).fit(frame, UNIVARIATE).predict().point
    pipe = _tuned(numeric_checkpoint, strategy).fit(frame, UNIVARIATE)
    report = pipe.training_report_
    assert report["steps_run"] == 4 and np.isfinite(report["final_train_loss"])
    assert "103 quantiles" in report["objective"] and "aggregation head" in report["objective"]
    assert report["trained_on"] == "univariate windows without covariates"
    tuned = pipe.predict().point
    assert not np.allclose(tuned, zero_shot, atol=1e-6)
    # Training leaves the network frozen and in eval mode.
    net = pipe.adapter_._model.model
    assert not net.training and not any(p.requires_grad for p in net.parameters())

    pipe.save(str(tmp_path / "chronos3.joblib"))
    restored = TimeSeriesPipeline.load(str(tmp_path / "chronos3.joblib"))
    np.testing.assert_allclose(restored.predict().point, tuned, atol=1e-5)
    # The tuned weights also steer the aggregation head, and survive the round trip there.
    np.testing.assert_allclose(
        restored.predict_aggregate(how="sum")["point"], pipe.predict_aggregate(how="sum")["point"], atol=1e-4
    )
    again = _tuned(numeric_checkpoint).fit(frame, UNIVARIATE).predict().point
    np.testing.assert_allclose(again, zero_shot, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("strategy, expected", [("finetune", 1e-6), ("peft", 1e-5)])
def test_default_learning_rate_is_gentle_for_full_fine_tuning(numeric_checkpoint, strategy, expected):
    budget = {k: v for k, v in TUNING.items() if k != "learning_rate"}
    pipe = TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": numeric_checkpoint},
        forecast_params={"prediction_length": 8},
        tuning_strategy=strategy,
        tuning_params={"device": "cpu", **budget, "steps_per_epoch": 1},
    ).fit(_long_frame(2), UNIVARIATE)
    assert pipe.training_report_["learning_rate"] == pytest.approx(expected)
    explicit = _tuned(numeric_checkpoint, strategy).fit(_long_frame(2), UNIVARIATE)
    assert explicit.training_report_["learning_rate"] == pytest.approx(TUNING["learning_rate"])


@pytest.mark.unit
def test_fine_tuning_a_text_checkpoint_keeps_text_steering(tiny_checkpoint):
    pipe = _tuned(tiny_checkpoint, "peft", horizon=3).fit(_long_frame(2), UNIVARIATE)
    statement = Statement(
        sentence="There is a spike of 200 in the first two steps.",
        type="spike",
        episodes=((0, 1),),
        value_hints=(200.0,),
    )
    cutoff = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=159)
    texts = ForecastTexts(
        freq="h",
        prediction_length=3,
        text_version=1,
        items={"item0": ItemTranslation(cutoff=cutoff, statements=(statement,))},
    )
    steered = pipe.predict(text=texts).point
    assert steered.shape == (2, 3) and np.isfinite(steered).all()
    assert not np.allclose(steered[0], pipe.predict().point[0])


@pytest.mark.unit
def test_peft_wraps_only_the_encoder_blocks(numeric_checkpoint):
    from tabtune._internal.lora import LoRALinear

    pipe = _tuned(numeric_checkpoint, "peft", steps_per_epoch=1).fit(_long_frame(2), UNIVARIATE)
    net = pipe.adapter_._model.model
    wrapped = [n for n, m in net.named_modules() if isinstance(m, LoRALinear)]
    # q, k, v, o of time and group attention, and wi, wo of the feed-forward, per block.
    assert len(wrapped) == 10 * net.config.num_layers
    assert all(n.startswith("encoder.block.") for n in wrapped)
    trainable = {n for n, p in net.named_parameters() if "lora_" in n}
    assert trainable and all(".lora_A" in n or ".lora_B" in n for n in trainable)


@pytest.mark.unit
def test_fine_tuning_is_reproducible_with_a_seed(numeric_checkpoint):
    frame = _long_frame()
    runs = []
    for offset in (0, 1):
        torch.manual_seed(100 + offset)
        runs.append(_tuned(numeric_checkpoint, "finetune").fit(frame, UNIVARIATE).predict().point)
    np.testing.assert_allclose(runs[0], runs[1], atol=1e-6)


@pytest.mark.unit
def test_fine_tuning_lowers_the_loss_on_the_series(numeric_checkpoint):
    from tabtune.models.TimeSeries.base import TrainingSpec

    adapter = _adapter(numeric_checkpoint)
    frame = _long_frame()
    windows = np.stack([frame.loc[frame["s"] == item, "y"].to_numpy(np.float32) for item in frame["s"].unique()])
    context, label = windows[:, -48:-8], windows[:, -8:]

    def loss() -> float:
        with torch.no_grad():
            return float(adapter._training_loss(torch, context, label))

    before = loss()
    spec = TrainingSpec(prediction_length=8, steps=100, learning_rate=1e-3, batch_size=8, seed=0)
    report = adapter.finetune(UNIVARIATE.to_panel(frame, native_missing=True), spec)
    assert report["steps_run"] == 100
    assert loss() < 0.6 * before


@pytest.mark.unit
def test_half_precision_trains_in_float32_and_casts_back(numeric_checkpoint):
    adapter = _adapter(numeric_checkpoint, dtype="float16")
    before = {n: p.dtype for n, p in adapter._model.model.named_parameters()}
    pipe = TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": numeric_checkpoint, "dtype": "float16"},
        forecast_params={"prediction_length": 8},
        tuning_strategy="finetune",
        tuning_params={"device": "cpu", **TUNING, "steps_per_epoch": 1},
    ).fit(_long_frame(2), UNIVARIATE)
    after = {n: p.dtype for n, p in pipe.adapter_._model.model.named_parameters()}
    assert after == before and torch.float16 in after.values()


@pytest.mark.unit
def test_training_loss_is_the_models_own_loss(numeric_checkpoint):
    """With the network in eval mode both aggregation masks cover the label, so the loss is
    exactly what the model's forward returns for them."""
    adapter = _adapter(numeric_checkpoint)
    net = adapter._network()
    rng = np.random.default_rng(0)
    context = rng.normal(10, 1, (4, 40)).astype(np.float32)
    context[0, :5] = np.nan
    label = rng.normal(10, 1, (4, 12)).astype(np.float32)
    label[1, -2:] = np.nan
    with torch.no_grad():
        loss = adapter._training_loss(torch, context, label)
        expected = net(
            context=torch.as_tensor(context),
            future_target=torch.as_tensor(label),
            num_output_patches=2,
            aggregation_mask=torch.ones(4, 2, 12),
        ).loss
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    with torch.no_grad():
        quantile_only = net(
            context=torch.as_tensor(context), future_target=torch.as_tensor(label), num_output_patches=2
        ).loss
    assert loss > quantile_only  # the aggregation head's loss is added


@pytest.mark.unit
def test_aggregation_masks_are_contiguous_windows():
    from tabtune.models.TimeSeries.chronos3 import _aggregation_masks

    torch.manual_seed(0)
    masks = _aggregation_masks(torch, 64, 10, random=True, device="cpu")
    assert masks.shape == (64, 2, 10)
    assert (masks[:, 0] == 1).all()
    window = masks[:, 1]
    assert (window.sum(-1) >= 1).all()
    assert ((window.diff(dim=-1) != 0).sum(-1) <= 2).all()  # one run of ones
    assert (window.sum(-1) < 10).any()
    assert (_aggregation_masks(torch, 4, 10, random=False, device="cpu") == 1).all()


@pytest.mark.unit
def test_training_horizon_is_capped_at_the_decoder(numeric_checkpoint):
    pipe = _tuned(numeric_checkpoint, "finetune", horizon=48, steps_per_epoch=1)
    with pytest.warns(UserWarning, match="32"):
        pipe.fit(_long_frame(2, 200), UNIVARIATE)
    assert pipe.predict().point.shape == (2, 48)


# Aggregates -----------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("how", ["sum", "max", "min"])
def test_predict_aggregate_matches_upstream(tiny_checkpoint, how):
    frame = _frame(missing=False)[["s", "t", "y"]]
    pipe = _pipeline(tiny_checkpoint, horizon=6, quantile_levels=[0.1, 0.5, 0.9]).fit(frame, UNIVARIATE)
    table = pipe.predict_aggregate(how=how)
    assert list(table.columns) == ["s", "target", "aggregation", "start", "end", "point", "0.1", "0.5", "0.9"]
    assert table["aggregation"].eq(how).all() and table["s"].tolist() == ["a", "b"]
    assert (table["start"] == CUTOFF + pd.Timedelta(hours=1)).all()
    assert (table["end"] == CUTOFF + pd.Timedelta(hours=6)).all()
    values = table[["0.1", "0.5", "0.9"]].to_numpy()
    assert (np.diff(values, axis=1) >= 0).all()
    np.testing.assert_array_equal(table["point"], table["0.5"])

    histories = [frame.loc[frame["s"] == item, "y"].to_numpy() for item in ("a", "b")]
    expected, _ = Chronos3Pipeline.from_pretrained(tiny_checkpoint).predict_quantiles(
        histories, prediction_length=6, quantile_levels=[0.1, 0.5, 0.9], aggregation=how, cross_learning=False
    )
    expected = torch.stack([q[0, 0] for q in expected]).numpy()
    np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_predict_aggregate_over_selected_steps_with_covariates(tiny_checkpoint):
    schema = TimeSeriesSchema(
        target=("y", "z"), timestamp="t", item_id="s", past_covariates=("temp",), known_covariates=("weather",)
    )
    pipe = _pipeline(tiny_checkpoint, horizon=6).fit(_frame(), schema, future_df=_future(6).drop(columns="temp"))
    whole = pipe.predict_aggregate(how="sum")
    part = pipe.predict_aggregate(how="sum", steps=[1, 2, 3])
    assert len(part) == 4 and part["target"].tolist() == ["y", "z", "y", "z"]
    assert (part["start"] == CUTOFF + pd.Timedelta(hours=2)).all()
    assert (part["end"] == CUTOFF + pd.Timedelta(hours=4)).all()
    assert not np.allclose(part["point"], whole["point"])
    changed = pipe.predict_aggregate(how="sum", future_df=_future(6, shift=50.0).drop(columns="temp"))
    assert np.isfinite(changed["point"]).all()


@pytest.mark.unit
def test_predict_aggregate_refuses_bad_requests(tiny_checkpoint, numeric_checkpoint):
    pipe = _pipeline(tiny_checkpoint, horizon=4).fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    with pytest.raises(ConfigError, match="how"):
        pipe.predict_aggregate(how="mean")
    with pytest.raises(ConfigError, match="steps"):
        pipe.predict_aggregate(steps=[0, 4])
    with pytest.raises(ConfigError, match="steps"):
        pipe.predict_aggregate(steps=[1, 1])
    with pytest.raises(ConfigError, match="steps"):
        pipe.predict_aggregate(steps=[])

    no_head = numeric_checkpoint + "-nohead"
    config = _config(text_model=None)
    config.use_aggregation_head = False
    Chronos3Model(config).save_pretrained(no_head)
    bare = _pipeline(no_head, horizon=4).fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    with pytest.raises(ConfigError, match="aggregation head"):
        bare.predict_aggregate()


@pytest.mark.unit
@pytest.mark.parametrize("name", ["SeasonalNaive"])
def test_predict_aggregate_is_refused_for_marginal_models(name):
    pipe = TimeSeriesPipeline(name, forecast_params={"prediction_length": 3})
    pipe.fit(_frame()[["s", "t", "y"]], UNIVARIATE)
    with pytest.raises(ConfigError, match="marginal quantiles.*Chronos3"):
        pipe.predict_aggregate(how="sum")


@pytest.mark.slow
@pytest.mark.weights
def test_released_checkpoint_forecasts_a_trend():
    """The released tiny model, end to end, with a known-future covariate."""
    pipe = TimeSeriesPipeline(
        "Chronos3",
        model_params={"checkpoint": "amazon/chronos-3-tiny"},
        forecast_params={"prediction_length": 4, "quantile_levels": [0.1, 0.5, 0.9]},
        tuning_params={"device": "cpu"},
    )
    frame = _frame(missing=False)[["s", "t", "y", "temp", "weather"]]
    result = pipe.fit(frame, WITH_KNOWN, future_df=_future(4)).predict()

    assert result.point.shape == (2, 4)
    assert np.isfinite(result.point).all()
    assert (np.diff(result.point, axis=1) > 0).all()
    assert (np.diff(result.quantiles, axis=2) >= 0).all()
