"""Chronos-3 adapter: the only place TabTune talks to the Chronos-3 API.

Chronos-3 extends Chronos-2's encoder-only group attention to a 32,768-step
context. It is deterministic and quantile-native (103 levels, 0.001 to 0.999);
the point forecast is the median, which upstream's ``predict_quantiles``
returns in the slot it calls ``mean``.

The panel has one row per ``(item, target)``. An item's variates are forecast
jointly, so the adapter groups rows with
:meth:`~tabtune.TimeSeries.schema.TimeSeriesPanel.item_groups` and scatters the
per-item results back into row order.

A ``ForecastTexts`` passed to ``TimeSeriesPipeline.predict(text=...)`` arrives
as ``panel.text`` and is applied as upstream's ``Chronos3Pipeline.predict_df``
applies it, including its side effect: a forecast with text runs without
cross-learning or the inference adjustments, for every item in it.

Upstream ships no fine-tuning for Chronos-3 (``Chronos3Pipeline.fit`` raises),
so ``"finetune"`` and ``"peft"`` are TabTune's: the shared loop in
:mod:`._training` minimises the checkpoint's own training loss, which the
vendored ``Chronos3Model.forward`` computes from a future target: the quantile
loss over its 103 levels in normalised units, plus the aggregation head's loss
on sum/max/min masks of the forecast window. LoRA wraps the attention and MLP
projections of the encoder blocks only.

:meth:`Chronos3Adapter.forecast_aggregate` serves
``TimeSeriesPipeline.predict_aggregate``: quantiles of the sum, max or min of a
target over forecast steps, read off the aggregation head rather than combined
from per-step marginals.

Upstream computes in float64 on the model's device, so MPS falls back to CPU.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..._internal.deprecation import warn_once
from ...registry.errors import ConfigError
from ._levels import warn_clamped_levels
from ._params import as_bool, as_int, check_median_only, hub_kwargs, read_params
from .base import AdapterOutput, TrainingSpec, TSFMAdapter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...config.schemas import ForecastConfig
    from ...registry.TimeSeries import TimeSeriesModelSpec
    from ...TimeSeries.schema import TimeSeriesPanel

logger = logging.getLogger(__name__)

__all__ = ["Chronos3Adapter"]

#: Upstream's inference adjustments, each on by default as in ``Chronos3Pipeline.predict``.
_ADJUSTMENTS = ("symmetric_averaging", "context_upsampling", "clip_nonnegative", "snap_integers")
_KNOWN_KEYS = (
    "batch_size",
    "dtype",
    "cross_learning",
    *_ADJUSTMENTS,
    "trend_differencing",
    "text_model_id",
    "point_forecast",
    "revision",
    "local_files_only",
)
_DTYPES = ("float32", "float16", "bfloat16")

#: Hugging Face commits of the released checkpoints, used unless ``revision`` is given.
REVISIONS = {
    "amazon/chronos-3-tiny": "2e83f1493447bff4ff28c9e810298afca3d52273",
    "amazon/chronos-3-mini": "5cb6b99d5bc3d8c2817dd54045e683835aba4746",
    "amazon/chronos-3-small": "807c03969daac1d7048aa2af2b7dadcee11d4747",
    "amazon/chronos-3-base": "82143e8cca0640097599f53020829e66423e1f20",
    "amazon/chronos-3-large": "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
}

#: Aggregates the aggregation head forecasts, in its output order.
AGGREGATES = ("sum", "max", "min")


class Chronos3Adapter(TSFMAdapter):
    """Run Chronos-3 (``amazon/chronos-3-*``) behind the TSFM adapter interface.

    ``model_params`` accepted:
        batch_size: Series per forward pass (default 128, as upstream). Upstream
            counts every series fed to the model, targets and covariates alike.
        dtype: ``"float32"``, ``"float16"`` or ``"bfloat16"``. Defaults to
            float16 (the checkpoint's precision; upstream keeps its residual
            stream in float32) on CUDA and float32 elsewhere, as upstream does.
            Fine-tuning always trains in float32.
        cross_learning: When ``True`` the model attends across all items in a
            batch instead of forecasting each independently (default ``False``,
            so a forecast does not depend on the batch). Upstream defaults to
            ``True``.
        symmetric_averaging, context_upsampling, clip_nonnegative,
            snap_integers: upstream's inference adjustments, all ``True`` by
            default as upstream sets them.
        trend_differencing: ``True``/``False``, or ``None`` (default) to turn it
            on for daily or coarser frequencies, as upstream's ``predict_df`` does.
        text_model_id: Embedding model for text steering, e.g. a local copy of
            ``Qwen/Qwen3-Embedding-0.6B`` for offline use. Defaults to the
            checkpoint's.
        point_forecast: Only ``"median"``.
        revision, local_files_only: Hugging Face download options. The
            released checkpoints are pinned to the commits in :data:`REVISIONS`
            unless ``revision`` is given.

    Forecasts are deterministic; ``tuning_params={"seed": ...}`` seeds only the
    sampling of fine-tuning windows.
    """

    point_forecast = "median"
    supported_dtypes = _DTYPES
    cuda_default_dtype = "float16"
    # Full fine-tuning at 1e-5 moved every weight far enough to double the
    # forecast error of chronos-3-small on a small panel; 1e-6 is the safe default.
    default_learning_rates = {"full": 1e-6}
    default_train_context = 1024
    # The encoder blocks' time attention (layer.0), group attention (layer.1) and
    # feed-forward (layer.2). Not the aggregation head ("layers."), the patch
    # embeddings, the quantile head or the text layers.
    lora_targets = (
        "layer.0.self_attention.",
        "layer.1.self_attention.",
        "layer.2.mlp.",
    )

    def __init__(
        self,
        spec: TimeSeriesModelSpec,
        *,
        checkpoint: str,
        device: str,
        model_params: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        if device.startswith("mps"):
            warn_once(
                f"{spec.name} cannot run on MPS: upstream Chronos-3 computes in float64 on the "
                f"model's device, which MPS does not support. Running on CPU instead.",
                UserWarning,
                key=f"ts-mps-fallback:{spec.name}",
            )
            device = "cpu"
        super().__init__(
            spec, checkpoint=checkpoint, device=device, model_params=model_params, seed=seed
        )
        params = self.model_params = read_params(
            self.model_params, name=spec.name, known=_KNOWN_KEYS
        )
        self.batch_size = as_int(params, "batch_size", 128, name=spec.name, minimum=1)
        self.dtype = self._resolve_dtype()
        self.cross_learning = as_bool(params, "cross_learning", False, name=spec.name)
        self.adjustments = {key: as_bool(params, key, True, name=spec.name) for key in _ADJUSTMENTS}
        self.trend_differencing: bool | None = (
            None
            if params.get("trend_differencing") is None
            else as_bool(params, "trend_differencing", False, name=spec.name)
        )
        text_model_id = params.get("text_model_id")
        if text_model_id is not None and not isinstance(text_model_id, str):
            raise ConfigError(
                f"{spec.name} model_params['text_model_id'] must be a string, got {text_model_id!r}"
            )
        self.text_model_id: str | None = text_model_id
        check_median_only(params, name=spec.name)

    def load(self) -> None:
        import torch

        from ..chronos.chronos3 import Chronos3Pipeline
        from ..chronos.chronos3.text import Chronos3TextEncoder

        logger.info("[Chronos-3] Loading %s (%s) on %s", self.checkpoint, self.dtype, self.device)
        hub = hub_kwargs(self.model_params)
        if self.checkpoint in REVISIONS:
            hub.setdefault("revision", REVISIONS[self.checkpoint])
        # Load in float32: fine-tuned weights are saved as float32 and must not be rounded on
        # restore. The cast afterwards keeps what a float16 load keeps in float32.
        pipeline = Chronos3Pipeline.from_pretrained(self.checkpoint, dtype=torch.float32, **hub)
        pipeline.model.to(self.device)
        self._restore_tuned(pipeline.model)
        cast_like_from_pretrained(pipeline.model, getattr(torch, self.dtype))
        pipeline.model.eval()
        # Upstream builds the text encoder on the device the model was loaded on; follow the move.
        text_config = pipeline.model.text_config
        if text_config is not None:
            pipeline.text_encoder = Chronos3TextEncoder(
                text_config, device=self.device, model_id=self.text_model_id
            )
        self._model = pipeline

    def forecast(self, panel: TimeSeriesPanel, config: ForecastConfig) -> AdapterOutput:
        import torch

        horizon = int(config.prediction_length)
        levels = [float(q) for q in config.quantile_levels]
        # predict_quantiles needs at least one level; its "mean" return is the median.
        requested = levels or [0.5]
        warn_clamped_levels(list(self._model.quantiles), levels, model=self.spec.name)

        groups = panel.item_groups()
        inputs: list[Any] = [self._input_for(panel, rows) for rows in groups]
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "cross_learning": self.cross_learning,
            "limit_prediction_length": False,
            "trend_differencing": self._trend_differencing(panel.freq),
            **self.adjustments,
        }
        item_texts = None
        if panel.text is not None:
            inputs, item_texts = self._with_text(panel, groups, inputs, horizon)
            kwargs["text"] = item_texts

        with torch.inference_mode():
            quantiles, medians = self._model.predict_quantiles(
                inputs, prediction_length=horizon, quantile_levels=requested, **kwargs
            )

        # One entry per item: [n_variates, H, Q] quantiles and [n_variates, H] medians.
        point = np.empty((len(panel), horizon), dtype="float64")
        quantiles_np = np.empty((len(panel), horizon, len(requested)), dtype="float64")
        for index, (rows, item_quantiles, item_median) in enumerate(
            zip(groups, quantiles, medians, strict=True)
        ):
            variates = len(rows)
            item_quantiles = (
                item_quantiles.float().numpy().reshape(variates, horizon, len(requested))
            )
            item_median = item_median.float().numpy().reshape(variates, horizon)
            if item_texts is not None:
                # The bounds the text states, as upstream's predict_df applies them.
                floor, ceiling = item_texts[index].floor, item_texts[index].ceiling
                item_quantiles = np.clip(item_quantiles, floor[..., None], ceiling[..., None])
                item_median = np.clip(item_median, floor, ceiling)
            for variate, row in enumerate(rows):
                point[row] = item_median[variate]
                quantiles_np[row] = item_quantiles[variate]

        return AdapterOutput(point=point, quantiles=quantiles_np if levels else None)

    def embed(self, panel: TimeSeriesPanel) -> np.ndarray:
        """Mean of the encoder states over the context patches that hold the series.

        ``encode`` returns the text tokens (when the checkpoint has them) before
        ``[context patches, [REG], future patches]``; the context patches are the
        first ``patched_context_mask.shape[1]`` of the latter, and the mask
        excludes padding. Rows are encoded independently (no ``group_ids``).
        Dimension is ``d_model``.
        """
        import torch

        net = self._model.model
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(panel), self.batch_size):
                chunk = [
                    np.asarray(v, dtype=np.float32)
                    for v in panel.values[start : start + self.batch_size]
                ]
                width = max(len(c) for c in chunk)
                padded = np.full((len(chunk), width), np.nan, dtype=np.float32)
                for i, series in enumerate(chunk):
                    padded[i, width - len(series) :] = series
                context = torch.as_tensor(padded, device=self.device)
                hidden, embedding = net.encode(context=context)
                hidden = hidden[:, -embedding.inputs_embeds.shape[1] :]
                mask = embedding.patched_context_mask
                patches = hidden[:, : mask.shape[1]].float()
                weights = mask[..., None].to(patches.dtype)
                pooled = (patches * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                vectors.append(pooled.cpu().numpy())
        return np.concatenate(vectors).astype(float)

    def forecast_aggregate(
        self,
        panel: TimeSeriesPanel,
        config: ForecastConfig,
        how: str,
        steps: Sequence[int] | None = None,
    ) -> AdapterOutput:
        """Quantiles of the ``how`` (sum, max or min) of each target over forecast steps.

        ``steps`` are 0-based steps of the ``config.prediction_length`` horizon
        (default: all of them). Upstream's aggregation head forecasts the
        aggregate's own quantiles from the forecast tokens, so they are not the
        sum (or max, min) of the per-step quantiles. As upstream, aggregates run
        without symmetric averaging, trend differencing or context upsampling,
        and need ``prediction_length`` <= 1024. ``point`` is the median and
        both arrays have a horizon of 1: ``[row, 1]`` and ``[row, 1, quantile]``.
        """
        import torch

        if how not in AGGREGATES:
            raise ConfigError(f"{self.spec.name} aggregates with one of {AGGREGATES}, got how={how!r}")
        if self._model.model.aggregation_head is None:
            raise ConfigError(
                f"{self.spec.name} checkpoint {self.checkpoint!r} has no aggregation head "
                f"(use_aggregation_head=False), so it cannot forecast aggregates."
            )
        horizon = int(config.prediction_length)
        if steps is not None:
            steps = [int(step) for step in steps]
        levels = [float(q) for q in config.quantile_levels]
        requested = levels or [0.5]
        warn_clamped_levels(list(self._model.quantiles), levels, model=self.spec.name)
        groups = panel.item_groups()
        inputs = [self._input_for(panel, rows) for rows in groups]
        try:
            with torch.inference_mode():
                quantiles, medians = self._model.predict_quantiles(
                    inputs,
                    prediction_length=horizon,
                    quantile_levels=requested,
                    aggregation=how,
                    aggregation_indices=steps,
                    batch_size=self.batch_size,
                    cross_learning=self.cross_learning,
                    clip_nonnegative=self.adjustments["clip_nonnegative"],
                    snap_integers=self.adjustments["snap_integers"],
                )
        except ValueError as exc:
            raise ConfigError(f"{self.spec.name} cannot forecast this aggregate: {exc}") from exc
        point = np.empty((len(panel), 1), dtype="float64")
        quantiles_np = np.empty((len(panel), 1, len(requested)), dtype="float64")
        for rows, item_quantiles, item_median in zip(groups, quantiles, medians, strict=True):
            item_quantiles = item_quantiles.float().numpy().reshape(len(rows), 1, len(requested))
            item_median = item_median.float().numpy().reshape(len(rows), 1)
            for variate, row in enumerate(rows):
                point[row] = item_median[variate]
                quantiles_np[row] = item_quantiles[variate]
        return AdapterOutput(point=point, quantiles=quantiles_np if levels else None)

    # ---- fine-tuning ------------------------------------------------------------------------

    def finetune(self, panel: TimeSeriesPanel, spec: TrainingSpec) -> dict[str, Any]:
        import torch

        net = self._model.model
        cc = net.chronos_config
        limit = int(cc.max_output_patches) * int(cc.output_patch_size)
        spec = self.training_horizon(spec, limit, reason=f"predicts at most {limit} steps in one pass")
        # AdamW on 16-bit parameters is unsound, so train in float32 and cast back.
        net.float()
        try:
            report = super().finetune(panel, spec)
        finally:
            for p in net.parameters():
                p.requires_grad = False
            cast_like_from_pretrained(net, getattr(torch, self.dtype))
            net.eval()
        objective = "the checkpoint's own quantile loss over its 103 quantiles"
        if net.aggregation_head is not None:
            objective += ", plus its aggregation head's loss on sum/max/min windows"
        return {"objective": objective, "trained_on": "univariate windows without covariates", **report}

    def _network(self) -> Any:
        return self._model.model

    def _training_context(self, spec: TrainingSpec) -> int:
        limit = int(self._model.model.chronos_config.context_length)
        return min(spec.context_length or self.default_train_context, limit)

    def _training_loss(self, torch: Any, context: np.ndarray, label: np.ndarray) -> Any:
        """The checkpoint's own training loss, computed by its own ``forward``.

        Masks for the context and the future target come from ``NaN``, and
        ``group_ids`` is left unset so every window is its own group. With an
        aggregation head, each window also gets two aggregation masks, the whole
        label and a random contiguous part of it (in training; validation uses
        the whole label for both), so the head keeps up with the tuned encoder.
        """
        net = self._model.model
        patch = int(net.chronos_config.output_patch_size)
        horizon = label.shape[1]
        patches = min(math.ceil(horizon / patch), int(net.chronos_config.max_output_patches))
        kwargs: dict[str, Any] = {}
        if net.aggregation_head is not None:
            kwargs["aggregation_mask"] = _aggregation_masks(
                torch, label.shape[0], horizon, random=net.training, device=self.device
            )
        return net(
            context=torch.as_tensor(context, dtype=torch.float32, device=self.device),
            future_target=torch.as_tensor(label, dtype=torch.float32, device=self.device),
            num_output_patches=patches,
            **kwargs,
        ).loss

    @property
    def native_levels(self) -> tuple[float, ...]:
        """The 103 quantile levels the checkpoint predicts."""
        return tuple(float(q) for q in self._model.quantiles)

    def quantile_range(self) -> tuple[float, float] | None:
        trained = list(getattr(self._model, "quantiles", []) or [])
        return (float(min(trained)), float(max(trained))) if trained else (0.001, 0.999)

    def _trend_differencing(self, freq: str) -> bool:
        if self.trend_differencing is not None:
            return self.trend_differencing
        from ..chronos.chronos3.pipeline import _is_daily_or_coarser

        return bool(_is_daily_or_coarser(freq))

    def _input_for(self, panel: TimeSeriesPanel, rows: tuple[int, ...]) -> dict[str, Any]:
        """Build one upstream input dict for the panel rows of a single item.

        A single row stays a 1-D target; several rows stack into
        ``(n_variates, history)``. Covariates are read from the first row; the
        past ones span the history of every covariate, known or not.
        """
        histories = [panel.values[row] for row in rows]
        target = histories[0] if len(rows) == 1 else np.stack(histories)

        prepared: dict[str, Any] = {"target": target}
        past = panel.past_covariates[rows[0]]
        if past:
            prepared["past_covariates"] = dict(past)
        future = panel.future_covariates[rows[0]]
        if future:
            prepared["future_covariates"] = dict(future)
        return prepared

    def _with_text(
        self,
        panel: TimeSeriesPanel,
        groups: tuple[tuple[int, ...], ...],
        inputs: list[dict[str, Any]],
        horizon: int,
    ) -> tuple[list[Any], list[Any]]:
        """Prepared inputs with the text's position rows appended, and each item's text.

        Mirrors the text branch of upstream ``Chronos3Pipeline.predict_df``.
        """
        from ..chronos.chronos2.preprocess import prepare_inputs
        from ..chronos.chronos3.text import ForecastTexts
        from ..chronos.chronos3.text.encoding import _append_known_covariates, _build_item_text

        text = panel.text
        if not isinstance(text, ForecastTexts):
            raise ConfigError(
                f"{self.spec.name} reads text as a ForecastTexts (or the path of one saved "
                f"as JSON), got {type(text).__name__}."
            )
        text_config = self._model.model.text_config
        if text_config is None:
            raise ConfigError(
                f"{self.spec.name} checkpoint {self.checkpoint!r} was not trained with text, "
                f"so it cannot read predict(text=...)."
            )
        if text.text_version != text_config.text_version:
            raise ConfigError(
                f"text is in text_version {text.text_version}, the model reads "
                f"{text_config.text_version}; write the statements for that version."
            )
        keys = [self._text_key(panel.item_ids[rows[0]], text) for rows in groups]
        text.check_window(
            freq=panel.freq,
            prediction_length=horizon,
            item_ids=np.asarray(keys, dtype=object),
            cutoffs=np.asarray([panel.last_timestamps[rows[0]] for rows in groups]),
        )
        prepared = prepare_inputs(inputs, prediction_length=horizon)
        item_texts = []
        for rows, key, item_input, item_prepared in zip(
            groups, keys, inputs, prepared, strict=True
        ):
            item_texts.append(
                _build_item_text(
                    text.items.get(key),
                    columns=self._stacked_columns(panel, rows, item_input),
                    n_targets=len(rows),
                    context_length=item_prepared["context"].shape[-1],
                    prediction_length=horizon,
                )
            )
        prepared = [
            _append_known_covariates(p, t.position_rows)
            for p, t in zip(prepared, item_texts, strict=True)
        ]
        return prepared, item_texts

    @staticmethod
    def _stacked_columns(
        panel: TimeSeriesPanel, rows: tuple[int, ...], item_input: Mapping[str, Any]
    ) -> list[str]:
        """The series upstream stacks for one dict input, in order: the targets,
        the past-only covariates, the known-future ones (each sorted by name, as
        ``from_list_of_dicts`` stacks them)."""
        past = sorted(item_input.get("past_covariates", {}))
        known = set(item_input.get("future_covariates", {}))
        return [
            *(panel.target_names[row] for row in rows),
            *(c for c in past if c not in known),
            *(c for c in past if c in known),
        ]

    @staticmethod
    def _text_key(item: Any, text: Any) -> str:
        """The ``ForecastTexts.items`` key of a panel item: ``str(item_id)``.

        A single series given without an item column has no id; it takes the
        text's only item, whatever its key.
        """
        if item is not None:
            return str(item)
        keys = list(text.items)
        if len(keys) > 1:
            raise ValueError(
                f"The history is a single series without an item column, but the text has "
                f"{len(keys)} items ({keys[:3]}...). Pass text for one item."
            )
        return keys[0] if keys else "None"


def cast_like_from_pretrained(model: Any, dtype: Any) -> None:
    """Cast ``model`` to ``dtype`` in place, as ``from_pretrained(dtype=...)`` would load it.

    For float16, transformers keeps the parameters of ``_keep_in_fp32_modules``
    (the residual stream's embeddings, heads and final norms) in float32; other
    dtypes cast everything. Buffers are left alone, as from_pretrained leaves them.
    """
    import torch

    keep = set(getattr(model, "_keep_in_fp32_modules", None) or ()) if dtype == torch.float16 else set()
    with torch.no_grad():
        for name, param in model.named_parameters():
            target = torch.float32 if keep.intersection(name.split(".")) else dtype
            if param.dtype != target:
                param.data = param.data.to(target)


def _aggregation_masks(torch: Any, rows: int, horizon: int, *, random: bool, device: str) -> Any:
    """``(rows, 2, horizon)`` aggregation masks: the whole horizon, and a random
    contiguous window of it (the whole horizon again unless ``random``). Drawn from
    torch's RNG, which the training loop seeds."""
    masks = torch.ones(rows, 2, horizon, device=device)
    if random and horizon > 1:
        lengths = torch.randint(1, horizon + 1, (rows, 1), device=device)
        starts = (torch.rand(rows, 1, device=device) * (horizon - lengths + 1)).long()
        steps = torch.arange(horizon, device=device)
        masks[:, 1] = ((steps >= starts) & (steps < starts + lengths)).float()
    return masks
