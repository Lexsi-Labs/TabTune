"""ChakraTS adapter (model code vendored in :mod:`tabtune.models.chakrats`).

Forecasts go through upstream's own inference path, so they match
``yhatmodels``; fine-tuning minimises upstream's training loss. The weights are
under the Chakra Non-Commercial Model License and need a one-time licence
acceptance with a yhatlabs.com account before the first download.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ...registry.errors import ConfigError
from ._params import as_bool, as_int, hub_kwargs, read_params
from .base import AdapterOutput, TrainingSpec, TSFMAdapter

if TYPE_CHECKING:
    from ...config.schemas import ForecastConfig
    from ...registry.TimeSeries import TimeSeriesModelSpec
    from ...TimeSeries.schema import TimeSeriesPanel

logger = logging.getLogger(__name__)

__all__ = ["ChakraTSAdapter", "verify_yhat_token"]

_KNOWN_KEYS = (
    "preset",
    "batch_size",
    "max_context",
    "cross_series",
    "dtype",
    "accept_license",
    "yhat_token",
    "license_token",
    "revision",
    "local_files_only",
)

#: The yhatlabs.com licence token; ``license_token`` is an alias.
_SECRET_KEYS = ("yhat_token", "license_token")

#: Steps one forecast pass covers; longer horizons roll forward.
_PASS_STEPS = 768
#: Items per pass when embedding: time attention is quadratic in the patches read.
_EMBED_BATCH = 64


class ChakraTSAdapter(TSFMAdapter):
    """Run ChakraTS (``yhatlabs/ChakraTS-OS-10M``) behind the adapter interface.

    ``model_params`` accepted:
        preset: ``"pro"`` (the checkpoint's default) reads each series at every
            patch size the model knows and averages the forecasts, for horizons
            up to 400 steps; ``"fast"`` reads it at the model's own patch size
            only and is several times faster.
        batch_size: Items per call into the forecaster (default 1024).
        max_context: Read at most this many of the last steps of each history
            (default and upper bound: 32,768).
        cross_series: Forecast single-target series without covariates
            together, 16 at a time (``True``) or in groups of the given size.
            Off by default.
        dtype: ``"bfloat16"`` (default on CUDA) or ``"float32"``.
        accept_license: ``True`` accepts the weights' licence through TabTune,
            skipping the yhatlabs.com account step. Off by default.
        yhat_token: Your yhatlabs.com licence token, used in place of
            ``YHAT_MODELS_TOKEN`` or a saved token. A rejected token raises
            ``LicenseNotAcceptedError`` instead of opening a browser. Never
            saved, logged or returned by ``get_params``. Alias: ``license_token``.
        revision, local_files_only: Hugging Face download options.
    """

    point_forecast = "median"
    supported_dtypes = ("float32", "bfloat16")
    cuda_default_dtype = "bfloat16"
    # Transformer blocks only: at other patch sizes upstream reads the patch
    # embedding and head weights directly, which would bypass a LoRA wrapper.
    lora_targets = ("qkv", ".out", ".gate", ".wi", ".wo")
    default_train_context = 1024

    def __init__(
        self,
        spec: TimeSeriesModelSpec,
        *,
        checkpoint: str,
        device: str,
        model_params: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            spec, checkpoint=checkpoint, device=device, model_params=model_params, seed=seed
        )
        name = spec.name
        params = read_params(self.model_params, name=name, known=_KNOWN_KEYS)
        self.dtype = self._resolve_dtype()
        if self.dtype == "bfloat16" and not device.startswith("cuda"):
            raise ConfigError(f"{name} runs in bfloat16 only on CUDA; use dtype='float32' on {device}")
        self.batch_size = as_int(params, "batch_size", 1024, name=name, minimum=1)
        self.max_context = (
            None
            if params.get("max_context") is None
            else as_int(params, "max_context", 0, name=name, minimum=1)
        )
        self.preset = params.get("preset")
        if self.preset is not None and not isinstance(self.preset, str):
            raise ConfigError(f"{name} model_params['preset'] must be a string, got {self.preset!r}")
        if isinstance(params.get("cross_series"), (bool, str, type(None))):
            self.group_size = 16 if as_bool(params, "cross_series", False, name=name) else 1
        else:
            self.group_size = as_int(params, "cross_series", 1, name=name, minimum=1)
        self.accept_license = as_bool(params, "accept_license", False, name=name)
        self.license_token = _token(params, name)
        self.model_params = {k: v for k, v in params.items() if k not in _SECRET_KEYS}

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["license_token"] = None
        return state

    # ---- loading ----------------------------------------------------------------------------

    def load(self) -> None:
        from ..chakrats import ChakraTS, LicenseNotAcceptedError

        logger.info("[ChakraTS] Loading %s on %s", self.checkpoint, self.device)
        hub = hub_kwargs(self.model_params)
        if self.license_token and not self.accept_license:
            verify_yhat_token(self.license_token, self.checkpoint, revision=hub.get("revision"))
        try:
            model = ChakraTS.from_pretrained(
                self.checkpoint,
                device=self.device,
                accept_license=self.accept_license,
                license_token=self.license_token,
                **hub,
            )
        except LicenseNotAcceptedError as exc:
            raise LicenseNotAcceptedError(
                f"{exc}\nIn TabTune: pass model_params={{'yhat_token': '<token>'}}, set YHAT_MODELS_TOKEN, or call "
                f"tabtune.models.chakrats.accept_license('{self.spec.default_checkpoint.split('/')[-1]}') once."
            ) from exc
        if self.preset is not None and self.preset not in model.presets:
            raise ConfigError(
                f"{self.spec.name} preset must be one of {sorted(model.presets)}, got {self.preset!r}"
            )
        self._restore_tuned(model.net)
        model.net.eval()
        self._model = model

    @property
    def native_levels(self) -> tuple[float, ...]:
        return tuple(float(q) for q in self._model.net.cfg.levels)

    def quantile_range(self) -> tuple[float, float]:
        if self._model is None:
            return 0.01, 0.99
        return min(self.native_levels), max(self.native_levels)

    # ---- forecasting ------------------------------------------------------------------------

    def forecast(self, panel: TimeSeriesPanel, config: ForecastConfig) -> AdapterOutput:
        horizon = int(config.prediction_length)
        levels = [float(q) for q in config.quantile_levels]
        served = tuple(sorted({*levels, 0.5}))
        groups = panel.item_groups()
        series = [self._series(panel, rows, horizon) for rows in groups]

        model = self._model
        window = {} if self.max_context is None else {"max_context": min(self.max_context, model.max_context)}
        predictor = model.predictor(self.preset, fp32=self.dtype == "float32", **window)
        outputs: list[np.ndarray] = []
        for start in range(0, len(series), self.batch_size):
            outputs.extend(
                model._forecast_series(
                    series[start : start + self.batch_size], horizon, served, predictor, self.group_size
                )
            )

        mid = served.index(0.5)
        columns = [served.index(q) for q in levels]
        point = np.empty((len(panel), horizon), dtype="float64")
        quantiles = np.empty((len(panel), horizon, len(levels)), dtype="float64") if levels else None
        for rows, out in zip(groups, outputs, strict=True):
            out = np.asarray(out, dtype="float64")  # (targets, horizon, levels)
            for variate, row in enumerate(rows):
                point[row] = out[variate, :, mid]
                if quantiles is not None:
                    quantiles[row] = out[variate][:, columns]
        return AdapterOutput(point=point, quantiles=quantiles)

    def _series(self, panel: TimeSeriesPanel, rows: tuple[int, ...], horizon: int) -> Any:
        """One item as upstream's ``Series``: its targets, past-only covariates and
        known-future covariates (those with future values). Covariates are shared
        by an item's rows, so the first row's are used."""
        from ..chakrats.ts.covariates import rows as covariate_rows
        from ..chakrats.ts.predictor import Series

        target = _stack_right_aligned([panel.values[row] for row in rows])
        width = target.shape[1]
        past = panel.past_covariates[rows[0]]
        future = panel.future_covariates[rows[0]]
        past_only = {
            name: _pad_left(past[name], width) for name in panel.covariate_names if name not in future
        }
        known = {
            name: np.concatenate([_pad_left(past[name], width), np.asarray(future[name])[:horizon]])
            for name in panel.covariate_names
            if name in future
        }
        return Series(
            target,
            covariate_rows(past_only or None, target),
            covariate_rows(known or None, target),
        )

    # ---- embeddings -------------------------------------------------------------------------

    def embed(self, panel: TimeSeriesPanel) -> np.ndarray:
        """Mean of the final normalised hidden states over the observed patches.
        Rows of one item attend to each other, as when forecasting."""
        import torch

        net = self._model.net
        patch = int(net.cfg.patch)
        limit = self._model.max_context if self.max_context is None else self.max_context
        groups = panel.item_groups()
        vectors: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for start in range(0, len(groups), _EMBED_BATCH):
                chunk = groups[start : start + _EMBED_BATCH]
                values = _pad_to_patches(
                    _stack_right_aligned([panel.values[row][-limit:] for rows in chunk for row in rows]), patch
                )
                group = np.concatenate([[g] * len(rows) for g, rows in enumerate(chunk)])
                hidden, observed = _hidden_states(
                    torch,
                    net,
                    torch.as_tensor(values, device=self.device),
                    torch.as_tensor(group, device=self.device),
                    patch,
                )
                weights = observed[..., None].to(hidden.dtype)
                pooled = ((hidden * weights).sum(1) / weights.sum(1).clamp_min(1.0)).float().cpu().numpy()
                for i, row in enumerate(row for rows in chunk for row in rows):
                    vectors[row] = pooled[i]
        return np.stack([vectors[row] for row in range(len(panel))]).astype(float)

    # ---- fine-tuning ------------------------------------------------------------------------

    def finetune(self, panel: TimeSeriesPanel, spec: TrainingSpec) -> dict[str, Any]:
        spec = self.training_horizon(
            spec, _PASS_STEPS, reason=f"forecasts at most {_PASS_STEPS} steps in one pass"
        )
        net = self._model.net
        try:
            report = super().finetune(panel, spec)
        finally:
            for p in net.parameters():
                p.requires_grad = False
            net.eval()
        return {"objective": "next-patch quantile loss over the native quantiles", **report}

    def _network(self) -> Any:
        return self._model.net

    def _training_context(self, spec: TrainingSpec) -> int:
        patch = int(self._model.net.cfg.patch)
        limit = self._model.max_context
        context = min(spec.context_length or self.default_train_context, limit)
        return max(patch, context - context % patch)

    def _training_loss(self, torch: Any, context: np.ndarray, label: np.ndarray) -> Any:
        """Upstream's ``tune._loss`` on each window (context and label joined).
        As upstream, half the training windows are negated, because the forecast
        averages in the mirrored series; validation windows are not."""
        from ..chakrats.ts.scaling import squash

        net = self._model.net
        patch = int(net.cfg.patch)
        windows = _pad_to_patches(np.concatenate([context, label], axis=1).astype(np.float32), patch)
        x = torch.as_tensor(windows, device=self.device)
        rows = x.shape[0]
        if net.training:
            sign = torch.where(torch.rand(rows, 1, device=self.device) < 0.5, -1.0, 1.0)
            x = x * sign
        group = torch.arange(rows, device=self.device)
        role = torch.zeros(rows, dtype=torch.long, device=self.device)
        bf16 = self.device.startswith("cuda") and self.dtype == "bfloat16"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            pred, loc, scale, ok = net(x, group, role)
        steps = x.shape[1]
        observed = torch.isfinite(x).view(rows, steps // patch, patch)
        y = torch.nan_to_num(x).view(rows, steps // patch, patch)
        z = squash((y[:, 1:] - loc[:, :-1, None]) / scale[:, :-1, None])
        mask = (observed[:, 1:] & ok[:, :-1, None]).float()
        levels = torch.tensor(net.cfg.levels, device=self.device)
        err = z[..., None] - pred[:, :-1].float()
        loss = torch.maximum(levels * err, (levels - 1) * err).mean(-1)
        return (loss * mask).sum() / mask.sum().clamp_min(1e-6)


def verify_yhat_token(token: str, checkpoint: str = "yhatlabs/ChakraTS-OS-10M", *, revision: str | None = None) -> str:
    """Check ``token`` with YHat Labs' licence service before downloading ``checkpoint``.

    The vendored loader falls back to an interactive sign-in when a token is
    rejected; this raises instead. Local folders, non-catalogue checkpoints and
    cached weights are not checked, as in the vendored loader.

    Returns ``"accepted"``, ``"unreachable"`` or ``"skipped"``; raises
    ``LicenseNotAcceptedError`` otherwise.
    """
    from pathlib import Path

    from ..chakrats import LicenseNotAcceptedError, account, catalog, hub

    entry = catalog.lookup(str(checkpoint))
    if entry is None or Path(str(checkpoint)).expanduser().is_dir() or hub._cached(entry["repo"], revision):
        return "skipped"
    status = account.check(token, entry["license"])
    if status in ("accepted", "unreachable"):
        return status
    why = {
        "invalid": "is not a valid yhatlabs.com licence token",
        "not_accepted": "belongs to an account that has not accepted the license yet",
    }.get(status, f"was refused ({status})")
    raise LicenseNotAcceptedError(
        f"The token passed for {entry['name']} {why}. Accept the license at "
        f"{account.license_page(entry['license'], entry['name'])}, then pass the token the page shows "
        "as model_params['yhat_token']."
    )


def _token(params: Mapping[str, Any], name: str) -> str | None:
    """The licence token from ``yhat_token`` or its alias ``license_token``."""
    given = {k: params[k] for k in _SECRET_KEYS if params.get(k) is not None}
    if len(set(given.values())) > 1:
        raise ConfigError(f"{name} got different tokens in yhat_token and license_token; pass one")
    token = next(iter(given.values()), None)
    if token is not None and (not isinstance(token, str) or not token.strip()):
        raise ConfigError(f"{name} model_params['yhat_token'] must be a non-empty string")
    return token.strip() if token else None


def _hidden_states(torch: Any, net: Any, values: Any, group: Any, patch: int) -> tuple[Any, Any]:
    """``ChakraTSNet.forward`` up to the head: ``[row, patch, d]`` normalised hidden
    states of target rows, and which patches hold an observation."""
    observed = torch.isfinite(values)
    filled = torch.nan_to_num(values)
    rows, steps = values.shape
    role = torch.zeros(rows, dtype=torch.long, device=values.device)
    role_p = role[:, None].expand(-1, steps // patch)
    z, _, _, _ = net.scale(filled, observed, role_p, patch)
    x = net.tokens(z, observed, role_p, patch)
    pos, valid = net.positions(observed, group, patch)
    time_mask = net.time_mask(valid, role_p)[:, None]
    if bool((torch.bincount(group)[group] == 1).all()):
        var_mask: Any = "solo"
    else:
        eye = torch.eye(rows, dtype=torch.bool, device=values.device)
        var_mask = ((net.firewall(group, role)[None] & valid.T[:, None, :]) | eye)[:, None].contiguous()
    hidden = net.norm(net._blocks(x, time_mask, pos, var_mask))
    return hidden, observed.view(rows, steps // patch, patch).any(-1)


def _stack_right_aligned(histories: list[np.ndarray]) -> np.ndarray:
    """``(rows, width)`` float32, shorter rows left-padded with ``NaN``."""
    width = max(len(h) for h in histories)
    out = np.full((len(histories), width), np.nan, dtype=np.float32)
    for i, h in enumerate(histories):
        out[i, width - len(h) :] = np.asarray(h, dtype=np.float32)
    return out


def _pad_to_patches(values: np.ndarray, patch: int) -> np.ndarray:
    """Left-pad ``(rows, steps)`` with ``NaN`` to a whole number of patches."""
    pad = (-values.shape[1]) % patch
    return np.pad(values, ((0, 0), (pad, 0)), constant_values=np.nan) if pad else values


def _pad_left(values: np.ndarray, width: int) -> np.ndarray:
    """A covariate history left-padded to ``width`` (``NaN``, or ``None`` for categories)."""
    values = np.asarray(values)
    missing = width - len(values)
    if missing <= 0:
        return values[-width:]
    if values.dtype.kind in "fiu":
        return np.concatenate([np.full(missing, np.nan), values.astype(float)])
    return np.concatenate([np.full(missing, None, dtype=object), values.astype(object)])
