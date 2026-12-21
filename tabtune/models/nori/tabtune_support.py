"""TabTune estimator, local fine-tuning and LoRA for Synthefy Nori (regression only).

The vendored tree is synthefy-nori 0.25.0's regression inference closure with
its absolute ``synthefy_nori.`` / ``synthefy.`` imports rewritten to this
package; ``PROVENANCE.md`` lists every file and every change. TabTune's
additions live here.

Nori's network (``model.transformer.FeaturesTransformer``) has a plain,
differentiable ``forward(x, y, eval_pos, task_type="reg")`` that maps a
context/query table to the 999-level quantile bank of the query rows. Only
the predictor's call sites run under ``torch.inference_mode``. Upstream
offers no local fine-tuning (its only fine-tuning is a hosted SageMaker
service), so TabTune drives that forward under
``tabtune._internal.episodic_finetune``: each episode takes one fitted
ensemble member's feature view (the predictor's own preprocessing pipeline,
fitted on the training rows), a random support/query split of the training
part, targets standardised by the support rows (exactly as upstream's trainer
and predictor do), and the model's own objective, the pinball loss averaged
over its 999 native quantile levels. Validation refits the estimator on the
context rows and scores the held-out rows through ``predict``, so the whole
ensemble (and the Yeo-Johnson target member) is what gets selected.

Gradient flow was checked on the released checkpoints: every trainable
parameter of the Model v3 two-phase encoder (``nori-1-5``) receives a
gradient, so ``finetune`` and ``peft`` are supported for all four sizes.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from tabtune._internal.episodic_finetune import (
    EpisodicConfig,
    FinetuneReport,
    rmse,
    run_episodic_finetune,
)

from .api import NoriRegressor, _as_device, get_expected_inference_config_path
from .featurize import CATEGORICAL_AUTO, DEFAULT_CATEGORICAL_ENCODING, DEFAULT_MAX_CARDINALITY
from .hf import DEFAULT_CHECKPOINT_FILENAME, NORI_MODELS, NORI_REVISIONS, download_checkpoint
from .inference.large_context import DEFAULT_LARGE_CONTEXT_THRESHOLD
from .model.layer import MultiheadAttention

logger = logging.getLogger(__name__)

#: Checkpoint selected when none is given: Nori 1.5 (Model v3, ~21M parameters).
DEFAULT_CHECKPOINT = "nori-1-5"

#: ``checkpoint=`` name -> (Hugging Face repo, file, pinned revision).
CHECKPOINTS: dict[str, tuple[str, str, str]] = {
    name: (repo, DEFAULT_CHECKPOINT_FILENAME, NORI_REVISIONS[repo]) for name, repo in NORI_MODELS.items()
}

# nn.Linear leaves adapted by TabTune's LoRALinear: the SwiGLU feed-forwards of every
# cell / row / dense layer, the two-phase target-token mix and cell-to-row projection,
# and the quantile decoder.
NORI_LORA_TARGETS: tuple[str, ...] = ("w_up", "w_gate", "w_down", "target_mix", "cell_to_row", "reg_y_decoder")
# Nori's attention keeps its projections as raw parameter tensors read inside
# einsum / F.linear (``qkv_proj_weight [3, H, D, E]``, ``out_proj_weight [H, D, E]``),
# so they cannot be wrapped as nn.Linear. They get weight-space low-rank adapters
# (the FunctionalWeightLoRALinear idea: the delta is merged into the weight on read).
NORI_ATTENTION_LORA_WEIGHTS: tuple[str, ...] = ("qkv_proj_weight", "out_proj_weight")
# Target/label encoders (context y values and the query placeholder token), the
# target-aware feature embedding and the QASSMax attention-temperature gates stay frozen.
NORI_LORA_EXCLUDE: tuple[str, ...] = ("y_encoder", "target_encoder", "target_aware", "qassmax")
# Parameter-name prefixes the regression forward never reads (kept frozen in full fine-tuning).
_UNUSED_BY_REGRESSION: tuple[str, ...] = ("cls_y_encoder", "cls_y_decoder", "cls_target_aware", "feature_decoder")

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 30,
    "episodes_per_step": 2,
    "support_size": None,
    "max_support_size": 2048,
    "query_size": 256,
}


def resolve_checkpoint_name(checkpoint: str | None) -> str | None:
    """Canonical ``checkpoint=`` name: ``"Nori-1.5"``/``"nori_1_5"`` -> ``"nori-1-5"``."""
    if checkpoint is None:
        return None
    key = str(checkpoint).strip().lower().replace("_", "-").replace(".", "-")
    aliases = {"nori-15": "nori-1-5", "nori1-5": "nori-1-5", "nori-6": "nori-6m", "nori": "nori-6m"}
    key = aliases.get(key, key)
    if key not in CHECKPOINTS:
        raise ValueError(f"Unknown Nori checkpoint {checkpoint!r}; choose one of {sorted(CHECKPOINTS)}.")
    return key


def _densify(X):
    if hasattr(X, "toarray"):
        return X.toarray()
    if isinstance(X, pd.DataFrame):
        sparse = [c for c in X.columns if isinstance(X[c].dtype, pd.SparseDtype)]
        if sparse:
            X = X.copy()
            for col in sparse:
                X[col] = X[col].sparse.to_dense()
        return X.reset_index(drop=True)
    return X


def _take_rows(X, rows):
    if isinstance(X, pd.DataFrame):
        return X.iloc[rows].reset_index(drop=True)
    return np.asarray(X)[rows]


def _as_target(y) -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("Nori in TabTune fits one regression target; got a frame with several columns.")
        y = y.iloc[:, 0]
    values = np.asarray(y, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.ravel()
    return values


def reset_attention_scratch(model: nn.Module) -> None:
    """Drop the projection slices ``MultiheadAttention.forward`` keeps on the module.

    Every forward stores ``q_proj_weight``/``kv_proj_weight`` views of the live
    weight as plain attributes. After a training forward they are non-leaf graph
    tensors that cannot be deep-copied or pickled; each forward recomputes them.
    """
    for module in model.modules():
        if isinstance(module, MultiheadAttention):
            module.q_proj_weight = None
            module.kv_proj_weight = None


class NoriTabTuneRegressor(NoriRegressor):
    """``NoriRegressor`` with TabTune's constructor conventions, lazy loading and persistence.

    ``checkpoint`` names a released size (``"nori-1-5"``, the default, ``"nori-6m"``,
    ``"nori-30m"``, ``"nori-100m"``), downloaded from its pinned Hub commit into the
    Hugging Face cache (``cache_dir``); ``model_path`` loads a local ``nori.pt``
    instead. Weights load during ``fit``; ``.model`` is the network and raises
    ``AttributeError`` before that. Every other argument is upstream's.
    """

    def __init__(
        self,
        checkpoint: str | None = DEFAULT_CHECKPOINT,
        model_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        checkpoint_revision: str | None = None,
        allow_download: bool = True,
        token: str | bool | None = None,
        device=None,
        inference_config=None,
        random_state: int = 0,
        augmentations: Sequence[str] | None = ("yj",),
        yj_skew_threshold: float = 10.0,
        quantile_collapse: str = "mean",
        discrete_y_snap_max_unique: int = 0,
        discretize: str | None = None,
        categorical_levels=None,
        categorical_columns=CATEGORICAL_AUTO,
        categorical_encoding: str = DEFAULT_CATEGORICAL_ENCODING,
        max_categorical_cardinality: int = DEFAULT_MAX_CARDINALITY,
        text_columns=None,
        svd_dim: int | None = 128,
        embedder="minilm",
        text_normalize: bool | None = None,
        memory_policy=None,
        large_context_policy=None,
        large_context_threshold: int = DEFAULT_LARGE_CONTEXT_THRESHOLD,
        large_context_seed: int = 0,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            model_path=model_path,
            model=None,
            device=device,
            inference_config=inference_config,
            token=token,
            augmentations=augmentations,
            yj_skew_threshold=yj_skew_threshold,
            quantile_collapse=quantile_collapse,
            discrete_y_snap_max_unique=discrete_y_snap_max_unique,
            discretize=discretize,
            categorical_levels=categorical_levels,
            categorical_columns=categorical_columns,
            categorical_encoding=categorical_encoding,
            max_categorical_cardinality=max_categorical_cardinality,
            text_columns=text_columns,
            svd_dim=svd_dim,
            embedder=embedder,
            text_normalize=text_normalize,
            memory_policy=memory_policy,
            large_context_policy=large_context_policy,
            large_context_threshold=large_context_threshold,
            large_context_seed=large_context_seed,
        )
        # Upstream normalises these two; sklearn's clone wants the objects handed in.
        self.augmentations = augmentations
        self.checkpoint = checkpoint
        self.cache_dir = cache_dir
        self.checkpoint_revision = checkpoint_revision
        self.allow_download = allow_download
        self.random_state = random_state
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    # ------------------------------------------------------------ network access

    @property
    def model(self) -> nn.Module:
        """The Nori network; AttributeError before the first fit."""
        predictor = self.__dict__.get("_predictor")
        if predictor is None:
            raise AttributeError("Nori loads its weights during fit; call fit() first.")
        return predictor.model

    @model.setter
    def model(self, value) -> None:
        # Upstream's constructor stores its variant selector here (``model=None``);
        # TabTune names the selector ``checkpoint``.
        if value is not None:
            raise AttributeError("Select Nori weights with checkpoint= or model_path=, not model=.")

    def _variant_name(self) -> str | None:
        return resolve_checkpoint_name(self.checkpoint)

    def _checkpoint_path(self) -> str:
        if self.model_path is not None:
            return str(self.model_path)
        name = self._variant_name()
        if name is None:
            raise ValueError("Nori needs checkpoint= (a released size) or model_path= (a local nori.pt).")
        repo, filename, pinned = CHECKPOINTS[name]
        return download_checkpoint(
            repo_id=repo,
            filename=filename,
            revision=self.checkpoint_revision or pinned,
            cache_dir=None if self.cache_dir is None else str(self.cache_dir),
            token=self.token,
            local_files_only=not self.allow_download,
        )

    def _weights_key(self) -> tuple:
        return (
            self._variant_name(),
            None if self.model_path is None else str(self.model_path),
            self.checkpoint_revision,
            repr(self.inference_config),
            int(self.random_state),
            tuple(self.augmentations or ()),
            float(self.yj_skew_threshold),
            self.quantile_collapse,
            int(self.discrete_y_snap_max_unique),
        )

    def _get_predictor(self):
        """Build (once) the upstream ``NoriPredictor`` from TabTune's parameters."""
        if self.__dict__.get("_predictor") is None:
            from .inference.predictor import NoriPredictor

            device = self.device_ if hasattr(self, "device_") else _as_device(self.device)
            network = self.__dict__.pop("_tabtune_network_", None)
            common = dict(
                device=device,
                inference_config=self.inference_config,
                # A local model_path uses the config stored in that file (else the bundled
                # default), exactly like upstream's NoriRegressor(model_path=...).
                expected_inference_config=(
                    None if self.model_path is not None
                    else get_expected_inference_config_path(self._variant_name())
                ),
                seed=int(self.random_state),
                augmentations=tuple(self.augmentations or ()),
                yj_skew_threshold=self.yj_skew_threshold,
                quantile_collapse=self.quantile_collapse,
                bar_temperature=self.bar_temperature,
                bar_point_estimator=self.bar_point_estimator,
                discrete_y_snap_max_unique=self.discrete_y_snap_max_unique,
                memory_policy=self.memory_policy,
            )
            if network is not None:
                network.to(device)
                self._predictor = NoriPredictor(model=network, model_path=None, **common)
            else:
                self._predictor = NoriPredictor(model_path=self._checkpoint_path(), **common)
            self._tabtune_weights_key_ = self._weights_key()
        else:
            self._predictor.memory_policy = self.memory_policy
        self._predictor.context_cache_entries = self.large_context_cache_entries
        return self._predictor

    def invalidate_context_cache(self) -> None:
        """Forget context K/V bundles the predictor retained; required after a weight change."""
        predictor = self.__dict__.get("_predictor")
        if predictor is not None and getattr(predictor, "_context_cache", None) is not None:
            predictor._context_cache = None

    # ---------------------------------------------------------------- sklearn API

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    def fit(self, X, y):
        X = _densify(X)
        y = _as_target(y)
        if not getattr(self, "_tabtune_internal_fit_", False):
            self._tabtune_X_ = X
            self._tabtune_y_ = y
            stale = (
                self.__dict__.get("_predictor") is not None
                and getattr(self, "_tabtune_weights_key_", None) != self._weights_key()
            )
            if stale and getattr(self, "_tabtune_finetuned", False):
                logger.warning("[Nori] Parameters changed after fine-tuning; keeping the fine-tuned weights.")
            elif stale:
                self._predictor = None
        super().fit(X, y)
        self._get_predictor()  # load the weights now so that .model is available after fit
        return self

    def predict(self, X, **kwargs):
        return super().predict(_densify(X), **kwargs)

    def predict_quantiles(self, X, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
        """Quantiles of the predictive distribution, shape ``(n_samples, len(quantiles))``.

        Interpolated from the network's 999-level quantile bank (ensemble-averaged,
        without the Yeo-Johnson point member, exactly as upstream's
        ``predict(output_type="quantiles")``).
        """
        out = super().predict(_densify(X), output_type="quantiles", quantiles=[float(q) for q in quantiles])
        return np.asarray(out, dtype=np.float64).T

    def predict_interval(self, X, alpha: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Central ``1 - alpha`` prediction interval ``(lower, upper)`` from the quantile bank."""
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie in (0, 1).")
        band = self.predict_quantiles(X, quantiles=(float(alpha) / 2, 1.0 - float(alpha) / 2))
        return band[:, 0], band[:, 1]

    # ------------------------------------------------------------------ pickling

    def __getstate__(self):
        state = super().__getstate__() if hasattr(super(), "__getstate__") else dict(self.__dict__)
        state = dict(state)
        predictor = state.pop("_predictor", None)
        # The predictor holds the network plus refittable pipelines and context caches;
        # it is rebuilt lazily. Fine-tuned weights (and LoRA adapters) travel with it.
        if predictor is not None and getattr(self, "_tabtune_finetuned", False):
            reset_attention_scratch(predictor.model)
            state["_tabtune_network_"] = predictor.model
        state["_predictor"] = None
        state.pop("_tabtune_weights_key_", None)
        state["_tabtune_internal_fit_"] = False
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.__dict__.get("_tabtune_network_") is not None and hasattr(self, "X_train_"):
            self._get_predictor()


# ---------------------------------------------------------------- LoRA


class NoriLoRAAttention(MultiheadAttention):
    """``MultiheadAttention`` whose projection tensors carry trainable low-rank updates.

    Installed by swapping the class of an existing module (no constructor call).
    ``qkv_proj_weight`` / ``out_proj_weight`` stay registered, frozen, under their
    names, so the state-dict schema is unchanged; reading the attribute returns
    ``W + (B @ A) * alpha / r`` reshaped to ``W``'s shape, where ``W`` is viewed as a
    ``[prod(shape[:-1]), shape[-1]]`` matrix. ``B`` starts at zero.
    """

    def _lora_weight(self, name: str) -> torch.Tensor:
        base = self._parameters[name]
        lora_a = self._parameters.get(f"lora_A_{name}")
        lora_b = self._parameters.get(f"lora_B_{name}")
        if lora_a is None or lora_b is None:
            return base
        delta = (lora_b @ lora_a) * self._lora_scaling
        return base + delta.reshape(base.shape).to(base.dtype)

    @property
    def qkv_proj_weight(self) -> torch.Tensor:
        return self._lora_weight("qkv_proj_weight")

    @property
    def out_proj_weight(self) -> torch.Tensor:
        return self._lora_weight("out_proj_weight")


def inject_attention_lora(model: nn.Module, *, r: int, alpha: float) -> list[str]:
    """Give every Nori attention module weight-space LoRA adapters; returns their names."""
    adapted: list[str] = []
    if r <= 0:
        return adapted
    for name, module in model.named_modules():
        if type(module) is not MultiheadAttention or any(t in name.lower() for t in NORI_LORA_EXCLUDE):
            continue
        module.__class__ = NoriLoRAAttention
        module._lora_scaling = float(alpha) / float(r)
        for weight_name in NORI_ATTENTION_LORA_WEIGHTS:
            base = module._parameters[weight_name]
            base.requires_grad = False
            rows, cols = int(np.prod(base.shape[:-1])), int(base.shape[-1])
            lora_a = torch.empty(r, cols, device=base.device, dtype=base.dtype)
            nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
            lora_b = torch.zeros(rows, r, device=base.device, dtype=base.dtype)
            module.register_parameter(f"lora_A_{weight_name}", nn.Parameter(lora_a))
            module.register_parameter(f"lora_B_{weight_name}", nn.Parameter(lora_b))
        adapted.append(name)
    return adapted


def apply_lora(model: nn.Module, peft_config: dict[str, Any] | None) -> list[nn.Parameter]:
    """Inject LoRA when ``peft_config`` is given and return the parameters to optimise."""
    if peft_config is None:
        for name, parameter in model.named_parameters():
            # Nori 1.0 checkpoints keep classification heads (and possibly the masked-
            # feature decoder) that the regression forward never reads.
            parameter.requires_grad = not name.startswith(_UNUSED_BY_REGRESSION)
        # The two-phase encoder never reads its dense-path y encoder; upstream keeps it
        # frozen to preserve the checkpoint schema, and so does TabTune.
        if getattr(model, "two_phase_config", None) is not None:
            for parameter in model.reg_y_encoder.parameters():
                parameter.requires_grad = False
        return [p for p in model.parameters() if p.requires_grad]

    from tabtune.TuningManager.peft_utils import apply_tabular_lora

    for parameter in model.parameters():
        parameter.requires_grad = False
    apply_tabular_lora("Nori", model, peft_config=peft_config)
    if peft_config.get("attention_lora", True):
        inject_attention_lora(model, r=int(peft_config.get("r", 8)), alpha=float(peft_config.get("lora_alpha", 16)))
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[Nori] LoRA trainable params: %s / %s (%.2f%%)",
        f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


# ---------------------------------------------------------------- fine-tuning


def quantile_levels(model: nn.Module) -> torch.Tensor:
    """The pinball levels of the regression head (999 for every released checkpoint)."""
    levels = getattr(model, "regression_quantiles", None)
    if levels is None:
        count = int(getattr(model, "num_reg_quantiles", 1))
        levels = [(index + 1.0) / (count + 1.0) for index in range(count)]
    return torch.as_tensor([float(level) for level in levels], dtype=torch.float32)


def ensemble_views(estimator) -> list[np.ndarray]:
    """Every ensemble member's transformed training features, rows in training order.

    Runs the predictor's own per-member pipelines (outlier filtering, quantile /
    adaptive rebalancing, polynomial interactions, fingerprints, feature
    shuffling), fitted on the training rows with the member seeds inference uses.
    """
    predictor = estimator._get_predictor()
    x_train = np.asarray(estimator.X_train_, dtype=np.float32)
    y_norm = ((np.asarray(estimator.y_train_) - estimator.y_mean_) / estimator.y_std_).astype(np.float32)
    x_train, y_norm = predictor.validate_data(
        x_train, y_norm, reset=True, validate_separately=False, accept_sparse=False, dtype=None,
        ensure_all_finite=False,
    )
    x_base, x_probe, categorical_idx = predictor._prepare_inductive_features(x_train, x_train[:1])
    views = []
    for id_pipe, pipe in enumerate(predictor.preprocess_pipelines):
        x_view, x_query, cat_idx = x_base.copy(), x_probe.copy(), list(categorical_idx)
        for id_step, step in enumerate(pipe):
            seed = predictor.seeds[id_pipe * predictor.preprocess_num + predictor._seed_step_index(pipe, id_step)]
            x_view, x_query, cat_idx = predictor._fit_transform_step_inductive(
                step, x_view, x_query, cat_idx, seed, y_train=y_norm
            )
        views.append(np.ascontiguousarray(x_view, dtype=np.float32))
    if not views:
        raise RuntimeError("The Nori predictor has no ensemble members.")
    return views


def episode_loss(
    model: nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    device: torch.device,
    levels: torch.Tensor,
) -> torch.Tensor:
    """Pinball loss over the native quantile levels on one support/query episode."""
    rows = np.concatenate([support, query])
    table = torch.as_tensor(features[rows], dtype=torch.float32, device=device).unsqueeze(0)
    y_support = np.asarray(targets[support], dtype=np.float64)
    centre, scale = float(y_support.mean()), float(y_support.std())
    scale = scale if scale >= 1e-12 else 1.0
    y_context = torch.as_tensor((y_support - centre) / scale, dtype=torch.float32, device=device).unsqueeze(0)
    y_query = torch.as_tensor((np.asarray(targets[query]) - centre) / scale, dtype=torch.float32, device=device)
    output = model(x=table, y=y_context, eval_pos=len(support), task_type="reg")
    if isinstance(output, dict):
        output = output["reg_output"]
    output = output[0].float()
    levels = levels.to(device=output.device)
    error = y_query.unsqueeze(-1) - output
    return torch.maximum(levels * error, (levels - 1.0) * error).mean()


def finetune(
    estimator,
    *,
    task: str = "regression",
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted Nori estimator, in place.

    The outcome is kept on the estimator as ``finetune_report_``. When no epoch
    beats the pretrained weights on the validation split, the pretrained
    weights are kept.
    """
    if task != "regression":
        raise ValueError("Nori is a regression model; fine-tuning supports task='regression' only.")
    if estimator.__dict__.get("_predictor") is None or not hasattr(estimator, "X_train_"):
        raise RuntimeError("Fit the Nori estimator before fine-tuning it.")
    if getattr(estimator, "_multi_target_active_", False):
        raise ValueError("Nori fine-tuning supports one regression target.")

    config = EpisodicConfig.from_params(params, defaults=FINETUNE_DEFAULTS)
    device = estimator.device_
    model = estimator.model
    model.to(device)
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_, dtype=float)
    views = ensemble_views(estimator)
    targets = np.asarray(estimator.y_train_, dtype=np.float64)
    levels = quantile_levels(model)
    trainable = apply_lora(model, peft_config)
    y_scale = float(np.std(y_all)) or 1.0

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        features = views[int(rng.integers(len(views)))]
        return episode_loss(model, features, targets, support, query, device, levels)

    def _evaluate(context: np.ndarray, holdout: np.ndarray) -> float:
        estimator.invalidate_context_cache()
        with estimator._internal_refit():
            estimator.fit(_take_rows(X_all, context), y_all[context])
            prediction = np.asarray(estimator.predict(_take_rows(X_all, holdout)), dtype=float)
        return rmse(y_all[holdout], prediction) / y_scale

    try:
        report: FinetuneReport = run_episodic_finetune(
            name="Nori",
            module=model,
            trainable=trainable,
            config=config,
            n_rows=len(y_all),
            stratify=None,
            episode_loss=_episode_loss,
            evaluate=_evaluate,
            metric_name="rmse/std",
            device=device,
            lora=peft_config is not None,
        )
    finally:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        reset_attention_scratch(model)
        estimator.invalidate_context_cache()
        with estimator._internal_refit():
            estimator.fit(X_all, y_all)
    estimator.finetune_report_ = report
    estimator._tabtune_finetuned = True
    return estimator


__all__ = [
    "CHECKPOINTS",
    "DEFAULT_CHECKPOINT",
    "FINETUNE_DEFAULTS",
    "NORI_ATTENTION_LORA_WEIGHTS",
    "NORI_LORA_EXCLUDE",
    "NORI_LORA_TARGETS",
    "NoriLoRAAttention",
    "NoriTabTuneRegressor",
    "apply_lora",
    "ensemble_views",
    "episode_loss",
    "finetune",
    "inject_attention_lora",
    "quantile_levels",
    "reset_attention_scratch",
    "resolve_checkpoint_name",
]
