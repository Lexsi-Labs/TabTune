"""TabTune estimator, fine-tuning and LoRA for FirePFN.

The vendored tree is FirePFN 0.0.4 with the TabTune changes listed in ``PROVENANCE.md``;
TabTune's additions live here.

``FirePFN.forward(x, y, single_eval_pos)`` is the model's training entry point: x ``(T, B, H)``
preprocessed features, y the context labels, logits ``(T - n, B, n_out)`` for the query rows, with
gradients everywhere except the frozen Kumo-Tabular encoder (``kumo_frozen``). Fine-tuning drives
it under ``tabtune._internal.episodic_finetune``: each episode takes the fitted preprocessing
pipeline's training matrix, one ensemble member's class / feature shift, a stratified
support/query split, and upstream's objective -- cross-entropy with label smoothing 0.01 over the
10 output slots plus the linear-attention state-norm penalty -- optimised with upstream's AdamW
parameter groups (``firepfn.train.optim.make_optimizer``) and its per-mixer adaptive gradient
clipping (``clip_grad_norm_per_group`` + ``AdaptiveClipThreshold``). Validation refits the
estimator on the context rows and scores held-out rows through ``predict_proba``, so the full
ensemble is what gets selected.
"""

from __future__ import annotations

import contextvars
import logging
import math
import re
import threading
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from tabtune._internal.episodic_finetune import (
    EpisodicConfig,
    FinetuneReport,
    log_loss,
    run_episodic_finetune,
)

from .classifier import FirePFNClassifier
from .encoding import _OrdinalEncoder
from .loading import HF_REVISION, _read, _skip_init, default_model_path
from .model import FirePFN

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "LUHAI/FirePFN"
DEFAULT_FILENAME = "fire-pfn.ckpt"
DEFAULT_REVISION = HF_REVISION

# Projections of every backbone mixer (Hydra2 in/out, linear attention q/k/v/g/o, GatedDeltaNet
# q/k/v/g/o), the query/context projections, the cross-attention and the decoder MLP.
FIREPFN_LORA_TARGETS: tuple[str, ...] = (
    "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "g_proj",
    "query_proj", "context_proj", "decoder.0",
)
# The frozen Kumo-Tabular encoder and the label embedding (rows are class slots the ensemble
# shifts; LabelEmbedding is an nn.Linear subclass applied to one-hot labels); the low-dimensional
# SSM / DeltaNet / linear-attention gate projections that upstream keeps out of weight decay.
FIREPFN_LORA_EXCLUDE: tuple[str, ...] = (
    "table_encoder", "col_y_encoder", "dt_proj", "a_proj", "b_proj", "trap_proj", "decay_proj", "fc_d",
)

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 30,
    "episodes_per_step": 2,
    "support_size": None,
    "max_support_size": 2048,
    "query_size": 256,
    "weight_decay": 0.02,  # upstream's base AdamW weight decay
    "grad_clip": 1.0,      # cap of upstream's adaptive per-mixer clip threshold
}
# Upstream objective / optimiser settings (firepfn/train/configs.py STAGE1/STAGE2).
LABEL_SMOOTHING = 0.01
S_NORM_PENALTY_COEF = 0.01
S_NORM_PENALTY_MULT = 3.0
CROSS_ATTN_WEIGHT_DECAY = 0.2
LINATTN_QK_WEIGHT_DECAY = 0.2
CLIP_FLOOR, CLIP_EMA_DECAY, CLIP_EMA_MULT = 0.3, 0.98, 3.0

CUDA_REQUIRED_MESSAGE = (
    "FirePFN requires a CUDA GPU with triton for its SSM/DeltaNet layers (the released checkpoint "
    "uses both). On CPU, pass allow_cpu=True (e.g. model_params={'allow_cpu': True}) to run the "
    "slow pure-torch reference kernels instead, or set TABTUNE_FIREPFN_KERNELS=torch."
)

# --------------------------------------------------------------------------- weights

_CKPT_LOCK = threading.Lock()
_CKPT_CACHE: dict[str, tuple[dict, dict]] = {}  # path -> (config, CPU state_dict); one entry


def _read_checkpoint(path: str) -> tuple[dict, dict]:
    with _CKPT_LOCK:
        if path not in _CKPT_CACHE:
            config, state, _ = _read(path)
            _CKPT_CACHE.clear()
            _CKPT_CACHE[path] = (config, state)
        return _CKPT_CACHE[path]


def build_model(path: str | None = None, *, config: dict | None = None, device: str = "cpu",
                seed: int | None = 0) -> tuple[FirePFN, dict]:
    """A private FirePFN instance: the checkpoint at ``path`` (copied, never shared with other
    estimators, so fine-tuning one cannot change another), or a randomly initialised model from
    ``config`` (tests / tiny configs). Parameters keep upstream's optimiser tags
    (``_no_weight_decay`` ...): the state is copied into them rather than assigned."""
    if path is not None:
        ckpt_config, state = _read_checkpoint(path)
        with _skip_init():
            model = FirePFN.from_config(ckpt_config)
        model.load_state_dict(state, strict=True)
        for module in model.modules():
            if hasattr(module, "init_nonpersistent_buffers"):
                module.init_nonpersistent_buffers()
        resolved = FirePFN.resolve_config(ckpt_config)
    else:
        if config is None:
            raise ValueError("build_model needs a checkpoint path or a model config")
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            if seed is not None:
                torch.manual_seed(int(seed))
            model = FirePFN.from_config(config)
        resolved = FirePFN.resolve_config(config)
    return model.to(device).eval(), resolved


def mixer_kinds(model: nn.Module) -> set[str]:
    return {m.kind for m in model.modules() if hasattr(m, "kind") and hasattr(m, "output_projection")}


# Estimators fitted inside another one's fit (disjoint context members, ECOC/OvR base problems)
# reuse the outer estimator's network instead of loading a copy each.
_SHARED_MODEL: contextvars.ContextVar = contextvars.ContextVar("firepfn_shared_model", default=None)


# --------------------------------------------------------------------------- estimator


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


class FirePFNTabTuneClassifier(FirePFNClassifier):
    """``FirePFNClassifier`` with TabTune's conventions.

    Additions: ``tuning_strategy`` / ``task_type``; ``cache_dir`` / ``revision`` /
    ``local_files_only`` for the Hub download (pinned revision by default); ``allow_cpu`` to opt
    into the slow pure-torch kernels for the released (SSM/DeltaNet) checkpoint without CUDA;
    ``model_config`` to build a randomly initialised model instead of loading weights (tests).
    DataFrames with string / categorical columns are ordinal-encoded (upstream
    ``firepfn.encoding``). Each estimator owns its network (upstream shares one per process),
    fine-tuned weights survive refits and pickling, and ``.model`` raises AttributeError before
    fit.
    """

    # fit() always encodes the context once (build_context_cache) and predict_proba only encodes
    # the query rows; there is no parameter that switches it, so nothing for the Scale Engine
    # to enable.
    tabtune_context_cache = None

    def __init__(
        self,
        model_path: str | None = None,
        n_estimators: int = 2,
        max_features: int = 200,
        feature_selection: str = "f_classif_sub",
        softmax_temperature: float = 1.0,
        average_logits: bool = True,
        feature_shift: bool = True,
        row_shift: bool = True,
        many_class_strategy: str = "tree",
        many_class_kwargs: dict | None = None,
        max_context_rows: int | None = 100_000,
        context_sampling: str = "disjoint",
        precision: str = "bf16",
        device: str | None = None,
        random_state: int = 42,
        cache_dir: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        allow_cpu: bool = False,
        model_config: dict | None = None,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            model_path=model_path,
            n_estimators=n_estimators,
            max_features=max_features,
            feature_selection=feature_selection,
            softmax_temperature=softmax_temperature,
            average_logits=average_logits,
            feature_shift=feature_shift,
            row_shift=row_shift,
            many_class_strategy=many_class_strategy,
            many_class_kwargs=many_class_kwargs,
            max_context_rows=max_context_rows,
            context_sampling=context_sampling,
            precision=precision,
            device=device,
            random_state=random_state,
        )
        self.cache_dir = cache_dir
        self.revision = revision
        self.local_files_only = local_files_only
        self.allow_cpu = allow_cpu
        self.model_config = model_config
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    # -- network --------------------------------------------------------------------------

    @property
    def model(self) -> nn.Module:
        """The FirePFN network; AttributeError before the first fit."""
        network = getattr(self, "model_", None)
        if network is None:
            raise AttributeError("FirePFN loads its weights during fit; call fit() first.")
        return network

    def _resolve_device(self) -> str:
        return str(super()._resolve_device())

    def _load_model(self, device: str):
        shared = _SHARED_MODEL.get()
        if shared is not None:
            return shared
        model = getattr(self, "model_", None)
        if model is not None:  # loaded / fine-tuned weights are the ones to keep
            if next(model.parameters()).device != torch.device(device):
                model.to(device)
            return model, self.config_
        if self.model_config is not None and self.model_path is None:
            return build_model(config=self.model_config, device=device, seed=self.random_state)
        path = self.model_path
        if path is None:
            path = default_model_path(cache_dir=self.cache_dir, revision=self.revision,
                                      local_files_only=self.local_files_only)
        if str(device).startswith("cuda"):
            from .model.kernels import triton_available

            if triton_available():  # fla kernels otherwise re-autotune at every new size class
                from .model.fla_autotune import patch as _patch_fla

                _patch_fla()
        return build_model(str(path), device=device)

    def _check_kernels(self, model: nn.Module, device: str) -> None:
        from .model.kernels import kernel_mode

        if str(device).startswith("cuda") or self.allow_cpu or kernel_mode() == "torch":
            return
        heavy = mixer_kinds(model) & {"ssm", "deltanet"}
        if heavy:
            raise RuntimeError(CUDA_REQUIRED_MESSAGE + f" (layers: {sorted(heavy)}, device: {device})")

    # -- data -----------------------------------------------------------------------------

    def _encode(self, X, fit: bool) -> np.ndarray:
        X = _densify(X)
        if not isinstance(X, pd.DataFrame):
            return np.asarray(X, dtype=np.float32)
        X = X.copy()
        if fit:
            self._tabtune_cat_cols_ = X.select_dtypes(exclude="number").columns.tolist()
            self._tabtune_encoder_ = _OrdinalEncoder().fit(X[self._tabtune_cat_cols_]) if self._tabtune_cat_cols_ else None
        cols = getattr(self, "_tabtune_cat_cols_", [])
        if cols and self._tabtune_encoder_ is not None:
            X[cols] = self._tabtune_encoder_.transform(X[cols])
        return X.to_numpy(dtype=np.float32)

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    def fit(self, X, y):
        if not getattr(self, "_tabtune_internal_fit_", False) and _SHARED_MODEL.get() is None:
            self._tabtune_X_ = X
            self._tabtune_y_ = np.asarray(y).ravel()
        X_num = self._encode(X, fit=True)
        y = np.asarray(y).ravel()
        device = self._resolve_device()
        model, config = self._load_model(device)
        self._check_kernels(model, device)
        self.model_, self.config_ = model, config
        token = _SHARED_MODEL.set((model, config))
        try:
            super().fit(X_num, y)
        finally:
            _SHARED_MODEL.reset(token)
        return self

    def predict_proba(self, X):
        return super().predict_proba(self._encode(X, fit=False))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_tabtune_internal_fit_", None)
        return state


# --------------------------------------------------------------------------- fine-tuning


def apply_lora(model: nn.Module, peft_config: dict[str, Any] | None) -> list[nn.Parameter]:
    """Inject LoRA when ``peft_config`` is given and return the parameters to optimise
    (everything but the frozen Kumo encoder otherwise)."""
    encoder = {id(p) for p in model.table_encoder.parameters()} if getattr(model, "kumo_frozen", False) else set()
    if peft_config is None:
        for parameter in model.parameters():
            parameter.requires_grad = id(parameter) not in encoder
        return [p for p in model.parameters() if p.requires_grad]

    from tabtune.TuningManager.peft_utils import apply_tabular_lora

    for parameter in model.parameters():
        parameter.requires_grad = False
    apply_tabular_lora("FirePFN", model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info("[FirePFN] LoRA trainable params: %s / %s (%.2f%%)",
                f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total))
    return trainable


def param_groups(model: nn.Module, trainable: list[nn.Parameter], *, weight_decay: float,
                 cross_attn_wd: float = CROSS_ATTN_WEIGHT_DECAY,
                 linattn_qk_wd: float = LINATTN_QK_WEIGHT_DECAY) -> list[dict[str, Any]]:
    """Upstream ``make_optimizer`` grouping (by the parameters' tags) for the episodic driver:
    Hydra2 ``D``: no decay, 0.1x lr; ``_no_weight_decay``: no decay; linear-attention q/k:
    ``linattn_qk_wd``; cross-attention / linear-attention v (``_extra_weight_decay``):
    ``cross_attn_wd``; the rest: ``weight_decay``."""
    wanted = {id(p) for p in trainable}
    decay, no_decay, d_slow, extra, qk = [], [], [], [], []
    for name, p in model.named_parameters():
        if id(p) not in wanted:
            continue
        if name.endswith(".D") and p.dim() == 1:
            d_slow.append(p)
        elif getattr(p, "_no_weight_decay", False):
            no_decay.append(p)
        elif getattr(p, "_qk_weight_decay", False):
            qk.append(p)
        elif getattr(p, "_extra_weight_decay", False):
            extra.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
        {"params": d_slow, "weight_decay": 0.0, "lr_scale": 0.1},
        {"params": extra, "weight_decay": float(cross_attn_wd)},
        {"params": qk, "weight_decay": float(linattn_qk_wd)},
    ]
    return [g for g in groups if g["params"]]


_MIXER_PARAM_RE = re.compile(r"\.mixer\.(ssm|attn|deltanet)\.")


class AdaptiveGroupClipper:
    """Upstream's ``clip_grad_norm_per_group`` with an ``AdaptiveClipThreshold``: each backbone
    mixer kind (ssm / attn / deltanet) and the rest ("trunk") are clipped separately at
    ``min(cap, max(floor, mult * EMA of accepted pre-clip norms))``. A non-finite norm drops the
    step's gradients (upstream skips the optimiser step)."""

    def __init__(self, model: nn.Module, trainable: list[nn.Parameter], cap: float,
                 floor: float = CLIP_FLOOR, decay: float = CLIP_EMA_DECAY, mult: float = CLIP_EMA_MULT):
        wanted = {id(p) for p in trainable}
        self.groups: dict[str, list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if id(p) in wanted:
                m = _MIXER_PARAM_RE.search(name)
                self.groups.setdefault(m.group(1) if m else "trunk", []).append(p)
        self.cap, self.floor, self.decay, self.mult = float(cap), float(floor), float(decay), float(mult)
        self.ema: float | None = None
        self.skipped = 0

    def threshold(self) -> float:
        value = self.floor if self.ema is None else max(self.floor, self.ema * self.mult)
        return min(value, self.cap)

    def __call__(self) -> None:
        limit = self.threshold()
        norms = []
        for params in self.groups.values():
            with_grad = [p for p in params if p.grad is not None]
            if with_grad:
                norms.append(float(nn.utils.clip_grad_norm_(with_grad, limit)))
        grad_norm = max(norms) if norms else 0.0
        if not math.isfinite(grad_norm):
            self.skipped += 1
            for params in self.groups.values():
                for p in params:
                    p.grad = None
            return
        self.ema = grad_norm if self.ema is None else self.decay * self.ema + (1 - self.decay) * grad_norm


def s_norm_penalty(model: nn.Module, mult: float = S_NORM_PENALTY_MULT):
    """Upstream ``s_norm_penalty``: linear-attention context-matrix norms above ``mult`` x their
    median across layers (None with fewer than two linear-attention layers)."""
    from .model.linear_attention import RowLinearAttentionBranch

    s = [m._last_s_norm for m in model.modules()
         if isinstance(m, RowLinearAttentionBranch) and m._last_s_norm is not None]
    if len(s) < 2:
        return None
    threshold = torch.stack([v.detach() for v in s]).median() * mult
    return torch.stack([torch.relu(v / threshold - 1.0) ** 2 for v in s]).mean()


def episode_loss(model: nn.Module, features: np.ndarray, labels: np.ndarray, member, n_classes: int,
                 support: np.ndarray, query: np.ndarray, device) -> torch.Tensor:
    """Upstream's training objective on one support/query split, seen through one ensemble
    member (circular class shift and feature shift, as ``apply_ensemble_member``)."""
    class_shift, feature_shift, _ = (int(v) for v in member)
    rows = np.concatenate([support, query])
    x = torch.as_tensor(features[rows], dtype=torch.float32, device=device)
    if feature_shift:
        x = torch.cat([x[:, feature_shift:], x[:, :feature_shift]], dim=-1)
    y = torch.as_tensor((labels[rows] + class_shift) % n_classes, dtype=torch.float32, device=device)
    n = len(support)
    for m in model.modules():  # stale norms from an inference pass must not enter the penalty
        if hasattr(m, "_last_s_norm"):
            m._last_s_norm = None
    logits = model(x.unsqueeze(1), y.unsqueeze(1), n)[:, 0].float()      # (Q, n_out)
    loss = nn.functional.cross_entropy(logits, y[n:].long(), label_smoothing=LABEL_SMOOTHING)
    penalty = s_norm_penalty(model)
    if penalty is not None:
        loss = loss + S_NORM_PENALTY_COEF * penalty
    return loss


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


def finetune(estimator: FirePFNTabTuneClassifier, *, task: str = "classification",
             params: dict[str, Any] | None = None, peft_config: dict[str, Any] | None = None):
    """Validated episodic fine-tuning of a fitted FirePFN estimator, in place.

    The outcome is kept on the estimator as ``finetune_report_``. When no epoch beats the
    pretrained weights on the validation split, the pretrained weights are kept.
    """
    if task != "classification":
        raise ValueError("FirePFN is classification-only (the release has no regression head).")
    if getattr(estimator, "model_", None) is None:
        raise RuntimeError("Fit the FirePFN estimator before fine-tuning it.")
    model = estimator.model
    n_out = int(model.decoder[-1].out_features)
    if int(estimator.n_classes_) > n_out:
        raise ValueError(
            f"FirePFN fine-tuning supports up to {n_out} classes (the native head width); got "
            f"{estimator.n_classes_}. Inference handles more through its class tree / ECOC, so "
            "use tuning_strategy='inference'.")
    if getattr(estimator, "members_", None) or estimator.state_ is None:
        raise ValueError(
            "FirePFN fine-tuning needs one shared context (training rows <= max_context_rows); "
            "set max_context_rows=None or a larger value.")

    params = dict(params or {})
    config = EpisodicConfig.from_params(params, defaults=FINETUNE_DEFAULTS)
    device = torch.device(estimator.device_)
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    codes = np.asarray(estimator.label_encoder_.transform(y_all), dtype=np.int64)
    all_classes = np.asarray(estimator.classes_)
    n_classes = int(estimator.n_classes_)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        features = np.asarray(estimator.pipeline_.transform(estimator._encode(X_all, fit=False)), dtype=np.float32)
    members = list(estimator.state_["configs"])
    trainable = apply_lora(model, peft_config)
    groups = None
    if peft_config is None:
        groups = param_groups(model, trainable, weight_decay=config.weight_decay,
                              cross_attn_wd=params.get("cross_attn_weight_decay", CROSS_ATTN_WEIGHT_DECAY),
                              linattn_qk_wd=params.get("linattn_qk_weight_decay", LINATTN_QK_WEIGHT_DECAY))
    clipper = AdaptiveGroupClipper(model, trainable, cap=float(config.grad_clip or 1.0)) if config.grad_clip else None

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        member = members[int(rng.integers(len(members)))]
        return episode_loss(model, features, codes, member, n_classes, support, query, device)

    def _evaluate(context: np.ndarray, holdout: np.ndarray) -> float:
        with estimator._internal_refit():
            estimator.fit(_take_rows(X_all, context), y_all[context])
            proba = np.asarray(estimator.predict_proba(_take_rows(X_all, holdout)), dtype=np.float64)
            proba = _align_proba(proba, np.asarray(estimator.classes_), all_classes)
            return log_loss(codes[holdout], proba)

    try:
        report: FinetuneReport = run_episodic_finetune(
            name="FirePFN",
            module=model,
            trainable=trainable,
            config=config,
            n_rows=len(y_all),
            stratify=codes,
            episode_loss=_episode_loss,
            evaluate=_evaluate,
            metric_name="logloss",
            device=device,
            lora=peft_config is not None,
            param_groups=groups,
            clip_gradients=clipper,
        )
    finally:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        with estimator._internal_refit():
            estimator.fit(X_all, y_all)
    estimator.finetune_report_ = report
    estimator._tabtune_finetuned = True
    return estimator


__all__ = [
    "CUDA_REQUIRED_MESSAGE",
    "DEFAULT_FILENAME",
    "DEFAULT_REPO_ID",
    "DEFAULT_REVISION",
    "FINETUNE_DEFAULTS",
    "FIREPFN_LORA_EXCLUDE",
    "FIREPFN_LORA_TARGETS",
    "AdaptiveGroupClipper",
    "FirePFNTabTuneClassifier",
    "apply_lora",
    "build_model",
    "episode_loss",
    "finetune",
    "param_groups",
]
