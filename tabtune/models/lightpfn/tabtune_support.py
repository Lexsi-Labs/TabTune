"""TabTune estimators, fine-tuning and LoRA for LightPFN 2.

The vendored tree (``_lightpfn``) is the inference part of LightPFN 2.0.2 as
published, with its absolute ``lightpfn.`` imports rewritten to this package.
TabTune's additions live here.

Weights. Each TabTune estimator owns one trainable, unfolded network
(``network_``, exposed as ``.model``). Upstream accepts a user-supplied source
network (its ``model=`` option) and builds its own inference copies from it
(``shared_inference_nets``: an eval copy, folded for speed when ``fold``
applies), keyed by the source's parameter versions. The estimators hand
``network_`` to that mechanism, so every in-place update of the weights - an
optimiser step, a restored snapshot - makes the next ``fit`` rebuild the
inference copies, and the predictions always come from the current weights.
A network carrying LoRA adapters is handed over as a merged plain copy
(``W + B A * alpha / r``), because upstream's folding rewrites ``weight``
tensors in place.

Fine-tuning. LightPFN 2 ships supervised training forwards next to the
inference path: ``forward_train_logits`` (classification) and
``forward_train_quantiles`` (regression), the one-pass forwards of upstream's
``train.py``. ``finetune`` drives them under
``tabtune._internal.episodic_finetune``: each episode takes one estimator
member's view of the training table (robust IQR feature view, categorical code
bijection, feature permutation, a random label-slot permutation and, for
regression, the member's target transform), a stratified support/query split,
and upstream's own objective - cross-entropy over the class slots, or the mean
pinball loss over the 999 quantile levels of the regression head on targets
normalised by the support rows. Validation refits the estimator on the context
rows and scores the held-out rows through ``predict_proba`` / ``predict``, so
the whole ensemble is what gets selected.
"""

from __future__ import annotations

import copy
import json
import logging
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
    log_loss,
    rmse,
    run_episodic_finetune,
)

from ._lightpfn.checkpoint import load_model, load_pretrained
from ._lightpfn.device import kind, resolve_device
from ._lightpfn.model.regression import pinball_loss
from ._lightpfn.precision import _source_signature
from ._lightpfn.regressor import LightPFNRegressor
from ._lightpfn.sklearn import HIER_MAX_CLASSES, LightPFNClassifier
from ._lightpfn.views import MAX_FEATURES, WIDE_FEATURE_CAP

logger = logging.getLogger(__name__)

_PIN = json.loads((Path(__file__).parent / "_lightpfn" / "pretrained.json").read_text(encoding="utf-8"))
DEFAULT_REPO_ID: str = _PIN["repo_id"]
DEFAULT_REVISION: str = _PIN["revision"]

# Attention projections (query, key/value, output) and feed-forward layers of
# every transformer block (column, row, refinement and ICL stages), and the
# retrieval decoder's query/key projections. The regression head's MLP
# (``reg.head.net``) is the regressor's output layer.
LIGHTPFN_LORA_TARGETS: tuple[str, ...] = (
    "attn.q", "attn.kv", "attn.out", "mlp.fc1", "mlp.fc2", "decoder.q", "decoder.k", "head.net",
)
# The block projections are also read as tensors (rotary bmm weights,
# ``F.linear(x, q.weight)``, the fused Triton and eager kernels), so their
# adapters must live in ``weight``.
LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES: tuple[str, ...] = ("attn.q", "attn.kv", "attn.out", "mlp.fc1", "mlp.fc2")
# Softmax-scaling MLPs gate attention logits by context length; the regression
# label projections and the cell/categorical embedders encode the inputs.
LIGHTPFN_LORA_EXCLUDE: tuple[str, ...] = ("scaling", "label", "cells.", "cat_stats")

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 30,
    "episodes_per_step": 2,
    "support_size": None,
    "max_support_size": 1024,
    "query_size": 256,
}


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


def _has_lora(network: nn.Module) -> bool:
    from tabtune.TuningManager.peft_utils import LoRALinear

    return any(isinstance(m, LoRALinear) for m in network.modules())


def merged_copy(network: nn.Module) -> nn.Module:
    """A plain copy of ``network`` with every LoRA adapter folded into its base weight."""
    from tabtune.TuningManager.peft_utils import LoRALinear

    with torch.inference_mode(False), torch.no_grad():
        merged = copy.deepcopy(network)

        def walk(parent: nn.Module) -> None:
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    base = child.base
                    if child.r > 0 and child.lora_A is not None and child.lora_B is not None:
                        delta = (child.lora_B.weight @ child.lora_A.weight) * child.scaling
                        base.weight.add_(delta.to(base.weight.dtype))
                    setattr(parent, name, base)
                else:
                    walk(child)

        walk(merged)
        for parameter in merged.parameters():
            parameter.requires_grad_(False)
    return merged.eval()


class _TabTuneMixin:
    """Owns the trainable network, keeps it across refits and pickles, and exposes it as ``.model``."""

    _TASK = "classifier"
    _FITTED_ATTR = "net_"
    # Read by upstream's backend initialisation; TabTune passes weights through
    # ``model_path`` and hands upstream the loaded network instead.
    checkpoint = None

    @property
    def model(self) -> nn.Module:
        """The trainable LightPFN network; AttributeError before the first fit."""
        if self.__dict__.get("_tabtune_upstream_view_", False):
            # Upstream's _initialize_backend reads ``self.model`` as its source network.
            return self.__dict__.get("_tabtune_source_")
        network = self.__dict__.get("network_")
        if network is None:
            raise AttributeError("LightPFN loads its weights during fit; call fit() first.")
        return network

    def _weights_key(self, torch_device: str) -> tuple:
        return (str(self.model_path) if self.model_path is not None else None, self.repo_id,
                self.revision, self.cache_dir, self.local_files_only, self.allow_auto_download, torch_device)

    def _load_network(self, torch_device: str) -> nn.Module:
        # Outside inference mode: upstream's fit runs under torch.inference_mode(),
        # whose tensors could never be trained.
        with torch.inference_mode(False):
            if self.model_path is not None:
                network = load_model(self.model_path, device=torch_device)
            else:
                network = load_pretrained(
                    task=self._TASK, repo_id=self.repo_id, revision=self.revision, device=torch_device,
                    cache_dir=self.cache_dir,
                    local_files_only=bool(self.local_files_only) or not self.allow_auto_download,
                )
        if (network.reg is None) != (self._TASK == "classifier"):
            raise ValueError(
                f"The LightPFN checkpoint has a {'classification' if network.reg is None else 'quantile'} head; "
                f"the {type(self).__name__} needs the {self._TASK} weights."
            )
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        return network.eval()

    def _inference_source(self, network: nn.Module) -> nn.Module:
        if not _has_lora(network):
            return network
        signature = _source_signature(network)
        cached = self.__dict__.get("_tabtune_merged_")
        if cached is not None and signature is not None and cached[0] == signature:
            return cached[1]
        merged = merged_copy(network)
        self._tabtune_merged_ = (signature, merged)
        return merged

    def _initialize_backend(self):
        device = resolve_device(self.device)
        torch_device = "cpu" if kind(device) == "vulkan" else device
        network = self.__dict__.get("network_")
        keep = network is not None and (
            getattr(self, "_tabtune_finetuned", False) or getattr(self, "_tabtune_internal_fit_", False)
        )
        key = self._weights_key(torch_device)
        if not keep and (network is None or self.__dict__.get("_tabtune_weights_key_") != key):
            network = self._load_network(torch_device)
            self.network_ = network
            self._tabtune_weights_key_ = key
        elif network is not None and next(network.parameters()).device != torch.device(torch_device):
            with torch.inference_mode(False):
                network.to(torch_device)
        self._tabtune_source_ = self._inference_source(network)
        self._tabtune_upstream_view_ = True
        try:
            super()._initialize_backend()
        finally:
            self._tabtune_upstream_view_ = False

    def to(self, device):
        """Move the network (and, once fitted, the fitted contexts) to ``device``; return self.

        Before the first fit this is a no-op: the constructor's ``device``
        decides where the weights load (the pipeline calls ``to`` before ``fit``).
        """
        network = self.__dict__.get("network_")
        if network is not None:
            with torch.inference_mode(False):
                network.to(resolve_device(str(device)))
        if self.__dict__.get(self._FITTED_ATTR) is None:
            return self
        return super().to(device)

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    def _remember(self, X, y) -> None:
        if not getattr(self, "_tabtune_internal_fit_", False):
            self._tabtune_X_ = X
            self._tabtune_y_ = y

    def tabtune_reset(self) -> None:
        """Drop the network so that the next fit starts again from the checkpoint."""
        for name in ("network_", "_tabtune_source_", "_tabtune_merged_", "_tabtune_weights_key_"):
            self.__dict__.pop(name, None)
        self._tabtune_finetuned = False

    def __getstate__(self):
        state = super().__getstate__()
        state = dict(state)
        # Rebuilt from network_ at the next fit; the fitted inference copies
        # (model_, net_ and the encoded contexts) are pickled by upstream.
        for name in ("_tabtune_source_", "_tabtune_merged_", "_tabtune_upstream_view_"):
            state.pop(name, None)
        return state


class LightPFNTabTuneClassifier(_TabTuneMixin, LightPFNClassifier):
    """``LightPFNClassifier`` with TabTune's constructor conventions.

    Upstream's parameters keep their names and defaults, except that weights
    come from ``model_path`` (a local ``model.safetensors`` + ``config.json``
    directory or file) or the pinned Hugging Face revision, and
    ``allow_auto_download=False`` forbids downloads. Adds ``tuning_strategy``
    and ``task_type``.
    """

    _TASK = "classifier"
    seed = None  # upstream's keyword-only alias of random_state

    def __init__(
        self,
        device: str | torch.device | None = "auto",
        n_estimators: int = 8,
        max_context: int | str | None = "auto",
        random_state: int | None = 0,
        cache_context: bool = True,
        multiclass: str = "decomp",
        *,
        max_features: int | None = MAX_FEATURES,
        model_path: str | Path | None = None,
        allow_auto_download: bool = True,
        precision: str = "auto",
        n_threads: int | None = None,
        chunk_rows: int = 2048,
        chunk_cells: int | str | None = "auto",
        batch_cells: int | str = "auto",
        fold: bool = True,
        repo_id: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        self.device = device
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.random_state = random_state
        self.cache_context = cache_context
        self.multiclass = multiclass
        self.max_features = max_features
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.precision = precision
        self.n_threads = n_threads
        self.chunk_rows = chunk_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.fold = fold
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y, cat="auto"):
        X = _densify(X)
        y = np.asarray(y).ravel()
        self._remember(X, y)
        return super().fit(X, y, cat=cat)

    def predict_proba(self, X):
        return super().predict_proba(_densify(X))

    def predict(self, X):
        return super().predict(_densify(X))


class LightPFNTabTuneRegressor(_TabTuneMixin, LightPFNRegressor):
    """``LightPFNRegressor`` with TabTune's constructor conventions.

    ``predict`` is upstream's point prediction (the mean integrated over the
    999 predicted quantiles); ``predict_quantiles(X, quantiles=None)`` returns
    the 999 levels 0.001..0.999 or interpolates the requested levels.
    """

    _TASK = "regressor"
    _FITTED_ATTR = "regressor_"

    def __init__(
        self,
        device: str | torch.device | None = "auto",
        n_estimators: int = 8,
        max_context: int | str | None = "auto",
        random_state: int | None = 0,
        cache_context: bool = True,
        *,
        max_features: int | None = MAX_FEATURES,
        model_path: str | Path | None = None,
        allow_auto_download: bool = True,
        precision: str = "auto",
        n_threads: int | None = None,
        query_rows: int = 4096,
        chunk_cells: int | str | None = "auto",
        batch_cells: int | str = "auto",
        fold: bool | str = "auto",
        log_skew: float | None = 1.0,
        repo_id: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        self.device = device
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.random_state = random_state
        self.cache_context = cache_context
        self.max_features = max_features
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.precision = precision
        self.n_threads = n_threads
        self.query_rows = query_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.fold = fold
        self.log_skew = log_skew
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y, cat="auto"):
        X = _densify(X)
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = np.asarray(y, dtype=float).ravel()
        self._remember(X, y)
        return super().fit(X, y, cat=cat)

    def predict(self, X):
        return super().predict(_densify(X))

    def predict_quantiles(self, X, quantiles=None):
        return super().predict_quantiles(_densify(X), quantiles=quantiles)


# ---------------------------------------------------------------- fine-tuning


def apply_lora(model: nn.Module, peft_config: dict[str, Any] | None) -> list[nn.Parameter]:
    """Inject LoRA when ``peft_config`` is given and return the parameters to optimise."""
    if peft_config is None:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return list(model.parameters())

    from tabtune.TuningManager.peft_utils import apply_tabular_lora

    for parameter in model.parameters():
        parameter.requires_grad = False
    apply_tabular_lora("LightPFN", model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[LightPFN] LoRA trainable params: %s / %s (%.2f%%)",
        f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


class EpisodeSource:
    """The fitted estimator's member views of its training table, for training episodes.

    ``X`` holds the training rows as the network reads them (fit-time category
    codes and integer origins, infinite as missing, the screened columns).
    ``view(member, rows, rng)`` applies that member's robust feature view and
    categorical code bijection, then a fresh feature permutation (a random
    subset of ``WIDE_FEATURE_CAP`` columns on wider tables, as upstream's
    hybrid wide-table members), and returns the categorical mask of the
    selected columns.
    """

    def __init__(self, estimator, X_all, task: str):
        self.task = task
        if task == "classification":
            if getattr(estimator, "hier_", None) is not None:
                raise RuntimeError("hierarchical (more than 10 classes) LightPFN fits have no member views")
            engine = estimator
            X = estimator._encode_query(X_all)
            cols = getattr(estimator, "_active_cols_", None)
            if cols is not None:
                X = X[:, cols]
            self.cat = getattr(estimator, "_active_cat_", None)
            self.n_members = int(estimator.n_estimators)
            self.label_slots = int(estimator.net_.cfg.label_slots)
            self.transforms = ("id",) * self.n_members
        else:
            engine = estimator.regressor_
            X = engine._validate_x(X_all)
            cat = np.asarray(engine.cat_, dtype=bool)
            self.cat = cat if cat.any() else None
            self.n_members = int(engine._members)
            self.label_slots = 0
            self.transforms = tuple(engine.transforms_)
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.iqr = engine._view_obj()
        self.cat_perm = engine._cat_perm_obj()
        views = getattr(engine, "_member_views", None)
        self.member_views = np.zeros(self.n_members, bool) if views is None else np.asarray(views, bool)

    def view(self, member: int, rows: np.ndarray, rng: np.random.Generator):
        X = self.X[rows]
        if member < len(self.member_views) and self.member_views[member]:
            X = self.iqr.transform_np(X)
        X = self.cat_perm.transform_np(X, member)
        m = X.shape[1]
        feats = rng.permutation(m)
        if m > WIDE_FEATURE_CAP:
            feats = feats[:WIDE_FEATURE_CAP]
        cat = None if self.cat is None else self.cat[feats]
        return np.ascontiguousarray(X[:, feats]), cat

    def targets(self, member: int, y: np.ndarray) -> np.ndarray:
        mode = self.transforms[member % len(self.transforms)]
        if mode in ("log", "nlog"):
            y = np.log(y)
        return -y if mode in ("flip", "nlog") else y


def episode_loss(
    model: nn.Module,
    X: np.ndarray,
    y_support: np.ndarray,
    y_query: np.ndarray,
    task: str,
    device: torch.device | str,
    *,
    cat: np.ndarray | None = None,
    n_classes: int | None = None,
    slots: np.ndarray | None = None,
    anchor_k: int | None = None,
) -> torch.Tensor:
    """Upstream's training objective on one episode: ``X`` holds the support rows, then the query rows.

    Classification: cross-entropy of ``forward_train_logits`` over the class
    slots (label slots permuted by ``slots``). Regression: mean pinball loss of
    ``forward_train_quantiles`` over the 999 levels, on query targets
    normalised with the support rows' mean and standard deviation.
    """
    table = torch.as_tensor(X, dtype=torch.float32, device=device).unsqueeze(0)
    kwargs: dict[str, Any] = {}
    if cat is not None and np.any(cat):
        kwargs["cat"] = torch.as_tensor(np.asarray(cat, dtype=bool), device=device).unsqueeze(0)
    if anchor_k is not None:
        kwargs["anchor_k"] = int(anchor_k)
    if task == "classification":
        ys = torch.as_tensor(np.asarray(y_support, dtype=np.int64), device=device).unsqueeze(0)
        yq = torch.as_tensor(np.asarray(y_query, dtype=np.int64), device=device)
        if slots is not None:
            kwargs["slots"] = torch.as_tensor(np.asarray(slots, dtype=np.int64), device=device).unsqueeze(0)
        logits = model.forward_train_logits(table, ys, n_classes=n_classes, **kwargs).float()
        return nn.functional.cross_entropy(logits[0], yq)
    ys = torch.as_tensor(np.asarray(y_support, dtype=np.float64), device=device).unsqueeze(0)
    yq = torch.as_tensor(np.asarray(y_query, dtype=np.float64), device=device).unsqueeze(0)
    q, mean, scale = model.forward_train_quantiles(table, ys, **kwargs)
    target = ((yq - mean[:, None]) / scale[:, None]).float()
    return pinball_loss(q, target, reduction="mean")


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


def finetune(
    estimator,
    *,
    task: str,
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted LightPFN estimator, in place.

    The outcome is kept on the estimator as ``finetune_report_``. When no epoch
    beats the pretrained weights on the validation split, the pretrained
    weights are kept.
    """
    if estimator.__dict__.get("network_") is None or not hasattr(estimator, "_tabtune_X_"):
        raise RuntimeError("Fit the LightPFN estimator before fine-tuning it.")
    model = estimator.model
    if task == "classification" and len(estimator.classes_) > HIER_MAX_CLASSES:
        raise ValueError(
            f"LightPFN fine-tuning supports up to {HIER_MAX_CLASSES} classes (the classes one native "
            f"prediction holds); got {len(estimator.classes_)}. Inference handles more through class "
            "hierarchies, so use tuning_strategy='inference'."
        )

    config = EpisodicConfig.from_params(params, defaults=FINETUNE_DEFAULTS)
    device = torch.device("cpu" if kind(estimator.device_) == "vulkan" else estimator.device_)
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    source = EpisodeSource(estimator, X_all, task)

    if task == "classification":
        all_classes = np.asarray(estimator.classes_)
        codes = np.searchsorted(all_classes, y_all).astype(np.int64)
        n_classes = len(all_classes)
        stratify = codes
        anchor_k = estimator._anchor_k(estimator.net_, n_classes)
    else:
        y_values = y_all.astype(float)
        y_scale = float(np.std(y_values)) or 1.0
        stratify = None
        engine = estimator.regressor_
        anchor_k = engine._anchor_k(engine.model, min(len(y_values), int(config.max_support_size)))

    trainable = apply_lora(model, peft_config)

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        member = int(rng.integers(source.n_members))
        X, cat = source.view(member, np.concatenate([support, query]), rng)
        if task == "classification":
            slots = rng.permutation(source.label_slots)
            return episode_loss(model, X, codes[support], codes[query], task, device, cat=cat,
                                n_classes=n_classes, slots=slots, anchor_k=anchor_k)
        y_s, y_q = source.targets(member, y_values[support]), source.targets(member, y_values[query])
        return episode_loss(model, X, y_s, y_q, task, device, cat=cat, anchor_k=anchor_k)

    def _evaluate(context: np.ndarray, holdout: np.ndarray) -> float:
        with estimator._internal_refit():
            estimator.fit(_take_rows(X_all, context), y_all[context])
            if task == "classification":
                proba = np.asarray(estimator.predict_proba(_take_rows(X_all, holdout)), dtype=np.float64)
                proba = _align_proba(proba, np.asarray(estimator.classes_), all_classes)
                return log_loss(codes[holdout], proba)
            prediction = np.asarray(estimator.predict(_take_rows(X_all, holdout)), dtype=float)
            return rmse(y_values[holdout], prediction) / y_scale

    try:
        report: FinetuneReport = run_episodic_finetune(
            name="LightPFN",
            module=model,
            trainable=trainable,
            config=config,
            n_rows=len(y_all),
            stratify=stratify,
            episode_loss=_episode_loss,
            evaluate=_evaluate,
            metric_name="logloss" if task == "classification" else "rmse/std",
            device=device,
            lora=peft_config is not None,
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
    "DEFAULT_REPO_ID",
    "DEFAULT_REVISION",
    "EpisodeSource",
    "FINETUNE_DEFAULTS",
    "LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES",
    "LIGHTPFN_LORA_EXCLUDE",
    "LIGHTPFN_LORA_TARGETS",
    "LightPFNTabTuneClassifier",
    "LightPFNTabTuneRegressor",
    "apply_lora",
    "episode_loss",
    "finetune",
    "merged_copy",
]
