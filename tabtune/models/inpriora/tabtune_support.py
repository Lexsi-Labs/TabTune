"""TabTune estimators, fine-tuning and LoRA for Ant Group's Inpriora.

The vendored tree is the ``inpriora`` package as published (its imports were
already package-relative). TabTune's additions live here.

Upstream ships inference only: the estimators call ``InprioraModel.forward``
under ``torch.inference_mode()`` through ``InferenceRunner``, but the module
itself is an ordinary differentiable network (no ``no_grad`` inside it apart
from a parameter-free Fourier summary). Fine-tuning therefore calls
``InprioraModel.forward`` directly, in train mode with gradients, under
``tabtune._internal.episodic_finetune``. Each episode takes one fitted ensemble
view (normalisation, feature permutation, class shift or regression target
transform), a stratified support/query split of the training part, recomputes
the per-cell rank channel against the support rows (as inference ranks against
the context), and applies the model's own objective: cross-entropy over the
class slots, or the negative log-likelihood of the regressor's bucket
distribution (bar distribution with half-normal tails) on its native grid.
Validation refits the estimator on the context rows and scores the held-out
rows through ``predict_proba`` / ``predict``, so the full ensemble is what gets
selected.
"""

from __future__ import annotations

import copy
import logging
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
    log_loss,
    rmse,
    run_episodic_finetune,
)

from .core.distribution import _half_normal
from .estimators.classifier import InprioraClassifier
from .estimators.loading import load_model
from .estimators.regressor import InprioraRegressor
from .features.rank import RankReference

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "ai-for-data/inpriora"
#: Commit of ``ai-for-data/inpriora`` on the Hugging Face Hub that TabTune was
#: verified against (classifier and regressor ``model.safetensors``).
INPRIORA_REVISION = "8c41fb1a17dc775cf5c2d76bbe91097d55a040c9"

# Packed self-attention ``qkv`` and its output projection in the column,
# row and refinement stages; the role-separated ICL layer's shared ``kv`` and
# per-role query / output projections; every SwiGLU feed-forward.
INPRIORA_LORA_TARGETS: tuple[str, ...] = (
    "attention.qkv",
    "attention.out",
    "kv",
    "context_q",
    "query_q",
    "context_out",
    "query_out",
    "feed_forward.expand",
    "feed_forward.contract",
)
# ``MultiHeadAttention._project`` slices ``qkv.weight`` and applies it with
# ``F.linear`` for cross-attention; its adapter must live in ``weight``.
INPRIORA_FUNCTIONAL_WEIGHT_LEAVES: tuple[str, ...] = ("qkv",)
# ``label_embedding`` rows are class slots (permuted by the ensemble's class
# shift) or the target embedding; ``query_mlp`` is the bounded query-scaling
# gate; ``fusion_gate`` is a tanh gate read through ``F.linear``; the head's
# output rows are class slots / regression buckets.
INPRIORA_LORA_EXCLUDE: tuple[str, ...] = ("label_embedding", "query_mlp", "fusion_gate", "head")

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


class _TabTuneMixin:
    """Pinned weights, ``cache_dir``, seed alias, fine-tuned weights kept across refits."""

    @property
    def model(self) -> nn.Module:
        """The Inpriora network; AttributeError before the first fit."""
        network = getattr(self, "model_", None)
        if network is None:
            raise AttributeError("Inpriora loads its weights during fit; call fit() first.")
        return network

    def _load_model(self, kind: str | None = None) -> None:
        # fit() reloads the checkpoint every time. After fine-tuning, or while
        # validation refits the context, the weights in memory are the ones to keep.
        if getattr(self, "model_", None) is not None and (
            getattr(self, "_tabtune_finetuned", False) or getattr(self, "_tabtune_internal_fit_", False)
        ):
            return
        kind = kind or self._model_kind
        if self.device_.type == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
            self._resolve_device()
        self.model_, self.model_config_, self.model_paths_ = load_model(
            model_path=self.model_path,
            repo_id=self.repo_id,
            revision=self.revision,
            kind=kind,
            device=str(self.device_),
            offline=self.offline,
            cache_dir=self.cache_dir,
        )
        self._tabtune_private_model_ = False

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    @contextmanager
    def _seed(self):
        # ``random_state`` is TabTune's name for upstream's ``random_seed``.
        if self.random_state is None:
            yield
            return
        previous = self.random_seed
        self.random_seed = int(self.random_state)
        try:
            yield
        finally:
            self.random_seed = previous

    def _remember(self, X, y) -> None:
        if not getattr(self, "_tabtune_internal_fit_", False):
            self._tabtune_X_ = X
            self._tabtune_y_ = y


class InprioraTabTuneClassifier(_TabTuneMixin, InprioraClassifier):
    """``InprioraClassifier`` with TabTune's constructor conventions.

    Adds ``cache_dir``, ``random_state`` (alias of ``random_seed``),
    ``tuning_strategy`` and ``task_type``, and pins ``revision`` to the Hub
    commit TabTune was verified against. The signature repeats upstream's
    parameters so ``get_params`` and ``clone`` see all of them.
    """

    def __init__(
        self,
        n_estimators: int = 8,
        norm_methods: list[str] | None = None,
        feature_shuffle: str = "latin",
        class_shuffle: str = "shift",
        outlier_threshold: float = 4.0,
        temperature: float = 1.0,
        average_logits: bool = True,
        many_class: bool = True,
        batch_size: int | None = 8,
        cache: bool | str = True,
        model_path: str | Path | None = None,
        repo_id: str = DEFAULT_REPO_ID,
        revision: str | None = INPRIORA_REVISION,
        cache_dir: str | Path | None = None,
        device=None,
        amp: bool = True,
        random_seed: int = 0,
        random_state: int | None = None,
        n_jobs: int | None = None,
        verbose: bool = False,
        offline: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            norm_methods=norm_methods,
            feature_shuffle=feature_shuffle,
            class_shuffle=class_shuffle,
            outlier_threshold=outlier_threshold,
            temperature=temperature,
            average_logits=average_logits,
            many_class=many_class,
            batch_size=batch_size,
            cache=cache,
            model_path=model_path,
            repo_id=repo_id,
            revision=revision,
            device=device,
            amp=amp,
            random_seed=random_seed,
            n_jobs=n_jobs,
            verbose=verbose,
            offline=offline,
        )
        self.cache_dir = cache_dir
        self.random_state = random_state
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y):
        X = _densify(X)
        y = np.asarray(y).ravel()
        self._remember(X, y)
        with self._seed():
            return super().fit(X, y)

    def predict_proba(self, X):
        return super().predict_proba(_densify(X))

    def predict(self, X):
        return super().predict(_densify(X))

    def predict_logits(self, X, *, return_raw: bool = False):
        return super().predict_logits(_densify(X), return_raw=return_raw)


class InprioraTabTuneRegressor(_TabTuneMixin, InprioraRegressor):
    """``InprioraRegressor`` with TabTune's constructor conventions."""

    def __init__(
        self,
        n_estimators: int = 8,
        norm_methods: list[str] | None = None,
        target_transforms: Sequence[str | None] = (
            None,
            None,
            None,
            None,
            "safepower",
            "safepower",
            "rankgauss",
            "rankgauss",
        ),
        temperature: float = 1.0,
        feature_shuffle: str = "latin",
        outlier_threshold: float = 4.0,
        batch_size: int | None = 8,
        cache: bool | str = True,
        model_path: str | Path | None = None,
        repo_id: str = DEFAULT_REPO_ID,
        revision: str | None = INPRIORA_REVISION,
        cache_dir: str | Path | None = None,
        device=None,
        amp: bool = True,
        random_seed: int = 0,
        random_state: int | None = None,
        n_jobs: int | None = None,
        verbose: bool = False,
        offline: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            norm_methods=norm_methods,
            target_transforms=target_transforms,
            temperature=temperature,
            feature_shuffle=feature_shuffle,
            outlier_threshold=outlier_threshold,
            batch_size=batch_size,
            cache=cache,
            model_path=model_path,
            repo_id=repo_id,
            revision=revision,
            device=device,
            amp=amp,
            random_seed=random_seed,
            n_jobs=n_jobs,
            verbose=verbose,
            offline=offline,
        )
        self.cache_dir = cache_dir
        self.random_state = random_state
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y):
        X = _densify(X)
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = np.asarray(y, dtype=float).ravel()
        self._remember(X, y)
        with self._seed():
            return super().fit(X, y)

    def predict(self, X, output_type="mean", alphas=None):
        return super().predict(_densify(X), output_type=output_type, alphas=alphas)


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
    apply_tabular_lora("Inpriora", model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[Inpriora] LoRA trainable params: %s / %s (%.2f%%)",
        f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


class EnsembleView:
    """One fitted ensemble member: what the estimator feeds the network for the training rows."""

    __slots__ = ("features", "targets", "feature_order")

    def __init__(self, features: np.ndarray, targets: np.ndarray, feature_order: np.ndarray):
        self.features = features
        self.targets = targets
        self.feature_order = feature_order


def ensemble_views(estimator) -> list[EnsembleView]:
    """Every fitted ensemble member, rows in training order.

    Features are normalised, outlier-clipped and feature-permuted exactly as in
    ``EnsembleBuilder.transform(mode="train")``. Classification targets are the
    member's class-shifted codes; regression targets are the member's
    standardised and transformed targets (``target_values_``).
    """
    ensemble = getattr(estimator, "ensemble_", None)
    if ensemble is None:
        if getattr(estimator, "is_constant_target_", False):
            raise RuntimeError("Inpriora predicts a constant target without the network; nothing to fine-tune.")
        raise RuntimeError("Inpriora builds its ensemble during fit; call fit() before fine-tuning.")
    classification = bool(ensemble.classification)
    views = []
    for norm_method, configs in ensemble.ensemble_configs_.items():
        transformed = ensemble.preprocessors_[norm_method].X_transformed_
        for index, (feature_order, class_pattern) in enumerate(configs):
            order = np.asarray(feature_order, dtype=np.int64)
            if classification:
                targets = np.asarray(class_pattern)[np.asarray(ensemble.y_).astype(int)]
            else:
                targets = np.asarray(estimator.target_values_[norm_method][index])
            views.append(
                EnsembleView(
                    np.ascontiguousarray(transformed[:, order], dtype=np.float32),
                    np.asarray(targets, dtype=np.float32),
                    order,
                )
            )
    if not views:
        raise RuntimeError("The fitted Inpriora ensemble produced no views.")
    return views


def bar_distribution_log_density(distribution: nn.Module, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row log-density of ``target`` under the regressor's bucket distribution.

    The density is ``softmax(logits)[b] / width[b]`` inside bucket ``b`` and
    ``softmax(logits)[b] * HalfNormal(width[b]).pdf(distance)`` in the two outer
    buckets, the half-normal tails ``BucketDistribution`` uses for its moments
    (TabPFN's full-support bar distribution).
    """
    borders = distribution.borders.to(device=logits.device, dtype=torch.float32)
    n_buckets = borders.numel() - 1
    target = target.to(device=logits.device, dtype=torch.float32).reshape(-1)
    logits = logits.float().reshape(target.shape[0], n_buckets)
    index = (torch.searchsorted(borders, target.contiguous()) - 1).clamp(0, n_buckets - 1)
    bucket = torch.log_softmax(logits, dim=-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    widths = borders[1:] - borders[:-1]
    inner = bucket - torch.log(widths[index])
    left = _half_normal(widths[0]).log_prob((borders[1] - target).clamp_min(0.0))
    right = _half_normal(widths[-1]).log_prob((target - borders[-2]).clamp_min(0.0))
    log_density = torch.where(index == 0, bucket + left, inner)
    return torch.where(index == n_buckets - 1, bucket + right, log_density)


def bar_distribution_nll(distribution: nn.Module, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of ``target`` (the regressor's native objective)."""
    return -bar_distribution_log_density(distribution, logits, target).mean()


def episode_loss(
    model: nn.Module,
    view: EnsembleView,
    raw_features: np.ndarray | None,
    support: np.ndarray,
    query: np.ndarray,
    task: str,
    device: torch.device,
    n_classes: int | None = None,
) -> torch.Tensor:
    """The model's own objective on one support/query split of one ensemble view.

    ``raw_features`` are the estimator's unique-filtered, un-normalised training
    features (``ensemble_.X_``); when given, the rank channel is recomputed with
    the support rows as the reference, as inference ranks against the context.
    """
    rows = np.concatenate([support, query])
    table = torch.as_tensor(view.features[rows], dtype=torch.float32, device=device).unsqueeze(0)
    y_support = torch.as_tensor(view.targets[support], dtype=torch.float32, device=device).unsqueeze(0)
    y_query = torch.as_tensor(view.targets[query], dtype=torch.float32, device=device)
    ranks = None
    if raw_features is not None:
        reference = RankReference.fit(raw_features[support])
        rank_values = reference.transform(raw_features[rows])[:, view.feature_order]
        ranks = torch.as_tensor(rank_values, dtype=torch.float32, device=device).unsqueeze(0)
    if task == "classification":
        output = model(table, y_support, ranks=ranks, n_classes=int(n_classes))[0].float()
        return nn.functional.cross_entropy(output, y_query.long())
    output = model(table, y_support, ranks=ranks)[0]
    return bar_distribution_nll(model.bucket_distribution, output, y_query)


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


def _private_model(estimator) -> nn.Module:
    # Upstream shares loaded networks between estimators through a process-wide
    # cache; fine-tuning and LoRA injection must not leak into those.
    if not getattr(estimator, "_tabtune_private_model_", False):
        estimator.model_ = copy.deepcopy(estimator.model_)
        estimator._tabtune_private_model_ = True
    return estimator.model_


def finetune(
    estimator,
    *,
    task: str,
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted Inpriora estimator, in place.

    The outcome is kept on the estimator as ``finetune_report_``. When no epoch
    beats the pretrained weights on the validation split, the pretrained
    weights are kept.
    """
    if getattr(estimator, "model_", None) is None:
        raise RuntimeError("Fit the Inpriora estimator before fine-tuning it.")
    if task == "classification":
        native = int(estimator.model_config_.native_classes)
        if int(estimator.n_classes_) > native:
            raise ValueError(
                f"Inpriora fine-tuning supports up to {native} classes (the native class slots); "
                f"got {estimator.n_classes_}. Inference handles more through hierarchical "
                "classification, so use tuning_strategy='inference'."
            )

    config = EpisodicConfig.from_params(params, defaults=FINETUNE_DEFAULTS)
    device = estimator.device_
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    views = ensemble_views(estimator)
    raw_features = np.asarray(estimator.ensemble_.X_, dtype=np.float64) if estimator._wants_ranks() else None
    model = _private_model(estimator)
    trainable = apply_lora(model, peft_config)

    if task == "classification":
        all_classes = np.asarray(estimator.classes_)
        codes = np.asarray(estimator.y_encoder_.transform(y_all), dtype=np.int64)
        stratify = codes
        n_classes = int(estimator.n_classes_)
    else:
        y_values = y_all.astype(float)
        y_scale = float(np.std(y_values)) or 1.0
        stratify = None
        n_classes = None

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        view = views[int(rng.integers(len(views)))]
        return episode_loss(model, view, raw_features, support, query, task, device, n_classes)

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
            name="Inpriora",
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
    "FINETUNE_DEFAULTS",
    "INPRIORA_FUNCTIONAL_WEIGHT_LEAVES",
    "INPRIORA_LORA_EXCLUDE",
    "INPRIORA_LORA_TARGETS",
    "INPRIORA_REVISION",
    "EnsembleView",
    "InprioraTabTuneClassifier",
    "InprioraTabTuneRegressor",
    "apply_lora",
    "bar_distribution_log_density",
    "bar_distribution_nll",
    "ensemble_views",
    "episode_loss",
    "finetune",
]
