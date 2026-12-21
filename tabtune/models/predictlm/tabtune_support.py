"""TabTune estimators, fine-tuning and LoRA for ZeroOne Research PredictLM v11.

``predictlm_v11`` is the model code that ships inside the Hugging Face repos
(identical to the ``predictlm`` 11.1.0 wheel). Inference goes through the
vendored ``PredictLM`` front door unchanged: per-feature z-scoring with the
context statistics, clipping to +-10, a 1,024-row context cap, 256-row query
batches, masked softmax over the class slots and the bar-distribution mean for
regression. TabTune adds the sklearn surface around it (label handling,
categorical and missing-value encoding, lazy and pinned weight loading,
pickling) and the fine-tuning below.

``PredictLMv11.forward`` has no ``no_grad``; only the estimator's
``_predict_batch`` does. Fine-tuning therefore runs support/query episodes
through the same forward in train mode under
``tabtune._internal.episodic_finetune`` with the model's own objectives:
``cls_masked_loss`` (cross-entropy over the task's valid class slots) and
``bar_distribution_loss`` (cross-entropy over the 1,024 bins of the
context-standardised target). Validation refits the estimator on the context
rows and scores the held-out rows through ``predict_proba`` / ``predict``.

``tuning_params={"recipe": "ttt"}`` selects upstream's test-time-training
schedule (constant learning rate 1e-4, no warm-up, support capped at 384 rows,
15 steps) inside the same validated, keep-best driver.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from torch import nn

from tabtune._internal.episodic_finetune import (
    EpisodicConfig,
    FinetuneReport,
    log_loss,
    rmse,
    run_episodic_finetune,
)

from .predictlm_v11.heads import bar_distribution_loss, cls_masked_loss, standardize_y_per_task
from .predictlm_v11.inference import HF_CHECKPOINTS, PredictLM, load_checkpoint

logger = logging.getLogger(__name__)

#: ``size`` -> Hugging Face repo id. Filenames and pinned commits are in ``HF_CHECKPOINTS``.
SIZES: dict[str, str] = {
    "base": "zerooneresearch/predictlm-base-26m",
    "mini": "zerooneresearch/predictlm-mini-13m",
}
DEFAULT_SIZE = "base"
MAX_CLASSES = 10

# Attention projections and feed-forward layers of every alternating
# (feature / datapoint) attention block, shared trunk and both task branches.
PREDICTLM_LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "ffn")
# Every target is called as a module; no weight is read functionally.
PREDICTLM_FUNCTIONAL_WEIGHT_LEAVES: tuple[str, ...] = ()
# Class-slot and target-value embeddings, and the output heads (class-slot
# logits; the 1,024 fixed bins of the regression distribution).
PREDICTLM_LORA_EXCLUDE: tuple[str, ...] = ("class_embed", "y_embed", "cls_head", "reg_head")

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 30,
    "episodes_per_step": 2,
    "support_size": None,
    # The model was trained on contexts of up to 1,024 rows and 256 query rows.
    "max_support_size": 1024,
    "query_size": 256,
}
#: Upstream ``fit_and_predict_with_ttt`` defaults (15 Adam steps at 1e-4, inner
#: context of min(80%, 384) rows, grad clip 1.0), validated and keep-best here.
TTT_DEFAULTS: dict[str, Any] = {
    "epochs": 3,
    "steps_per_epoch": 5,
    "episodes_per_step": 1,
    "learning_rate": 1e-4,
    "weight_decay": 0.0,
    "warmup_fraction": 0.0,
    "min_lr_fraction": 1.0,
    "support_size": None,
    "max_support_size": 384,
    "query_size": 256,
    "grad_clip": 1.0,
}
RECIPES = {"episodic": FINETUNE_DEFAULTS, "ttt": TTT_DEFAULTS}


def _resolve_device(device: Any) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_checkpoint(
    size: str,
    model_path: str | Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    allow_auto_download: bool = True,
) -> str:
    """Local file, local snapshot directory, or a pinned Hugging Face download."""
    if size not in SIZES and not (model_path or repo_id):
        raise ValueError(f"size must be one of {tuple(SIZES)}, got {size!r}")
    default_repo = SIZES.get(size)
    repo = repo_id or default_repo
    filename, pinned = HF_CHECKPOINTS.get(repo, HF_CHECKPOINTS[default_repo or SIZES[DEFAULT_SIZE]])
    if model_path:
        path = Path(model_path).expanduser()
        if path.is_dir():
            path = path / filename
        if not path.is_file():
            raise FileNotFoundError(f"PredictLM checkpoint not found: {path}")
        return str(path)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - huggingface_hub is a TabTune dependency
        raise ImportError(
            "Downloading PredictLM weights needs huggingface_hub (pip install huggingface_hub), "
            "or pass model_path= to a local checkpoint."
        ) from exc
    return hf_hub_download(
        repo_id=repo,
        filename=filename,
        revision=revision or (pinned if repo in HF_CHECKPOINTS else None),
        cache_dir=cache_dir,
        local_files_only=not allow_auto_download,
    )


# ------------------------------------------------------------------ features


class _FeatureEncoder:
    """Numeric matrix for PredictLM, which reads numbers only.

    Numeric and boolean columns pass through; any other column is ordinal
    encoded by the sorted string values seen in fit (unseen values become
    missing). Missing and infinite cells are filled with the column mean of the
    training rows, i.e. 0 after PredictLM's own standardisation. A numeric
    table without missing values reaches the model exactly as given.
    """

    def fit(self, X) -> _FeatureEncoder:
        frame = self._frame(X)
        self.columns_ = list(frame.columns)
        self.categories_: dict[Any, dict[str, int]] = {}
        for column in self.columns_:
            values = frame[column]
            if not self._is_numeric(values):
                levels = sorted(pd.unique(values.dropna().astype(str)))
                self.categories_[column] = {level: i for i, level in enumerate(levels)}
        encoded = self._encode(frame)
        with np.errstate(all="ignore"):
            fill = np.nanmean(np.where(np.isfinite(encoded), encoded, np.nan), axis=0)
        self.fill_ = np.where(np.isfinite(fill), fill, 0.0).astype(np.float32)
        return self

    def transform(self, X) -> np.ndarray:
        frame = self._frame(X)
        if len(frame.columns) != len(self.columns_):
            raise ValueError(
                f"X has {len(frame.columns)} features, but PredictLM was fitted with {len(self.columns_)}."
            )
        frame.columns = self.columns_
        encoded = self._encode(frame)
        bad = ~np.isfinite(encoded)
        if bad.any():
            encoded = np.where(bad, self.fill_[None, :], encoded)
        return np.ascontiguousarray(encoded, dtype=np.float32)

    @staticmethod
    def _is_numeric(values: pd.Series) -> bool:
        return pd.api.types.is_bool_dtype(values) or (
            pd.api.types.is_numeric_dtype(values) and not isinstance(values.dtype, pd.CategoricalDtype)
        )

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if hasattr(X, "toarray"):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            frame = X.reset_index(drop=True).copy()
            for column in frame.columns:
                if isinstance(frame[column].dtype, pd.SparseDtype):
                    frame[column] = frame[column].sparse.to_dense()
            return frame
        array = np.asarray(X)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        return pd.DataFrame(array)

    def _encode(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), len(self.columns_)), dtype=np.float64)
        for j, column in enumerate(self.columns_):
            values = frame[column]
            mapping = self.categories_.get(column)
            if mapping is None:
                if pd.api.types.is_datetime64_any_dtype(values):
                    values = values.astype("int64").where(values.notna())
                out[:, j] = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                text = values.astype(str).where(values.notna())
                out[:, j] = text.map(mapping).to_numpy(dtype=np.float64, na_value=np.nan)
        return out


# ---------------------------------------------------------------- estimators


class _PredictLMBase(BaseEstimator):
    _task = "classification"

    def __init__(
        self,
        size: str = DEFAULT_SIZE,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        allow_auto_download: bool = True,
        device: Any = None,
        random_state: int | None = 42,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        self.size = size
        self.model_path = model_path
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.allow_auto_download = allow_auto_download
        self.device = device
        self.random_state = random_state
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    # -- weights

    @property
    def model(self) -> nn.Module:
        """The PredictLM network; AttributeError before the first fit."""
        network = getattr(self, "model_", None)
        if network is None:
            raise AttributeError("PredictLM loads its weights during fit; call fit() first.")
        return network

    def _source(self) -> tuple:
        return (self.size, str(self.model_path), self.repo_id, self.revision)

    def _load_model(self) -> None:
        if getattr(self, "model_", None) is not None and (
            getattr(self, "_tabtune_finetuned", False)
            or getattr(self, "_tabtune_internal_fit_", False)
            or getattr(self, "_loaded_from_", None) == self._source()
        ):
            # Fine-tuned weights, or the checkpoint already in memory.
            return
        self.device_ = _resolve_device(self.device)
        self.checkpoint_path_ = resolve_checkpoint(
            self.size, self.model_path, self.repo_id, self.revision, self.cache_dir,
            self.allow_auto_download,
        )
        model, cfg, step = load_checkpoint(self.checkpoint_path_, map_location="cpu")
        self.model_ = model.to(self.device_).eval()
        self.cfg_ = cfg
        self.checkpoint_step_ = step
        self._loaded_from_ = self._source()

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    # -- fit / predict

    def _fit(self, X, y):
        self._load_model()
        if not getattr(self, "_tabtune_internal_fit_", False):
            self._tabtune_X_ = X
            self._tabtune_y_ = y
        self.encoder_ = _FeatureEncoder().fit(X)
        features = self.encoder_.transform(X)
        self.n_features_in_ = features.shape[1]
        if self.n_features_in_ > self.cfg_.max_features:
            logger.warning(
                "[PredictLM] %d features; the model reads the first %d and ignores the rest.",
                self.n_features_in_, self.cfg_.max_features,
            )
        if len(features) > min(self.cfg_.max_context, PredictLM.MAX_CONTEXT_ROWS):
            logger.info(
                "[PredictLM] %d training rows; every prediction uses a fixed random subset of %d "
                "as context.", len(features), min(self.cfg_.max_context, PredictLM.MAX_CONTEXT_ROWS),
            )
        predictor = PredictLM(self.model_, self.cfg_, step=self.checkpoint_step_,
                              device=self.device_, auto_duo=False)
        predictor._context_seed = 42 if self.random_state is None else int(self.random_state)
        predictor.fit(features, y, task_type=self._task)
        self.predictor_ = predictor
        self.n_samples_in_ = len(features)
        return self

    def _forward(self, X, return_probs: bool):
        predictor = getattr(self, "predictor_", None)
        if predictor is None:
            raise RuntimeError("Call fit() before predicting.")
        was_training = self.model_.training
        self.model_.eval()
        try:
            return predictor._predict_internal(self.encoder_.transform(X), return_probs=return_probs)
        finally:
            if was_training:
                self.model_.train()

    # -- persistence

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_tabtune_internal_fit_", None)
        if not getattr(self, "_tabtune_finetuned", False) and state.get("model_") is not None:
            # Pretrained weights are reloaded from the (cached) checkpoint on unpickling.
            state["model_"] = None
            predictor = state.get("predictor_")
            if predictor is not None:
                predictor = object.__new__(type(predictor))
                predictor.__dict__.update(state["predictor_"].__dict__)
                predictor._model = None
                state["predictor_"] = predictor
            state["_reload_weights_"] = True
        return state

    def __setstate__(self, state):
        reload = state.pop("_reload_weights_", False)
        self.__dict__.update(state)
        if reload:
            self._loaded_from_ = None
            self._load_model()
            if getattr(self, "predictor_", None) is not None:
                self.predictor_._model = self.model_


class PredictLMTabTuneClassifier(ClassifierMixin, _PredictLMBase):
    """PredictLM v11 in-context classifier (at most ten classes).

    Args:
        size: ``"base"`` (26.2M parameters, default) or ``"mini"`` (13.6M,
            distilled with cross-layer sharing).
        model_path: Local ``.pt`` checkpoint or a directory holding it.
        repo_id / revision: Hugging Face source; defaults to the pinned
            ``zerooneresearch`` repo of ``size``.
        cache_dir: Hugging Face cache directory.
        allow_auto_download: ``False`` only reads the local cache.
        device: ``"cpu"``, ``"cuda"``, ... ; ``None`` picks CUDA when available.
        random_state: Seed of the fixed 1,024-row context subsample used when
            there are more training rows (upstream uses 42).
    """

    _task = "classification"

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) > MAX_CLASSES:
            raise ValueError(
                f"PredictLM supports at most {MAX_CLASSES} classes (its classification head "
                f"has {MAX_CLASSES} slots); got {len(self.classes_)}."
            )
        self._fit(X, y)
        # Upstream assigns class slots in str-sorted label order; map them to classes_.
        inverse = self.predictor_._class_label_inv
        slot_of = {label: slot for slot, label in inverse.items()}
        self.slot_order_ = np.array([slot_of[label] for label in self.classes_.tolist()])
        self.n_classes_ = len(self.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        probabilities = np.asarray(self._forward(X, return_probs=True).probabilities, dtype=np.float64)
        probabilities = probabilities[:, self.slot_order_]
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class PredictLMTabTuneRegressor(RegressorMixin, _PredictLMBase):
    """PredictLM v11 in-context regressor (bar-distribution mean).

    Takes the same arguments as :class:`PredictLMTabTuneClassifier`.
    """

    _task = "regression"

    def fit(self, X, y):
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = np.asarray(y, dtype=np.float64).ravel()
        return self._fit(X, y)

    def predict(self, X) -> np.ndarray:
        return np.asarray(self._forward(X, return_probs=False).predictions, dtype=np.float64)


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
    apply_tabular_lora("PredictLM", model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[PredictLM] LoRA trainable params: %s / %s (%.2f%%)",
        f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


def episode_loss(
    model: nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    task: str,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """The model's own training objective on one support/query episode.

    ``features`` are the estimator's standardised, clipped context features;
    ``targets`` are class slots (classification) or raw targets (regression,
    standardised here with the support statistics as at inference).
    """
    X_support = torch.as_tensor(features[support], dtype=torch.float32, device=device).unsqueeze(0)
    X_query = torch.as_tensor(features[query], dtype=torch.float32, device=device).unsqueeze(0)
    feature_mask = torch.zeros(1, features.shape[1], dtype=torch.bool, device=device)
    if task == "classification":
        y_support = torch.as_tensor(targets[support], dtype=torch.long, device=device).unsqueeze(0)
        y_query = torch.as_tensor(targets[query], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(X_support, y_support, X_query, feature_mask, task_type="classification")
        valid = torch.tensor([n_classes], dtype=torch.long, device=device)
        return cls_masked_loss(logits.float(), y_query, valid)
    y_support = torch.as_tensor(targets[support], dtype=torch.float32, device=device).unsqueeze(0)
    y_query = torch.as_tensor(targets[query], dtype=torch.float32, device=device).unsqueeze(0)
    y_support_std, y_query_std, _, _ = standardize_y_per_task(y_support, y_query)
    logits = model(X_support, y_support_std, X_query, feature_mask, task_type="regression")
    return bar_distribution_loss(logits.float(), y_query_std, model.reg_head)


def _take_rows(X, rows):
    if isinstance(X, pd.DataFrame):
        return X.iloc[rows].reset_index(drop=True)
    if hasattr(X, "tocsr"):
        return X.tocsr()[rows]
    return np.asarray(X)[rows]


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


def finetune(
    estimator: _PredictLMBase,
    *,
    task: str,
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted PredictLM estimator, in place.

    ``params`` takes the vocabulary of ``EpisodicConfig`` plus ``recipe``:
    ``"episodic"`` (default) or ``"ttt"`` (upstream's test-time-training
    schedule). The outcome is kept on the estimator as ``finetune_report_``.
    When no epoch beats the pretrained weights on the validation split, the
    pretrained weights are kept.
    """
    if getattr(estimator, "model_", None) is None or getattr(estimator, "predictor_", None) is None:
        raise RuntimeError("Fit the PredictLM estimator before fine-tuning it.")
    params = dict(params or {})
    recipe = str(params.pop("recipe", "episodic")).lower()
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {tuple(RECIPES)}, got {recipe!r}")
    config = EpisodicConfig.from_params(params, defaults=RECIPES[recipe])

    model = estimator.model
    device = estimator.device_
    predictor = estimator.predictor_
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    # The episode inputs are what the network reads at inference: standardised,
    # clipped features (first max_features columns) and encoded targets.
    features = np.ascontiguousarray(predictor._X_ctx[:, : estimator.cfg_.max_features], dtype=np.float32)
    targets = np.asarray(predictor._y_ctx).copy()
    n_classes = int(predictor._n_classes)
    trainable = apply_lora(model, peft_config)

    if task == "classification":
        all_classes = np.asarray(estimator.classes_)
        codes = np.searchsorted(all_classes, y_all)
        stratify = targets.astype(np.int64)
    else:
        y_values = y_all.astype(float)
        y_scale = float(np.std(y_values)) or 1.0
        stratify = None

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        return episode_loss(model, features, targets, support, query, task, n_classes, device)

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
            name="PredictLM",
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
    report.config["recipe"] = recipe
    estimator.finetune_report_ = report
    estimator._tabtune_finetuned = True
    return estimator


__all__ = [
    "DEFAULT_SIZE",
    "FINETUNE_DEFAULTS",
    "PREDICTLM_FUNCTIONAL_WEIGHT_LEAVES",
    "PREDICTLM_LORA_EXCLUDE",
    "PREDICTLM_LORA_TARGETS",
    "PredictLMTabTuneClassifier",
    "PredictLMTabTuneRegressor",
    "SIZES",
    "TTT_DEFAULTS",
    "apply_lora",
    "episode_loss",
    "finetune",
    "resolve_checkpoint",
]
