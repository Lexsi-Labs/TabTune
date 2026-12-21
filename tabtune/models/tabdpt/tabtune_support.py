"""TabTune estimators, fine-tuning and LoRA for Layer 6 TabDPT v1.3.

The vendored files next to this one are ``tabdpt==1.3.2`` as published (see
``PROVENANCE.md``). TabTune's additions live here:

* ``TabDPTTabTuneClassifier`` / ``TabDPTTabTuneRegressor``: upstream's
  estimators with lazy checkpoint loading (pinned Hugging Face revision,
  ``model_path`` / ``cache_dir`` / offline use), inference settings fixed at
  construction (``n_ensembles``, ``temperature``, ``context_size``, ``seed``)
  so ``predict`` / ``predict_proba`` need no arguments, label encoding,
  DataFrame input and quantile output for regression.
* ``TabDPTTabTuneModel``: the v1.3 network, which also accepts the 0.2.x call
  convention ``model(x_src, y_src[..., None], task="cls" | "reg")`` that the
  ``sft``, ``meta-learning`` and ``turn_by_turn`` fine-tuners in
  ``tabtune.TuningManager.tuning`` use.
* ``finetune``: validated episodic fine-tuning on
  ``tabtune._internal.episodic_finetune``. Each episode is a training-mode
  forward of the real network on a support/query split, with a random
  feature permutation and (classification) class relabelling, the same
  augmentations the inference ensemble applies. The loss is the model's
  native objective: cross-entropy over the class slots, or the negative
  log-likelihood of the 2048-bin regression bar distribution. Validation
  refits the context and scores held-out rows through ``predict_proba`` /
  ``predict``, ensembling included.
"""

from __future__ import annotations

import json
import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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

from .bar_distribution import FullPrediction, distribution_quantiles
from .classifier import TabDPTClassifier
from .model import TabDPTModel
from .regressor import TabDPTRegressor
from .utils import Log1pScaler, normalize_data, pad_x

logger = logging.getLogger(__name__)

UPSTREAM_VERSION = "1.3.2"
DEFAULT_REPO_ID = "Layer6/TabDPT"
#: Commit of https://huggingface.co/Layer6/TabDPT that holds ``tabdpt1_3.safetensors``.
DEFAULT_REVISION = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
DEFAULT_CHECKPOINT = "tabdpt1_3.safetensors"
#: Rows of training context per prediction when ``context_size`` is not given
#: (the setting of upstream's published CC18 / CTR23 results).
DEFAULT_CONTEXT_SIZE = 2048

# Attention projections, the SwiGLU feed-forward, the input encoder, the
# regression target encoders and the output head. Matched as substrings.
TABDPT_LORA_TARGETS: tuple[str, ...] = ("transformer_encoder", "encoder", "y_encoder", "head")
# ``cls_y_encoders`` are class-slot embeddings that the ensemble permutes
# (``nn.Embedding``, never wrapped anyway); ``q_gate`` is the per-head
# sigmoid output gate of each attention block.
TABDPT_LORA_EXCLUDE: tuple[str, ...] = ("cls_y_encoders", "q_gate")

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 16,
    "episodes_per_step": 1,
    "support_size": None,
    "max_support_size": 1024,
    "query_size": 256,
}

_UNSET: Any = object()
_NORMALIZERS = ("standard", "minmax", "robust", "power", "quantile-uniform", "quantile-normal", "log1p", None)


# --------------------------------------------------------------------- network


class TabDPTTabTuneModel(TabDPTModel):
    """The TabDPT v1.3 network, also callable with the 0.2.x convention.

    ``forward(x_src, y_src, is_cls)`` is upstream's: ``y_src`` is ``(B, T)``
    and the output is ``(T_eval, B, n_out + regression_bin_count)``.

    ``forward(x_src, y_src, task="cls" | "reg")`` is the convention of the
    v1.1 network TabTune 0.2.x vendored, kept for the existing fine-tuners:
    ``y_src`` may carry a trailing singleton dimension, ``"cls"`` returns the
    ``n_out`` class logits and ``"reg"`` returns the mean of the predicted
    bar distribution in the units of ``y_src`` (the context targets are
    standardised per batch, as upstream's regressor does), shape
    ``(T_eval, B)``. Both stay differentiable.
    """

    def forward(self, x_src, y_src, is_cls=None, task=None):  # type: ignore[override]
        if task is None:
            if is_cls is None:
                raise TypeError("TabDPT forward needs is_cls=True/False (or the legacy task='cls'/'reg').")
            return super().forward(x_src, y_src, bool(is_cls))
        if y_src.dim() == 3 and y_src.shape[-1] == 1:
            y_src = y_src.squeeze(-1)
        if task == "cls":
            return super().forward(x_src, y_src, True)[..., : self.n_out]
        if task != "reg":
            raise ValueError(f"Invalid task: {task}")
        y_norm, mean_y, std_y = normalize_data(y_src.float(), dim=1, return_mean_std=True)
        logits = super().forward(x_src, y_norm, False)[..., self.n_out:]
        return self.expected_value(logits) * std_y.transpose(0, 1) + mean_y.transpose(0, 1)

    def bin_borders(self, device=None, dtype=torch.float32) -> torch.Tensor:
        """Edges of the regression bins in standardised target units."""
        return torch.linspace(
            self.regression_bin_min, self.regression_bin_max, self.regression_bin_count + 1,
            device=device, dtype=dtype,
        )

    def expected_value(self, reg_logits: torch.Tensor) -> torch.Tensor:
        """Mean of the piecewise-uniform distribution given by ``reg_logits``."""
        edges = self.bin_borders(reg_logits.device)
        centres = 0.5 * (edges[:-1] + edges[1:])
        return torch.softmax(reg_logits.float(), dim=-1) @ centres


def _check_state(state: dict[str, torch.Tensor], path: str) -> None:
    if any(k.split(".")[0] in ("y_encoder", "y_encoders") for k in state):
        raise ValueError(
            f"{path} is a TabDPT v1.1 or v1.2 (Turbo) checkpoint. TabTune vendors the v1.3 "
            "architecture (tabdpt==1.3.2), which loads tabdpt1_3.safetensors only."
        )


# ------------------------------------------------------------------ estimators


def _to_float_frame(X) -> np.ndarray:
    """Numeric ``float32`` array; string / categorical columns become integer codes, NaN stays."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    if isinstance(X, pd.DataFrame):
        X = X.copy()
        for col in X.columns:
            dtype = X[col].dtype
            if isinstance(dtype, pd.SparseDtype):
                X[col] = X[col].sparse.to_dense()
                dtype = X[col].dtype
            if pd.api.types.is_object_dtype(dtype) or dtype.name in ("category", "string", "bool", "boolean"):
                codes = pd.Categorical(X[col]).codes.astype(np.float32)
                codes[codes < 0] = np.nan
                X[col] = codes
        X = X.to_numpy(dtype=np.float32, na_value=np.nan)
    X = np.asarray(X)
    if X.dtype == object:
        try:
            X = X.astype(np.float32)
        except (TypeError, ValueError):
            return _to_float_frame(pd.DataFrame(X))
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.ascontiguousarray(X, dtype=np.float32)


def _make_scaler(normalizer):
    from sklearn.preprocessing import (
        MinMaxScaler,
        PowerTransformer,
        QuantileTransformer,
        RobustScaler,
        StandardScaler,
    )

    # Same table as upstream TabDPTEstimator.__init__.
    match normalizer:
        case "standard":
            return StandardScaler()
        case "minmax":
            return MinMaxScaler(feature_range=(-1, 1))
        case "robust":
            return RobustScaler()
        case "power":
            return PowerTransformer()
        case "quantile-uniform":
            return QuantileTransformer(output_distribution="uniform")
        case "quantile-normal":
            return QuantileTransformer(output_distribution="normal")
        case "log1p":
            return Log1pScaler()
        case None:
            return None
    raise ValueError(f"normalizer must be one of {list(_NORMALIZERS)}")


class _TabDPTTabTuneMixin:
    """Lazy, pinned checkpoint loading and TabTune conventions on top of upstream's estimator."""

    def _setup(
        self,
        *,
        mode: str,
        normalizer,
        missing_indicators: bool,
        clip_sigma: float,
        feature_reduction: str,
        context_reduction: str,
        faiss_metric: str,
        device,
        use_flash: bool,
        compile: bool,
        model_weight_path,
        verbose: bool,
        n_ensembles: int,
        context_size: int | None,
        seed: int | None,
        batch_size: int | None,
        inf_batch_size: int | None,
        model_path,
        cache_dir,
        checkpoint_file: str,
        checkpoint_revision: str | None,
        repo_id: str,
        allow_auto_download: bool,
        tuning_strategy: str,
        task_type: str | None,
    ) -> None:
        # Mirrors TabDPTEstimator.__init__ except that the checkpoint is read on
        # first use of ``model`` instead of here.
        self.mode = mode
        device = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        on_cuda = device.startswith("cuda")
        self.use_flash = bool(use_flash) and on_cuda
        self.compile = bool(compile) and on_cuda
        self.missing_indicators = missing_indicators
        self.clip_sigma = clip_sigma
        self.model_weight_path = model_weight_path
        self.feature_reduction = feature_reduction
        self.context_reduction = context_reduction
        self.faiss_metric = faiss_metric
        self.verbose = verbose
        self.normalizer = normalizer
        self.n_ensembles = n_ensembles
        self.context_size = context_size
        self.seed = seed
        self.batch_size = batch_size
        self.inf_batch_size = inf_batch_size
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.checkpoint_file = checkpoint_file
        self.checkpoint_revision = checkpoint_revision
        self.repo_id = repo_id
        self.allow_auto_download = allow_auto_download
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

        if mode not in ("cls", "reg"):
            raise ValueError("mode must be 'cls' or 'reg'")
        if feature_reduction not in ("pca", "subsample"):
            raise ValueError("feature_reduction must be 'pca' or 'subsample'")
        if context_reduction not in ("retrieval", "subsample", "subsample-balanced"):
            raise ValueError("context_reduction must be 'retrieval', 'subsample', or 'subsample-balanced'")
        if mode == "reg" and context_reduction == "subsample-balanced":
            raise ValueError("context_reduction='subsample-balanced' is only supported for classification")
        if faiss_metric not in ("l2", "ip"):
            raise ValueError('faiss_metric must be "l2" or "ip"')
        if inf_batch_size is not None:
            warnings.warn(
                "TabDPT 'inf_batch_size' (v1.1) is deprecated; v1.3 batches test rows with 'batch_size'.",
                DeprecationWarning,
                stacklevel=3,
            )
        self.scaler = _make_scaler(normalizer)
        self.projection = None
        self.faiss_knn = None

    # ---- network ---------------------------------------------------------

    @property
    def model(self) -> TabDPTTabTuneModel:
        """The TabDPT network, read from the checkpoint on first access."""
        network = self.__dict__.get("_tabtune_model")
        if network is None:
            self._load_model()
            network = self.__dict__["_tabtune_model"]
        return network

    @model.setter
    def model(self, network) -> None:
        self.__dict__["_tabtune_model"] = network

    @property
    def max_features(self) -> int:
        return int(self.model.num_features)

    @property
    def max_num_classes(self) -> int:
        return int(self.model.n_out)

    @property
    def V(self):  # noqa: N802 - name used by TabTune 0.2.x fine-tuners
        """Alias of ``projection`` (the PCA basis), which v1.1 called ``V``."""
        if self.projection is None:
            raise AttributeError("V")
        return self.projection

    @V.setter
    def V(self, value) -> None:  # noqa: N802
        self.projection = value

    def checkpoint_path(self) -> str:
        """Local path of the checkpoint, downloading it at the pinned revision if needed."""
        local = self.model_path or self.model_weight_path
        if local:
            return str(Path(local).expanduser())
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=self.repo_id,
            filename=self.checkpoint_file,
            revision=self.checkpoint_revision,
            cache_dir=self.cache_dir,
            local_files_only=not self.allow_auto_download,
        )

    def _load_model(self) -> None:
        from omegaconf import OmegaConf
        from safetensors import safe_open

        path = self.checkpoint_path()
        with safe_open(path, framework="pt", device="cpu") as handle:
            cfg = OmegaConf.create(json.loads(handle.metadata()["cfg"]))
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        _check_state(state, path)
        OmegaConf.update(cfg, "env.device", str(self.device), force_add=True)
        network = TabDPTTabTuneModel.load(
            model_state=state, config=cfg, use_flash=self.use_flash, clip_sigma=self.clip_sigma
        )
        network.eval()
        self.model = network

    def to(self, device) -> None:
        """Move the estimator (and the network, once loaded) to ``device``."""
        self.device = str(device)
        network = self.__dict__.get("_tabtune_model")
        if network is not None:
            network.to(self.device)
        if self.projection is not None:
            self.projection = self.projection.to(self.device)

    def reset_weights(self) -> None:
        """Drop the network (fine-tuned weights, adapters); the next use re-reads the checkpoint."""
        self.model = None
        self._tabtune_finetuned = False

    def _get_faiss_knn_indices(self, X_test: np.ndarray, context_size: int, seed: int | None = None):
        # Upstream also sets ``index.seed``: flat indexes are exact, and faiss >= 1.13
        # refuses unknown attributes, so the seed is not forwarded.
        if self.faiss_knn is None:
            from .utils import FAISS

            self.faiss_knn = FAISS(self.X_train, metric=self.faiss_metric)
        return self.faiss_knn.get_knn_indices(X_test, k=context_size)

    # ---- fitting ---------------------------------------------------------

    @contextmanager
    def _internal_refit(self):
        self._tabtune_internal_fit_ = True
        try:
            yield
        finally:
            self._tabtune_internal_fit_ = False

    def _fit_arrays(self, X: np.ndarray, y: np.ndarray) -> None:
        """Upstream ``fit`` with a reproducible PCA basis.

        ``torch.pca_lowrank`` draws a random sketch from the global RNG, so
        upstream's basis (and every prediction above 128 features) changes
        from one fit to the next. The sketch is seeded here; while fine-tuning
        refits a context subset, the basis the episodes use is kept.
        """
        device = torch.device(self.device)
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(0 if self.seed is None else int(self.seed))
            if device.type == "cuda":
                torch.cuda.manual_seed(0 if self.seed is None else int(self.seed))
            super().fit(X, y)
        frozen = getattr(self, "_tabtune_frozen_projection_", None)
        if getattr(self, "_tabtune_internal_fit_", False) and frozen is not None and self.projection is not None:
            self.projection = frozen.to(self.projection.device)

    def _remember(self, X, y) -> None:
        if not getattr(self, "_tabtune_internal_fit_", False):
            self._tabtune_X_ = X
            self._tabtune_y_ = y

    def _resolve(self, n_ensembles=None, context_size=_UNSET, batch_size=None, seed=_UNSET) -> dict[str, Any]:
        batch = batch_size if batch_size is not None else self.batch_size
        return {
            "n_ensembles": int(n_ensembles if n_ensembles is not None else self.n_ensembles),
            "context_size": self.context_size if context_size is _UNSET else context_size,
            "batch_size": batch if batch is not None else self.inf_batch_size,
            "seed": self.seed if seed is _UNSET else seed,
        }

    def __getstate__(self):
        state = dict(super().__getstate__())
        state["faiss_knn"] = None  # SWIG index; rebuilt lazily
        state.pop("_tabtune_internal_fit_", None)
        return state


class TabDPTTabTuneClassifier(_TabDPTTabTuneMixin, TabDPTClassifier):
    """``TabDPTClassifier`` (v1.3) with TabTune's conventions.

    Inference settings given here are the defaults of ``predict``,
    ``predict_proba`` and ``ensemble_predict_proba``; each can still be
    overridden per call. ``predict_proba`` is the ensembled prediction, so
    ``predict`` is its argmax. Labels may be arbitrary; they are encoded at
    fit and decoded by ``predict``.
    """

    def __init__(
        self,
        normalizer: str | None = "standard",
        missing_indicators: bool = False,
        clip_sigma: float = 8.0,
        feature_reduction: Literal["pca", "subsample"] = "pca",
        context_reduction: Literal["retrieval", "subsample", "subsample-balanced"] = "subsample",
        faiss_metric: Literal["l2", "ip"] = "l2",
        device: str | None = None,
        use_flash: bool = True,
        compile: bool = True,
        model_weight_path: str | None = None,
        verbose: bool = False,
        n_ensembles: int = 8,
        temperature: float = 1.0,
        context_size: int | None = DEFAULT_CONTEXT_SIZE,
        permute_classes: bool = True,
        seed: int | None = 0,
        batch_size: int | None = None,
        inf_batch_size: int | None = None,
        model_path: str | None = None,
        cache_dir: str | None = None,
        checkpoint_file: str = DEFAULT_CHECKPOINT,
        checkpoint_revision: str | None = DEFAULT_REVISION,
        repo_id: str = DEFAULT_REPO_ID,
        allow_auto_download: bool = True,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        self._setup(
            mode="cls", normalizer=normalizer, missing_indicators=missing_indicators, clip_sigma=clip_sigma,
            feature_reduction=feature_reduction, context_reduction=context_reduction, faiss_metric=faiss_metric,
            device=device, use_flash=use_flash, compile=compile, model_weight_path=model_weight_path,
            verbose=verbose, n_ensembles=n_ensembles, context_size=context_size, seed=seed,
            batch_size=batch_size, inf_batch_size=inf_batch_size, model_path=model_path, cache_dir=cache_dir,
            checkpoint_file=checkpoint_file, checkpoint_revision=checkpoint_revision, repo_id=repo_id,
            allow_auto_download=allow_auto_download, tuning_strategy=tuning_strategy, task_type=task_type,
        )
        self.temperature = temperature
        self.permute_classes = permute_classes

    def fit(self, X, y):
        X = _to_float_frame(X)
        y = np.asarray(y).ravel()
        self._remember(X, y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._fit_arrays(X, codes.astype(np.int64))
        return self

    @contextmanager
    def _single_pass(self):
        previous = getattr(self, "_tabtune_single_pass_", False)
        self._tabtune_single_pass_ = True
        try:
            yield
        finally:
            self._tabtune_single_pass_ = previous

    def predict_proba(
        self,
        X,
        temperature: float | None = None,
        context_size=_UNSET,
        batch_size: int | None = None,
        return_logits: bool = False,
        seed=_UNSET,
        class_perm: np.ndarray | None = None,
        n_ensembles: int | None = None,
    ) -> np.ndarray:
        """Ensembled class probabilities (columns follow ``classes_``).

        With ``return_logits`` or ``class_perm`` (or when called by
        ``ensemble_predict_proba``) this is upstream's single forward pass.
        """
        X = _to_float_frame(X)
        if getattr(self, "_tabtune_single_pass_", False) or return_logits or class_perm is not None:
            settings = self._resolve(context_size=context_size, batch_size=batch_size, seed=seed)
            return TabDPTClassifier.predict_proba(
                self, X,
                temperature=self.temperature if temperature is None else temperature,
                context_size=settings["context_size"], batch_size=settings["batch_size"],
                return_logits=return_logits, seed=settings["seed"], class_perm=class_perm,
            )
        return self.ensemble_predict_proba(
            X, n_ensembles=n_ensembles, temperature=temperature, context_size=context_size,
            batch_size=batch_size, seed=seed,
        )

    def ensemble_predict_proba(
        self,
        X,
        n_ensembles: int | None = None,
        temperature: float | None = None,
        context_size=_UNSET,
        batch_size: int | None = None,
        permute_classes: bool | None = None,
        seed=_UNSET,
    ) -> np.ndarray:
        X = _to_float_frame(X)
        settings = self._resolve(n_ensembles, context_size, batch_size, seed)
        with self._single_pass():
            proba = TabDPTClassifier.ensemble_predict_proba(
                self, X,
                temperature=self.temperature if temperature is None else temperature,
                permute_classes=self.permute_classes if permute_classes is None else permute_classes,
                **settings,
            )
        return np.asarray(proba, dtype=np.float64)

    def predict(
        self,
        X,
        n_ensembles: int | None = None,
        temperature: float | None = None,
        context_size=_UNSET,
        batch_size: int | None = None,
        permute_classes: bool | None = None,
        seed=_UNSET,
    ) -> np.ndarray:
        proba = self.ensemble_predict_proba(
            X, n_ensembles=n_ensembles, temperature=temperature, context_size=context_size,
            batch_size=batch_size, permute_classes=permute_classes, seed=seed,
        )
        return np.asarray(self.classes_)[proba.argmax(axis=-1)]


class TabDPTTabTuneRegressor(_TabDPTTabTuneMixin, TabDPTRegressor):
    """``TabDPTRegressor`` (v1.3) with TabTune's conventions.

    ``predict`` returns the mean of the predicted bar distribution;
    ``output_type="full"`` returns upstream's ``FullPrediction`` and
    ``output_type="quantiles"`` a list of arrays, one per level.
    """

    def __init__(
        self,
        normalizer: str | None = "standard",
        missing_indicators: bool = False,
        clip_sigma: float = 8.0,
        feature_reduction: Literal["pca", "subsample"] = "pca",
        context_reduction: Literal["retrieval", "subsample"] = "subsample",
        faiss_metric: Literal["l2", "ip"] = "l2",
        device: str | None = None,
        use_flash: bool = True,
        compile: bool = True,
        model_weight_path: str | None = None,
        verbose: bool = False,
        n_ensembles: int = 8,
        context_size: int | None = DEFAULT_CONTEXT_SIZE,
        seed: int | None = 0,
        batch_size: int | None = None,
        inf_batch_size: int | None = None,
        model_path: str | None = None,
        cache_dir: str | None = None,
        checkpoint_file: str = DEFAULT_CHECKPOINT,
        checkpoint_revision: str | None = DEFAULT_REVISION,
        repo_id: str = DEFAULT_REPO_ID,
        allow_auto_download: bool = True,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        self._setup(
            mode="reg", normalizer=normalizer, missing_indicators=missing_indicators, clip_sigma=clip_sigma,
            feature_reduction=feature_reduction, context_reduction=context_reduction, faiss_metric=faiss_metric,
            device=device, use_flash=use_flash, compile=compile, model_weight_path=model_weight_path,
            verbose=verbose, n_ensembles=n_ensembles, context_size=context_size, seed=seed,
            batch_size=batch_size, inf_batch_size=inf_batch_size, model_path=model_path, cache_dir=cache_dir,
            checkpoint_file=checkpoint_file, checkpoint_revision=checkpoint_revision, repo_id=repo_id,
            allow_auto_download=allow_auto_download, tuning_strategy=tuning_strategy, task_type=task_type,
        )

    def fit(self, X, y):
        X = _to_float_frame(X)
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = np.asarray(y, dtype=np.float64).ravel()
        self._remember(X, y)
        self.n_features_in_ = X.shape[1]
        self._fit_arrays(X, y)
        return self

    def predict(
        self,
        X,
        n_ensembles: int | None = None,
        context_size=_UNSET,
        batch_size: int | None = None,
        seed=_UNSET,
        *,
        output_type: str = "mean",
        quantiles: list[float] | None = None,
    ):
        X = _to_float_frame(X)
        settings = self._resolve(n_ensembles, context_size, batch_size, seed)
        if output_type == "quantiles":
            full = TabDPTRegressor.predict(self, X, output_type="full", **settings)
            levels = [float(q) for q in (quantiles if quantiles is not None else [0.1, 0.5, 0.9])]
            return distribution_quantiles(full, levels)
        out = TabDPTRegressor.predict(self, X, output_type=output_type, **settings)
        if output_type == "mean":
            return np.asarray(out, dtype=np.float64).reshape(-1)
        return out

    def predict_distribution(self, X, **kwargs) -> FullPrediction:
        """Ensembled bar-distribution logits and bin borders in target units."""
        return self.predict(X, output_type="full", **kwargs)


# ----------------------------------------------------------------- fine-tuning


def apply_lora(model: nn.Module, peft_config: dict[str, Any] | None) -> list[nn.Parameter]:
    """Inject LoRA when ``peft_config`` is given and return the parameters to optimise."""
    if peft_config is None:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return list(model.parameters())

    from tabtune.TuningManager.peft_utils import apply_tabular_lora

    for parameter in model.parameters():
        parameter.requires_grad = False
    apply_tabular_lora("TabDPT", model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[TabDPT] LoRA trainable params: %s / %s (%.2f%%)",
        f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


@dataclass
class EpisodeData:
    """The fitted arrays episodes are drawn from, frozen when fine-tuning starts.

    ``X`` is imputed and scaled as at inference; ``y`` holds class codes or
    raw regression targets. Validation refits the estimator on a subset, so
    episodes must not read the estimator's (changing) arrays.
    """

    X: np.ndarray
    y: np.ndarray
    projection: torch.Tensor | None
    feature_reduction: str
    max_features: int

    @classmethod
    def from_estimator(cls, estimator) -> EpisodeData:
        projection = estimator.projection
        return cls(
            X=np.array(estimator.X_train, dtype=np.float32, copy=True),
            y=np.array(estimator.y_train, copy=True),
            projection=None if projection is None else projection.detach().clone(),
            feature_reduction=estimator.feature_reduction,
            max_features=int(estimator.max_features),
        )


def episode_inputs(
    data: EpisodeData,
    support: np.ndarray,
    query: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """``x_src (1, S+Q, max_features)`` and the support / query targets of one episode.

    Features are reduced to ``max_features`` the way inference reduces them
    (PCA basis or a random subset), then given a random column order, as
    each ensemble member does.
    """
    rows = np.concatenate([support, query])
    x = torch.as_tensor(data.X[rows], dtype=torch.float32, device=device)
    if x.shape[1] > data.max_features:
        if data.feature_reduction == "pca":
            x = x @ data.projection.to(device=device, dtype=x.dtype)
        else:
            keep = torch.as_tensor(rng.permutation(x.shape[1])[: data.max_features], device=device)
            x = x[:, keep]
    x = x[:, torch.as_tensor(rng.permutation(x.shape[1]), device=device)]
    x = pad_x(x.unsqueeze(0), data.max_features)
    return x, data.y[support], data.y[query]


def episode_loss(
    model: nn.Module,
    x_src: torch.Tensor,
    y_support: np.ndarray,
    y_query: np.ndarray,
    task: str,
    n_classes: int | None = None,
    class_perm: np.ndarray | None = None,
) -> torch.Tensor:
    """The model's own objective on one episode (call in train mode).

    Classification: cross-entropy over the first ``n_classes`` slots, with
    labels relabelled by ``class_perm``. Regression: the negative
    log-likelihood of the query targets under the predicted bar distribution
    (targets standardised with the support's mean and standard deviation, as
    at inference).
    """
    device = x_src.device
    if task == "classification":
        perm = np.arange(n_classes) if class_perm is None else np.asarray(class_perm)
        ys = torch.as_tensor(perm[np.asarray(y_support, dtype=np.int64)], dtype=torch.float32, device=device)
        yq = torch.as_tensor(perm[np.asarray(y_query, dtype=np.int64)], dtype=torch.long, device=device)
        out = model(x_src=x_src, y_src=ys.unsqueeze(0), is_cls=True)[:, 0, :n_classes].float()
        return nn.functional.cross_entropy(out, yq)

    ys = torch.as_tensor(np.asarray(y_support, dtype=np.float32), device=device)
    yq = torch.as_tensor(np.asarray(y_query, dtype=np.float32), device=device)
    ys_norm, mean_y, std_y = normalize_data(ys, return_mean_std=True)
    yq_norm = (yq - mean_y) / std_y
    out = model(x_src=x_src, y_src=ys_norm.unsqueeze(0), is_cls=False)[:, 0, :].float()
    logits = out[:, model.n_out:]
    borders = model.bin_borders(device)
    width = borders[1] - borders[0]
    inner = yq_norm.clamp(borders[0], borders[-1])
    bins = (torch.searchsorted(borders, inner, right=True) - 1).clamp(0, logits.shape[-1] - 1)
    log_prob = torch.log_softmax(logits, dim=-1).gather(-1, bins.unsqueeze(-1)).squeeze(-1)
    return (torch.log(width) - log_prob).mean()


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


def _take_rows(X, rows):
    return np.asarray(X)[rows]


def finetune(
    estimator,
    *,
    task: str,
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted TabDPT estimator, in place.

    ``params`` are ``EpisodicConfig`` fields (aliases accepted) plus
    ``eval_n_ensembles`` (ensemble size used for validation scoring; defaults
    to the estimator's ``n_ensembles``). The outcome is kept on the estimator
    as ``finetune_report_``; when no epoch beats the pretrained weights on the
    validation split, the pretrained weights are kept.
    """
    if not getattr(estimator, "is_fitted_", False) or getattr(estimator, "_tabtune_X_", None) is None:
        raise RuntimeError("Fit the TabDPT estimator before fine-tuning it.")
    model = estimator.model
    params = dict(params or {})
    eval_n_ensembles = params.pop("eval_n_ensembles", None)
    if task == "classification" and int(estimator.num_classes) > int(model.n_out):
        raise ValueError(
            f"TabDPT fine-tuning supports up to {model.n_out} classes (the native head width); got "
            f"{estimator.num_classes}. Inference handles more through mixed-radix ensembling, so use "
            "tuning_strategy='inference'."
        )

    config = EpisodicConfig.from_params(params, defaults=FINETUNE_DEFAULTS)
    device = torch.device(estimator.device)
    model.to(device)
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    trainable = apply_lora(model, peft_config)

    if task == "classification":
        all_classes = np.asarray(estimator.classes_)
        codes = np.searchsorted(all_classes, y_all).astype(np.int64)
        n_classes = len(all_classes)
        stratify = codes
    else:
        y_values = y_all.astype(float)
        y_scale = float(np.std(y_values)) or 1.0
        n_classes = None
        stratify = None

    data = EpisodeData.from_estimator(estimator)
    estimator._tabtune_frozen_projection_ = data.projection

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        x_src, y_support, y_query = episode_inputs(data, support, query, rng, device)
        perm = None
        if task == "classification" and estimator.permute_classes:
            perm = rng.permutation(n_classes)
        return episode_loss(model, x_src, y_support, y_query, task, n_classes=n_classes, class_perm=perm)

    def _evaluate(context: np.ndarray, holdout: np.ndarray) -> float:
        kwargs = {} if eval_n_ensembles is None else {"n_ensembles": int(eval_n_ensembles)}
        with estimator._internal_refit():
            estimator.fit(_take_rows(X_all, context), y_all[context])
            if task == "classification":
                proba = np.asarray(estimator.predict_proba(_take_rows(X_all, holdout), **kwargs), dtype=np.float64)
                proba = _align_proba(proba, np.asarray(estimator.classes_), all_classes)
                return log_loss(codes[holdout], proba)
            prediction = np.asarray(estimator.predict(_take_rows(X_all, holdout), **kwargs), dtype=float)
            return rmse(y_values[holdout], prediction) / y_scale

    try:
        report: FinetuneReport = run_episodic_finetune(
            name="TabDPT",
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
        # As freshly loaded (inference runs under inference_mode); the 0.2.x
        # fine-tuners rely on parameters that require gradients.
        for parameter in model.parameters():
            parameter.requires_grad = True
        with estimator._internal_refit():
            estimator.fit(X_all, y_all)
        estimator._tabtune_frozen_projection_ = None
    estimator.finetune_report_ = report
    estimator._tabtune_finetuned = True
    return estimator


__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_CONTEXT_SIZE",
    "DEFAULT_REPO_ID",
    "DEFAULT_REVISION",
    "EpisodeData",
    "FINETUNE_DEFAULTS",
    "TABDPT_LORA_EXCLUDE",
    "TABDPT_LORA_TARGETS",
    "TabDPTTabTuneClassifier",
    "TabDPTTabTuneModel",
    "TabDPTTabTuneRegressor",
    "UPSTREAM_VERSION",
    "apply_lora",
    "episode_inputs",
    "episode_loss",
    "finetune",
]
