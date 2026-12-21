"""TabTune estimators, fine-tuning and LoRA for Causilo 1.0 and Causilo 1.5.

The vendored tree is the upstream ``causilo`` 1.5.1 package, which contains
both model generations: ``v1_0`` (the network TabTune shipped as ``Causilo``
since 0.2.3) and ``v1_5``. Upstream picks the runtime from the checkpoint's
``architecture`` field, so one estimator class serves both and only
``model_version`` differs: ``Causilo`` keeps ``model_version="1.0"`` and
``Causilo15`` uses ``"1.5"``. Inference goes through upstream's estimators and
engines unchanged. Everything below is TabTune's.

Why fine-tuning needs its own forward
-------------------------------------
Causilo is an inference library. ``Engine.fit`` prepares a context without
touching weights, and every prediction path runs under ``torch.inference_mode``
(1.0) or ``run_inference``'s ``torch.no_grad`` (1.5); the 1.5 ``ModelRunner``
also refuses a model in train mode. The networks are ordinary modules, though:

* 1.0: ``v1_0.execution.runner.ModelRunner.predict(table, targets)`` maps
  ``(B, T+Q, F)`` and ``(B, T)`` targets to ``(B, Q, outputs)`` and keeps the
  autograd graph when it is not called under inference mode.
* 1.5: :func:`forward_v15` replays ``ModelRunner._predict_direct`` (feature
  embedding with context-fitted ECDF ranks, the paired column/row layers, row
  pooling, target-conditioned prediction layers and the head) directly on the
  ``nn`` modules, without the chunking and precision wrappers that detach. In
  eval mode it reproduces upstream's direct path to float32 round-off.

``finetune`` drives these under ``tabtune._internal.episodic_finetune``: each
episode takes one fitted ensemble member (feature view, feature signs or
permutation, class shift or target sign), a stratified support/query split of
the training part, and the model's native objective - cross-entropy over the
fitted class slots (over one ECOC code row's symbols above ten classes), or the
pinball loss at the 999 native quantile levels of the regression head.
Validation refits the estimator on the context rows and scores the held-out
rows through ``predict_proba`` / ``predict``, so the full ensemble is what gets
selected.
"""

from __future__ import annotations

import copy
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

from .estimators import (
    CausiloClassifier as _UpstreamClassifier,
)
from .estimators import (
    CausiloRegressor as _UpstreamRegressor,
)
from .estimators import (
    device_key,
    fit_options,
    invalidate_fit,
    memory_budget_key,
    publish_fitted_attributes,
)
from .model_selection import (
    MODEL_SOURCES,
    RUNTIME15_FORMAT,
    runtime_for,
    select_checkpoint,
)
from .serialization import STATE_SCHEMA, export_estimator, import_estimator, runtime_versions

logger = logging.getLogger(__name__)

#: Model names in TabTune's registry, keyed by upstream ``model_version``.
MODEL_NAMES = {"1.0": "Causilo", "1.5": "Causilo15"}

#: LoRA target substrings. ``Attention.projection`` is the packed Q/K/V matrix
#: (sliced and applied with ``F.linear`` / ``F._in_projection_packed``, so it
#: needs the functional-weight wrapper), ``output`` the attention and
#: feed-forward output projections, ``value``/``gate`` the SwiGLU inputs.
#: ``feature_embedding.projection`` (the cell embedder) matches too.
CAUSILO_LORA_TARGETS: tuple[str, ...] = ("projection", "output", "value", "gate")
CAUSILO_FUNCTIONAL_WEIGHT_LEAVES: tuple[str, ...] = ("projection",)
#: The prediction head's output rows are the class slots that the ensemble's
#: class shifts permute (and ECOC symbols above ten classes); ``*target*``
#: projections embed the context labels.
CAUSILO_LORA_EXCLUDE: tuple[str, ...] = ("head", "target")
#: 1.5 additionally keeps its learned query gains (``QueryScale``: context-
#: length and content gates on every attention) frozen.
CAUSILO15_LORA_TARGETS: tuple[str, ...] = CAUSILO_LORA_TARGETS
CAUSILO15_FUNCTIONAL_WEIGHT_LEAVES: tuple[str, ...] = CAUSILO_FUNCTIONAL_WEIGHT_LEAVES
CAUSILO15_LORA_EXCLUDE: tuple[str, ...] = ("head", "target", "scaling")

FINETUNE_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "steps_per_epoch": 30,
    "episodes_per_step": 2,
    "support_size": None,
    "max_support_size": 1024,
    "query_size": 256,
}


# ----------------------------------------------------------------- helpers


def _densify(X):
    if hasattr(X, "toarray"):
        return X.toarray()
    if isinstance(X, pd.DataFrame):
        sparse = [c for c in X.columns if isinstance(X[c].dtype, pd.SparseDtype)]
        if sparse:
            X = X.copy()
            for col in sparse:
                X[col] = X[col].sparse.to_dense()
    return X


def _take_rows(X, rows):
    if isinstance(X, pd.DataFrame):
        return X.iloc[rows]
    return np.asarray(X)[rows]


def model_version_of(engine) -> str:
    """``"1.0"`` or ``"1.5"`` for a fitted engine, from its checkpoint architecture."""
    return "1.5" if engine.source.architecture == RUNTIME15_FORMAT else "1.0"


def download_checkpoint(
    model_version: str, task: str, *, cache_dir=None, local_files_only: bool = False
) -> Path:
    """Fetch (or find in the cache) the pinned checkpoint folder for ``task``.

    Uses the same repository, revision and files as upstream, with an explicit
    cache directory and offline switch. Returns the folder holding
    ``config.json`` and ``model.safetensors``.
    """
    from huggingface_hub import snapshot_download

    source = select_checkpoint(model_version, task)
    root = snapshot_download(
        source.repository,
        revision=source.revision,
        allow_patterns=[f"{source.folder}/config.json", f"{source.folder}/model.safetensors"],
        cache_dir=None if cache_dir is None else str(cache_dir),
        local_files_only=bool(local_files_only),
        token=False,
    )
    return Path(root) / source.folder


def _bf16_projections(model: nn.Module, enabled: bool) -> None:
    """Refresh (or drop) 1.5's cached BF16 copies of the feed-forward output weights.

    On BF16-capable CUDA devices upstream caches ``output.weight`` in BF16 once
    per replica and uses that copy instead of the module. After the weights
    change the copy is stale, and a LoRA-wrapped output would be bypassed, so
    it is rebuilt from plain linears and dropped otherwise.
    """
    from .v1_5.nn.layers.feedforward import FeedForward

    for layer in model.modules():
        if not isinstance(layer, FeedForward):
            continue
        if enabled and type(layer.output) is nn.Linear:
            layer.prepare_bf16_output()
        else:
            layer._output_weight_bf16 = None
            layer._output_bias_bf16 = None


# -------------------------------------------------------------- estimators


class _TabTuneMixin:
    """TabTune conventions over upstream's estimators.

    * ``model_path`` (alias of upstream ``checkpoint_path``), ``cache_dir`` and
      ``local_files_only`` select where the pinned weights come from;
    * ``.model`` exposes the network (``AttributeError`` before the first fit);
    * refits keep fine-tuned weights, and pickling keeps them too;
    * the training frame is remembered for fine-tuning.
    """

    _task: str = "classification"

    #: tabtune.scale hook: ``use_kv_cache=True`` makes ``fit`` encode the
    #: context once (upstream's exact cached path) for every later predict.
    tabtune_context_cache = ("use_kv_cache", True)

    # ------------------------------------------------------------ weights

    @property
    def model(self) -> nn.Module:
        """The network, for fine-tuning and PEFT.

        Raises:
            AttributeError: Before the first fit. TabTune probes
                ``hasattr(model, 'model')``; ``hasattr`` only swallows
                AttributeError.
        """
        engine = getattr(self, "_engine", None)
        network = getattr(engine, "model", None) if engine is not None else None
        if network is None:
            raise AttributeError("Causilo loads its weights during fit; call fit() first.")
        return network

    def _resolve_checkpoint_request(self, task: str) -> tuple[str, str | None]:
        path = self.checkpoint_path
        if self.model_path is not None:
            if path is not None and str(path) != str(self.model_path):
                raise ValueError("Pass either model_path or checkpoint_path, not both.")
            path = self.model_path
        if path is None and (self.cache_dir is not None or self.local_files_only):
            path = download_checkpoint(
                self.model_version, task, cache_dir=self.cache_dir, local_files_only=self.local_files_only
            )
        return self.model_version, None if path is None else str(path)

    def _engine_for_fit(self, task: str):
        """Upstream ``engine_for_fit``, keeping fine-tuned weights across refits."""
        engine = getattr(self, "_engine", None)
        if (
            engine is not None
            and engine.model is not None
            and engine.task == task
            and (getattr(self, "_tabtune_finetuned", False) or getattr(self, "_tabtune_internal_fit_", False))
        ):
            return engine
        request = self._resolve_checkpoint_request(task)
        budgets = memory_budget_key(self.device_memory_budget_bytes)
        device = device_key(self.device)
        if (
            engine is not None
            and engine.model is not None
            and engine.task == task
            and getattr(self, "_tabtune_checkpoint_request_", None) == request
            and engine.device_request == device
            and getattr(engine, "memory_budgets", {}) == budgets
        ):
            return engine
        source = select_checkpoint(request[0], task, request[1])
        engine = runtime_for(source.architecture).make_engine(task, device, source, memory_budgets=budgets)
        self._engine = engine
        # Upstream's serialization reads ``_checkpoint_request``.
        self.__dict__["_checkpoint_request"] = request
        self._tabtune_checkpoint_request_ = request
        return engine

    def _fit_context(self, X, y, sample_count=None):
        invalidate_fit(self)
        engine = self._engine_for_fit(self._task)
        engine.fit(X, y, sample_count=sample_count, **fit_options(self, engine))
        publish_fitted_attributes(self)
        return self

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
            self._tabtune_y_ = np.asarray(y)

    def _install_model(self, model: nn.Module) -> None:
        """Attach an in-memory network (fine-tuned weights) to a fresh engine."""
        version = "1.5" if model.__class__.__module__.endswith("v1_5.nn.model") else "1.0"
        task = self._task
        source = MODEL_SOURCES[version, task]
        budgets = memory_budget_key(self.device_memory_budget_bytes)
        engine = runtime_for(source.architecture).make_engine(
            task, device_key(self.device), source, memory_budgets=budgets
        )
        model = model.to(engine.device).eval()
        if version == "1.5":
            engine._model_replicas = {engine.device: model}
            _bf16_projections(model, engine.bf16_output_projection)
        engine.model = model
        self._engine = engine

    # -------------------------------------------------------- persistence

    def __getstate__(self):
        engine = getattr(self, "_engine", None)
        if not (getattr(self, "_tabtune_finetuned", False) and engine is not None and engine.model is not None):
            return export_estimator(self)
        # Upstream saves the prepared context and reloads the pinned checkpoint
        # on restore, which would discard fine-tuned weights and LoRA adapters.
        # Keep the network and the training frame, and refit on restore.
        from . import __version__

        model = engine.model
        if any(t.device.type != "cpu" for t in model.state_dict().values()):
            model = copy.deepcopy(model).to("cpu")
        return {
            "schema": STATE_SCHEMA,
            "version": __version__,
            "dependencies": runtime_versions(),
            "parameters": self.get_params(deep=False),
            "fitted": None,
            "_tabtune_model_": model,
            "_tabtune_X_": self._tabtune_X_,
            "_tabtune_y_": self._tabtune_y_,
            "_tabtune_request_": getattr(self, "_tabtune_checkpoint_request_", None),
            "finetune_report_": getattr(self, "finetune_report_", None),
        }

    def __setstate__(self, saved):
        saved = dict(saved)
        model = saved.pop("_tabtune_model_", None)
        X, y = saved.pop("_tabtune_X_", None), saved.pop("_tabtune_y_", None)
        request = saved.pop("_tabtune_request_", None)
        report = saved.pop("finetune_report_", None)
        import_estimator(self, saved)
        if model is None:
            return
        self._install_model(model)
        self.__dict__["_checkpoint_request"] = request
        self._tabtune_checkpoint_request_ = request
        self._tabtune_finetuned = True
        if report is not None:
            self.finetune_report_ = report
        self.fit(X, y)


_COMMON_DOC = """
    TabTune parameters (in addition to upstream's):

    model_path : str or path-like, default=None
        Local ``model.safetensors`` (or its folder, with ``config.json``
        beside it). Alias of upstream ``checkpoint_path``.
    cache_dir : str or path-like, default=None
        Hugging Face cache directory for the pinned download.
    local_files_only : bool, default=False
        Use only files already in the cache (offline).
    tuning_strategy : str, default="inference"
        Set by TabTune's pipeline; ``finetune``/``peft`` run
        :func:`finetune`.
"""


class CausiloTabTuneClassifier(_TabTuneMixin, _UpstreamClassifier):
    """Upstream ``CausiloClassifier`` with TabTune's conventions (Causilo 1.0 by default)."""

    __doc__ = (__doc__ or "") + _COMMON_DOC
    _task = "classification"

    def __init__(
        self,
        n_estimators: int | None = None,
        *,
        mode: str | None = None,
        random_state: int | None = 42,
        device: str | list[str] | tuple[str, ...] = "auto",
        device_memory_budget_bytes=None,
        use_kv_cache: bool = False,
        retain_preprocessing: bool = True,
        checkpoint_path=None,
        model_version: str = "1.0",
        max_context: int | None = None,
        model_path=None,
        cache_dir=None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            n_estimators,
            mode=mode,
            random_state=random_state,
            device=device,
            device_memory_budget_bytes=device_memory_budget_bytes,
            use_kv_cache=use_kv_cache,
            retain_preprocessing=retain_preprocessing,
            checkpoint_path=checkpoint_path,
            model_version=model_version,
            max_context=max_context,
        )
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y, sample_count=None):
        X = _densify(X)
        y = np.asarray(y).ravel() if isinstance(y, (pd.Series, pd.DataFrame)) else y
        self._remember(X, y)
        return self._fit_context(X, y, sample_count)

    def predict_proba(self, X):
        return super().predict_proba(_densify(X))

    def predict(self, X):
        return super().predict(_densify(X))

    def predict_logits(self, X):
        return super().predict_logits(_densify(X))


class CausiloTabTuneRegressor(_TabTuneMixin, _UpstreamRegressor):
    """Upstream ``CausiloRegressor`` with TabTune's conventions (Causilo 1.0 by default)."""

    __doc__ = (__doc__ or "") + _COMMON_DOC
    _task = "regression"

    def __init__(
        self,
        n_estimators: int | None = None,
        *,
        mode: str | None = None,
        random_state: int | None = 42,
        device: str | list[str] | tuple[str, ...] = "auto",
        device_memory_budget_bytes=None,
        use_kv_cache: bool = False,
        retain_preprocessing: bool = True,
        checkpoint_path=None,
        model_version: str = "1.0",
        max_context: int | None = None,
        model_path=None,
        cache_dir=None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            n_estimators,
            mode=mode,
            random_state=random_state,
            device=device,
            device_memory_budget_bytes=device_memory_budget_bytes,
            use_kv_cache=use_kv_cache,
            retain_preprocessing=retain_preprocessing,
            checkpoint_path=checkpoint_path,
            model_version=model_version,
            max_context=max_context,
        )
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.tuning_strategy = tuning_strategy
        self.task_type = task_type

    def fit(self, X, y, sample_count=None):
        X = _densify(X)
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = np.asarray(y, dtype=float).ravel()
        self._remember(X, y)
        return self._fit_context(X, y, sample_count)

    def predict(self, X, **kwargs):
        return super().predict(_densify(X), **kwargs)


class Causilo15TabTuneClassifier(CausiloTabTuneClassifier):
    """Causilo 1.5 classifier: ``CausiloTabTuneClassifier`` with ``model_version="1.5"``.

    Defaults follow upstream 1.5.1: four ensemble members (two Base, two
    Robust views), ``mode="light"`` for one, all context rows
    (``max_context=None``), ECOC above ten classes.
    """

    def __init__(
        self,
        n_estimators: int | None = None,
        *,
        mode: str | None = None,
        random_state: int | None = 42,
        device: str | list[str] | tuple[str, ...] = "auto",
        device_memory_budget_bytes=None,
        use_kv_cache: bool = False,
        retain_preprocessing: bool = True,
        checkpoint_path=None,
        model_version: str = "1.5",
        max_context: int | None = None,
        model_path=None,
        cache_dir=None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            n_estimators, mode=mode, random_state=random_state, device=device,
            device_memory_budget_bytes=device_memory_budget_bytes, use_kv_cache=use_kv_cache,
            retain_preprocessing=retain_preprocessing, checkpoint_path=checkpoint_path,
            model_version=model_version, max_context=max_context, model_path=model_path,
            cache_dir=cache_dir, local_files_only=local_files_only,
            tuning_strategy=tuning_strategy, task_type=task_type,
        )


class Causilo15TabTuneRegressor(CausiloTabTuneRegressor):
    """Causilo 1.5 regressor: ``CausiloTabTuneRegressor`` with ``model_version="1.5"``.

    Defaults follow upstream 1.5.1: eight members (Base, Robust and
    Rank-Gaussian views), trimming one member from each end per four.
    """

    def __init__(
        self,
        n_estimators: int | None = None,
        *,
        mode: str | None = None,
        random_state: int | None = 42,
        device: str | list[str] | tuple[str, ...] = "auto",
        device_memory_budget_bytes=None,
        use_kv_cache: bool = False,
        retain_preprocessing: bool = True,
        checkpoint_path=None,
        model_version: str = "1.5",
        max_context: int | None = None,
        model_path=None,
        cache_dir=None,
        local_files_only: bool = False,
        tuning_strategy: str = "inference",
        task_type: str | None = None,
    ):
        super().__init__(
            n_estimators, mode=mode, random_state=random_state, device=device,
            device_memory_budget_bytes=device_memory_budget_bytes, use_kv_cache=use_kv_cache,
            retain_preprocessing=retain_preprocessing, checkpoint_path=checkpoint_path,
            model_version=model_version, max_context=max_context, model_path=model_path,
            cache_dir=cache_dir, local_files_only=local_files_only,
            tuning_strategy=tuning_strategy, task_type=task_type,
        )


def torch_module(estimator: Any) -> nn.Module:
    """The network behind a fitted Causilo estimator.

    Raises:
        RuntimeError: Before the first fit, which is what loads the weights.
    """
    engine = getattr(estimator, "_engine", None)
    model = getattr(engine, "model", None) if engine is not None else None
    if model is None:
        raise RuntimeError("Causilo loads its weights during fit; call fit() before asking for the torch module.")
    return model


# -------------------------------------------------------- training forward


def forward_v15(model: nn.Module, table: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Differentiable Causilo 1.5 forward: ``(B, T+Q, F)``, ``(B, T)`` -> ``(B, Q, outputs)``.

    The order of operations is upstream's ``ModelRunner._predict_direct``
    (``v1_5/execution/runner.py``) with the stage runners unrolled: ECDF ranks
    are fitted on the ``T`` context rows of each column, labels are added to the
    context cells, every column layer is followed by its paired row layer, the
    row latents are pooled, context labels are added again before the
    prediction layers, and the head scores the query rows. ``num_classes``
    keeps the first fitted class slots (``0`` for regression).
    """
    from .v1_5.execution.column import column_features
    from .v1_5.nn.ecdf import fit_ecdf_context
    from .v1_5.nn.model_config import ROW_LATENTS

    context_rows = targets.shape[-1]
    features = column_features(table)  # (B, F, R, 1): columns are batch axes
    context = fit_ecdf_context(features, context_rows)
    column_targets = targets.float().unsqueeze(1).expand(-1, features.shape[1], -1)
    cells = model.feature_embedding(features, context, column_targets).transpose(1, 2)  # (B, R, F, W)
    latents = None
    last = len(model.columns.layers) - 1
    for index, column in enumerate(model.columns.layers):
        cells = column(cells.transpose(1, 2).float(), context_rows).transpose(1, 2)
        updated = model.row.refine(cells, latents, layer_index=index)
        if index != last:
            latents, cells = updated.split((ROW_LATENTS, cells.shape[-2]), dim=-2)
    rows = model.row.pool_latents(updated)  # (B, R, ROW_LATENTS * W)
    conditioned = model.prediction.add_context_targets(rows, targets)
    output = model.prediction.head(model.prediction(conditioned, context_rows=context_rows))
    return output[..., :num_classes] if num_classes else output


def forward_v10(model: nn.Module, table: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Differentiable Causilo 1.0 forward through upstream's own ``ModelRunner.predict``."""
    from .v1_0.execution.runner import ModelRunner

    output = ModelRunner(model).predict(table, targets)
    return output[..., :num_classes] if num_classes else output


def native_quantile_levels(count: int, device=None) -> torch.Tensor:
    """The regression heads' native levels ``i / (count + 1)``, ``i = 1..count``."""
    return torch.arange(1, count + 1, device=device, dtype=torch.float32) / (count + 1)


def episode_loss(
    model: nn.Module,
    version: str,
    features: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    support: np.ndarray,
    query: np.ndarray,
    task: str,
    device: torch.device,
) -> torch.Tensor:
    """The native objective on one support/query split of one ensemble view.

    Classification: cross-entropy over the ``num_classes`` fitted slots, with
    the member's class shift (or ECOC code row) already applied to the
    targets. Regression: pinball loss of the sorted head outputs (the order
    statistics upstream reduces) at the native quantile levels, against the
    member's standardised, sign-flipped targets.
    """
    rows = np.concatenate([support, query])
    table = torch.as_tensor(features[rows], dtype=torch.float32, device=device).unsqueeze(0)
    y_support = torch.as_tensor(targets[support], dtype=torch.float32, device=device).unsqueeze(0)
    y_query = torch.as_tensor(targets[query], dtype=torch.float32, device=device)
    forward = forward_v15 if version == "1.5" else forward_v10
    output = forward(model, table, y_support, num_classes if task == "classification" else 0)[0].float()
    if task == "classification":
        return nn.functional.cross_entropy(output, y_query.long())
    quantiles = output.sort(dim=-1).values
    levels = native_quantile_levels(quantiles.shape[-1], quantiles.device)
    error = y_query.unsqueeze(-1) - quantiles
    return torch.maximum(levels * error, (levels - 1.0) * error).mean()


def ensemble_views(estimator) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Every fitted ``(features, targets, num_classes)`` view, rows in training order.

    Features are what the estimator feeds the network for each member (1.0:
    normalised and feature-permuted; 1.5: the member's feature view with its
    column signs). Targets are the member's class-shifted labels (per ECOC code
    row above ten classes) or its standardised, sign-flipped regression
    targets.
    """
    engine = getattr(estimator, "_engine", None)
    if engine is None or engine.model is None:
        raise RuntimeError("Causilo builds its context during fit; call fit() before fine-tuning.")
    state = engine.require_state()
    classification = engine.task == "classification"
    views: list[tuple[np.ndarray, np.ndarray, int]] = []
    if model_version_of(engine) == "1.0":
        datasets = state.code_datasets if state.code_datasets is not None else (state.dataset,)
        for dataset in datasets:
            for member in dataset.members_by_normalization():
                features = dataset.training_table(member.normalization)[:, member.feature_order]
                classes = len(member.class_order) if classification else 0
                views.append((
                    np.ascontiguousarray(features, dtype=np.float32),
                    np.asarray(dataset.targets_for(member)), classes,
                ))
        return views

    from .v1_5.data.dataset import PreparedDataset

    dataset = state.dataset
    if not hasattr(state, "runner"):
        # max_context sampled an independent context per member; episodes are
        # drawn from the full table with the same ensemble settings instead.
        options = fit_options(estimator, engine)
        dataset = PreparedDataset.prepare(
            estimator._tabtune_X_, estimator._tabtune_y_, task=engine.task,
            n_estimators=options["n_estimators"], random_state=options["random_state"],
        )
    train = dataset.training_table()
    for member in range(len(dataset.ensemble.feature_signs)):
        features = np.ascontiguousarray(dataset.signed_views(train, slice(member, member + 1))[0], dtype=np.float32)
        code_rows = range(dataset.code_rows) if dataset.code_rows else (None,)
        for code_row in code_rows:
            targets = dataset.targets_for(slice(member, member + 1), code_row=code_row)[0]
            views.append((features, np.asarray(targets), dataset.num_classes))
    return views


# ----------------------------------------------------------- fine-tuning


def apply_lora(model: nn.Module, peft_config: dict[str, Any] | None, model_name: str = "Causilo15") -> list[nn.Parameter]:
    """Inject LoRA when ``peft_config`` is given and return the parameters to optimise."""
    if peft_config is None:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return list(model.parameters())

    from tabtune.TuningManager.peft_utils import apply_tabular_lora

    for parameter in model.parameters():
        parameter.requires_grad = False
    apply_tabular_lora(model_name, model, peft_config=peft_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    tuned = sum(p.numel() for p in trainable)
    logger.info(
        "[%s] LoRA trainable params: %s / %s (%.2f%%)",
        model_name, f"{tuned:,}", f"{total:,}", 100.0 * tuned / max(1, total),
    )
    return trainable


def _align_proba(proba: np.ndarray, context_classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    if len(context_classes) == len(all_classes) and np.array_equal(context_classes, all_classes):
        return proba
    full = np.full((proba.shape[0], len(all_classes)), 1e-12, dtype=np.float64)
    full[:, np.searchsorted(all_classes, context_classes)] = proba
    return full


#: Names the pre-0.2.5 Causilo loop accepted; ``EpisodicConfig`` resolves the
#: rest of TabTune's vocabulary itself.
def _legacy_params(params: dict[str, Any] | None) -> dict[str, Any]:
    resolved = dict(params or {})
    ratio = resolved.pop("context_ratio", None)
    rows = resolved.pop("max_episode_rows", None)
    if rows is not None and "support_size" not in resolved and "query_size" not in resolved:
        ratio = 0.7 if ratio is None else float(ratio)
        resolved["support_size"] = max(2, int(int(rows) * ratio))
        resolved["query_size"] = max(1, int(rows) - resolved["support_size"])
    return resolved


def finetune(
    estimator,
    *,
    task: str,
    params: dict[str, Any] | None = None,
    peft_config: dict[str, Any] | None = None,
):
    """Validated episodic fine-tuning of a fitted Causilo 1.0 / 1.5 estimator, in place.

    The outcome is kept on the estimator as ``finetune_report_``; when no epoch
    beats the pretrained weights on the validation split, the pretrained
    weights are kept. The estimator is refitted on its training frame at the
    end, so its context and caches come from the kept weights.
    """
    engine = getattr(estimator, "_engine", None)
    if engine is None or engine.model is None or not hasattr(estimator, "_tabtune_X_"):
        raise RuntimeError("Fit the Causilo estimator before fine-tuning it (call fit first).")
    if engine.task != task:
        raise ValueError(f"The estimator was fitted for {engine.task}, not {task}.")
    version = model_version_of(engine)
    name = MODEL_NAMES[version]
    model = engine.model
    device = engine.device

    config = EpisodicConfig.from_params(_legacy_params(params), defaults=FINETUNE_DEFAULTS)
    X_all, y_all = estimator._tabtune_X_, np.asarray(estimator._tabtune_y_)
    views = ensemble_views(estimator)
    if any(len(features) != len(y_all) for features, _, _ in views):
        raise RuntimeError("The fitted context does not align with the training frame; refit before fine-tuning.")
    trainable = apply_lora(model, peft_config, name)
    if version == "1.5":
        _bf16_projections(model, False)

    if task == "classification":
        all_classes, codes = np.unique(y_all, return_inverse=True)
        stratify = codes.astype(np.int64)
    else:
        y_values = y_all.astype(float)
        y_scale = float(np.std(y_values)) or 1.0
        stratify = None

    def _episode_loss(support: np.ndarray, query: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        features, targets, classes = views[int(rng.integers(len(views)))]
        return episode_loss(model, version, features, targets, classes, support, query, task, device)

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
            name=name,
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
        if version == "1.5":
            _bf16_projections(model, engine.bf16_output_projection)
        with estimator._internal_refit():
            estimator.fit(X_all, y_all)
    estimator.finetune_report_ = report
    estimator._tabtune_finetuned = True
    return estimator


__all__ = [
    "CAUSILO15_FUNCTIONAL_WEIGHT_LEAVES",
    "CAUSILO15_LORA_EXCLUDE",
    "CAUSILO15_LORA_TARGETS",
    "CAUSILO_FUNCTIONAL_WEIGHT_LEAVES",
    "CAUSILO_LORA_EXCLUDE",
    "CAUSILO_LORA_TARGETS",
    "Causilo15TabTuneClassifier",
    "Causilo15TabTuneRegressor",
    "CausiloTabTuneClassifier",
    "CausiloTabTuneRegressor",
    "FINETUNE_DEFAULTS",
    "MODEL_NAMES",
    "apply_lora",
    "download_checkpoint",
    "ensemble_views",
    "episode_loss",
    "finetune",
    "forward_v10",
    "forward_v15",
    "model_version_of",
    "native_quantile_levels",
    "torch_module",
]
