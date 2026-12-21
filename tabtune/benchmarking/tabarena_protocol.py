"""Protocol-faithful TabArena runner on the official OpenML task splits.

TabArena (Erickson et al., 2025, "TabArena: A Living Benchmark for Machine
Learning on Tabular Data", arXiv:2506.16791) evaluates on the OpenML
*tasks* of suite 457 with the task's own pre-computed repeated
cross-validation splits. This runner therefore never re-splits the data: it
uses ``openml.tasks.get_task(tid)`` and
``task.get_train_test_split_indices(fold=..., repeat=...)``.

Metrics follow the TabArena defaults for ``metric='auto'``: ROC-AUC for binary
classification, log loss for multiclass classification and RMSE for
regression. The long-format result carries both ``score`` (higher is better;
losses negated) and ``error`` (lower is better: ``1 - AUC``, log loss, RMSE)
so it plugs straight into :mod:`tabtune.benchmarking.aggregate`.

``openml`` is imported lazily; tests pass a fake ``task_loader`` or monkeypatch
``openml.tasks.get_task``.
"""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["TabArenaProtocol", "TABARENA_SUITE_ID", "RESULT_COLUMNS"]

TABARENA_SUITE_ID = 457

RESULT_COLUMNS = ["task", "fold", "repeat", "model", "task_type", "metric", "score", "error",
                  "fit_s", "predict_s", "status", "reason"]


def _import_openml():
    try:
        import openml
    except ImportError as exc:  # pragma: no cover - openml is a core dependency
        raise ImportError("TabArenaProtocol needs the 'openml' package: pip install openml") from exc
    return openml


def _task_type(task: Any, y: pd.Series) -> str:
    label = " ".join(str(getattr(task, attr, "")) for attr in ("task_type", "task_type_id"))
    label = (label + " " + type(task).__name__).lower()
    if "regression" in label:
        return "regression"
    if "classification" in label or "supervised_classification" in label:
        return "classification"
    from ._scoring import infer_task

    return infer_task(y)


def _load_xy(task: Any) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target of an OpenML task as pandas objects."""
    target = getattr(task, "target_name", None)
    get_dataset = getattr(task, "get_dataset", None)
    if get_dataset is not None:
        dataset = get_dataset()
        out = dataset.get_data(target=target or dataset.default_target_attribute)
        X, y = out[0], out[1]
    else:
        X, y = task.get_X_and_y()
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    y = y if isinstance(y, pd.Series) else pd.Series(np.asarray(y).ravel(), name=target)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def _metric_for(task_type: str, n_classes: int, metric: str) -> str:
    if metric != "auto":
        return metric
    if task_type == "regression":
        return "rmse"
    return "roc_auc" if n_classes == 2 else "log_loss"


def _score_error(metric: str, y_true, pred, classes) -> tuple[float, float]:
    """``(score, error)``: higher-is-better score and lower-is-better error."""
    from ._scoring import get_scorer

    task = "regression" if metric in ("rmse", "mae", "r2", "neg_rmse", "neg_mae") else \
        "classification"
    score = get_scorer(metric, task)(np.asarray(y_true), pred, classes)
    if metric in ("roc_auc", "accuracy", "balanced_accuracy"):
        return score, 1.0 - score
    if metric == "r2":
        return score, 1.0 - score
    return score, -score  # negated losses


def _instantiate(model: Any, task_type: str) -> Any:
    """Turn a ``models`` value into a fresh unfitted estimator/adapter."""
    if isinstance(model, str):
        from ..adapters.plugins import create

        return create(model, task_type=task_type)
    if isinstance(model, Mapping):
        return _instantiate(model[task_type], task_type)
    if hasattr(model, "fit_context"):
        return model.spawn() if hasattr(model, "spawn") else model
    if hasattr(model, "fit"):
        from sklearn.base import clone

        try:
            return clone(model)
        except Exception:
            import copy

            return copy.deepcopy(model)
    if callable(model):
        try:
            params = inspect.signature(model).parameters
        except (TypeError, ValueError):
            params = {}
        return model(task_type) if len(params) >= 1 else model()
    raise TypeError(f"unsupported model {model!r}")


class TabArenaProtocol:
    """Run models on TabArena / OpenML tasks with the official splits.

    Args:
        task_ids: OpenML task ids; ``None`` uses every task of ``suite_id``.
        suite_id: OpenML suite (457 = TabArena-v0.1).
        folds: Fold indices of the task's split to evaluate.
        repeats: Repeat indices.
        metric: ``'auto'`` (TabArena defaults) or a metric name understood by
            :func:`tabtune.benchmarking._scoring.get_scorer` (``'accuracy'``,
            ``'log_loss'``, ``'rmse'`` ...).
        task_loader: ``tid -> task``; defaults to ``openml.tasks.get_task``.
        max_train_rows: Optional stratification-free sub-sample of each
            training split (for smoke runs; ``None`` keeps the protocol exact).
        random_state: Seed for ``max_train_rows`` sub-sampling.
    """

    def __init__(
        self,
        task_ids: Iterable[int] | None = None,
        suite_id: int = TABARENA_SUITE_ID,
        folds: Iterable[int] = range(3),
        repeats: Iterable[int] = range(1),
        metric: str = "auto",
        *,
        task_loader: Callable[[int], Any] | None = None,
        max_train_rows: int | None = None,
        random_state: int = 0,
    ) -> None:
        self.task_ids = list(task_ids) if task_ids is not None else None
        self.suite_id = suite_id
        self.folds = list(folds)
        self.repeats = list(repeats)
        self.metric = metric
        self.task_loader = task_loader
        self.max_train_rows = max_train_rows
        self.random_state = random_state

    # ------------------------------------------------------------ data
    def resolve_task_ids(self) -> list[int]:
        """The task ids to run (fetches the suite when ``task_ids`` is ``None``)."""
        if self.task_ids is not None:
            return list(self.task_ids)
        openml = _import_openml()
        suite = openml.study.get_suite(self.suite_id)
        return list(suite.tasks)

    def get_task(self, tid: int) -> Any:
        if self.task_loader is not None:
            return self.task_loader(tid)
        return _import_openml().tasks.get_task(tid)

    def split(self, task: Any, X: pd.DataFrame, y: pd.Series, fold: int, repeat: int
              ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """Official train/test split of ``task`` for ``(fold, repeat)``."""
        train_idx, test_idx = task.get_train_test_split_indices(fold=fold, repeat=repeat)
        train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
        if np.intersect1d(train_idx, test_idx).size:
            raise ValueError("OpenML split has overlapping train and test indices")
        if self.max_train_rows is not None and len(train_idx) > self.max_train_rows:
            rng = np.random.default_rng(self.random_state)
            train_idx = np.sort(rng.choice(train_idx, self.max_train_rows, replace=False))
        return (X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx], y.iloc[test_idx])

    # ------------------------------------------------------------ run
    def _evaluate(self, model: Any, task_type: str, metric: str, classes,
                  X_tr, y_tr, X_te, y_te) -> dict[str, Any]:
        from ..adapters._align import align_proba
        from ..adapters.estimator import EstimatorAdapter

        obj = _instantiate(model, task_type)
        if not hasattr(obj, "fit_context"):
            obj = EstimatorAdapter(obj, task_type=task_type,
                                   classes=classes if task_type == "classification" else None)
        t0 = time.perf_counter()
        obj.fit_context(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        if task_type == "classification":
            proba = np.asarray(obj.predict_proba(X_te), dtype=float)
            own = getattr(obj, "classes_", None)
            pred = align_proba(proba, list(own), list(classes)) if own is not None else proba
        else:
            pred = np.asarray(obj.predict(X_te), dtype=float).ravel()
        predict_s = time.perf_counter() - t0
        score, error = _score_error(metric, y_te.to_numpy(), pred, classes)
        return {"score": score, "error": error, "fit_s": fit_s, "predict_s": predict_s}

    def run(self, models: Mapping[str, Any], max_tasks: int | None = None) -> pd.DataFrame:
        """Evaluate every model on every (task, fold, repeat).

        Args:
            models: ``name -> model``. A model is an sklearn estimator (cloned),
                a TabTune adapter, a registry name, a zero- or one-argument
                factory (``task_type`` is passed to a one-argument factory) or a
                ``{'classification': m, 'regression': m}`` mapping.
            max_tasks: Run at most this many tasks.

        Returns:
            Long DataFrame with :data:`RESULT_COLUMNS`. Failures are rows with
            ``status='failed'`` and the exception in ``reason``.
        """
        if not models:
            raise ValueError("models must name at least one model")
        rows: list[dict[str, Any]] = []
        tids = self.resolve_task_ids()
        if max_tasks is not None:
            tids = tids[:max_tasks]
        for tid in tids:
            try:
                task = self.get_task(tid)
                X, y = _load_xy(task)
            except Exception as exc:  # noqa: BLE001 - a broken task is recorded
                logger.warning("[Benchmark] task %s could not be loaded: %s", tid, exc)
                for name in models:
                    rows.append({"task": tid, "fold": None, "repeat": None, "model": name,
                                 "task_type": None, "metric": None, "score": np.nan,
                                 "error": np.nan, "fit_s": np.nan, "predict_s": np.nan,
                                 "status": "failed", "reason": f"load: {exc}"[:300]})
                continue
            task_type = _task_type(task, y)
            classes = np.unique(y.dropna()) if task_type == "classification" else None
            metric = _metric_for(task_type, len(classes) if classes is not None else 0,
                                 self.metric)
            for repeat in self.repeats:
                for fold in self.folds:
                    X_tr, y_tr, X_te, y_te = self.split(task, X, y, fold, repeat)
                    for name, model in models.items():
                        base = {"task": tid, "fold": fold, "repeat": repeat, "model": name,
                                "task_type": task_type, "metric": metric}
                        try:
                            res = self._evaluate(model, task_type, metric, classes,
                                                 X_tr, y_tr, X_te, y_te)
                            rows.append({**base, **res, "status": "ok", "reason": ""})
                        except Exception as exc:  # noqa: BLE001 - recorded, run continues
                            logger.warning("[Benchmark] %s failed on task %s fold %s: %s",
                                           name, tid, fold, exc)
                            rows.append({**base, "score": np.nan, "error": np.nan,
                                         "fit_s": np.nan, "predict_s": np.nan,
                                         "status": "failed",
                                         "reason": f"{type(exc).__name__}: {exc}"[:300]})
            logger.info("[Benchmark] task %s (%s, %s) done", tid, task_type, metric)
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)
