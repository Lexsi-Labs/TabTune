"""Task inference and higher-is-better scorers for the benchmarking protocol."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["Scorer", "get_scorer", "infer_task"]


def infer_task(y: Any, max_classes: int = 30) -> str:
    """Guess ``'classification'`` or ``'regression'`` from a target vector.

    Non-numeric, boolean or categorical targets are classification. Numeric
    targets are classification when every value is integral and there are at
    most ``max_classes`` distinct values covering less than half the rows;
    otherwise regression.
    """
    s = pd.Series(np.asarray(y).ravel() if not isinstance(y, pd.Series) else y).dropna()
    if s.empty:
        raise ValueError("cannot infer the task from an all-missing target")
    if (
        s.dtype == bool
        or isinstance(s.dtype, pd.CategoricalDtype)
        or not pd.api.types.is_numeric_dtype(s)
    ):
        return "classification"
    values = s.to_numpy(dtype=float)
    n_unique = int(pd.unique(values).size)
    integral = bool(np.all(np.isfinite(values)) and np.all(np.mod(values, 1) == 0))
    if integral and n_unique <= max_classes and n_unique < max(2, 0.5 * len(values)):
        return "classification"
    return "regression"


@dataclass(frozen=True)
class Scorer:
    """A higher-is-better metric on aligned predictions.

    ``fn(y_true, pred, classes)`` where ``pred`` is ``(n, K)`` probabilities
    (columns follow ``classes``) for classification and ``(n,)`` for regression.
    """

    name: str
    fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]
    task: str

    def __call__(self, y_true, pred, classes=None) -> float:
        return float(self.fn(np.asarray(y_true), np.asarray(pred), classes))


def _labels_to_index(y, classes) -> np.ndarray:
    index = {c: i for i, c in enumerate(np.asarray(classes).tolist())}
    return np.array([index[v] for v in np.asarray(y).tolist()])


def _accuracy(y, p, classes):
    return float(np.mean(np.asarray(classes)[np.argmax(p, axis=1)] == y))


def _balanced_accuracy(y, p, classes):
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(y, np.asarray(classes)[np.argmax(p, axis=1)]))


def _roc_auc(y, p, classes):
    from sklearn.metrics import roc_auc_score

    idx = _labels_to_index(y, classes)
    if p.shape[1] == 2:
        return float(roc_auc_score(idx, p[:, 1]))
    present = np.unique(idx)
    p = p[:, present]
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    remap = {c: i for i, c in enumerate(present)}
    return float(roc_auc_score([remap[i] for i in idx], p, multi_class="ovr",
                               labels=list(range(len(present)))))


def _neg_log_loss(y, p, classes):
    idx = _labels_to_index(y, classes)
    eps = 1e-15
    picked = np.clip(p[np.arange(len(idx)), idx], eps, 1.0)
    return float(np.mean(np.log(picked)))


def _neg_brier(y, p, classes):
    idx = _labels_to_index(y, classes)
    onehot = np.eye(p.shape[1])[idx]
    return -float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def _r2(y, p, classes):
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - p) ** 2)) / ss if ss > 0 else 0.0


def _neg_rmse(y, p, classes):
    return -float(np.sqrt(np.mean((y - p) ** 2)))


def _neg_mae(y, p, classes):
    return -float(np.mean(np.abs(y - p)))


_SCORERS: dict[str, tuple[Callable, str]] = {
    "accuracy": (_accuracy, "classification"),
    "balanced_accuracy": (_balanced_accuracy, "classification"),
    "roc_auc": (_roc_auc, "classification"),
    "neg_log_loss": (_neg_log_loss, "classification"),
    "log_loss": (_neg_log_loss, "classification"),
    "neg_brier": (_neg_brier, "classification"),
    "r2": (_r2, "regression"),
    "neg_rmse": (_neg_rmse, "regression"),
    "rmse": (_neg_rmse, "regression"),
    "neg_mae": (_neg_mae, "regression"),
    "mae": (_neg_mae, "regression"),
}

DEFAULT_METRIC = {"classification": "roc_auc", "regression": "neg_rmse"}


def get_scorer(metric: str | Scorer | None, task: str) -> Scorer:
    """Return a :class:`Scorer`; ``None``/``'auto'`` gives ROC-AUC or negative RMSE.

    Loss names (``'log_loss'``, ``'rmse'``, ``'mae'``) are negated so that
    every scorer is higher-is-better.
    """
    if isinstance(metric, Scorer):
        return metric
    if metric in (None, "auto"):
        metric = DEFAULT_METRIC[task]
    try:
        fn, kind = _SCORERS[metric]
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(_SCORERS)}") from None
    if kind != task:
        raise ValueError(f"metric {metric!r} is for {kind}, not {task}")
    return Scorer(name=metric, fn=fn, task=task)
