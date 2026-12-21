"""Small helpers shared by the ``tabtune tabular`` commands.

Kept private: the public surfaces are :mod:`tabtune.sklearn`,
:mod:`tabtune.explain` and :class:`tabtune.TabularLeaderboard`.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "infer_task",
    "evaluate",
    "jsonable",
    "feature_names_of",
    "task_of",
    "explain_rows",
    "leaderboard",
]


def infer_task(y: Any) -> str:
    """Heuristic task inference: labels -> classification, continuous -> regression."""
    import pandas as pd

    s = pd.Series(y).dropna()
    if s.empty:
        return "classification"
    if (s.dtype == bool or s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(s.dtype)):
        return "classification"
    nunique = s.nunique()
    if pd.api.types.is_integer_dtype(s.dtype):
        return "classification" if nunique <= max(20, int(0.05 * len(s))) else "regression"
    values = s.to_numpy(dtype=float)
    if nunique <= 10 and np.allclose(values, np.round(values)):
        return "classification"
    return "regression"


def make_estimator(model: str, task: str, tuning_strategy: str = "inference",
                   license_mode: str = "research", model_params: dict | None = None):
    from ..sklearn import TabTuneClassifier, TabTuneRegressor

    cls = TabTuneClassifier if task == "classification" else TabTuneRegressor
    return cls(model=model, tuning_strategy=tuning_strategy,
               model_params=dict(model_params or {}), license_mode=license_mode)


def evaluate(est: Any, task: str, X_te: Any, y_te: Any) -> dict[str, Any]:
    """Hold-out metrics through :func:`tabtune.evaluation.metrics.compute_metrics`."""
    from ..evaluation.metrics import compute_metrics

    if task == "classification" and hasattr(est, "predict_proba"):
        proba = est.predict_proba(X_te)
        classes = np.asarray(est.classes_)
        pred = classes[np.argmax(proba, axis=1)]
        return compute_metrics(y_te, pred, proba, task_type=task, labels=classes)
    return compute_metrics(y_te, est.predict(X_te), task_type="regression")


def jsonable(value: Any) -> Any:
    """Recursively convert numpy / pandas values to plain JSON types (NaN -> None)."""
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if hasattr(value, "to_dict") and type(value).__name__ == "DataFrame":
        return jsonable(value.to_dict(orient="records"))
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def feature_names_of(model: Any) -> list[str] | None:
    """Training feature names of a fitted estimator or pipeline, if recorded."""
    for attr in ("feature_names_in_", "_columns_", "_columns", "feature_names"):
        names = getattr(model, attr, None)
        if names is not None and not callable(names):
            try:
                return [str(n) for n in list(names)]
            except TypeError:
                continue
    return None


def task_of(model: Any) -> str:
    """Return ``'classification'`` or ``'regression'`` for a fitted model."""
    for attr in ("task_type", "_task_type"):
        value = getattr(model, attr, None)
        if value in ("classification", "regression"):
            return value
    try:
        from sklearn.base import is_classifier

        if is_classifier(model):
            return "classification"
    except Exception:  # noqa: BLE001 - foreign objects
        pass
    if getattr(model, "classes_", None) is not None or hasattr(model, "predict_proba"):
        return "classification"
    return "regression"


def _top_features(phi: np.ndarray, names: Sequence[str], top_k: int) -> list[list[dict]]:
    k = max(1, min(int(top_k), len(names)))
    out = []
    for row in phi:
        order = np.argsort(-np.abs(row), kind="stable")[:k]
        out.append([{"feature": names[j], "attribution": float(row[j])} for j in order])
    return out


def _occlusion(model: Any, X: Any, background: Any, task: str) -> np.ndarray:
    """Single-feature occlusion sensitivity (Zeiler & Fergus, 2014): f(x) - f(x with x_j := median_j)."""
    import pandas as pd

    bg = background if background is not None else X
    n, d = X.shape
    blocks = []
    for col in X.columns:
        block = X.copy()
        series = bg[col]
        block[col] = (series.median() if pd.api.types.is_numeric_dtype(series)
                      else series.mode().iloc[0])
        blocks.append(block)
    stacked = pd.concat([X, *blocks], axis=0, ignore_index=True)
    if task == "classification" and hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(stacked))
        base, rest = proba[:n], proba[n:].reshape(d, n, -1)
        cls = np.argmax(base, axis=1)
        f0, fj = base[np.arange(n), cls], rest[:, np.arange(n), cls]
    else:
        pred = np.asarray(model.predict(stacked), dtype=float)
        f0, fj = pred[:n], pred[n:].reshape(d, n)
    return (f0[None, :] - fj).T


def explain_rows(model: Any, X: Any, background: Any = None, top_k: int = 5) -> dict[str, Any]:
    """Local attributions for the rows of ``X``.

    Uses :class:`tabtune.explain.ICLExplainer` (Shapley values over the
    in-context set) and falls back to occlusion when it cannot be built.
    """
    names = [str(c) for c in X.columns]
    task = task_of(model)
    try:
        from ..explain import ICLExplainer

        result = ICLExplainer(model, background=background).explain(X)
        arr = np.asarray(getattr(result, "values", result), dtype=float)
        if arr.ndim == 3:  # (n, d, K): positive class for binary, else predicted class
            if arr.shape[2] == 2:
                cols = np.ones(arr.shape[0], dtype=int)
            else:
                cols = np.argmax(np.abs(arr).sum(axis=1), axis=1)
            arr = arr[np.arange(arr.shape[0]), :, cols]
        method = "tabtune.explain.ICLExplainer"
    except Exception:  # noqa: BLE001 - any failure falls back to occlusion
        arr = _occlusion(model, X, background, task)
        method = "occlusion"
    return {"method": method, "feature_names": names, "attributions": jsonable(arr),
            "top_features": _top_features(arr, names, top_k)}


def leaderboard(X: Any, y: Any, models: Sequence[str], *, task: str | None = None,
                test_size: float = 0.25, random_state: int = 0,
                license_mode: str = "research") -> dict[str, Any]:
    """Fit each model zero-shot on one split and rank by the task's primary metric."""
    from sklearn.model_selection import train_test_split

    from ..evaluation.metrics import is_higher_better, primary_metric
    from ..registry import check_license, get_model_spec

    task = task or infer_task(y)
    strat = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=float(test_size),
                                              random_state=random_state, stratify=strat)
    rows, skipped = [], []
    for name in models:
        try:
            spec = get_model_spec(name)
            check_license(spec, license_mode)
        except Exception as exc:  # noqa: BLE001 - unknown model or licence refusal
            skipped.append({"model": name, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        row: dict[str, Any] = {"model": spec.name, "status": "ok"}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = make_estimator(spec.name, task, "inference", license_mode)
                t0 = time.perf_counter()
                est.fit(X_tr, y_tr)
                row["fit_seconds"] = time.perf_counter() - t0
                row.update(evaluate(est, task, X_te, y_te))
        except Exception as exc:  # noqa: BLE001 - record and continue the sweep
            row["status"] = f"failed: {type(exc).__name__}: {exc}"
        rows.append(row)
    rank_by = primary_metric(task)
    sign = -1.0 if is_higher_better(rank_by) else 1.0

    def key(r: dict[str, Any]) -> float:
        value = r.get(rank_by)
        return np.inf if value is None or not np.isfinite(value) else sign * value

    rows.sort(key=key)
    ok = [r for r in rows if r["status"] == "ok"]
    return jsonable({"task": task, "rank_by": rank_by, "n_train": len(X_tr), "n_test": len(X_te),
                     "rows": rows, "skipped": skipped, "best": ok[0]["model"] if ok else None})
