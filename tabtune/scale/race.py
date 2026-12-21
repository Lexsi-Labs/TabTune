"""Strategy race: pick the context strategy by measuring it, within a time budget.

``ScalePlan.auto(model, X, y=y, tune=True, budget_s=60)`` replaces the rule
table's context choice by a short **successive-halving race** on the actual
model and data:

1. a stratified holdout slice (``holdout_rows``, at most 20% of the rows) is
   set aside; candidates train on the remaining *pool*;
2. the admissible candidates are ``full`` (only when ``n <= R``, the row
   budget), ``bagging`` (``subsample`` when ``n <= 1.25 R``),
   ``retrieval``, ``coreset`` and ``router``; when the full context fits,
   ``bagging`` and ``coreset`` would be copies of it and are left out;
3. rung ``r`` trains every surviving candidate on ``n_r`` pool rows
   (doubling per rung up to ``race_rows``) and keeps the best half; the
   context budget is scaled with the rows, ``R_r = R x n_r / n`` (floored at
   ``min(R, 256)`` rows), so every rung sees the full-scale *context
   pressure* ``n / R`` and strategies behave as they would on the whole table;
4. before each run the elapsed time plus twice that candidate's previous run
   is compared with ``budget_s``; when it would overrun, the race stops and the
   best candidate of the last *complete* rung wins.

Scores: log-loss (``predict_proba``) for classification, falling back to
accuracy for models without probabilities; RMSE for regression. ``metric``
may name ``'log_loss'``, ``'accuracy'``, ``'balanced_accuracy'``, ``'rmse'``,
``'mae'`` or ``'r2'``, or be a callable ``metric(y_true, y_pred) -> float``
(probabilities aligned to the sorted labels for classification), lower is
better unless it has ``greater_is_better = True``.

Every run is a :class:`~tabtune.scale.ScaledModel` fitted on a copy of the
model (the caller's object is never conditioned) with a fixed chunk size (no
memory probe) on the plan's first device. The rows of the race end up in
``plan.race`` and in :meth:`~tabtune.scale.ScalePlan.explain`.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["RaceResult", "race_strategies", "METRICS"]

#: Metric name -> whether higher is better.
METRICS: dict[str, bool] = {"log_loss": False, "accuracy": True, "balanced_accuracy": True,
                            "rmse": False, "mae": False, "r2": True}

RACE_CANDIDATES = ("full", "bagging", "retrieval", "coreset", "router")
_MIN_CONTEXT = 256
#: Probability floor of the race log-loss: one zero-probability row costs at most 16 nats.
_LOG_LOSS_EPS = 1e-7
_RACE_CHUNK = 2_048
#: Plan-level overrides forwarded to every candidate plan.
_FORWARD = ("features", "feature_params", "classes", "class_params", "precision", "oom",
            "safety", "random_state", "wrapper", "max_features", "max_classes")


@dataclass
class RaceResult:
    """What :func:`race_strategies` measured.

    Attributes:
        winner: Winning strategy name, or ``None`` when no run completed.
        rows: One dict per run (strategy, params, rung, rows, context, score,
            seconds, status).
        metric: Metric name.
        greater_is_better: Direction of ``metric``.
        holdout_rows: Rows in the holdout slice.
        seconds: Wall time of the race.
        budget_s: The time budget.
        stopped_early: Whether the budget cut the race short.
    """

    winner: str | None
    rows: list[dict[str, Any]] = field(default_factory=list)
    metric: str = ""
    greater_is_better: bool = False
    holdout_rows: int = 0
    seconds: float = 0.0
    budget_s: float = 0.0
    stopped_early: bool = False

    def summary(self) -> str:
        """One-line description used in the plan's reasons."""
        best = [r for r in self.rows if r["status"] == "winner"]
        score = f" ({self.metric}={best[0]['score']:.4g})" if best else ""
        cut = ", stopped early by the budget" if self.stopped_early else ""
        return (f"strategy race: {self.winner!r} won{score} by successive halving on "
                f"{self.holdout_rows:,} holdout rows in {self.seconds:.1f}s of "
                f"{self.budget_s:g}s{cut}")


def _clip_proba(p: np.ndarray) -> np.ndarray:
    """Probabilities clipped to ``[1e-7, 1]`` and renormalised (the race log-loss floor)."""
    p = np.clip(np.asarray(p, dtype=float), _LOG_LOSS_EPS, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _resolve_metric(metric: Any, task: str, has_proba: bool) -> tuple[str, Callable, bool]:
    from sklearn import metrics as skm

    if callable(metric):
        name = getattr(metric, "__name__", "custom")
        return name, metric, bool(getattr(metric, "greater_is_better", False))
    if metric is None:
        metric = ("log_loss" if has_proba else "accuracy") if task == "classification" \
            else "rmse"
    if metric not in METRICS:
        raise ValueError(f"unknown race metric {metric!r}; expected one of {sorted(METRICS)} "
                         "or a callable(y_true, y_pred)")
    if task == "classification" and metric in ("rmse", "mae", "r2"):
        raise ValueError(f"metric {metric!r} is for regression")
    if task == "regression" and metric in ("log_loss", "accuracy", "balanced_accuracy"):
        raise ValueError(f"metric {metric!r} is for classification")
    if metric == "log_loss" and not has_proba:
        raise ValueError("metric 'log_loss' needs a model with predict_proba")
    fns: dict[str, Callable] = {
        "log_loss": lambda yt, p, labels: skm.log_loss(yt, _clip_proba(p), labels=labels),
        "accuracy": lambda yt, p, labels: skm.accuracy_score(yt, labels[np.argmax(p, axis=1)]),
        "balanced_accuracy": lambda yt, p, labels: skm.balanced_accuracy_score(
            yt, labels[np.argmax(p, axis=1)]),
        "rmse": lambda yt, p, labels: float(np.sqrt(np.mean((yt - p) ** 2))),
        "mae": lambda yt, p, labels: float(np.mean(np.abs(yt - p))),
        "r2": lambda yt, p, labels: skm.r2_score(yt, p),
    }
    return metric, fns[metric], METRICS[metric]


def _candidates(n_rows: int, budget: int | None) -> tuple[list[str], dict[str, str]]:
    skipped: dict[str, str] = {}
    if budget is None or n_rows <= budget:
        skipped["bagging"] = skipped["coreset"] = "the full context fits: same as full"
        return ["full", "retrieval", "router"], skipped
    skipped["full"] = f"n={n_rows:,} > R={budget:,}: outside the envelope"
    return [c for c in RACE_CANDIDATES if c != "full"], skipped


def _race_model(model: Any) -> Any:
    if model is None or isinstance(model, str):
        return model
    try:
        return copy.deepcopy(model)
    except Exception as exc:  # noqa: BLE001 - un-copyable models: race the original
        logger.warning("[Scale] race: could not copy %s (%s); racing on the object itself",
                       type(model).__name__, exc)
        return model


def race_strategies(
    model: Any,
    X: Any,
    y: Any,
    *,
    task: str,
    hardware: Any,
    plan: Any,
    plan_kw: Mapping[str, Any],
    budget_s: float = 60.0,
    metric: Any = None,
    race_rows: int = 20_000,
    holdout_rows: int = 2_000,
    random_state: int = 0,
) -> RaceResult:
    """Race the admissible context strategies for ``model`` on ``(X, y)``.

    Args:
        model: The model given to :meth:`ScalePlan.auto`.
        X: Training table (a DataFrame or array, not a shape).
        y: Labels.
        task: ``'classification'`` or ``'regression'``.
        hardware: The :class:`~tabtune.scale.Hardware` snapshot.
        plan: The rule-table plan (row budget, devices, precision).
        plan_kw: Plan-level overrides given to :meth:`ScalePlan.auto`.
        budget_s: Wall-time budget of the whole race.
        metric: See the module docstring.
        race_rows: Training rows at the last rung.
        holdout_rows: Upper bound of the holdout slice.
        random_state: Seed of the holdout split and the rung samples.

    Returns:
        A :class:`RaceResult`.
    """
    from ..adapters._align import align_proba
    from ..adapters._frames import to_pandas, to_series
    from ._base import full_classes, stratified_indices
    from .plan import ScalePlan, _default_params
    from .scaled import ScaledModel

    t_start = time.perf_counter()
    Xd = to_pandas(X).reset_index(drop=True)
    ys = to_series(y).reset_index(drop=True)
    if len(Xd) != len(ys):
        raise ValueError(f"X has {len(Xd)} rows but y has {len(ys)}")
    n, d = Xd.shape
    if n < 20:
        raise ValueError(f"the strategy race needs at least 20 labelled rows, got {n}")
    clf = task == "classification"
    labels = full_classes(ys) if clf else None
    rng = np.random.default_rng(random_state)
    h = int(max(1, min(holdout_rows, round(0.2 * n))))
    hold = stratified_indices(ys.to_numpy() if clf else None, h, rng, n=n)
    pool = np.setdiff1d(np.arange(n), hold)
    Xh, yh = Xd.iloc[hold], ys.iloc[hold].to_numpy()
    if not clf:
        yh = yh.astype(float)

    budget = plan.limits.get("row_budget")
    cands, skipped = _candidates(n, budget)
    R_eff = int(budget) if budget is not None else max(1, n // 4)
    race_model = _race_model(model)
    has_proba = clf and (race_model is None or isinstance(race_model, str)
                         or hasattr(race_model, "predict_proba"))
    metric_name, score_fn, higher = _resolve_metric(metric, task, has_proba)

    n_max = int(min(len(pool), max(race_rows, 1)))
    n_rungs = max(1, math.ceil(math.log2(len(cands))))
    floor_rows = int(min(n_max, max(64, 5 * (len(labels) if clf else 1))))
    sizes = sorted({max(floor_rows, n_max // 2 ** (n_rungs - 1 - r)) for r in range(n_rungs)})
    forward = {k: plan_kw[k] for k in _FORWARD if k in plan_kw}
    forward.setdefault("random_state", random_state)

    rows: list[dict[str, Any]] = []
    for name, why in skipped.items():
        rows.append({"strategy": name, "params": {}, "rung": None, "rows": None, "context": None,
                     "score": None, "seconds": 0.0, "status": f"skipped: {why}"})
    last_seconds: dict[str, float] = {}
    alive = list(cands)
    complete: dict[str, float] | None = None
    stopped = False
    for rung, n_r in enumerate(sizes):
        R_r = int(max(min(R_eff, _MIN_CONTEXT), round(R_eff * n_r / n)))
        sub_rng = np.random.default_rng(random_state + 1 + rung)
        sub = pool[stratified_indices(ys.iloc[pool].to_numpy() if clf else None, n_r, sub_rng,
                                      n=len(pool))]
        Xr, yr = Xd.iloc[sub].reset_index(drop=True), ys.iloc[sub].reset_index(drop=True)
        scores: dict[str, float] = {}
        for strategy in alive:
            elapsed = time.perf_counter() - t_start
            guess = 2.0 * last_seconds.get(strategy, 0.0)
            if (rung > 0 or scores) and elapsed + guess > budget_s:
                stopped = True
                rows.append({"strategy": strategy, "params": {}, "rung": rung, "rows": int(n_r),
                             "context": R_r, "score": None, "seconds": 0.0,
                             "status": "skipped: budget"})
                continue
            run_strategy = strategy
            if strategy == "bagging" and n_r / R_r <= 1.25:
                run_strategy = "subsample"
            params = _default_params(run_strategy, R_r, n_r / R_r, n_r) \
                if run_strategy != "full" else {}
            t0 = time.perf_counter()
            status, score = "ok", math.nan
            try:
                cand = ScalePlan.auto(race_model, (int(n_r), int(d)), task, hardware,
                                      n_classes=len(labels) if clf else None,
                                      strategy=run_strategy, strategy_params=params,
                                      max_context_rows=R_r, chunk_size=_RACE_CHUNK,
                                      devices=(plan.devices[0],), **forward)
                fitted = ScaledModel(race_model, plan=cand, task=task,
                                     hardware=hardware).fit(Xr, yr)
                if clf and has_proba:
                    proba = fitted.predict_proba(Xh)
                    pred = align_proba(proba, list(fitted.classes_), list(labels))
                elif clf:
                    hard = np.asarray(fitted.predict(Xh))
                    pred = (hard[:, None] == labels[None, :]).astype(float)
                else:
                    pred = np.asarray(fitted.predict(Xh), dtype=float)
                score = float(score_fn(yh, pred, labels) if not callable(metric)
                              else score_fn(yh, pred))
                if not math.isfinite(score):
                    raise ValueError(f"non-finite score {score}")
            except Exception as exc:  # noqa: BLE001 - a failing candidate just loses
                status = f"error: {type(exc).__name__}: {str(exc)[:80]}"
                score = -math.inf if higher else math.inf
                logger.warning("[Scale] race: %s failed at rung %d: %s", strategy, rung, exc)
            seconds = time.perf_counter() - t0
            last_seconds[strategy] = seconds
            scores[strategy] = score
            rows.append({"strategy": run_strategy, "params": dict(params), "rung": rung,
                         "rows": int(n_r), "context": R_r,
                         "score": score if math.isfinite(score) else None,
                         "seconds": round(seconds, 4), "status": status, "_key": strategy})
            logger.info("[Scale] race rung %d: %s on %d rows (R=%d) -> %s=%.4g in %.2fs",
                        rung, run_strategy, n_r, R_r, metric_name, score, seconds)
        if len(scores) < len(alive):
            if not complete:
                complete = scores or None
            break
        complete = scores
        keep = sorted(scores, key=lambda s: -scores[s] if higher else scores[s])
        alive = keep[:max(1, math.ceil(len(keep) / 2))]
        for row in rows:
            if row.get("rung") == rung and row.get("_key") in scores and row["status"] == "ok":
                row["status"] = "kept" if row["_key"] in alive else "eliminated"
        if len(alive) == 1:
            break

    winner = None
    if complete:
        winner = sorted(complete, key=lambda s: -complete[s] if higher else complete[s])[0]
        if not math.isfinite(complete[winner]):
            winner = None
    if winner is not None:
        last = max((i for i, r in enumerate(rows) if r.get("_key") == winner
                    and r["score"] is not None), default=None)
        if last is not None:
            rows[last]["status"] = "winner"
    for row in rows:
        row.pop("_key", None)
    seconds = time.perf_counter() - t_start
    result = RaceResult(winner, rows, metric_name, higher, int(h), seconds, float(budget_s),
                        stopped)
    logger.info("[Scale] %s", result.summary())
    return result
