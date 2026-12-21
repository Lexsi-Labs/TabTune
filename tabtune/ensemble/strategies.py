"""
TabTune Ensemble Strategies
============================


Strategies
----------
1. **WeightedAveraging** — probability/prediction averaging with uniform,
   performance-based, or inverse-error weights.
2. **GreedyEnsembleSelection** — iterative forward selection with
   replacement .
3. **StackingEnsemble** — meta-learner (LR / Ridge / GBDT / MLP) trained
   on cross-validated out-of-fold predictions .
4. **TemperatureScaledBlending** — per-model temperature calibration
    followed by weighted combination.
5. **CascadeStackingEnsemble** — multi-level cascade stacking with skip
   connections and final GES aggregation .
6. **RandomInitEnsemble** — deep ensembles via multiple random seeds
   per model .

"""

from __future__ import annotations

import logging
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax as sp_softmax
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

from .._internal.experimental import experimental_notice
from .._internal.probability import LOG_FLOOR as _LOG_FLOOR
from .._internal.probability import log_probs as _log_probs

logger = logging.getLogger(__name__)


def _experimental(name: str, detail: str = "") -> None:
    """One ``[ensemble] experimental: ...`` log line (called once per fit)."""
    experimental_notice("ensemble", name, detail, logger=logger)


_CLS_METRICS: Dict[str, Tuple[Any, bool]] = {
    "accuracy": (accuracy_score, True),
    "log_loss": (log_loss, False),
    "f1_score": (lambda y, p: f1_score(y, p, average="weighted"), True),
}

#: Classification metrics computed on probabilities rather than labels.
_PROBA_METRICS = ("log_loss",)

_REG_METRICS: Dict[str, Tuple[Any, bool]] = {
    "mse": (mean_squared_error, False),
    "rmse": (lambda y, p: float(np.sqrt(mean_squared_error(y, p))), False),
    "r2": (r2_score, True),
    "mae": (mean_absolute_error, False),
}


def _get_metric_fn(
    metric_name: str, task_type: str = "classification"
) -> Tuple[Any, bool]:
    """Return ``(metric_fn, higher_is_better)`` for *metric_name*.

    Parameters
    ----------
    metric_name : str
        One of ``accuracy``, ``log_loss``, ``f1_score`` (classification) or
        ``mse``, ``rmse``, ``r2``, ``mae`` (regression).
    task_type : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    tuple
        ``(callable, bool)`` where *callable* is ``fn(y_true, y_pred)`` and
        *bool* indicates whether higher values are better.

    Raises
    ------
    ValueError
        If *metric_name* is not recognised for the given *task_type*.
    """
    metrics = _CLS_METRICS if task_type == "classification" else _REG_METRICS
    if metric_name not in metrics:
        raise ValueError(
            f"Unknown metric '{metric_name}' for task_type='{task_type}'. "
            f"Available: {list(metrics.keys())}"
        )
    return metrics[metric_name]


def _labels_to_column_indices(
    y: np.ndarray, n_columns: int, classes: Optional[Any] = None
) -> np.ndarray:
    """Map classification labels to probability-column indices.

    With ``classes`` (the label of each column, in column order) the labels
    are looked up there. Without it they must already be whole numbers in
    ``0..n_columns-1``; anything else raises instead of being scored against
    the wrong columns.
    """
    y = np.asarray(y)
    if classes is not None:
        classes = np.asarray(classes)
        if len(classes) != n_columns:
            raise ValueError(
                f"classes has {len(classes)} entries but the probabilities have "
                f"{n_columns} columns."
            )
        index = {c: i for i, c in enumerate(classes.tolist())}
        unknown = sorted({v for v in y.tolist() if v not in index}, key=str)
        if unknown:
            raise ValueError(f"y_val labels not in classes: {unknown[:10]}")
        return np.array([index[v] for v in y.tolist()], dtype=int)
    if y.dtype.kind in "iub" or (
        y.dtype.kind == "f" and np.all(np.isfinite(y)) and np.all(y == np.round(y))
    ):
        idx = y.astype(int)
        if idx.size == 0 or (idx.min() >= 0 and idx.max() < n_columns):
            return idx
    raise ValueError(
        "y_val must hold probability-column indices 0.."
        f"{n_columns - 1}, or pass classes= (the label of each column, e.g. a "
        "fitted model's classes_) to map the original labels."
    )


def _probas_to_preds(probas: np.ndarray) -> np.ndarray:
    """Convert a ``(n, k)`` probability matrix to ``(n,)`` class predictions."""
    if probas.ndim != 2:
        raise ValueError(
            f"Expected 2-D probability array, got shape {probas.shape}."
        )
    return np.argmax(probas, axis=1)


def _validate_model_outputs(
    model_outputs: Dict[str, np.ndarray],
    *,
    min_models: int = 1,
    context: str = "",
) -> None:
    """Sanity-check *model_outputs* dict.

    Raises
    ------
    ValueError
        If the dict is empty, has < *min_models* entries, or contains
        arrays with inconsistent first-dimension sizes.
    """
    tag = f"[{context}] " if context else ""
    if not model_outputs:
        raise ValueError(f"{tag}model_outputs is empty -- nothing to ensemble.")
    if len(model_outputs) < min_models:
        raise ValueError(
            f"{tag}Expected at least {min_models} models, "
            f"got {len(model_outputs)}."
        )
    sizes = {name: arr.shape[0] for name, arr in model_outputs.items()}
    unique_sizes = set(sizes.values())
    if len(unique_sizes) > 1:
        raise ValueError(
            f"{tag}Inconsistent sample counts across model outputs: {sizes}"
        )


def _to_numpy(y: Any) -> np.ndarray:
    """Coerce *y* (Series / list / array) to a 1-D numpy array."""
    if hasattr(y, "values"):
        return np.asarray(y.values)
    return np.asarray(y)


# ---------------------------------------------------------------------------
# Array-level helpers shared by the strategy classes
# ---------------------------------------------------------------------------

_PROB_EPS = 1e-15


def _score_output(
    metric: str,
    metric_fn: Any,
    y: np.ndarray,
    output: np.ndarray,
    task_type: str,
) -> float:
    """Score one model output with *metric*.

    Probability metrics (``log_loss``) see the probabilities;
    label metrics (accuracy, F1) see the argmax. ``y`` holds
    probability-column indices.
    """
    if task_type == "classification" and output.ndim == 2:
        # A member narrower than the label set cannot be scored. Check it here
        # rather than rely on the metric raising: some scikit-learn releases
        # return a score for log_loss when y holds a label outside ``labels``.
        y_arr = np.asarray(y)
        if y_arr.size and np.issubdtype(y_arr.dtype, np.number) and (
            np.nanmax(y_arr) >= output.shape[1] or np.nanmin(y_arr) < 0
        ):
            raise ValueError(
                f"output has {output.shape[1]} probability columns but y holds "
                f"class index {int(np.nanmax(y_arr))}"
            )
        if metric in _PROBA_METRICS:
            return float(metric_fn(y, output, labels=np.arange(output.shape[1])))
        return float(metric_fn(y, _probas_to_preds(output)))
    return float(metric_fn(y, output))


def _finite_members(
    model_outputs: Dict[str, np.ndarray], context: str
) -> Dict[str, np.ndarray]:
    """Drop members whose outputs contain NaN or infinite values (with a warning).

    A non-finite member would otherwise be chosen by an ``argmin`` over
    losses (NaN compares as smallest) or make an optimiser fail silently.
    Raises ``ValueError`` when no member is left.
    """
    bad = [
        name for name, arr in model_outputs.items()
        if not np.all(np.isfinite(np.asarray(arr, dtype=float)))
    ]
    if not bad:
        return model_outputs
    if len(bad) == len(model_outputs):
        raise ValueError(f"[{context}] every member output contains NaN or inf values.")
    logger.warning(
        "[%s] Dropping member(s) with NaN or inf outputs: %s", context, bad
    )
    return {k: v for k, v in model_outputs.items() if k not in bad}


def _softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _stack_outputs(
    model_outputs: Dict[str, np.ndarray], names: List[str]
) -> np.ndarray:
    """``(M, n, K)`` (classification) or ``(M, n)`` (regression) array."""
    return np.stack([np.asarray(model_outputs[n], dtype=float) for n in names], axis=0)


def _greedy_loss_counts(
    P: np.ndarray,
    y: np.ndarray,
    metric: str,
    ensemble_size: int,
    with_replacement: bool = True,
) -> np.ndarray:
    """Caruana forward selection on a probability loss, vectorised over members.

    ``P`` is ``(M, n, K)`` member probabilities and ``y`` column indices;
    the loss is the log-loss of the averaged probabilities (``metric`` must be
    ``"log_loss"``). Returns the ``(M,)`` selection counts. Candidates with a
    non-finite loss are skipped.
    """
    if metric != "log_loss":
        raise ValueError(f"unsupported loss {metric!r}")
    M = P.shape[0]
    counts = np.zeros(M, dtype=int)
    rows = np.arange(P.shape[1])
    # Only the true-class column matters for the arithmetic log-loss.
    src = P[:, rows, y]  # (M, n)
    run = np.zeros_like(src[0])
    for k in range(max(int(ensemble_size), 0)):
        avg = (run[None] + src) / (k + 1)
        losses = -np.log(np.clip(avg, _PROB_EPS, None)).mean(axis=1)
        if not with_replacement:
            losses = np.where(counts > 0, np.inf, losses)
        losses = np.where(np.isfinite(losses), losses, np.inf)
        if not np.isfinite(losses).any():
            break
        j = int(np.argmin(losses))
        counts[j] += 1
        run = run + src[j]
    return counts


def ensemble_diagnostics(
    model_outputs: Dict[str, np.ndarray],
    y: Any,
    weights: Optional[Dict[str, float]] = None,
    task_type: str = "classification",
) -> Dict[str, Any]:
    """Exact ambiguity (diversity) decompositions of an ensemble's loss.

    For each loss the combiner that matches it is used, so that
    ``ensemble_loss == average_member_loss - diversity`` holds exactly
    (Wood et al. 2023):

    * squared error (regression): weighted arithmetic mean of predictions,
      ``diversity = sum_m w_m (f_m - f_bar)^2``;
    * Brier score (classification): weighted arithmetic mean of probability
      vectors, ``diversity = sum_m w_m ||p_m - p_bar||^2``;
    * log-loss (classification): normalised weighted geometric mean,
      ``diversity = sum_m w_m KL(q || p_m)``.

    Parameters
    ----------
    model_outputs : dict[str, ndarray]
        Member probabilities ``(n, K)`` or predictions ``(n,)``.
    y : array-like
        Probability-column indices (classification) or targets.
    weights : dict[str, float] or None
        Combination weights (normalised here); uniform when ``None``.
    task_type : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    dict
        One entry per loss (``"log_loss"`` and ``"brier"``, or
        ``"squared_error"``), each with ``average_member_loss``,
        ``diversity``, ``ensemble_loss`` and ``residual`` (the identity's
        numerical error); plus ``member_losses``, ``weights`` and, for
        classification, ``disagreement_rate`` (share of rows on which the
        members' argmax labels are not all equal).
    """
    _validate_model_outputs(model_outputs, context="ensemble_diagnostics")
    names = list(model_outputs.keys())
    if weights is None:
        w = np.full(len(names), 1.0 / len(names))
    else:
        w = np.array([float(weights.get(n, 0.0)) for n in names])
        if w.sum() <= 0:
            raise ValueError("weights must have a positive sum.")
        w = w / w.sum()
    P = _stack_outputs(model_outputs, names)
    y = _to_numpy(y)
    out: Dict[str, Any] = {"weights": dict(zip(names, w.tolist()))}
    if task_type == "classification":
        y = _labels_to_column_indices(y, P.shape[2])
        rows = np.arange(P.shape[1])
        onehot = np.eye(P.shape[2])[y]
        # Brier with the arithmetic pool.
        pbar = np.tensordot(w, P, axes=1)
        mem_b = ((P - onehot[None]) ** 2).sum(axis=2).mean(axis=1)
        div_b = float(np.tensordot(w, ((P - pbar[None]) ** 2).sum(axis=2).mean(axis=1), axes=1))
        ens_b = float(((pbar - onehot) ** 2).sum(axis=1).mean())
        avg_b = float(w @ mem_b)
        # Log-loss with the normalised geometric pool.
        L = _log_probs(P)
        z = np.tensordot(w, L, axes=1)
        zmax = z.max(axis=1, keepdims=True)
        logq = z - zmax - np.log(np.exp(z - zmax).sum(axis=1, keepdims=True))
        q = np.exp(logq)
        mem_l = -L[:, rows, y].mean(axis=1)
        kl = (q[None] * (logq[None] - L)).sum(axis=2).mean(axis=1)
        div_l = float(w @ kl)
        ens_l = float(-logq[rows, y].mean())
        avg_l = float(w @ mem_l)
        labels = P.argmax(axis=2)
        out["log_loss"] = {
            "average_member_loss": avg_l, "diversity": div_l,
            "ensemble_loss": ens_l, "residual": ens_l - (avg_l - div_l),
        }
        out["brier"] = {
            "average_member_loss": avg_b, "diversity": div_b,
            "ensemble_loss": ens_b, "residual": ens_b - (avg_b - div_b),
        }
        out["member_losses"] = {
            n: {"log_loss": float(a), "brier": float(b)}
            for n, a, b in zip(names, mem_l, mem_b)
        }
        out["disagreement_rate"] = float(np.mean((labels != labels[:1]).any(axis=0)))
    else:
        y = y.astype(float)
        fbar = w @ P
        mem = ((P - y[None]) ** 2).mean(axis=1)
        div = float(w @ ((P - fbar[None]) ** 2).mean(axis=1))
        ens = float(((fbar - y) ** 2).mean())
        avg = float(w @ mem)
        out["squared_error"] = {
            "average_member_loss": avg, "diversity": div,
            "ensemble_loss": ens, "residual": ens - (avg - div),
        }
        out["member_losses"] = {n: {"squared_error": float(m)} for n, m in zip(names, mem)}
    return out


class WeightedAveraging:
    """Combine model outputs via weighted averaging.

    Supports three weighting schemes:

    * **uniform** -- equal weight for every model (``weight_scheme="uniform"``).
    * **performance** -- weight proportional to validation score
      (``weight_scheme="performance"``, default when *weights* is ``None``).
    * **inverse_error** -- weight proportional to ``1 / (1 - score + eps)``
      (``weight_scheme="inverse_error"``).
    * **manual** -- supply an explicit *weights* dict in :meth:`fit`.

    For classification the strategy averages probability matrices; for
    regression it averages point predictions.

    Experimental (classification, ``weight_scheme="uniform"`` only):
    ``pooling="geometric"`` averages the members' log-probabilities
    (normalised geometric mean, i.e. averaging logits) instead of their
    probabilities and then fits one temperature on the validation rows. It
    uses the pooling of :mod:`tabtune.scale` and the temperature fit of
    :class:`tabtune.uncertainty.Recalibrator`.

    Parameters
    ----------
    task_type : str
        ``"classification"`` or ``"regression"``.
    weight_scheme : str
        ``"uniform"``, ``"performance"`` (default), or ``"inverse_error"``.
    pooling : str
        ``"arithmetic"`` (default) or ``"geometric"`` (experimental; needs
        ``weight_scheme="uniform"``).

    Attributes
    ----------
    weights_ : dict[str, float] | None
        Normalised per-model weights (available after :meth:`fit`).
    model_names_ : list[str] | None
        Model identifiers in insertion order.
    temperature_ : float
        Temperature applied after geometric pooling (1.0 otherwise).
    """

    def __init__(
        self,
        task_type: str = "classification",
        weight_scheme: str = "performance",
        pooling: str = "arithmetic",
    ) -> None:
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        if weight_scheme not in ("uniform", "performance", "inverse_error"):
            raise ValueError(
                f"weight_scheme must be 'uniform', 'performance', or "
                f"'inverse_error', got '{weight_scheme}'."
            )
        if pooling not in ("arithmetic", "geometric"):
            raise ValueError(
                f"pooling must be 'arithmetic' or 'geometric', got '{pooling}'."
            )
        if pooling == "geometric" and (
            task_type != "classification" or weight_scheme != "uniform"
        ):
            raise ValueError(
                "pooling='geometric' is for classification with "
                "weight_scheme='uniform' only (with fitted weights it lost to "
                "arithmetic pooling)."
            )
        self.task_type = task_type
        self.weight_scheme = weight_scheme
        self.pooling = pooling
        self.weights_: Optional[Dict[str, float]] = None
        self.model_names_: Optional[List[str]] = None
        self.temperature_: float = 1.0

    def fit(
        self,
        model_outputs: Dict[str, np.ndarray],
        y_val: np.ndarray,
        metric: str = "accuracy",
        weights: Optional[Dict[str, float]] = None,
    ) -> "WeightedAveraging":
        """Learn per-model weights from validation performance.

        Parameters
        ----------
        model_outputs : dict[str, ndarray]
            ``{model_name: predictions_or_probabilities}`` on the validation
            set.  For classification with probability outputs each value
            should be ``(n, k)``; for regression ``(n,)``.
        y_val : array-like of shape ``(n,)``
            True validation labels / targets.
        metric : str
            Metric for computing performance-based weights.
        weights : dict[str, float] or None
            If provided, use directly (will be normalised to sum to 1).

        Returns
        -------
        self
        """
        _validate_model_outputs(model_outputs, context="WeightedAveraging.fit")
        model_outputs = _finite_members(model_outputs, "WeightedAveraging")
        self.model_names_ = list(model_outputs.keys())
        y_val = _to_numpy(y_val)
        self.temperature_ = 1.0
        if self.pooling == "geometric":
            if weights is not None:
                raise ValueError("pooling='geometric' uses uniform weights; drop weights=.")
            return self._fit_geometric(model_outputs, y_val)
        if weights is not None:
            missing = set(self.model_names_) - set(weights.keys())
            if missing:
                raise ValueError(
                    f"[WeightedAveraging] Manual weights missing for: {missing}"
                )
            total = sum(weights[k] for k in self.model_names_)
            if total <= 0:
                raise ValueError(
                    "[WeightedAveraging] Sum of manual weights must be > 0."
                )
            self.weights_ = {k: weights[k] / total for k in self.model_names_}
            logger.info("[WeightedAveraging] Using manual weights: %s", self.weights_)
            return self

        if self.weight_scheme == "uniform":
            n = len(self.model_names_)
            self.weights_ = {k: 1.0 / n for k in self.model_names_}
            logger.info("[WeightedAveraging] Uniform weights assigned.")
            return self

        metric_fn, higher_is_better = _get_metric_fn(metric, self.task_type)
        scores: Dict[str, float] = {}
        failed: List[str] = []
        for name, output in model_outputs.items():
            try:
                scores[name] = _score_output(
                    metric, metric_fn, y_val, output, self.task_type
                )
                if not np.isfinite(scores[name]):
                    raise ValueError(f"non-finite score {scores[name]}")
            except Exception as exc:
                logger.warning(
                    "[WeightedAveraging] Could not score model '%s': %s. "
                    "Assigning zero weight.", name, exc,
                )
                failed.append(name)
        if not scores or len(failed) == len(model_outputs):
            n = len(self.model_names_)
            self.weights_ = {k: 1.0 / n for k in self.model_names_}
            logger.warning(
                "[WeightedAveraging] No model could be scored; uniform weights."
            )
            return self
        scores = {k: v for k, v in scores.items() if k not in failed}

        if self.weight_scheme == "inverse_error":
            eps = 1e-6
            if higher_is_better:
                raw = {k: 1.0 / (1.0 - v + eps) for k, v in scores.items()}
            else:
                raw = {k: 1.0 / (v + eps) for k, v in scores.items()}
        else:  # "performance"
            if not higher_is_better:
                max_score = max(scores.values()) + 1e-8
                raw = {k: max_score - v for k, v in scores.items()}
            else:
                # Scores such as r2 can be negative; a negative weight would
                # flip that model's contribution, so clip at zero.
                raw = {k: max(v, 0.0) for k, v in scores.items()}
        raw.update({k: 0.0 for k in failed})
        if sum(raw.values()) <= 0:
            raw = {k: (0.0 if k in failed else 1.0) for k in raw}

        total = sum(raw.values()) + 1e-10
        self.weights_ = {k: v / total for k, v in raw.items()}
        logger.info(
            "[WeightedAveraging] Weights (%s): %s",
            self.weight_scheme, self.weights_,
        )
        return self

    def _geometric(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        from ..scale._aggregate import pool

        names = [n for n in self.model_names_ if n in model_outputs]
        if not names:
            raise RuntimeError("[WeightedAveraging] No valid model outputs to combine.")
        pooled, _ = pool(_stack_outputs(model_outputs, names), pooling="geometric",
                         floor=_LOG_FLOOR)
        return pooled

    def _fit_geometric(
        self, model_outputs: Dict[str, np.ndarray], y_val: np.ndarray
    ) -> "WeightedAveraging":
        from ..uncertainty._scaling import fit_temperature

        _experimental("WeightedAveraging(pooling='geometric')")
        n = len(self.model_names_)
        self.weights_ = {k: 1.0 / n for k in self.model_names_}
        pooled = self._geometric(model_outputs)
        y_idx = _labels_to_column_indices(y_val, pooled.shape[1])
        self.temperature_, _ = fit_temperature(pooled, y_idx)
        logger.info("[WeightedAveraging] geometric pool: T=%.4f", self.temperature_)
        return self

    def predict_proba(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return weighted average of probability matrices.

        Returns
        -------
        ndarray of shape ``(n, k)``
        """
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        _validate_model_outputs(model_outputs, context="WeightedAveraging.predict_proba")
        if getattr(self, "pooling", "arithmetic") == "geometric":
            from ..uncertainty._scaling import apply_temperature

            return apply_temperature(self._geometric(model_outputs), self.temperature_)
        combined: Optional[np.ndarray] = None
        for name in self.model_names_:
            if name not in model_outputs:
                logger.warning("[WeightedAveraging] Model '%s' missing at predict time.", name)
                continue
            w = self.weights_.get(name, 0.0)
            contribution = w * model_outputs[name]
            combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[WeightedAveraging] No valid model outputs to combine.")
        return combined

    def predict(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return final predictions (class labels or point estimates)."""
        if self.task_type == "classification":
            return _probas_to_preds(self.predict_proba(model_outputs))
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        combined: Optional[np.ndarray] = None
        for name in self.model_names_:
            if name not in model_outputs:
                continue
            w = self.weights_.get(name, 0.0)
            contribution = w * model_outputs[name]
            combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[WeightedAveraging] No model outputs to combine.")
        return combined


class GreedyEnsembleSelection:
    """Iterative forward ensemble selection with replacement.

    At each iteration the model whose inclusion most improves the ensemble
    is added.  Because selection is *with replacement*, a model can be
    picked multiple times, giving it higher effective weight.

    ``metric="log_loss"`` scores the averaged probabilities (before 0.2.5
    it was computed on argmax labels and crashed for multiclass); it is the
    recommended metric for
    probabilistic outputs (it never lost to the default ``"accuracy"`` in
    testing). Members whose outputs contain NaN or inf values are dropped
    with a warning.

    Parameters
    ----------
    ensemble_size : int
        Number of greedy iterations (default 50).
    task_type : str
        ``"classification"`` or ``"regression"``.
    metric : str or None
        Validation metric to maximise / minimise. If omitted or ``None``,
        defaults to ``"accuracy"`` for classification and ``"r2"`` for regression.
        ``"log_loss"`` and ``"f1_score"`` are also accepted for classification.
    with_replacement : bool
        If ``True`` (default) a model can be selected more than once.

    Attributes
    ----------
    weights_ : dict[str, float] | None
        Normalised per-model weights derived from selection counts.
    selection_history_ : list[tuple[str, float]]
        ``(model_name, ensemble_score)`` at each iteration (label and
        regression metrics).
    """

    def __init__(
        self,
        ensemble_size: int = 50,
        task_type: str = "classification",
        metric: Optional[str] = None,
        with_replacement: bool = True,
    ) -> None:
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be >= 1.")
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        self.ensemble_size = ensemble_size
        self.task_type = task_type
        self.metric = metric if metric is not None else (
            "r2" if task_type == "regression" else "accuracy"
        )
        self.with_replacement = with_replacement
        self.weights_: Optional[Dict[str, float]] = None
        self.model_names_: Optional[List[str]] = None
        self.selection_history_: List[Tuple[str, float]] = []

    def _counts_legacy(
        self, model_outputs: Dict[str, np.ndarray], y_val: np.ndarray
    ) -> np.ndarray:
        """Plain selection through ``metric_fn`` (any registered metric)."""
        metric_fn, higher_is_better = _get_metric_fn(self.metric, self.task_type)
        selected: List[str] = []
        self.selection_history_ = []
        is_cls_proba = (
            self.task_type == "classification"
            and next(iter(model_outputs.values())).ndim == 2
        )
        running_sum: Optional[np.ndarray] = None
        n_selected = 0

        def _score(avg: np.ndarray) -> float:
            if is_cls_proba:
                return _score_output(
                    self.metric, metric_fn, y_val, avg, self.task_type
                )
            return float(metric_fn(y_val, avg))

        for step in range(self.ensemble_size):
            best_name: Optional[str] = None
            best_score = -np.inf if higher_is_better else np.inf

            for name in self.model_names_:
                if not self.with_replacement and name in selected:
                    continue

                candidate_sum = (
                    model_outputs[name]
                    if running_sum is None
                    else running_sum + model_outputs[name]
                )
                candidate_avg = candidate_sum / (n_selected + 1)

                try:
                    score = _score(candidate_avg)
                except Exception:
                    continue

                improved = (
                    (higher_is_better and score > best_score)
                    or (not higher_is_better and score < best_score)
                )
                if improved:
                    best_score = score
                    best_name = name

            if best_name is None:
                logger.warning(
                    "[GreedyEnsembleSelection] No improving candidate at "
                    "step %d -- stopping early.", step,
                )
                break

            selected.append(best_name)
            if running_sum is None:
                running_sum = model_outputs[best_name].copy()
            else:
                running_sum += model_outputs[best_name]
            n_selected += 1
            self.selection_history_.append((best_name, best_score))

            if (step + 1) % 10 == 0:
                logger.info(
                    "[GreedyEnsembleSelection] Step %d/%d  %s=%.4f  picked=%s",
                    step + 1, self.ensemble_size,
                    self.metric, best_score, best_name,
                )
        counts = Counter(selected)
        return np.array([counts.get(n, 0) for n in self.model_names_], dtype=float)

    def fit(
        self,
        model_outputs: Dict[str, np.ndarray],
        y_val: np.ndarray,
    ) -> "GreedyEnsembleSelection":
        """Greedily select models to maximise validation performance.

        Parameters
        ----------
        model_outputs : dict[str, ndarray]
        y_val : array-like of shape ``(n,)``
            Classification: probability-column indices.

        Returns
        -------
        self
        """
        _validate_model_outputs(
            model_outputs, min_models=1, context="GreedyEnsembleSelection.fit"
        )
        model_outputs = _finite_members(model_outputs, "GreedyEnsembleSelection")
        self.model_names_ = list(model_outputs.keys())
        y_val = _to_numpy(y_val)
        _get_metric_fn(self.metric, self.task_type)
        self.selection_history_ = []

        first = next(iter(model_outputs.values()))
        if (
            self.metric in _PROBA_METRICS
            and self.task_type == "classification"
            and first.ndim == 2
        ):
            P = _stack_outputs(model_outputs, self.model_names_)
            y_idx = _labels_to_column_indices(y_val, P.shape[2])
            counts = _greedy_loss_counts(
                P, y_idx, self.metric, self.ensemble_size, self.with_replacement
            ).astype(float)
        else:
            counts = self._counts_legacy(model_outputs, y_val)

        total = float(np.sum(counts))
        if total <= 0:
            logger.warning(
                "[GreedyEnsembleSelection] No model could be selected; "
                "using uniform weights."
            )
            counts = np.ones(len(self.model_names_))
            total = float(len(self.model_names_))
        self.weights_ = {
            name: float(counts[i]) / total for i, name in enumerate(self.model_names_)
        }
        logger.info("[GreedyEnsembleSelection] Final weights: %s", self.weights_)
        if self.selection_history_:
            logger.info(
                "[GreedyEnsembleSelection] Final score: %.4f",
                self.selection_history_[-1][1],
            )
        return self

    def predict_proba(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted-average probability predictions."""
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in model_outputs:
                contribution = w * model_outputs[name]
                combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[GreedyEnsembleSelection] No outputs to combine.")
        return combined

    def predict(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return class labels (classification) or point estimates (regression)."""
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        if self.task_type == "classification":
            return _probas_to_preds(self.predict_proba(model_outputs))
        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in model_outputs:
                contribution = w * model_outputs[name]
                combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[GreedyEnsembleSelection] No outputs to combine.")
        return combined


class SimplexStacker:
    """Convex combination of members fitted on validation loss.

    Classification (log-linear): ``p ∝ exp(sum_m v_m log p_m)`` with
    ``v_m >= 0``, i.e. simplex weights ``w = v / sum(v)`` on the members'
    log-probabilities plus one global temperature ``T = 1 / sum(v)``. The
    negative log-likelihood is convex in ``v``, so L-BFGS-B finds the global
    optimum. Regression: weights on the simplex minimising squared error.

    Takes the stacked meta-feature matrix of :class:`StackingEnsemble`
    (``n_members`` blocks of equal width). Non-finite inputs raise
    ``ValueError`` (the optimiser would otherwise fail silently).
    """

    def __init__(self, n_members: int, task_type: str = "classification") -> None:
        self.n_members = n_members
        self.task_type = task_type
        self.coef_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.temperature_: float = 1.0

    def _blocks(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        if d % self.n_members:
            raise ValueError(
                f"{d} meta-features do not split into {self.n_members} members."
            )
        return X.reshape(n, self.n_members, d // self.n_members)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimplexStacker":
        from scipy.optimize import minimize as _minimize

        B = self._blocks(X)
        if not np.all(np.isfinite(B)):
            raise ValueError("SimplexStacker: member outputs contain NaN or inf values.")
        M = self.n_members
        if self.task_type == "classification":
            L = _log_probs(B)  # (n, M, K)
            y = _labels_to_column_indices(_to_numpy(y), L.shape[2])
            rows = np.arange(len(y))
            Ly = L[rows, :, y]  # (n, M)

            def _f(v: np.ndarray) -> Tuple[float, np.ndarray]:
                z = np.einsum("nmk,m->nk", L, v)
                zmax = z.max(axis=1, keepdims=True)
                e = np.exp(z - zmax)
                se = e.sum(axis=1, keepdims=True)
                lse = (np.log(se) + zmax)[:, 0]
                s_ = e / se
                f = float(np.mean(lse - Ly @ v))
                g = np.einsum("nk,nmk->m", s_, L) / len(y) - Ly.mean(axis=0)
                return f, g

            res = _minimize(
                _f, np.full(M, 1.0 / M), jac=True, method="L-BFGS-B",
                bounds=[(0.0, 100.0)] * M,
            )
            if not res.success:
                logger.warning("[SimplexStacker] optimiser: %s", res.message)
            v = np.maximum(res.x, 0.0)
            if v.sum() <= 0:
                v = np.full(M, 1.0 / M)
            self.coef_ = v
            self.weights_ = v / v.sum()
            self.temperature_ = float(1.0 / v.sum())
        else:
            y = _to_numpy(y).astype(float)
            # Standardise so the solver's tolerances do not depend on the
            # target's units (weights are scale-invariant).
            loc = float(np.mean(y))
            scale = float(np.std(y)) or 1.0
            F = (B[:, :, 0] - loc) / scale
            y = (y - loc) / scale
            cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                     "jac": lambda w: np.ones_like(w)},)

            def _f(w: np.ndarray) -> Tuple[float, np.ndarray]:
                r = F @ w - y
                return float(np.mean(r ** 2)), 2.0 * F.T @ r / len(y)

            res = _minimize(
                _f, np.full(M, 1.0 / M), jac=True, method="SLSQP",
                bounds=[(0.0, 1.0)] * M, constraints=cons,
                options={"ftol": 1e-12, "maxiter": 500},
            )
            w = np.clip(res.x, 0.0, None)
            w = w / w.sum() if w.sum() > 0 else np.full(M, 1.0 / M)
            self.coef_ = w
            self.weights_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("predict_proba is for classification only.")
        L = _log_probs(self._blocks(X))
        return _softmax_rows(np.einsum("nmk,m->nk", L, self.coef_))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.task_type == "classification":
            return self.predict_proba(X).argmax(axis=1)
        return self._blocks(X)[:, :, 0] @ self.coef_


class StackingEnsemble:
    """Meta-learner trained on base-model predictions.

    Base-model predictions are stacked as meta-features and a second-level
    learner is trained to combine them.  When using cross-validated OOF
    (out-of-fold) predictions as input, data leakage is avoided.

    Parameters
    ----------
    meta_learner : str
        ``"lr"`` (LogisticRegression / Ridge), ``"gbdt"`` (LightGBM, falls
        back to sklearn GBT), ``"mlp"`` (MLPClassifier / MLPRegressor), or
        ``"simplex"`` (experimental; :class:`SimplexStacker`: simplex weights
        on member log-probabilities plus one temperature; simplex weights on
        predictions for regression).
    task_type : str
    n_folds : int
        Number of CV folds for OOF generation (used externally by
        :class:`~tabtune.ensemble.TabularEnsemble`).
    use_original_features : bool
        If ``True``, append the raw features alongside meta-features.

    Attributes
    ----------
    meta_model_ : object
        Fitted sklearn-compatible meta-learner.
    model_names_ : list[str]
    """

    def __init__(
        self,
        meta_learner: str = "lr",
        task_type: str = "classification",
        n_folds: int = 5,
        use_original_features: bool = False,
    ) -> None:
        if meta_learner not in ("lr", "gbdt", "mlp", "simplex"):
            raise ValueError(
                f"meta_learner must be 'lr', 'gbdt', 'mlp', or 'simplex', "
                f"got '{meta_learner}'."
            )
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        if meta_learner == "simplex" and use_original_features:
            raise ValueError(
                "meta_learner='simplex' combines member outputs only; "
                "use_original_features must be False."
            )
        self.meta_learner = meta_learner
        self.task_type = task_type
        self.n_folds = n_folds
        self.use_original_features = use_original_features
        self.meta_model_: Any = None
        self.model_names_: Optional[List[str]] = None
        self.n_classes_: Optional[int] = None

    def _build_meta_model(self, n_features: int) -> Any:
        """Instantiate the meta-learner."""
        if self.meta_learner == "simplex":
            return SimplexStacker(len(self.model_names_), task_type=self.task_type)
        if self.task_type == "classification":
            if self.meta_learner == "lr":
                from sklearn.linear_model import LogisticRegression
                return LogisticRegression(max_iter=1000, C=1.0)
            elif self.meta_learner == "gbdt":
                try:
                    from lightgbm import LGBMClassifier
                    return LGBMClassifier(n_estimators=100, max_depth=3, verbose=-1)
                except ImportError:
                    from sklearn.ensemble import GradientBoostingClassifier
                    logger.info(
                        "[StackingEnsemble] LightGBM unavailable, "
                        "falling back to sklearn GradientBoosting."
                    )
                    return GradientBoostingClassifier(n_estimators=100, max_depth=3)
            else:  # mlp
                from sklearn.neural_network import MLPClassifier
                return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500)
        else:  # regression
            if self.meta_learner == "lr":
                from sklearn.linear_model import Ridge
                return Ridge(alpha=1.0)
            elif self.meta_learner == "gbdt":
                try:
                    from lightgbm import LGBMRegressor
                    return LGBMRegressor(n_estimators=100, max_depth=3, verbose=-1)
                except ImportError:
                    from sklearn.ensemble import GradientBoostingRegressor
                    logger.info(
                        "[StackingEnsemble] LightGBM unavailable, "
                        "falling back to sklearn GradientBoosting."
                    )
                    return GradientBoostingRegressor(n_estimators=100, max_depth=3)
            else:  # mlp
                from sklearn.neural_network import MLPRegressor
                return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500)

    def _build_meta_features(
        self,
        model_outputs: Dict[str, np.ndarray],
        X_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Stack base-model predictions into a meta-feature matrix."""
        features: List[np.ndarray] = []
        for name in self.model_names_:
            output = model_outputs[name]
            features.append(output if output.ndim == 2 else output.reshape(-1, 1))
        meta_X = np.hstack(features)

        if self.use_original_features and X_original is not None:
            if hasattr(X_original, "values"):
                X_original = X_original.values
            meta_X = np.hstack([meta_X, np.asarray(X_original, dtype=float)])

        return meta_X

    def fit(
        self,
        model_outputs: Dict[str, np.ndarray],
        y_val: np.ndarray,
        X_original: Optional[np.ndarray] = None,
    ) -> "StackingEnsemble":
        """Fit the stacking meta-learner.

        Parameters
        ----------
        model_outputs : dict[str, ndarray]
            Out-of-fold (or validation) predictions from each base model.
        y_val : array-like
            True labels / targets corresponding to *model_outputs*.
        X_original : ndarray or None
            Original feature matrix (only when ``use_original_features=True``).

        Returns
        -------
        self
        """
        _validate_model_outputs(model_outputs, context="StackingEnsemble.fit")
        if self.meta_learner == "simplex":
            _experimental("StackingEnsemble(meta_learner='simplex')")
            model_outputs = _finite_members(model_outputs, "StackingEnsemble")
        self.model_names_ = list(model_outputs.keys())
        y_val = _to_numpy(y_val)
        meta_X = self._build_meta_features(model_outputs, X_original)
        self.meta_model_ = self._build_meta_model(meta_X.shape[1])
        first = next(iter(model_outputs.values()))
        self.n_classes_ = (
            int(first.shape[1])
            if self.task_type == "classification" and first.ndim == 2 else None
        )

        try:
            self.meta_model_.fit(meta_X, y_val)
        except Exception as exc:
            raise RuntimeError(
                f"[StackingEnsemble] Meta-learner fitting failed: {exc}"
            ) from exc

        logger.info(
            "[StackingEnsemble] Meta-learner (%s) trained on %d features "
            "from %d base models.",
            self.meta_learner, meta_X.shape[1], len(self.model_names_),
        )
        return self

    def predict_proba(
        self,
        model_outputs: Dict[str, np.ndarray],
        X_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return meta-learner probability predictions."""
        if self.meta_model_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        meta_X = self._build_meta_features(model_outputs, X_original)
        if hasattr(self.meta_model_, "predict_proba"):
            proba = np.asarray(self.meta_model_.predict_proba(meta_X))
            return self._align_meta_proba(proba)
        return self.meta_model_.predict(meta_X)

    def _align_meta_proba(self, proba: np.ndarray) -> np.ndarray:
        """Scatter meta-learner columns to the members' class columns.

        A meta-learner fitted on labels that lack some classes returns one
        column per class it saw (its ``classes_``); the members return one
        per class of the task. Missing classes get probability 0.
        """
        k = getattr(self, "n_classes_", None)
        classes = getattr(self.meta_model_, "classes_", None)
        if k is None or classes is None or proba.shape[1] == k:
            return proba
        try:
            cols = np.asarray(classes).astype(int)
        except (TypeError, ValueError):
            return proba
        if cols.min() < 0 or cols.max() >= k:
            return proba
        out = np.zeros((proba.shape[0], k))
        out[:, cols] = proba
        return out

    def predict(
        self,
        model_outputs: Dict[str, np.ndarray],
        X_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return meta-learner class labels or point estimates."""
        if self.meta_model_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        meta_X = self._build_meta_features(model_outputs, X_original)
        return self.meta_model_.predict(meta_X)


class TemperatureScaledBlending:
    """Per-model temperature calibration followed by weighted combination.

    For each model a single temperature parameter *T* is learned by
    minimising NLL on the validation set:
    ``calibrated_p = softmax(log(p) / T)``.

    After calibration the models are combined with uniform weights.  For
    regression, the strategy falls back to :class:`WeightedAveraging`.

    Experimental: with ``mode="pool_then_calibrate"`` the order is reversed:
    the members are averaged uniformly first and one temperature is fitted
    on the pooled probabilities (averaging calibrated members does not give
    a calibrated pool; Wu & Gales 2021). The temperature fit is the one of
    :class:`tabtune.uncertainty.Recalibrator`.

    Parameters
    ----------
    task_type : str
    mode : str
        ``"per_model"`` (default: calibrate each member, then average) or
        ``"pool_then_calibrate"`` (experimental).

    Attributes
    ----------
    temperatures_ : dict[str, float]
        Learned temperatures per model (all 1.0 in ``pool_then_calibrate``).
    temperature_ : float
        Temperature applied to the pool (1.0 in ``per_model`` mode).
    weights_ : dict[str, float]
        Combination weights (uniform after calibration).
    """

    def __init__(
        self, task_type: str = "classification", mode: str = "per_model"
    ) -> None:
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        if mode not in ("per_model", "pool_then_calibrate"):
            raise ValueError(
                f"mode must be 'per_model' or 'pool_then_calibrate', got '{mode}'."
            )
        self.task_type = task_type
        self.mode = mode
        self.temperature_: float = 1.0
        self.temperatures_: Dict[str, float] = {}
        self.weights_: Optional[Dict[str, float]] = None
        self.model_names_: Optional[List[str]] = None

    @staticmethod
    def _optimize_temperature(probas: np.ndarray, y: np.ndarray) -> float:
        """Find optimal *T* by minimising NLL via L-BFGS-B in log-space.

        Parameters
        ----------
        probas : ndarray of shape ``(n, k)``
        y : ndarray of shape ``(n,)`` (integer class labels)

        Returns
        -------
        float
            Optimal temperature (always positive, clamped to [0.01, 20.0]).
        """
        logits = np.log(np.clip(probas, 1e-10, 1.0))
        y_int = y.astype(int)

        labels = np.arange(probas.shape[1])

        def _nll(log_T: np.ndarray) -> float:
            T = float(np.exp(log_T[0]))
            scaled = sp_softmax(logits / T, axis=1)
            return float(log_loss(y_int, scaled, labels=labels))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(_nll, x0=np.array([0.0]), method="L-BFGS-B")

        T_opt = float(np.exp(result.x[0]))
        return float(np.clip(T_opt, 0.01, 20.0))

    def _apply_temperature(
        self, probas: np.ndarray, temperature: float
    ) -> np.ndarray:
        """Apply temperature scaling to a probability array."""
        if temperature == 1.0 or probas.ndim != 2:
            return probas
        logits = np.log(np.clip(probas, 1e-10, 1.0))
        return sp_softmax(logits / temperature, axis=1)

    def fit(
        self,
        model_outputs: Dict[str, np.ndarray],
        y_val: np.ndarray,
    ) -> "TemperatureScaledBlending":
        """Learn per-model temperatures and set uniform combination weights.

        Parameters
        ----------
        model_outputs : dict[str, ndarray]
        y_val : array-like

        Returns
        -------
        self
        """
        _validate_model_outputs(
            model_outputs, context="TemperatureScaledBlending.fit"
        )
        self.model_names_ = list(model_outputs.keys())
        y_val = _to_numpy(y_val)

        if self.task_type != "classification":
            wa = WeightedAveraging(task_type="regression")
            wa.fit(model_outputs, y_val, metric="mse")
            self.weights_ = wa.weights_
            return self

        if self.mode == "pool_then_calibrate":
            return self._fit_pooled(model_outputs, y_val)

        for name, probas in model_outputs.items():
            if probas.ndim == 2:
                try:
                    t = self._optimize_temperature(probas, y_val)
                except Exception as exc:
                    logger.warning(
                        "[TempScaled] Temperature optimisation failed for "
                        "'%s': %s. Using T=1.0.", name, exc,
                    )
                    t = 1.0
                self.temperatures_[name] = t
                logger.info("[TempScaled] %s: T=%.4f", name, t)
            else:
                self.temperatures_[name] = 1.0

        n = len(self.model_names_)
        self.weights_ = {name: 1.0 / n for name in self.model_names_}
        return self

    def _fit_pooled(
        self, model_outputs: Dict[str, np.ndarray], y_val: np.ndarray
    ) -> "TemperatureScaledBlending":
        from ..uncertainty._scaling import fit_temperature

        _experimental("TemperatureScaledBlending(mode='pool_then_calibrate')")
        model_outputs = _finite_members(model_outputs, "TempScaled")
        self.model_names_ = list(model_outputs.keys())
        n = len(self.model_names_)
        self.temperatures_ = {name: 1.0 for name in self.model_names_}
        self.weights_ = {name: 1.0 / n for name in self.model_names_}
        pooled = self._combine(model_outputs)
        y_idx = _labels_to_column_indices(y_val, pooled.shape[1])
        self.temperature_, _ = fit_temperature(pooled, y_idx)
        logger.info("[TempScaled] pooled: T=%.4f", self.temperature_)
        return self

    def predict_proba(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine temperature-calibrated probability matrices."""
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        combined = self._combine(model_outputs)
        if self.mode == "pool_then_calibrate":
            from ..uncertainty._scaling import apply_temperature

            return apply_temperature(combined, self.temperature_)
        return combined

    def _combine(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        combined: Optional[np.ndarray] = None
        for name in self.model_names_:
            if name not in model_outputs:
                continue
            probas = self._apply_temperature(
                model_outputs[name], self.temperatures_.get(name, 1.0)
            )
            w = self.weights_[name]
            contribution = w * probas
            combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[TempScaled] No outputs to combine.")
        return combined

    def predict(self, model_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return class labels (classification) or point estimates (regression)."""
        if self.task_type == "classification":
            return _probas_to_preds(self.predict_proba(model_outputs))
        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in model_outputs:
                contribution = w * model_outputs[name]
                combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[TempScaled] No outputs to combine.")
        return combined


class CascadeStackingEnsemble:
    """Multi-level cascade stacking with skip connections and final GES.

    At each level, K-fold OOF predictions from all base models are
    concatenated with the original features (skip connection) and fed as
    input to the next stacking level.  After all levels, Greedy Ensemble
    Selection (GES) is applied across every stacker output from every
    level to produce the final combination.

    

    Parameters
    ----------
    n_levels : int
        Number of stacking levels (default 2).
    n_folds : int
        K-fold splits per level for OOF generation.
    ges_size : int
        Number of GES iterations in the final aggregation layer.
    task_type : str
    random_state : int
        Seed for K-fold splitting reproducibility.
    metric : str or None
        Metric of the final GES. ``None`` (default) keeps the historical
        rule: accuracy for classification, squared error for regression
        (``"r2"``, ``"mse"`` and ``"rmse"`` select identically). Any
        metric of :class:`GreedyEnsembleSelection` is accepted.

    Attributes
    ----------
    weights_ : dict[str, float] | None
        GES-derived weights for the final combination (keyed by
        ``"L{level}_{model_name}"``).
    level_info_ : list[dict]
        Per-level metadata (input dim, output dim, etc.).
    """

    def __init__(
        self,
        n_levels: int = 2,
        n_folds: int = 5,
        ges_size: int = 50,
        task_type: str = "classification",
        random_state: int = 42,
        metric: Optional[str] = None,
    ) -> None:
        if n_levels < 1:
            raise ValueError("n_levels must be >= 1.")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        self.n_levels = n_levels
        self.n_folds = n_folds
        self.ges_size = ges_size
        self.task_type = task_type
        self.random_state = random_state
        if metric is not None:
            _get_metric_fn(metric, task_type)
        self.metric = metric
        self.weights_: Optional[Dict[str, float]] = None
        self.model_names_: Optional[List[str]] = None
        self.level_info_: List[Dict[str, Any]] = []
        self._stacker_names: List[str] = []

    @staticmethod
    def _greedy_select_blocks(
        val_blocks: List[np.ndarray],
        test_blocks: List[np.ndarray],
        y_val: np.ndarray,
        ensemble_size: int = 50,
        task_type: str = "classification",
        metric: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply GES over a list of prediction blocks.

        For classification each block is ``(n, n_classes)`` probabilities.
        For regression each block is ``(n,)`` or ``(n, 1)`` point estimates.

        Returns
        -------
        val_blend : ndarray
        test_blend : ndarray
        weights : ndarray of floats summing to 1
        """
        n_cands = len(val_blocks)
        if n_cands == 0:
            raise ValueError("[CascadeStacking] No candidate blocks to select from.")

        is_reg = task_type == "regression"

        if is_reg:
            val_blocks = [b.ravel() if b.ndim > 1 else b for b in val_blocks]
            test_blocks = [b.ravel() if b.ndim > 1 else b for b in test_blocks]

        legacy = metric is None or (is_reg and metric in ("r2", "mse", "rmse")) or (
            not is_reg and metric == "accuracy"
        )
        if not legacy:
            metric_fn, higher_is_better = _get_metric_fn(metric, task_type)
            sign = 1.0 if higher_is_better else -1.0
            task = "regression" if is_reg else "classification"

        counts = np.zeros(n_cands, dtype=int)
        running_sum = np.zeros_like(val_blocks[0], dtype=float)
        n_selected = 0

        for _ in range(ensemble_size):
            best_score, best_k = -np.inf, -1
            for k in range(n_cands):
                candidate = (running_sum + val_blocks[k]) / (n_selected + 1)
                if not legacy:
                    try:
                        score = sign * _score_output(metric, metric_fn, y_val, candidate, task)
                    except Exception:
                        continue
                    if not np.isfinite(score):
                        continue
                elif is_reg:
                    score = -float(mean_squared_error(y_val, candidate))
                else:
                    score = float(accuracy_score(y_val, candidate.argmax(axis=1)))
                if score > best_score:
                    best_score, best_k = score, k
            if best_k < 0:
                break
            counts[best_k] += 1
            running_sum += val_blocks[best_k]
            n_selected += 1

        total = counts.sum()
        w = counts / total if total > 0 else np.ones(n_cands) / n_cands
        val_blend = sum(w[k] * val_blocks[k] for k in range(n_cands))
        test_blend = sum(w[k] * test_blocks[k] for k in range(n_cands))
        return val_blend, test_blend, w

    def fit(
        self,
        model_outputs_per_level: List[Dict[str, np.ndarray]],
        y_val: np.ndarray,
        model_names: Optional[List[str]] = None,
        classes: Optional[np.ndarray] = None,
    ) -> "CascadeStackingEnsemble":
        """Fit the cascade by applying final GES across all level outputs.

        This method expects *pre-computed* stacker outputs for each level
        (typically produced by :class:`TabularEnsemble` during its
        pipeline-level orchestration).

        Parameters
        ----------
        model_outputs_per_level : list[dict[str, ndarray]]
            One dict per level.  Each dict maps stacker names to their
            ``(n_val, n_classes)`` probability arrays on the validation set.
        y_val : array-like
            Classification: labels already encoded as probability-column
            indices ``0..n_classes-1``, or original labels together with
            ``classes``.
        model_names : list[str] or None
            Base model names (used for labelling).
        classes : array-like or None
            Classification only: the label of each probability column, in
            column order (e.g. a fitted model's ``classes_``). Used to map
            original ``y_val`` labels to column indices. It is not inferred
            from ``y_val``, which may lack some classes.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If no stacker outputs are provided, or (classification) if
            ``y_val`` holds labels that are not column indices and
            ``classes`` is not given or does not contain them.
        """
        y_val = _to_numpy(y_val)
        self.model_names_ = model_names or []
        self.level_info_ = []
        self._stacker_names = []

        val_blocks: List[np.ndarray] = []

        for level_idx, outputs in enumerate(model_outputs_per_level):
            _validate_model_outputs(
                outputs,
                context=f"CascadeStacking.fit Level {level_idx + 1}",
            )
            for name, arr in outputs.items():
                label = f"L{level_idx + 1}_{name}"
                self._stacker_names.append(label)
                val_blocks.append(arr)
            self.level_info_.append({
                "level": level_idx + 1,
                "n_stackers": len(outputs),
            })

        if not val_blocks:
            raise ValueError("[CascadeStackingEnsemble] No stacker outputs provided.")

        if self.task_type == "classification":
            y_val = _labels_to_column_indices(y_val, val_blocks[0].shape[1], classes)

        _, _, ges_weights = self._greedy_select_blocks(
            val_blocks, val_blocks, y_val, self.ges_size,
            task_type=self.task_type, metric=getattr(self, "metric", None),
        )

        self.weights_ = {
            self._stacker_names[i]: float(ges_weights[i])
            for i in range(len(self._stacker_names))
        }
        logger.info("[CascadeStacking] GES weights: %s", self.weights_)
        return self

    def predict_proba(
        self, stacker_outputs: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """Combine stacker outputs using learned GES weights.

        Parameters
        ----------
        stacker_outputs : dict[str, ndarray]
            Keys must match the ``L{level}_{model_name}`` labels produced
            during :meth:`fit`.
        """
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in stacker_outputs:
                contribution = w * stacker_outputs[name]
                combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[CascadeStacking] No outputs to combine.")
        return combined

    def predict(self, stacker_outputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return class labels or point estimates."""
        if self.task_type == "classification":
            return _probas_to_preds(self.predict_proba(stacker_outputs))
        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in stacker_outputs:
                contribution = w * stacker_outputs[name]
                combined = contribution if combined is None else combined + contribution
        if combined is None:
            raise RuntimeError("[CascadeStacking] No outputs to combine.")
        return combined


class RandomInitEnsemble:
    """Average multiple runs of the same model(s) with different seeds.

    Each model is trained *M* times with distinct random seeds, producing
    diverse predictions that are then averaged.  Cross-model averaging
    uses performance-based weights.

    This also yields a free epistemic uncertainty estimate: the variance
    across ensemble members per sample.

    Parameters
    ----------
    n_seeds : int
        Number of random seeds per model (default 5).
    base_seed : int
        Starting seed; subsequent seeds are ``base_seed + 1, ...``.
    task_type : str

    Attributes
    ----------
    weights_ : dict[str, float] | None
        Cross-model combination weights.
    uncertainty_ : ndarray or None
        Per-sample epistemic uncertainty from the last :meth:`predict_proba`
        call.
    """

    def __init__(
        self,
        n_seeds: int = 5,
        base_seed: int = 42,
        task_type: str = "classification",
    ) -> None:
        if n_seeds < 1:
            raise ValueError("n_seeds must be >= 1.")
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', "
                f"got '{task_type}'."
            )
        self.n_seeds = n_seeds
        self.base_seed = base_seed
        self.task_type = task_type
        self.weights_: Optional[Dict[str, float]] = None
        self.model_names_: Optional[List[str]] = None
        self.uncertainty_: Optional[np.ndarray] = None
        self._per_model_avg: Dict[str, np.ndarray] = {}

    def fit(
        self,
        model_outputs_per_seed: Dict[str, List[np.ndarray]],
        y_val: np.ndarray,
    ) -> "RandomInitEnsemble":
        """Compute per-model averages and cross-model weights.

        Parameters
        ----------
        model_outputs_per_seed : dict[str, list[ndarray]]
            ``{model_name: [seed_0_output, seed_1_output, ...]}`` where each
            output is ``(n, k)`` for classification or ``(n,)`` for
            regression.
        y_val : array-like

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If no valid model outputs are provided.
        RuntimeError
            If no models produced valid averages.
        """
        if not model_outputs_per_seed:
            raise ValueError("[RandomInitEnsemble] model_outputs_per_seed is empty.")
        y_val = _to_numpy(y_val)
        self.model_names_ = list(model_outputs_per_seed.keys())
        self._per_model_avg = {}

        val_scores: Dict[str, float] = {}
        for name, seed_outputs in model_outputs_per_seed.items():
            if not seed_outputs:
                logger.warning("[RandomInitEnsemble] No outputs for model '%s'.", name)
                continue
            stacked = np.stack(seed_outputs, axis=0)
            avg = stacked.mean(axis=0)
            self._per_model_avg[name] = avg

            try:
                if self.task_type == "classification" and avg.ndim == 2:
                    val_scores[name] = float(
                        accuracy_score(y_val, _probas_to_preds(avg))
                    )
                else:
                    val_scores[name] = float(r2_score(y_val, avg))
            except Exception as exc:
                logger.warning(
                    "[RandomInitEnsemble] Could not score '%s': %s", name, exc
                )
                val_scores[name] = 0.0

            logger.info(
                "[RandomInitEnsemble] %s: %d seeds, avg_score=%.4f",
                name, len(seed_outputs), val_scores[name],
            )

        active = list(self._per_model_avg.keys())
        if not active:
            raise RuntimeError("[RandomInitEnsemble] No valid model averages.")

        accs_arr = np.array([max(val_scores.get(n, 0.0), 0.0) for n in active])
        total = accs_arr.sum()
        if total <= 0:
            total = float(len(active))
            accs_arr = np.ones(len(active))
        self.weights_ = {n: float(accs_arr[i] / total) for i, n in enumerate(active)}
        logger.info("[RandomInitEnsemble] Cross-model weights: %s", self.weights_)
        return self

    def predict_proba(
        self,
        model_outputs_per_seed: Dict[str, List[np.ndarray]],
    ) -> np.ndarray:
        """Return weighted-average probabilities with uncertainty estimation.

        Side-effect: populates ``self.uncertainty_`` with per-sample
        epistemic uncertainty (mean squared deviation across all seed
        instances).

        Parameters
        ----------
        model_outputs_per_seed : dict[str, list[ndarray]]

        Returns
        -------
        ndarray of shape ``(n, k)``
        """
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")

        all_instances: List[np.ndarray] = []
        per_model_avg: Dict[str, np.ndarray] = {}

        for name, seed_outputs in model_outputs_per_seed.items():
            if name not in self.weights_ or not seed_outputs:
                continue
            stacked = np.stack(seed_outputs, axis=0)
            per_model_avg[name] = stacked.mean(axis=0)
            all_instances.extend(seed_outputs)

        combined: Optional[np.ndarray] = None
        for name, w in self.weights_.items():
            if w > 0 and name in per_model_avg:
                contribution = w * per_model_avg[name]
                combined = contribution if combined is None else combined + contribution

        if combined is None:
            raise RuntimeError("[RandomInitEnsemble] No outputs to combine.")

        if all_instances:
            try:
                all_stack = np.stack(all_instances, axis=0)
                mean_pred = all_stack.mean(axis=0)
                if all_stack.ndim == 3:
                    self.uncertainty_ = (
                        (all_stack - mean_pred[None, :, :]) ** 2
                    ).mean(axis=(0, 2))
                else:
                    self.uncertainty_ = (
                        (all_stack - mean_pred[None, :]) ** 2
                    ).mean(axis=0)
            except Exception as exc:
                logger.warning(
                    "[RandomInitEnsemble] Could not compute uncertainty: %s", exc
                )
                self.uncertainty_ = None

        return combined

    def predict(
        self,
        model_outputs_per_seed: Dict[str, List[np.ndarray]],
    ) -> np.ndarray:
        """Return class labels or point estimates."""
        probas = self.predict_proba(model_outputs_per_seed)
        if self.task_type == "classification" and probas.ndim == 2:
            return _probas_to_preds(probas)
        return probas


class QuantileAveraging:
    """Experimental: combine members' predictive quantiles level by level.

    Quantile averaging ("Vincentization") gives the quantile function
    ``Q(tau) = sum_m w_m Q_m(tau)``. The simplex weights ``w`` minimise the
    validation pinball loss summed over the levels (a CRPS approximation)
    and are found exactly by linear programming. The result is sorted per
    row so that quantiles never cross. Works on arrays; ``TabularEnsemble``
    does not collect member quantiles.

    The linear program has ``M + 2 n L`` variables, so its cost is bounded:
    at most :attr:`MAX_LEVELS` quantile levels, and at most ``max_rows``
    validation rows (a seeded subsample is used above that).

    Parameters
    ----------
    max_rows : int
        Row cap for the weight fit (default 2000).
    random_state : int
        Seed of the row subsample.

    Attributes
    ----------
    weights_ : dict[str, float]
    levels_ : ndarray
    """

    #: Largest number of quantile levels accepted by :meth:`fit`.
    MAX_LEVELS = 5

    def __init__(self, max_rows: int = 2000, random_state: int = 0) -> None:
        if int(max_rows) < 1:
            raise ValueError("max_rows must be >= 1.")
        self.max_rows = int(max_rows)
        self.random_state = random_state
        self.weights_: Optional[Dict[str, float]] = None
        self.levels_: Optional[np.ndarray] = None
        self.model_names_: Optional[List[str]] = None

    def fit(
        self,
        member_quantiles: Dict[str, np.ndarray],
        y_val: Any,
        levels: Any,
    ) -> "QuantileAveraging":
        """Fit the weights.

        Parameters
        ----------
        member_quantiles : dict[str, ndarray]
            ``(n, L)`` quantile predictions per member, columns at ``levels``.
        y_val : array-like of shape ``(n,)``
        levels : array-like of shape ``(L,)``
            Quantile levels in ``(0, 1)``; ``L <= MAX_LEVELS``.

        Raises
        ------
        ValueError
            On more than ``MAX_LEVELS`` levels, levels outside ``(0, 1)``,
            mismatched shapes, or NaN / inf quantiles or targets.
        """
        _validate_model_outputs(member_quantiles, context="QuantileAveraging.fit")
        _experimental("QuantileAveraging")
        self.model_names_ = list(member_quantiles.keys())
        self.levels_ = np.asarray(levels, dtype=float).ravel()
        L = len(self.levels_)
        if L < 1 or L > self.MAX_LEVELS:
            raise ValueError(
                f"QuantileAveraging takes 1..{self.MAX_LEVELS} quantile levels, got {L}."
            )
        if np.any((self.levels_ <= 0) | (self.levels_ >= 1)):
            raise ValueError("quantile levels must lie in (0, 1).")
        Q = _stack_outputs(member_quantiles, self.model_names_)  # (M, n, L)
        if Q.ndim != 3 or Q.shape[2] != L:
            raise ValueError("member quantiles must be (n, L) with L == len(levels).")
        y = _to_numpy(y_val).astype(float)
        if len(y) != Q.shape[1]:
            raise ValueError("y_val and the member quantiles have different row counts.")
        if not (np.all(np.isfinite(Q)) and np.all(np.isfinite(y))):
            raise ValueError("QuantileAveraging: quantiles or targets contain NaN or inf.")
        M = Q.shape[0]
        if M == 1:
            w = np.ones(1)
        else:
            if Q.shape[1] > self.max_rows:
                rows = np.random.default_rng(self.random_state).choice(
                    Q.shape[1], self.max_rows, replace=False
                )
                Q, y = Q[:, np.sort(rows)], y[np.sort(rows)]
            w = self._lp_weights(Q, y)
        self.weights_ = dict(zip(self.model_names_, w.tolist()))
        return self

    def _lp_weights(self, Q: np.ndarray, y: np.ndarray) -> np.ndarray:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix, hstack, identity, vstack

        M, n, L = Q.shape
        loc = float(np.median(y))
        scale = float(np.std(y)) or 1.0
        A_w = ((Q - loc) / scale).reshape(M, n * L).T  # (nL, M)
        b = np.repeat((y - loc) / scale, L)
        tau = np.tile(self.levels_, n)
        # y - A w = u+ - u-   ->   A w + u+ - u- = y
        eye = identity(n * L, format="csr")
        A_eq = hstack([csr_matrix(A_w), eye, -eye], format="csr")
        ones = csr_matrix(np.concatenate([np.ones(M), np.zeros(2 * n * L)])[None, :])
        A_eq = vstack([A_eq, ones], format="csr")
        b_eq = np.concatenate([b, [1.0]])
        c = np.concatenate([np.zeros(M), tau, 1.0 - tau]) / (n * L)
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if not res.success:
            logger.warning("[QuantileAveraging] LP failed (%s); uniform weights.", res.message)
            return np.full(M, 1.0 / M)
        w = np.clip(res.x[:M], 0.0, None)
        return w / w.sum() if w.sum() > 0 else np.full(M, 1.0 / M)

    def predict(self, member_quantiles: Dict[str, np.ndarray]) -> np.ndarray:
        """Combined ``(n, L)`` quantiles (sorted per row)."""
        if self.weights_ is None:
            raise RuntimeError("Strategy not fitted. Call fit() first.")
        out = None
        for name, w in self.weights_.items():
            if w > 0:
                part = w * np.asarray(member_quantiles[name], dtype=float)
                out = part if out is None else out + part
        return np.sort(out, axis=1)


STRATEGY_MAP: Dict[str, type] = {
    "weighted_averaging": WeightedAveraging,
    "greedy_selection": GreedyEnsembleSelection,
    "stacking": StackingEnsemble,
    "temperature_scaled": TemperatureScaledBlending,
    "cascade_stacking": CascadeStackingEnsemble,
    "random_init": RandomInitEnsemble,
}


def get_strategy(name: str, **kwargs: Any) -> Any:
    """Instantiate an ensemble strategy by name.

    Parameters
    ----------
    name : str
        One of the keys in :data:`STRATEGY_MAP`:
        ``weighted_averaging``, ``greedy_selection``, ``stacking``,
        ``temperature_scaled``, ``cascade_stacking``, ``random_init``.
    **kwargs
        Forwarded to the strategy constructor.

    Returns
    -------
    object
        Initialised (but unfitted) strategy instance.

    Raises
    ------
    ValueError
        If *name* is not recognised or *kwargs* are incompatible.
    """
    if name not in STRATEGY_MAP:
        raise ValueError(
            f"Unknown strategy '{name}'. "
            f"Available: {list(STRATEGY_MAP.keys())}"
        )
    try:
        return STRATEGY_MAP[name](**kwargs)
    except TypeError as exc:
        raise ValueError(
            f"Invalid kwargs for strategy '{name}': {exc}"
        ) from exc
