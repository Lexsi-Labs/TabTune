"""Cross-dataset aggregation: normalised scores, ranks, Elo, Friedman/Nemenyi.

Every function takes the long result frame of
:class:`~tabtune.benchmarking.tabarena_protocol.TabArenaProtocol` (columns
``task``, ``model``, ``score`` and optionally ``error``, ``fold``,
``repeat``, ``status``). Folds and repeats are first averaged per
``(task, model)``; failed rows are dropped. Only tasks on which every model
has a score are used for rank-based statistics (complete block design).

References:
    * Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data
      Sets", JMLR 7 - Friedman test (Eq. 2-3) and Nemenyi critical difference
      (Sec. 3.2.2).
    * Bradley & Terry (1952); Elo (1978); Chiang et al. (2024, Chatbot Arena) -
      Bradley-Terry Elo with bootstrap confidence intervals.
    * Erickson et al. (2025), TabArena - normalised score, Elo with
      bootstrapped CIs and improvability.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "per_task_scores",
    "normalized_scores",
    "average_ranks",
    "pairwise_battles",
    "elo_ratings",
    "friedman_test",
    "nemenyi_cd",
    "win_rate_matrix",
    "improvability",
]


def per_task_scores(df: pd.DataFrame, value: str = "score", *, complete: bool = True
                    ) -> pd.DataFrame:
    """Pivot to ``task x model`` means of ``value`` (failed rows dropped).

    Args:
        df: Long results.
        value: Column to aggregate.
        complete: Keep only tasks where every model has a value.
    """
    for col in ("task", "model", value):
        if col not in df.columns:
            raise ValueError(f"results need a {col!r} column")
    data = df
    if "status" in data.columns:
        data = data[data["status"].fillna("ok") == "ok"]
    data = data[np.isfinite(pd.to_numeric(data[value], errors="coerce"))]
    table = data.pivot_table(index="task", columns="model", values=value, aggfunc="mean")
    if complete:
        dropped = int(table.isna().any(axis=1).sum())
        if dropped:
            logger.info("[Benchmark] %d task(s) dropped: not every model has a result", dropped)
        table = table.dropna(axis=0, how="any")
    return table


def normalized_scores(df: pd.DataFrame, value: str = "score", higher_is_better: bool = True
                      ) -> pd.DataFrame:
    """Per-task min-max normalisation: ``1`` = best model, ``0`` = worst.

    Returns:
        ``task x model`` frame; a task on which all models tie gives ``1.0``.
        Use ``.mean()`` for the average normalised score per model.
    """
    table = per_task_scores(df, value, complete=False)
    sign = 1.0 if higher_is_better else -1.0
    t = table * sign
    best = t.max(axis=1)
    worst = t.min(axis=1)
    span = (best - worst).replace(0, np.nan)
    out = t.sub(worst, axis=0).div(span, axis=0)
    tied = span.isna()
    out.loc[tied] = out.loc[tied].where(t.loc[tied].isna(), 1.0)
    return out


def _ranks(table: pd.DataFrame, higher_is_better: bool) -> pd.DataFrame:
    return table.rank(axis=1, ascending=not higher_is_better, method="average")


def average_ranks(df: pd.DataFrame, value: str = "score", higher_is_better: bool = True
                  ) -> pd.Series:
    """Mean rank per model over complete tasks (1 = best; ties averaged)."""
    table = per_task_scores(df, value)
    if table.empty:
        raise ValueError("no task has a result for every model")
    return _ranks(table, higher_is_better).mean(axis=0).sort_values()


def pairwise_battles(df: pd.DataFrame, value: str = "score", higher_is_better: bool = True
                     ) -> pd.DataFrame:
    """One row per (task, model pair): ``a``, ``b``, ``outcome`` (1 a wins, .5 tie, 0 b wins)."""
    table = per_task_scores(df, value, complete=False)
    models = list(table.columns)
    sign = 1.0 if higher_is_better else -1.0
    rows = []
    for task, row in table.iterrows():
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                va, vb = row[a], row[b]
                if pd.isna(va) or pd.isna(vb):
                    continue
                diff = sign * (va - vb)
                rows.append({"task": task, "a": a, "b": b,
                             "outcome": 1.0 if diff > 0 else (0.0 if diff < 0 else 0.5)})
    return pd.DataFrame(rows, columns=["task", "a", "b", "outcome"])


def _bt_fit(battles: pd.DataFrame, models: Sequence[str], l2: float,
            max_iter: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Bradley-Terry log-strengths by L2-regularised maximum likelihood (damped Newton).

    Maximises ``sum s log sigma(t_a - t_b) + (1 - s) log sigma(t_b - t_a) - l2 ||t||^2``.
    """
    index = {m: i for i, m in enumerate(models)}
    a = battles["a"].map(index).to_numpy()
    b = battles["b"].map(index).to_numpy()
    s = battles["outcome"].to_numpy(dtype=float)
    k = len(models)
    D = np.zeros((len(a), k))
    D[np.arange(len(a)), a] = 1.0
    D[np.arange(len(a)), b] -= 1.0

    def objective(theta):
        d = D @ theta
        ll = -(s * np.logaddexp(0.0, -d) + (1 - s) * np.logaddexp(0.0, d)).sum()
        return -ll + l2 * theta @ theta

    theta = np.zeros(k)
    f = objective(theta)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(D @ theta)))
        grad = -D.T @ (s - p) + 2 * l2 * theta
        hess = (D * (p * (1 - p))[:, None]).T @ D + 2 * l2 * np.eye(k) + 1e-12 * np.eye(k)
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        t = 1.0
        while t > 1e-8:
            cand = theta - t * step
            fc = objective(cand)
            if fc <= f:
                break
            t *= 0.5
        if fc > f:
            break
        delta = np.max(np.abs(cand - theta))
        theta, f = cand, fc
        if delta < tol:
            break
    return theta - theta.mean()


def _online_elo(battles: pd.DataFrame, models: Sequence[str], k: float, base: float,
                scale: float, rng: np.random.Generator) -> np.ndarray:
    index = {m: i for i, m in enumerate(models)}
    r = np.full(len(models), base, dtype=float)
    order = rng.permutation(len(battles))
    a = battles["a"].map(index).to_numpy()[order]
    b = battles["b"].map(index).to_numpy()[order]
    s = battles["outcome"].to_numpy(dtype=float)[order]
    for i, j, sij in zip(a, b, s, strict=True):
        e = 1.0 / (1.0 + 10 ** ((r[j] - r[i]) / scale))
        r[i] += k * (sij - e)
        r[j] -= k * (sij - e)
    return r


def elo_ratings(
    df: pd.DataFrame,
    n_bootstrap: int = 200,
    k: float = 4.0,
    base: float = 1000.0,
    *,
    scale: float = 400.0,
    method: str = "bradley_terry",
    anchor: str | None = None,
    value: str = "score",
    higher_is_better: bool = True,
    ci: float = 0.95,
    l2: float = 1e-3,
    random_state: int = 0,
) -> pd.DataFrame:
    """Elo ratings from pairwise per-task battles, with bootstrap CIs over tasks.

    ``method='bradley_terry'`` fits the Bradley-Terry model by regularised
    maximum likelihood and maps log-strengths to the Elo scale,
    ``R = base + scale / ln(10) * theta`` (so ``P(a beats b) =
    1 / (1 + 10^{-(R_a - R_b)/scale})``). ``method='online'`` runs classic
    sequential Elo with K-factor ``k`` over shuffled battles.

    Args:
        df: Long results.
        n_bootstrap: Task-level bootstrap resamples for the CI (0 disables).
        k: K-factor of ``method='online'``.
        base: Mean rating (or the ``anchor`` model's rating).
        scale: Elo scale (400).
        method: ``'bradley_terry'`` or ``'online'``.
        anchor: Model fixed at ``base`` (e.g. a reference baseline).
        value / higher_is_better: Which column decides battles.
        ci: Central interval mass of the bootstrap CI.
        l2: Ridge penalty keeping undefeated models finite.
        random_state: Seed.

    Returns:
        Frame with ``model``, ``elo``, ``ci_low``, ``ci_high``, sorted by ``elo``.
    """
    if method not in ("bradley_terry", "online"):
        raise ValueError(f"method must be 'bradley_terry' or 'online', got {method!r}")
    rng = np.random.default_rng(random_state)
    battles = pairwise_battles(df, value, higher_is_better)
    if battles.empty:
        raise ValueError("no pairwise battles: need at least two models on a common task")
    models = sorted(set(battles["a"]) | set(battles["b"]))

    def rate(bt: pd.DataFrame) -> np.ndarray:
        if method == "bradley_terry":
            r = base + scale / np.log(10.0) * _bt_fit(bt, models, l2)
        else:
            r = _online_elo(bt, models, k, base, scale, rng)
            r = r - r.mean() + base
        if anchor is not None:
            r = r - r[models.index(anchor)] + base
        return r

    if anchor is not None and anchor not in models:
        raise ValueError(f"anchor {anchor!r} is not a model in the results")
    point = rate(battles)
    tasks = battles["task"].unique()
    groups = {t: g for t, g in battles.groupby("task", sort=False)}
    boots = []
    for _ in range(n_bootstrap):
        pick = rng.choice(tasks, size=len(tasks), replace=True)
        boots.append(rate(pd.concat([groups[t] for t in pick], ignore_index=True)))
    if boots:
        arr = np.vstack(boots)
        lo, hi = np.percentile(arr, [50 * (1 - ci), 100 - 50 * (1 - ci)], axis=0)
    else:
        lo = hi = np.full(len(models), np.nan)
    out = pd.DataFrame({"model": models, "elo": point, "ci_low": lo, "ci_high": hi})
    return out.sort_values("elo", ascending=False).reset_index(drop=True)


def friedman_test(df: pd.DataFrame, value: str = "score", higher_is_better: bool = True
                  ) -> dict[str, float]:
    """Friedman test over complete tasks (Demšar, 2006, Eq. 2) + Iman-Davenport F.

    Returns:
        ``statistic`` (chi^2_F), ``p_value``, ``iman_davenport_F``,
        ``iman_davenport_p``, ``n_datasets``, ``n_models``.
    """
    from scipy import stats

    table = per_task_scores(df, value)
    n, k = table.shape
    if k < 3 or n < 2:
        raise ValueError(f"Friedman test needs >= 3 models and >= 2 datasets (got {k}, {n})")
    stat, p = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
    denom = n * (k - 1) - stat
    f = (n - 1) * stat / denom if denom > 0 else np.inf
    p_f = float(stats.f.sf(f, k - 1, (k - 1) * (n - 1))) if np.isfinite(f) else 0.0
    return {"statistic": float(stat), "p_value": float(p), "iman_davenport_F": float(f),
            "iman_davenport_p": p_f, "n_datasets": int(n), "n_models": int(k)}


def nemenyi_cd(avg_ranks: pd.Series | Sequence[float] | int, n_datasets: int,
               alpha: float = 0.05) -> float:
    """Nemenyi critical difference (Demšar, 2006, Sec. 3.2.2).

    ``CD = q_alpha * sqrt(k (k + 1) / (6 N))`` with
    ``q_alpha = studentized_range.ppf(1 - alpha, k, inf) / sqrt(2)``.

    Args:
        avg_ranks: Average ranks (only their count ``k`` is used) or ``k``.
        n_datasets: Number of datasets ``N``.
        alpha: Significance level.
    """
    from scipy.stats import studentized_range

    k = int(avg_ranks) if isinstance(avg_ranks, (int, np.integer)) else len(avg_ranks)
    if k < 2 or n_datasets < 1:
        raise ValueError("need k >= 2 models and N >= 1 datasets")
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n_datasets)))


def win_rate_matrix(df: pd.DataFrame, value: str = "score", higher_is_better: bool = True
                    ) -> pd.DataFrame:
    """``model x model`` fraction of common tasks where the row beats the column (ties 0.5)."""
    table = per_task_scores(df, value, complete=False)
    models = list(table.columns)
    sign = 1.0 if higher_is_better else -1.0
    out = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a == b:
                continue
            both = table[[a, b]].dropna()
            if both.empty:
                continue
            d = sign * (both[a] - both[b])
            out.loc[a, b] = float(((d > 0) + 0.5 * (d == 0)).mean())
    return out


def improvability(df: pd.DataFrame, error: str = "error") -> pd.Series:
    """Mean relative error gap to the per-task best (TabArena "improvability").

    ``(err_model - err_best) / err_model`` per task (0 when the model is the
    best), averaged over tasks; lower is better. Needs a lower-is-better,
    non-negative ``error`` column (as produced by ``TabArenaProtocol``).
    """
    table = per_task_scores(df, error, complete=False)
    if (table < 0).any().any():
        raise ValueError("improvability needs a non-negative error column")
    best = table.min(axis=1)
    gap = table.sub(best, axis=0).div(table.where(table > 0), axis=0).fillna(0.0)
    gap = gap.where(table.notna())
    return gap.mean(axis=0).sort_values()
