"""Compact robust feature views for inference ensembles (zero O(n) state).

IQR4SView maps each numerical column with training values outside med +/- 4 * (IQR / 1.349)
to u = (x - med) / scale, identity inside [-4, 4] and smooth unbounded arcsinh outside.
Clean columns whose training values all stay within [-4, 4] are untouched (an affine map
would be a no-op after CellEmbedder standardization); categorical columns are untouched.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

IQR_SIGMA = 1.349
DEFAULT_THRESHOLD = 4.0
PARALLEL_MIN_CELLS = 1 << 26  # fit_iqr4s on several threads from here


@dataclass(frozen=True)
class IQR4SView:
    """Parameters for the active heavy-tailed / outlier numerical columns only (O(m) bytes)."""

    cols: np.ndarray       # int32 (k,)
    center: np.ndarray     # float64 (k,)
    scale: np.ndarray      # float64 (k,)
    threshold: float = DEFAULT_THRESHOLD

    @property
    def empty(self) -> bool:
        return len(self.cols) == 0

    def transform_np(self, X: np.ndarray) -> np.ndarray:
        """Apply the view on CPU NumPy without mutating X; returns X unchanged when empty."""
        if self.empty:
            return X
        out = np.array(X, dtype=np.float32, copy=True)
        v = out[:, self.cols].astype(np.float64)
        fin = np.isfinite(v)
        u = np.where(fin, (v - self.center) / self.scale, 0.0)
        t = self.threshold
        cl = np.clip(u, -t, t)
        ex = u - cl
        res = cl + np.arcsinh(ex)
        out[:, self.cols] = np.where(fin, res, np.nan).astype(np.float32)
        return out

    def transform_gpu(self, X_gpu: torch.Tensor) -> torch.Tensor:
        """Apply the view on GPU without mutating X_gpu; returns X_gpu unchanged when empty."""
        if self.empty:
            return X_gpu
        dev = X_gpu.device
        idx = torch.as_tensor(self.cols, device=dev, dtype=torch.long)
        center = torch.as_tensor(self.center, device=dev, dtype=torch.float64)
        scale = torch.as_tensor(self.scale, device=dev, dtype=torch.float64)
        v = X_gpu[:, idx].double()
        fin = torch.isfinite(v)
        u = torch.where(fin, (v - center) / scale, 0.0)
        t = self.threshold
        cl = u.clamp(-t, t)
        res = torch.where(fin, cl + torch.asinh(u - cl), float("nan")).to(X_gpu.dtype)
        out = X_gpu.clone()
        out[:, idx] = res
        return out

    def transform_gpu_(self, X_gpu: torch.Tensor, block_cells: int = 1 << 24) -> torch.Tensor:
        """transform_gpu in place, a few columns at a time (fp64 scratch of about block_cells cells)."""
        step = max(1, block_cells // max(1, X_gpu.shape[0]))
        for i in range(0, len(self.cols), step):
            part = IQR4SView(cols=np.arange(len(self.cols[i : i + step]), dtype=np.int32), center=self.center[i : i + step],
                             scale=self.scale[i : i + step], threshold=self.threshold)
            idx = torch.as_tensor(self.cols[i : i + step], device=X_gpu.device, dtype=torch.long)
            X_gpu[:, idx] = part.transform_gpu(X_gpu[:, idx])
        return X_gpu


_EMPTY_VIEW = IQR4SView(
    cols=np.empty(0, dtype=np.int32),
    center=np.empty(0, dtype=np.float64),
    scale=np.empty(0, dtype=np.float64),
)


def fit_iqr4s(X: np.ndarray, cat: np.ndarray | None = None, *, threshold: float = DEFAULT_THRESHOLD) -> IQR4SView:
    """Fit IQR4SView strictly on training rows X (n, m) in O(n * m_num) via linear-time partition."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] == 0:
        return _EMPTY_VIEW
    m = X.shape[1]
    num_idx = range(m) if cat is None else np.flatnonzero(~np.asarray(cat, dtype=bool))
    def fit_column(j):
        """(center, scale) of a column the view changes, else None."""
        col = X[:, j]
        fin = np.isfinite(col)
        n = int(fin.sum())
        if n < 4:
            return None
        v = col if n == len(col) else col[fin]
        p25, p50, p75 = 0.25 * (n - 1), 0.5 * (n - 1), 0.75 * (n - 1)
        lo25, hi25 = int(p25), min(n - 1, int(p25) + (p25 != int(p25)))
        lo50, hi50 = int(p50), min(n - 1, int(p50) + (p50 != int(p50)))
        lo75, hi75 = int(p75), min(n - 1, int(p75) + (p75 != int(p75)))
        kth = sorted({0, lo25, hi25, lo50, hi50, lo75, hi75, n - 1})
        part = np.partition(v, kth)
        q25 = float(part[lo25]) + (p25 - lo25) * (float(part[hi25]) - float(part[lo25]))
        q50 = float(part[lo50]) + (p50 - lo50) * (float(part[hi50]) - float(part[lo50]))
        q75 = float(part[lo75]) + (p75 - lo75) * (float(part[hi75]) - float(part[lo75]))
        v_min, v_max = float(part[0]), float(part[n - 1])
        if q75 > q25:
            sc = (q75 - q25) / IQR_SIGMA
        else:
            sc = float(np.std(v.astype(np.float64))) + 1e-6
        if not np.isfinite(sc) or sc <= 0.0:
            return None
        lim = threshold * sc
        return (q50, sc) if v_min < q50 - lim or v_max > q50 + lim else None

    if X.size >= PARALLEL_MIN_CELLS and len(num_idx) > 1:  # np.partition releases the GIL
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            fitted = list(pool.map(fit_column, num_idx))
    else:
        fitted = [fit_column(j) for j in num_idx]
    changed = [(int(j), f) for j, f in zip(num_idx, fitted) if f is not None]
    cols, centers, scales = [j for j, _ in changed], [f[0] for _, f in changed], [f[1] for _, f in changed]
    if not cols:
        return _EMPTY_VIEW
    return IQR4SView(
        cols=np.asarray(cols, dtype=np.int32),
        center=np.asarray(centers, dtype=np.float64),
        scale=np.asarray(scales, dtype=np.float64),
        threshold=float(threshold),
    )


def update_stats_for_cols(cells_module, base_stats: dict, X_gpu: torch.Tensor, cols) -> dict:
    """Recompute CellEmbedder.stats only for `cols`, reusing untouched columns from base_stats."""
    if len(cols) == 0:
        return base_stats
    has_r = "r_train" in base_stats
    m = X_gpu.shape[1]
    if len(cols) >= m:
        return cells_module.stats(X_gpu[None], compute_r_train=has_r)
    idx = torch.as_tensor(cols, device=X_gpu.device, dtype=torch.long)
    sub = cells_module.stats(X_gpu[None, :, idx], compute_r_train=has_r)
    mean = base_stats["mean"].clone()
    std = base_stats["std"].clone()
    cnt = base_stats["cnt"].clone()
    srt = base_stats["sorted"].clone()
    mean[:, idx] = sub["mean"]
    std[:, idx] = sub["std"]
    cnt[:, idx] = sub["cnt"]
    idx_srt = idx if srt.device == idx.device else idx.to(srt.device)
    srt[:, idx_srt] = sub["sorted"].to(srt.device)
    out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
    if has_r:
        r_train = base_stats["r_train"].clone()
        idx_r = idx if r_train.device == idx.device else idx.to(r_train.device)
        r_train.view(torch.int16)[:, idx_r] = sub["r_train"].view(torch.int16).to(r_train.device)
        out["r_train"] = r_train
    return out


def update_stats_for_view(cells_module, base_stats: dict, X_iqr_gpu: torch.Tensor, view: IQR4SView) -> dict:
    """Recompute CellEmbedder.stats only for view.cols, reusing untouched columns from base_stats."""
    if view.empty:
        return base_stats
    return update_stats_for_cols(cells_module, base_stats, X_iqr_gpu, view.cols)


def validate_feature_views(feature_views) -> str:
    if feature_views not in ("auto", "none"):
        raise ValueError('feature_views must be "auto" or "none".')
    return feature_views


WIDE_FEATURE_CAP = 128
WIDE_ADAPTIVE_TAIL_RATIO = 0.30  # below this mean(eta2[cap:]) / mean(eta2[:cap]), keep hybrid cap; else all cols


def active_columns(X: np.ndarray) -> np.ndarray | None:
    """Indices of informative (non-constant) training columns, or None when all columns are kept.

    Drops columns that are all-NaN or have zero variance with no missing values; keeps columns that mix
    missing and a single finite value (missingness indicators). Always keeps at least column 0.
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] <= 1 or X.shape[0] == 0:
        return None
    n, m = X.shape
    keep = np.zeros(m, dtype=bool)
    step = max(1, (1 << 22) // max(1, n))
    for j0 in range(0, m, step):
        xb = X[:, j0 : min(m, j0 + step)]
        fin = np.isfinite(xb)
        cnt = fin.sum(0)
        has_fin = cnt > 0
        has_nan = cnt < n
        # Columns with mixed NaN + finite are kept immediately; check min < max on all-finite columns.
        mixed = has_fin & has_nan
        keep[j0 : j0 + xb.shape[1]] = mixed
        full_idx = np.flatnonzero(has_fin & ~has_nan)
        if len(full_idx):
            xf = xb[:, full_idx]
            keep[j0 + full_idx] = xf.min(0) < xf.max(0)
    if keep.all():
        return None
    if not keep.any():
        return np.array([0], dtype=np.int64)
    return np.flatnonzero(keep).astype(np.int64)


MAX_FEATURES = 500  # default column budget of the GPU line: the 27.5M weights are fine-tuned on 101..500 columns


def _category_ids(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Level ids 0..G-1 of a categorical column (NaN is a level of its own), independent of the code values."""
    fin = np.isfinite(x)
    xf = x[fin]
    if not len(xf):
        return np.zeros(len(x), dtype=np.int64), 1
    if xf.min() >= 0 and xf.max() < 65536 and np.all(xf == np.floor(xf)):
        g = np.zeros(len(x), dtype=np.int64)
        g[fin] = xf.astype(np.int64) + 1
        used = np.bincount(g, minlength=1) > 0
        remap = np.cumsum(used) - 1
        return remap[g], int(used.sum())
    _, g = np.unique(np.where(fin, x, np.inf), return_inverse=True)
    return g.reshape(-1), int(g.max()) + 1


def _adjusted(r2: np.ndarray | float, df: np.ndarray | float, n: int) -> np.ndarray:
    """Share of target variance explained, minus its expectation for df free parameters under no relation."""
    base = np.minimum(np.asarray(df, dtype=np.float64) / max(n - 1, 1), 1.0)
    return np.where(base < 1.0, np.maximum(np.asarray(r2) - base, 0.0) / np.maximum(1.0 - base, 1e-12), 0.0)


def top_columns(X: np.ndarray, y: np.ndarray, k: int | None, regression: bool, cat: np.ndarray | None = None,
                cols: np.ndarray | None = None) -> np.ndarray | None:
    """Sorted indices (into X) of the k most relevant training columns by a univariate train-only screen, or None
    when there are at most k candidates. cols: candidate column indices (default all); cat: categorical mask over
    X's columns.

    Every score is a share of explained variance, corrected for its chance level (so that a column with many
    levels gains nothing from them): for a numeric column, centred on its finite mean (NaN cells count as the
    mean), the squared Pearson correlation with the target (regression, reported as its square root) or the
    one-way ANOVA eta^2 of the column across classes (classification); for a categorical column, the share of
    target variance its levels explain (correlation ratio, NaN a level), which does not depend on the level codes
    or their order. Memory: a block of about 2^24 cells at a time, never a copy of X. Deterministic.
    """
    X = np.asarray(X)
    n, m = X.shape
    cols = np.arange(m, dtype=np.int64) if cols is None else np.asarray(cols, dtype=np.int64)
    if k is None or len(cols) <= k:
        return None
    iscat = np.zeros(len(cols), dtype=bool) if cat is None else np.asarray(cat, dtype=bool)[cols]
    if regression:
        yc = np.asarray(y, dtype=np.float64)
        yc = yc - yc.mean()
        sst = float(yc @ yc)
    else:
        _, yi, counts = np.unique(np.asarray(y), return_inverse=True, return_counts=True)
        yi = yi.reshape(-1)
        C = len(counts)
        order = np.argsort(yi, kind="stable")
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        p = counts / float(n)
        sst = float(n * (p * (1 - p)).sum())
    score = np.zeros(len(cols), dtype=np.float64)
    num = np.flatnonzero(~iscat)
    step = max(1, (1 << 24) // max(1, n))
    for j0 in range(0, len(num), step):
        sel = num[j0 : j0 + step]
        xb = np.asarray(X[:, cols[sel]], dtype=np.float64)
        fin = np.isfinite(xb)
        xb[~fin] = 0.0
        xb -= xb.sum(0) / np.maximum(fin.sum(0), 1)
        xb[~fin] = 0.0
        del fin
        ss = (xb * xb).sum(0)
        ok = ss > 0
        if regression:
            r2 = np.where(ok, (yc @ xb) ** 2 / np.maximum(ss * sst, 1e-300), 0.0) if sst > 0 else np.zeros(len(sel))
            score[sel] = np.sqrt(_adjusted(r2, 1, n))
        else:
            sums = np.add.reduceat(xb[order], starts, axis=0)
            ssb = (sums * sums / counts[:, None]).sum(0)
            eta2 = np.where(ok, ssb / np.maximum(ss, 1e-300), 0.0)
            score[sel] = _adjusted(eta2, C - 1, n)
        del xb
    for j in np.flatnonzero(iscat):
        g, G = _category_ids(np.asarray(X[:, cols[j]], dtype=np.float64))
        if G < 2 or G >= n or sst <= 0:  # constant, or one level per row (an id): no usable signal
            continue
        ng = np.bincount(g, minlength=G).astype(np.float64)
        if regression:
            sg = np.bincount(g, weights=yc, minlength=G)
            score[j] = np.sqrt(_adjusted(float((sg * sg / ng).sum()) / sst, G - 1, n))
        else:
            key = g * C + yi
            if G * C <= 4 * n:
                cells = np.bincount(key, minlength=G * C).astype(np.float64)
                gl = np.repeat(np.arange(G), C)
            else:  # many levels: only the occupied (level, class) cells, O(n) memory
                occupied, counts_k = np.unique(key, return_counts=True)
                cells, gl = counts_k.astype(np.float64), occupied // C
            ssb = float((cells * cells / ng[gl]).sum() - n * (p * p).sum())
            score[j] = _adjusted(ssb / sst, G - 1, n)
    # stable ranking: ties keep the lower column index
    return np.sort(cols[np.argsort(-score, kind="stable")[:k]]).astype(np.int64)


def anova_eta2(X: np.ndarray, y: np.ndarray, cat: np.ndarray | None = None,
               max_rows: int = 20000, adjusted: bool = False) -> np.ndarray:
    """Memory-bounded O(C*m) relevance score in [0, 1] per feature on training data.

    Uses shifted-origin ANOVA eta^2 = SS_between / SS_total for numerical/binary columns, and
    code-order-invariant Goodman-Kruskal tau for multi-level categorical columns (3..256 levels).
    With adjusted=True, applies chance correction (_adjusted) so pure-noise columns have ~0 score
    regardless of class count C or sample size n.
    """
    n, m = X.shape
    if n > max_rows:
        idx = np.linspace(0, n - 1, max_rows, dtype=np.int64)
        X, y = X[idx], y[idx]
        n = max_rows
    classes = np.unique(y)
    C = len(classes)
    if C < 2 or n < 2 or m == 0:
        return np.zeros(m, dtype=np.float64)
    # Shift each column by its first finite value to avoid catastrophic cancellation on large-offset columns.
    ref = np.zeros(m, dtype=np.float64)
    step = 4096
    seen = np.zeros(m, dtype=bool)
    for i in range(0, n, step):
        xb = X[i : i + step]
        fin = np.isfinite(xb)
        need = ~seen & fin.any(0)
        if need.any():
            for j in np.flatnonzero(need):
                ref[j] = float(xb[fin[:, j], j][0])
            seen |= need
        if seen.all():
            break

    cnt_c = np.zeros((C, m), dtype=np.float64)
    sum_c = np.zeros((C, m), dtype=np.float64)
    sum2_all = np.zeros(m, dtype=np.float64)
    for i in range(0, n, step):
        xb = X[i : i + step].astype(np.float64, copy=False)
        yb = y[i : i + step]
        fin = np.isfinite(xb)
        xd = np.where(fin, xb - ref[None, :], 0.0)
        sum2_all += (xd * xd).sum(0)
        for ci, c in enumerate(classes):
            mask = yb == c
            if not mask.any():
                continue
            cnt_c[ci] += fin[mask].sum(0)
            sum_c[ci] += xd[mask].sum(0)
    cnt_all = cnt_c.sum(0)
    sum_all = sum_c.sum(0)
    mean_all = np.divide(sum_all, np.maximum(cnt_all, 1.0))
    ss_total = np.maximum(sum2_all - cnt_all * (mean_all * mean_all), 0.0)
    mean_c = np.divide(sum_c, np.maximum(cnt_c, 1.0))
    ss_between = (cnt_c * (mean_c - mean_all[None, :]) ** 2).sum(0)
    scores = np.divide(ss_between, np.maximum(ss_total, 1e-12))
    scores[~np.isfinite(scores) | (ss_total <= 1e-12)] = 0.0
    scores = np.clip(scores, 0.0, 1.0)
    if adjusted:
        scores = np.where(cnt_all > C, np.maximum(0.0, (scores - (C - 1) / np.maximum(cnt_all - 1.0, 1.0))
                          / np.maximum(1.0 - (C - 1) / np.maximum(cnt_all - 1.0, 1.0), 1e-12)), 0.0)

    if cat is not None and np.any(cat):
        y_inv = np.searchsorted(classes, y)
        p_all = np.bincount(y_inv, minlength=C).astype(np.float64) / n
        gini = float(1.0 - np.sum(p_all * p_all))
        if gini > 1e-12:
            for j in np.flatnonzero(cat):
                col = X[:, j]
                fin = np.isfinite(col)
                nf = int(fin.sum())
                if nf < 2:
                    continue
                vals, inv = np.unique(col[fin], return_inverse=True)
                K = len(vals)
                if 3 <= K <= 256:
                    yk = y_inv[fin]
                    counts = np.zeros((K, C), dtype=np.float64)
                    np.add.at(counts, (inv, yk), 1.0)
                    nk = counts.sum(1, keepdims=True)
                    pk = np.divide(counts, np.maximum(nk, 1.0))
                    # Goodman-Kruskal tau = explained Gini variance in [0, 1], invariant to code order
                    var_exp = float((nk[:, 0] * ((pk - p_all[None, :]) ** 2).sum(1)).sum()) / nf
                    tau = float(np.clip(var_exp / gini, 0.0, 1.0))
                    scores[j] = _adjusted(tau, K - 1, nf) if adjusted else tau
    return scores


def hybrid_feature_plans(rng: np.random.Generator, X: np.ndarray, y: np.ndarray,
                         n_estimators: int, cap: int = WIDE_FEATURE_CAP,
                         cat: np.ndarray | None = None,
                         adaptive: bool = False,
                         n_active_in: int | None = None) -> list[np.ndarray]:
    """Per-member feature index plans. Below cap (or n_estimators < 2) uses full permutations;
    on wide tables (m > cap), when adaptive=True and n >= n_active_in (pre-screen active column
    count), measures chance-corrected train-only tail_ratio = mean(adj[cap:]) / mean(adj[:cap])
    and uses all features on every member for dense tables (tail_ratio >= WIDE_ADAPTIVE_TAIL_RATIO).
    Chance correction prevents high-C/small-n noise inflation, and the n >= n_active_in guard keeps
    128-feature subspace regularization on p > n tables even after Top500 screening.
    For sparse/noisy wide tables, keeps half the members on all features and half on top-cap//2 by
    train-only relevance plus cap - cap//2 complementary rotating random features."""
    n, m = X.shape
    if m <= cap or n_estimators < 2:
        return [np.arange(m, dtype=np.int64) if e == 0 else rng.permutation(m) for e in range(n_estimators)]
    n_in = m if n_active_in is None else int(n_active_in)
    if adaptive and n >= n_in:
        adj = anova_eta2(X, y, cat=cat, adjusted=True)
        s = np.sort(adj)[::-1]
        tail_ratio = float(s[cap:].mean() / max(float(s[:cap].mean()), 1e-12))
        if tail_ratio >= WIDE_ADAPTIVE_TAIL_RATIO:
            return [np.arange(m, dtype=np.int64) if e == 0 else rng.permutation(m) for e in range(n_estimators)]
    scores = anova_eta2(X, y, cat=cat)
    order = np.argsort(-scores, kind="stable")
    half = n_estimators // 2
    full = [np.arange(m, dtype=np.int64) if e == 0 else rng.permutation(m) for e in range(half)]
    k_top = cap // 2
    top = order[:k_top]
    rest = rng.permutation(order[k_top:])
    k_rest = cap - k_top
    sub = []
    for e in range(n_estimators - half):
        start = (e * k_rest) % len(rest)
        pick = np.concatenate([rest[start:], rest[: max(0, start + k_rest - len(rest))]])[:k_rest]
        comb = np.concatenate([top, pick])
        sub.append(rng.permutation(comb).astype(np.int64))
    return full + sub


@dataclass(frozen=True)
class CatCodePermuter:
    """Deterministic per-member bijections of categorical integer codes (zero O(n) state).

    Member 0 keeps the original codes (preserving any natural ordinality); members e >= 1
    apply independent random bijections 0..K-1 on categorical columns with >= 3 training levels.
    Unseen finite query values map to float(K) (keeping zero target stats without colliding with NaN).
    """

    cols: tuple[int, ...]
    vals: tuple[np.ndarray, ...]
    luts: tuple[tuple[np.ndarray, ...], ...]  # length n_estimators - 1 (for e >= 1)

    @property
    def empty(self) -> bool:
        return len(self.cols) == 0 or len(self.luts) == 0

    def transform_gpu(self, X_gpu: torch.Tensor, member_idx: int) -> torch.Tensor:
        """Apply member_idx's categorical code bijection on GPU without mutating X_gpu (zero host sync)."""
        if self.empty or member_idx <= 0 or member_idx > len(self.luts):
            return X_gpu
        dev = X_gpu.device
        mc = len(self.cols)
        luts_e = self.luts[member_idx - 1]
        ks = [len(v) for v in self.vals]
        k_max = max(ks)
        vals_np = np.full((mc, k_max), np.inf, dtype=np.float32)
        luts_np = np.zeros((mc, k_max), dtype=np.float32)
        for ci, (v, l) in enumerate(zip(self.vals, luts_e)):
            vals_np[ci, : len(v)] = v
            luts_np[ci, : len(l)] = l
        cols_idx = torch.tensor(self.cols, device=dev, dtype=torch.long)
        vals_t = torch.from_numpy(vals_np).to(dev)
        luts_t = torch.from_numpy(luts_np).to(dev)
        k_long = torch.tensor(ks, device=dev, dtype=torch.long)[:, None]
        k_flt = k_long.float()
        sub = X_gpu[:, cols_idx].t().contiguous()  # (mc, n)
        fin = torch.isfinite(sub)
        q = torch.where(fin, sub, 0.0)
        pos = torch.searchsorted(vals_t, q)
        pos_c = pos.clamp(max=k_max - 1)
        ok = fin & (pos < k_long) & (vals_t.gather(1, pos_c) == q)
        mapped = torch.where(ok, luts_t.gather(1, pos_c), k_flt)
        res = torch.where(fin, mapped, sub).t().to(X_gpu.dtype)
        out = X_gpu.clone()
        out[:, cols_idx] = res
        return out

    def transform_np(self, X: np.ndarray, member_idx: int) -> np.ndarray:
        if self.empty or member_idx <= 0 or member_idx > len(self.luts):
            return X
        luts_e = self.luts[member_idx - 1]
        out = np.array(X, dtype=np.float32, copy=True)
        for j, vals, lut in zip(self.cols, self.vals, luts_e):
            col = out[:, j]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            v = col[fin]
            K = len(vals)
            pos = np.searchsorted(vals, v)
            ok = (pos < K) & (vals[np.minimum(pos, K - 1)] == v)
            mapped = np.full(len(v), float(K), dtype=np.float32)
            mapped[ok] = lut[pos[ok]]
            out[fin, j] = mapped
        return out


_EMPTY_CAT_PERM = CatCodePermuter(cols=(), vals=(), luts=())


def fit_cat_permuter(X: np.ndarray, cat: np.ndarray | None, n_estimators: int,
                     rng: np.random.Generator) -> CatCodePermuter:
    """Fit per-member random code bijections for categorical columns with >= 3 finite training levels."""
    if cat is None or n_estimators < 2 or not np.any(cat):
        return _EMPTY_CAT_PERM
    cols, vals_list = [], []
    for j in np.flatnonzero(cat):
        col = X[:, j]
        fin = np.isfinite(col)
        if not fin.any():
            continue
        u = np.unique(col[fin].astype(np.float32, copy=False))
        if len(u) >= 3:
            cols.append(int(j))
            vals_list.append(u)
    if not cols:
        return _EMPTY_CAT_PERM
    luts = tuple(
        tuple(rng.permutation(len(u)).astype(np.float32) for u in vals_list)
        for _ in range(n_estimators - 1)
    )
    return CatCodePermuter(cols=tuple(cols), vals=tuple(vals_list), luts=luts)


def apportion(take, counts, n):
    """Add rows to take (a floor of counts * n / counts.sum(), never above counts) until it sums to n, by largest
    fractional quota; equal fractions are spread evenly over the groups instead of going to the first ones."""
    total = int(counts.sum())
    fraction = (counts.astype(np.int64) * n) % total
    order = np.lexsort(((np.arange(len(counts)) * 0.6180339887498949) % 1.0, -fraction))
    rem = int(n - take.sum())
    while rem > 0:
        for i in order:
            if rem > 0 and take[i] < counts[i]:
                take[i] += 1
                rem -= 1
    return take


def quantile_stratified_subsamples(rng: np.random.Generator, y: np.ndarray, n: int,
                                   n_estimators: int, n_bins: int = 20) -> list[np.ndarray]:
    """n_estimators complementary quantile-stratified subsamples of size n from len(y) > n rows.

    Splits sorted target indices into equal-sized quantile strata and rotates contiguous windows
    across members so every member preserves the full target distribution (including extreme tails)
    with minimal overlap across members (0% overlap when n_estimators * n <= len(y), 100% dataset
    coverage when n_estimators * n >= len(y)).
    """
    N = len(y)
    B = min(n_bins, max(1, n // 5))
    order = np.argsort(y, kind="mergesort")
    strata = np.array_split(order, B)
    counts = np.array([len(s) for s in strata], dtype=int)
    mins = np.minimum(counts, 1 if n >= B else 0)
    take = np.maximum(np.floor(counts * n / N).astype(int), mins)
    while take.sum() > n:
        take[np.argmax(take - mins)] -= 1
    take = apportion(take, counts, n)
    pools = [rng.permutation(s) for s in strata]
    out = []
    for e in range(n_estimators):
        parts = []
        for pool, k in zip(pools, take):
            L = len(pool)
            if k >= L:
                parts.append(pool)
            elif k > 0:
                start = (e * int(k)) % L
                end = start + int(k)
                parts.append(pool[start:end] if end <= L else np.concatenate([pool[start:], pool[: end - L]]))
        out.append(np.sort(np.concatenate(parts)))
    return out
