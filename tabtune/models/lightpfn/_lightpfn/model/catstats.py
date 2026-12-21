"""Category statistics of the context rows for the categorical adapter (Config.cat_adapter).

Every categorical cell receives the class distribution of its category among the context rows,
as a deviation from the class prior, plus count features. Query rows use every context row of
their category. A context row uses only the context rows that come before it in a random order
of the rows (CatBoost's ordered target statistics), so its own label never enters its features,
and no label is ever correlated with its own statistics beyond the true dependence (leave-one-out
statistics are: the model collapsed on them in our tests). The count of rows the
statistics rest on is a feature, so the model can weigh a context row's noisier estimate.

Missing values form one category of their own. An unseen category gets zero features.
Everything is vectorized over tasks and columns; only the categorical columns are processed.
"""

import math

import torch
import torch.nn.functional as F

from .layers import fuse_enabled

N_COUNT = 3  # log1p(rows the statistics use), log1p(other rows of the category), their fraction of the rows


def _keys(x):
    """Category keys: the values, with missing values as one key that sorts last."""
    x = x.float()
    return torch.where(torch.isnan(x), torch.full_like(x, math.inf), x)


def _features(counts, n_used, n_freq, prior, n, smooth):
    """counts (..., C) class counts of the rows used, n_used/n_freq (...) row counts, prior (B, C)
    broadcastable to counts; returns (..., C + N_COUNT)."""
    delta = (counts - n_used[..., None] * prior) / (n_used[..., None] + smooth)
    cnt = torch.stack([torch.log1p(n_used) / 4, torch.log1p(n_freq) / 4, n_freq / n], -1)
    return torch.cat([delta, cnt], -1)


_CHUNK_ELEMS = 4_000_000


def _row_scan(x, op, integer_valued=True):
    """op ("cumsum" or "cummax") of x along dim 1. CUDA and ROCm scan a middle dimension with one thread per
    column, 10-40x slower than a scan of the last one (RX 7900 XT, 100k rows): on the GPU scan a contiguous copy
    with dim 1 last. For non-integer float targets (regression), cumsum runs in fp64 along dim -1 so parallel
    prefix subtraction has zero fp32 cancellation leak. LIGHTPFN_FUSE_DISABLE=catscan restores the direct scan."""
    if not (x.is_cuda and fuse_enabled("catscan")):
        return x.cumsum(1) if op == "cumsum" else x.cummax(1).values
    xt = x.movedim(1, -1).contiguous()
    if op == "cumsum":
        out = xt.cumsum(-1) if integer_valued else xt.double().cumsum(-1)
    else:
        out = xt.cummax(-1).values
    return out.movedim(-1, 1).contiguous()


def _stats_for_cols(keys, valid, y, perm, prior, n, C, smooth, regression):
    """Ordered context statistics and per-category summaries for a chunk of mc categorical columns."""
    B, _, mc = keys.shape
    dev = keys.device
    pe = perm[..., None].expand(B, n, mc)
    kp = torch.gather(keys, 1, pe)
    vs, order = torch.sort(kp, dim=1, stable=True)  # stable: rows of a category keep the random order
    rows = torch.gather(pe, 1, order)  # original row of every sorted position
    if regression:
        yc = torch.cat([y.float(), torch.ones_like(y[..., :1], dtype=torch.float32)], -1)
        oh = torch.gather(yc[:, :, None].expand(B, n, mc, C + 1), 1, rows[..., None].expand(B, n, mc, C + 1))
    else:
        ys = torch.gather(y.long()[..., None].expand(B, n, mc), 1, rows)
        oh = F.one_hot(ys, C).float()  # (B, n, mc, C)
    start = torch.ones_like(vs, dtype=torch.bool)
    start[:, 1:] = vs[:, 1:] != vs[:, :-1]
    end = torch.ones_like(start)
    end[:, :-1] = start[:, 1:]
    ar = torch.arange(n, device=dev)[None, :, None]
    first = _row_scan(torch.where(start, ar, 0), "cummax")  # first sorted position of the category
    last = (n - 1 - _row_scan(torch.where(end.flip(1), ar, 0), "cummax")).flip(1)  # last one
    incl = _row_scan(oh, "cumsum", integer_valued=not regression)
    excl = incl - oh
    del oh
    base = torch.gather(excl, 1, first[..., None].expand_as(excl))
    prefix = excl.sub_(base).float()  # rows of the category before this one in the random order
    n_keys = int((start.sum(1) * valid).max())
    category = _row_scan(start.long(), "cumsum") - 1
    bi, ri, ci = torch.where(end & valid[:, None])
    ki = category[bi, ri, ci]
    t_keys = vs[bi, ri, ci]
    t_total = (incl[bi, ri, ci] - base[bi, ri, ci]).float()
    del incl, excl, base
    n_used = (ar - first).float()
    feats = _features(prefix[..., :C], n_used, (last - first).float(), prior, n, smooth) * valid[:, None, :, None]
    out = torch.zeros(B, n, mc, feats.shape[-1], device=dev)
    out.scatter_(1, rows[..., None].expand_as(feats), feats)
    return out, n_keys, (bi, ci, ki, t_keys, t_total)


def context_stats(x, y, cat, n_classes, smooth=1.0, perm=None, generator=None, *, compact=False):
    """x: (B, n, m) context values (NaN = missing), y: (B, n) classes in 0..n_classes-1, cat: (B, m) bool.
    Regression (Config.head="quantiles"): y is a float (B, n, n_classes) tensor of target values (the
    normalized target, n_classes 1); the statistics are then the shrunk deviation of the category's mean
    target from the context mean (zero in these units). This fixed zero prior does not feed a row's own
    target back into its ordered statistic through an empirical prior.
    perm: (B, n) the row order of the ordered statistics. Default: random per task from the global RNG, or,
    with a generator, one order drawn from it for every task (the same whatever the batch).
    compact=True returns only the mc categorical columns (B, n, mc, C + N_COUNT) instead of zero-padding to m.

    Returns (feats, table): feats (B, n, m or mc, n_classes + N_COUNT) float32, and
    the table query_stats needs; (None, None) when no column is categorical."""
    B, n, m = x.shape
    C = int(n_classes)
    dev = x.device
    mc = int(cat.sum(1).max()) if cat.numel() else 0
    if mc == 0:
        return None, None
    regression = y.ndim == 3 and y.is_floating_point()
    if regression and y.shape != (B, n, C):
        raise ValueError("float targets must be (B, n, n_classes)")
    # the categorical columns of each task first, in order; the tail of a task with fewer is padding
    cols = torch.argsort((~cat).to(torch.int8), dim=1, stable=True)[:, :mc]  # (B, mc)
    valid = torch.gather(cat, 1, cols)
    if perm is None:
        if generator is None:
            perm = torch.argsort(torch.rand(B, n, device=dev), 1)
        else:
            perm = torch.argsort(torch.rand(n, generator=generator)).expand(B, n)
    perm = perm.to(dev)
    prior = (torch.zeros(B, 1, 1, C, device=dev) if regression else
             F.one_hot(y.long(), C).float().mean(1)[:, None, None])  # (B, 1, 1, C)

    # Chunk across categorical columns on large tables so one-hot/cumsum temporaries stay small (<~64 MB).
    col_step = max(1, _CHUNK_ELEMS // max(1, B * n * (C + 1))) if B * n * mc * (C + 1) > _CHUNK_ELEMS else mc
    if col_step >= mc:
        keys = _keys(torch.gather(x, 2, cols[:, None].expand(B, n, mc)))
        out, n_keys, (bi, ci, ki, t_keys, t_total) = _stats_for_cols(
            keys, valid, y, perm, prior, n, C, smooth, regression)
        table_keys = torch.full((B, mc, n_keys), math.inf, device=dev)
        table_total = torch.zeros(B, mc, n_keys, C + int(regression), device=dev)
        table_keys[bi, ci, ki] = t_keys
        table_total[bi, ci, ki] = t_total
    else:
        out = torch.empty(B, n, mc, C + N_COUNT, device=dev)
        pieces = []
        n_keys = 0
        for c0 in range(0, mc, col_step):
            c1 = min(mc, c0 + col_step)
            keys_c = _keys(torch.gather(x, 2, cols[:, None, c0:c1].expand(B, n, c1 - c0)))
            out_c, nk_c, pack = _stats_for_cols(
                keys_c, valid[:, c0:c1], y, perm, prior, n, C, smooth, regression)
            out[:, :, c0:c1] = out_c
            n_keys = max(n_keys, nk_c)
            pieces.append((c0, pack))
        table_keys = torch.full((B, mc, n_keys), math.inf, device=dev)
        table_total = torch.zeros(B, mc, n_keys, C + int(regression), device=dev)
        for c0, (bi, ci, ki, t_keys, t_total) in pieces:
            table_keys[bi, ci + c0, ki] = t_keys
            table_total[bi, ci + c0, ki] = t_total

    table = dict(cols=cols, valid=valid, keys=table_keys, total=table_total, prior=prior, n=n, smooth=smooth,
                 count_channel=regression)
    if compact:
        return out, table
    full = torch.zeros(B, n, m, out.shape[-1], device=dev)
    full.scatter_(2, cols[:, None, :, None].expand_as(out), out)  # cols is a permutation prefix: no repeats
    return full, table


def query_stats(table, x):
    """Features (B, M, m, C + N_COUNT) of query rows x: (B, M, m) from the table of context_stats."""
    if table is None:
        return None
    B, M, m = x.shape
    cols, valid, keys, total = table["cols"], table["valid"], table["keys"], table["total"]
    mc, n_keys, C = keys.shape[1], keys.shape[2], total.shape[-1]
    q = _keys(torch.gather(x, 2, cols[:, None].expand(B, M, mc))).transpose(1, 2).contiguous()  # (B, mc, M)
    pos = torch.searchsorted(keys, q).clamp(max=n_keys - 1)
    hit = torch.gather(keys, 2, pos) == q
    counts = torch.gather(total, 2, pos[..., None].expand(B, mc, M, C)) * hit[..., None]
    n_denom = table["n"]
    if table.get("count_channel"):  # regression: target sums, then the row count
        counts, n_used = counts[..., :-1], counts[..., -1]
    else:
        n_used = counts.sum(-1)
    feats = _features(counts, n_used, n_used, table["prior"], n_denom, table["smooth"])
    feats = (feats * valid[:, :, None, None]).transpose(1, 2)  # (B, M, mc, F)
    full = torch.zeros(B, M, m, feats.shape[-1], device=x.device)
    full.scatter_(2, cols[:, None, :, None].expand_as(feats), feats)
    return full


def _combined_for_cols(keys, valid, y, row_in, nt, prior, n_denom, C, smooth, regression):
    """Joint ordered context stats + full-context query stats for mc categorical columns via one stable sort.

    In row_in, every valid context row precedes every padded context and query row, so stable sorting by
    category key places all valid context rows of a category (in perm order) ahead of all query rows of
    that category. Query rows contribute 0 to prefix sums and therefore automatically read full-context
    statistics (or 0 for unseen categories), with no lookup table, nonzero, or host synchronization.
    """
    B, N, mc = keys.shape
    dev = keys.device
    n_tr_len = y.shape[1]
    ri_e = row_in[..., None].expand(B, N, mc)
    kp = torch.gather(keys, 1, ri_e)
    vs, order = torch.sort(kp, dim=1, stable=True)
    rows = torch.gather(ri_e, 1, order)
    is_tr = (rows < nt) if isinstance(nt, int) else (rows < nt[:, None, None])
    tr_f = is_tr.float()
    y_rows = rows.clamp(max=n_tr_len - 1)
    if regression:
        oh = torch.gather(
            y.float()[:, :, None].expand(B, n_tr_len, mc, C), 1, y_rows[..., None].expand(B, N, mc, C)
        ) * tr_f[..., None]
    else:
        ys = torch.gather(y.long().clamp(0, C - 1)[..., None].expand(B, n_tr_len, mc), 1, y_rows)
        oh = F.one_hot(ys, C).float() * tr_f[..., None]
    start = torch.ones_like(vs, dtype=torch.bool)
    start[:, 1:] = vs[:, 1:] != vs[:, :-1]
    end = torch.ones_like(start)
    end[:, :-1] = start[:, 1:]
    ar = torch.arange(N, device=dev)[None, :, None]
    first = _row_scan(torch.where(start, ar, 0), "cummax")
    last = (N - 1 - _row_scan(torch.where(end.flip(1), ar, 0), "cummax")).flip(1)
    incl_oh = _row_scan(oh, "cumsum", integer_valued=not regression)
    excl_oh = incl_oh - oh
    del oh, incl_oh
    base_oh = torch.gather(excl_oh, 1, first[..., None].expand_as(excl_oh))
    counts = excl_oh.sub_(base_oh).float()
    del base_oh
    incl_tr = _row_scan(tr_f, "cumsum")
    excl_tr = incl_tr - tr_f
    base_tr = torch.gather(excl_tr, 1, first)
    n_used = excl_tr - base_tr
    total_tr = torch.gather(incl_tr, 1, last) - base_tr
    n_freq = total_tr - tr_f
    del incl_tr, excl_tr, base_tr, total_tr
    feats = _features(counts, n_used, n_freq, prior, n_denom, smooth) * valid[:, None, :, None]
    if not isinstance(nt, int):
        feats = feats * (is_tr | (rows >= n_tr_len))[..., None]
    out = torch.empty(B, N, mc, feats.shape[-1], device=dev, dtype=feats.dtype)
    out.scatter_(1, rows[..., None].expand_as(feats), feats)
    return out


def combined_stats(x, y, cat, n_classes, n_train, smooth=1.0, perm=None, generator=None, *,
                   mc=None, n_train_per_task=None):
    """Compact category statistics for all rows x: (B, N, m) in one sync-free pass (training).

    Rows 0..n_train-1 hold the context (or, when n_train_per_task: (B,) is given, rows
    0..n_train_per_task[b]-1 are valid context rows and n_train_per_task[b]..n_train-1 are
    padded context rows that are ignored and zeroed); rows n_train..N-1 are query rows.
    Passing mc (precomputed on CPU from cat) avoids all GPU-CPU synchronization.

    Returns (feats, cols, valid): feats (B, N, mc, C + N_COUNT) float32, cols (B, mc) long,
    valid (B, mc) bool; or (None, None, None) when mc == 0.
    """
    B, N, _ = x.shape
    C = int(n_classes)
    dev = x.device
    if mc is None:
        mc = int(cat.sum(1).max()) if cat.numel() else 0
    if mc == 0:
        return None, None, None
    regression = y.ndim == 3 and y.is_floating_point()
    if regression and y.shape != (B, n_train, C):
        raise ValueError("float targets must be (B, n_train, n_classes)")
    cols = torch.argsort((~cat).to(torch.int8), dim=1, stable=True)[:, :mc]  # (B, mc)
    valid = torch.gather(cat, 1, cols)
    if n_train_per_task is None:
        nt = int(n_train)
        if perm is None:
            if generator is None:
                perm = torch.argsort(torch.rand(B, nt, device=dev), dim=1)
            else:
                perm = torch.argsort(torch.rand(nt, generator=generator)).expand(B, nt)
        perm = perm.to(dev)
        n_denom = float(nt)
        prior = (torch.zeros(B, 1, 1, C, device=dev) if regression else
                 F.one_hot(y.long(), C).float().mean(1)[:, None, None])
    else:
        nt = n_train_per_task.to(dev, dtype=torch.long)
        tr_mask = torch.arange(n_train, device=dev)[None] < nt[:, None]
        if perm is None:
            if generator is None:
                u = torch.rand(B, n_train, device=dev)
            else:
                u = torch.rand(n_train, generator=generator).to(dev)[None].expand(B, n_train)
            perm = torch.argsort(torch.where(tr_mask, u, 2.0), dim=1, stable=True)
        else:
            perm = perm.to(dev)
        n_denom = nt.float()[:, None, None]
        prior = (torch.zeros(B, 1, 1, C, device=dev) if regression else
                 (F.one_hot(y.long().clamp(0, C - 1), C).float() * tr_mask[:, :, None]).sum(1).div(
                     nt.float()[:, None])[:, None, None])

    if N > n_train:
        row_in = torch.cat([perm, torch.arange(n_train, N, device=dev)[None].expand(B, -1)], dim=1)
    else:
        row_in = perm

    col_step = max(1, _CHUNK_ELEMS // max(1, B * N * (C + 1))) if B * N * mc * (C + 1) > _CHUNK_ELEMS else mc
    if col_step >= mc:
        keys = _keys(torch.gather(x, 2, cols[:, None].expand(B, N, mc)))
        out = _combined_for_cols(keys, valid, y, row_in, nt, prior, n_denom, C, smooth, regression)
    else:
        out = torch.empty(B, N, mc, C + N_COUNT, device=dev)
        for c0 in range(0, mc, col_step):
            c1 = min(mc, c0 + col_step)
            keys_c = _keys(torch.gather(x, 2, cols[:, None, c0:c1].expand(B, N, c1 - c0)))
            out[:, :, c0:c1] = _combined_for_cols(
                keys_c, valid[:, c0:c1], y, row_in, nt, prior, n_denom, C, smooth, regression)
    return out, cols, valid
