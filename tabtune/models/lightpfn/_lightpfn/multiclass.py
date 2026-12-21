"""Multiclass decomposition at inference (multiclass="decomp" in LightPFNClassifier).

Besides the native multiclass prediction, binary members are evaluated on relabelled views of the
training context: one-vs-rest (class c against all others) and one-vs-one (classes i and k only,
pruned to the top confused pairs from train-only LOO neural similarity when C >= 7). Pairwise
probabilities are combined by the second method of Wu, Lin and Weng (2004) with calibrated native
probability ratios filling any omitted pair, and the three distributions are pooled with a weighted
geometric mean (native 0.7, one-vs-rest 0.1, pairwise 0.2).
"""
from __future__ import annotations

import math

import numpy as np
import torch

EPS = 1e-7
WEIGHTS = (0.7, 0.1, 0.2)  # native, one-vs-rest, pairwise
MIN_CLASS_ROWS = 2  # a binary member needs at least this many training rows of each of its classes
PAIR_BUCKET_RATIO = 1.12  # tight length ratio inside one batched GPU OvO bucket (max ~11% trim)
PAIR_BUCKET_MIN_TRIM = 64  # never trim pairs shorter than this when bucketing
PAIR_PAD_RATIO = 2.5  # exact-masked padded GPU OvO bucket ratio (zero row trimming!)
PAIR_PAD_MIN_N = 256  # group all very small pairs <= this length together into one padded GPU batch
PAIR_QUERY_MIN_MASS = 0.01  # skip OvO query rows where P_native[i] + P_native[k] < threshold (row-independent)


def normalize(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, EPS, None)
    return P / P.sum(1, keepdims=True)


def geometric_pool(terms) -> np.ndarray:
    """Renormalized weighted geometric mean of (weight, proba) pairs, each proba (n, C)."""
    L = sum(w * np.log(np.clip(P, EPS, None)) for w, P in terms)
    L = L - L.max(1, keepdims=True)
    return normalize(np.exp(L))


def pairwise_coupling(W: np.ndarray) -> np.ndarray:
    """Class probabilities from pairwise estimates W[:, i, k] = P(i | i or k) (Wu, Lin & Weng 2004, method 2):
    minimize sum_i sum_{k != i} (W_ki p_i - W_ik p_k)^2 subject to sum p = 1, solved per row."""
    n, C, _ = W.shape
    R = np.clip(W, EPS, 1 - EPS)
    Q = np.zeros((n, C, C))
    for i in range(C):
        for k in range(C):
            if i != k:
                Q[:, i, i] += R[:, k, i] ** 2
                Q[:, i, k] = -R[:, k, i] * R[:, i, k]
    A = np.zeros((n, C + 1, C + 1))
    A[:, :C, :C] = Q
    A[:, :C, C] = 1.0
    A[:, C, :C] = 1.0
    A[:, :C, :C] += 1e-12 * np.eye(C)
    b = np.zeros((n, C + 1, 1))
    b[:, C] = 1.0
    p = np.linalg.solve(A, b)[:, :C, 0]
    return normalize(np.clip(p, 0.0, None))


def default_max_pairs(n_classes: int) -> int:
    """Keep all pairs up to C=5 (<=10 pairs), and top 1.5*C..2*C confused pairs for C=6..10."""
    c = int(n_classes)
    if c <= 5:
        return c * (c - 1) // 2
    return max(10, (3 * c + 1) // 2)


def member_plans(y: np.ndarray, n_classes: int) -> list[tuple[str, int, int]]:
    """All valid binary members for class codes y in 0..n_classes-1: ("ovr", c, -1) and ("pair", i, k),
    skipping any whose classes have fewer than MIN_CLASS_ROWS training rows."""
    counts = np.bincount(y, minlength=n_classes)
    plans = [("ovr", c, -1) for c in range(n_classes) if MIN_CLASS_ROWS <= counts[c] <= len(y) - MIN_CLASS_ROWS]
    plans += [("pair", i, k) for i in range(n_classes) for k in range(i + 1, n_classes)
              if counts[i] >= MIN_CLASS_ROWS and counts[k] >= MIN_CLASS_ROWS]
    return plans


def select_plans(
    y: np.ndarray,
    n_classes: int,
    confusion: np.ndarray | None = None,
    max_pairs: int | None = None,
) -> list[tuple[str, int, int]]:
    """Select OvR plans plus up to max_pairs most-confused OvO pairs (strictly from train-only confusion)."""
    counts = np.bincount(y, minlength=n_classes)
    ovr = [("ovr", c, -1) for c in range(n_classes) if MIN_CLASS_ROWS <= counts[c] <= len(y) - MIN_CLASS_ROWS]
    pairs = [("pair", i, k) for i in range(n_classes) for k in range(i + 1, n_classes)
             if counts[i] >= MIN_CLASS_ROWS and counts[k] >= MIN_CLASS_ROWS]
    cap = default_max_pairs(n_classes) if max_pairs is None else int(max_pairs)
    if len(pairs) > cap and confusion is not None:
        sym = np.asarray(confusion, dtype=np.float64)
        pairs.sort(key=lambda p: (-(float(sym[p[1], p[2]] + sym[p[2], p[1]])), p[1], p[2]))
        pairs = pairs[:cap]
    return ovr + pairs


@torch.no_grad()
def loo_confusion_from_keys(dec_k: torch.Tensor, y: np.ndarray, n_classes: int, max_rows: int = 1024) -> np.ndarray:
    """Train-only leave-one-out class confusion matrix (C, C) from native member 0's decoder keys.

    Accepts (B, H, n, d), (H, n, d), or (n, d) decoder keys and averages per-head softmax LOO probabilities.
    """
    if dec_k.ndim == 4:
        dk = dec_k[0]          # (H, n, d)
    elif dec_k.ndim == 3:
        dk = dec_k             # (H, n, d)
    else:
        dk = dec_k.unsqueeze(0)  # (1, n, d)
    H, n, d = dk.shape
    y_arr = np.asarray(y, dtype=np.int64)
    if n < 2 or len(y_arr) != n:
        return np.zeros((n_classes, n_classes), dtype=np.float64)
    if n > max_rows:
        # Deterministic evenly spaced indices in sorted-by-class order to preserve all classes cleanly.
        order = np.argsort(y_arr, kind="mergesort")
        pick = order[np.linspace(0, n - 1, max_rows, dtype=np.int64)]
        idx_t = torch.from_numpy(pick).to(dk.device)
        K = dk.index_select(1, idx_t).float()
        ys = torch.from_numpy(y_arr[pick]).to(dk.device)
    else:
        K = dk.float()
        ys = torch.from_numpy(y_arr).to(dk.device)
    m = K.shape[1]
    with torch.autocast(K.device.type, enabled=False):
        sim = torch.matmul(K, K.transpose(-1, -2)) * (1.0 / math.sqrt(max(1, d)))  # (H, m, m)
        diag = torch.arange(m, device=K.device)
        sim[:, diag, diag] = -float("inf")
        w = torch.softmax(sim, dim=-1)  # (H, m, m)
        onehot = torch.zeros((m, n_classes), device=K.device, dtype=torch.float32)
        onehot.scatter_(1, ys[:, None], 1.0)
        p_loo = torch.matmul(w, onehot).mean(0)  # (m, C)
        conf = torch.matmul(onehot.t(), p_loo) / float(m)
    return conf.cpu().numpy().astype(np.float64)


def loo_confusion_from_features(X: np.ndarray, y: np.ndarray, n_classes: int, max_rows: int = 2048) -> np.ndarray:
    """Fast train-only fallback confusion matrix (C, C) from standardized input features (used on Vulkan)."""
    n = len(y)
    if n < 2:
        return np.zeros((n_classes, n_classes), dtype=np.float64)
    if n > max_rows:
        order = np.argsort(y, kind="mergesort")
        pick = order[np.linspace(0, n - 1, max_rows, dtype=np.int64)]
        Xs, ys = X[pick].astype(np.float32, copy=False), y[pick]
    else:
        Xs, ys = X.astype(np.float32, copy=False), y
    fin = np.isfinite(Xs)
    cnt = np.maximum(fin.sum(0), 1)
    mu = np.where(fin, Xs, 0.0).sum(0) / cnt
    Xc = np.where(fin, Xs - mu[None], 0.0)
    sd = np.sqrt((Xc * Xc).sum(0) / cnt)
    Xz = np.where(sd[None] > 1e-6, Xc / np.maximum(sd[None], 1e-6), 0.0)
    Xz = np.clip(Xz, -5.0, 5.0)
    d = max(1, Xz.shape[1])
    sq = (Xz * Xz).sum(1)
    dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Xz @ Xz.T), 0.0)
    sim = -dist2 / float(d)
    np.fill_diagonal(sim, -np.inf)
    sim -= sim.max(1, keepdims=True)
    w = np.exp(sim)
    w /= np.maximum(w.sum(1, keepdims=True), EPS)
    onehot = np.zeros((len(ys), n_classes), dtype=np.float64)
    onehot[np.arange(len(ys)), ys] = 1.0
    p_loo = w @ onehot
    return (onehot.T @ p_loo) / float(len(ys))


def member_data(y: np.ndarray, plan: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(row index, binary labels) of the training rows a member sees."""
    kind, i, k = plan
    if kind == "ovr":
        return np.arange(len(y)), (y == i).astype(np.int64)
    rows = np.flatnonzero((y == i) | (y == k))
    return rows, (y[rows] == i).astype(np.int64)


def _stratified_binary_trim(rng: np.random.Generator, rows: np.ndarray, y_bin: np.ndarray, target_n: int):
    """Stratified subsample of binary rows/labels down to target_n, preserving >= MIN_CLASS_ROWS per class."""
    n = len(rows)
    if n <= target_n:
        return rows, y_bin
    idx1 = np.flatnonzero(y_bin == 1)
    idx0 = np.flatnonzero(y_bin == 0)
    n1, n0 = len(idx1), len(idx0)
    k1 = int(round(target_n * n1 / n))
    lo = min(n1, MIN_CLASS_ROWS)
    hi = target_n - min(n0, MIN_CLASS_ROWS)
    k1 = max(lo, min(hi, min(n1, k1)))
    k0 = target_n - k1
    p1 = rng.choice(idx1, size=k1, replace=False) if k1 < n1 else idx1
    p0 = rng.choice(idx0, size=k0, replace=False) if k0 < n0 else idx0
    pick = np.sort(np.concatenate([p0, p1]))
    return rows[pick], y_bin[pick]


def bucket_pairs(
    pair_items: list[tuple[int, np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    *,
    ratio: float = PAIR_BUCKET_RATIO,
    max_batch: int = 8,
    min_trim_n: int = PAIR_BUCKET_MIN_TRIM,
) -> list[list[tuple[int, np.ndarray, np.ndarray]]]:
    """Group OvO pairs sorted by length into uniform-length buckets for batched GPU inference.

    With max_batch == 1 (CPU/Vulkan) no pair is trimmed. On GPU, consecutive pairs within `ratio`
    of the bucket's shortest length (when >= min_trim_n) are stratified-trimmed to that length so
    up to max_batch pairs execute in one batched GPU forward pass.
    """
    if not pair_items:
        return []
    if max_batch <= 1:
        return [[item] for item in pair_items]
    ordered = sorted(pair_items, key=lambda it: (len(it[1]), it[0]))
    buckets = []
    cur = []
    cur_min = 0
    for idx, rows, y_bin in ordered:
        n_r = len(rows)
        can_join = (
            bool(cur)
            and len(cur) < max_batch
            and (n_r == cur_min or (ratio > 1.0 and cur_min >= min_trim_n and n_r <= int(cur_min * ratio)))
        )
        if not can_join:
            if cur:
                buckets.append(cur)
            cur = [(idx, rows, y_bin)]
            cur_min = n_r
        else:
            if n_r > cur_min:
                rows, y_bin = _stratified_binary_trim(rng, rows, y_bin, cur_min)
            cur.append((idx, rows, y_bin))
    if cur:
        buckets.append(cur)
    return buckets


def bucket_pairs_padded(
    pair_items: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    ratio: float = PAIR_PAD_RATIO,
    max_batch: int = 8,
    min_pad_n: int = PAIR_PAD_MIN_N,
) -> list[list[tuple[int, np.ndarray, np.ndarray]]]:
    """Group OvO pairs sorted by length into exact-masked padded GPU buckets with ZERO row trimming.

    Pairs are joined into the current bucket while len(cur) < max_batch and len(rows) <= max(min_pad_n,
    int(cur_min * ratio)). Shorter pairs are NaN-padded to the bucket's max length and masked out in
    column inducing attention, ICL attention/Hedgehog, and retrieval decoding (mathematically identical
    to running each pair individually at full length).
    """
    if not pair_items:
        return []
    if max_batch <= 1:
        return [[item] for item in pair_items]
    ordered = sorted(pair_items, key=lambda it: (len(it[1]), it[0]))
    buckets = []
    cur = []
    cur_min = 0
    for item in ordered:
        n_r = len(item[1])
        can_join = (
            bool(cur)
            and len(cur) < max_batch
            and n_r <= max(min_pad_n, int(cur_min * ratio))
        )
        if not can_join:
            if cur:
                buckets.append(cur)
            cur = [item]
            cur_min = n_r
        else:
            cur.append(item)
    if cur:
        buckets.append(cur)
    return buckets


def combine(P_native: np.ndarray, plans, member_proba, weights=WEIGHTS) -> np.ndarray:
    """Pool the native proba (n, C) with the members' P(label 1) (list of (n,) arrays, in plan order)."""
    n, C = P_native.shape
    w_nat, w_ovr, w_pair = weights
    O = np.full((n, C), np.nan)
    # Initialize omitted pairs from calibrated native ratios rather than 0.5 so pruned pair sets stay sharp.
    P_c = np.clip(P_native, EPS, None)
    W = P_c[:, :, None] / (P_c[:, :, None] + P_c[:, None, :])
    have_ovr = have_pair = False
    for (kind, i, k), p in zip(plans, member_proba):
        if kind == "ovr":
            O[:, i] = p
            have_ovr = True
        else:
            W[:, i, k], W[:, k, i] = p, 1.0 - p
            have_pair = True
    terms = [(w_nat, P_native)]
    if have_ovr and w_ovr > 0:
        O = np.where(np.isnan(O), 1.0 / C, O)  # a class without its own member gets a neutral score
        terms.append((w_ovr, normalize(O)))
    if have_pair and w_pair > 0:
        terms.append((w_pair, pairwise_coupling(W)))
    total = sum(w for w, _ in terms)
    return geometric_pool([(w / total, P) for w, P in terms])
