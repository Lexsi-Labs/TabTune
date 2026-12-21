"""scikit-learn style wrapper: fit() encodes the training set once (column statistics, inducing
states, ICL key/value cache), predict_proba() only runs the test rows, in chunks.

Estimators beyond the first use a random feature order and a random class -> label-slot map;
their probabilities are averaged. Training sets larger than max_context are subsampled per
estimator with stratification, so every class (even one with a single row) stays in the context.
"""

import copy
import dataclasses
import gc
import logging
import os
import warnings
from contextlib import nullcontext
from numbers import Integral

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .checkpoint import load_model, load_pretrained
from .device import kind, resolve_device
from .model.lightpfn import Config, LightPFN, PermutedTable
from .model._triton_ops import _is_oom
from .model.layers import cuda_spare_bytes, fuse_enabled
from .precision import (_FP16_VIEWS, _half_linears, _half_signature, owned_for_move, shared_fp16_view,
                                shared_inference_nets, source_state)
from .views import (MAX_FEATURES, WIDE_FEATURE_CAP, _EMPTY_CAT_PERM, _EMPTY_VIEW, active_columns, apportion,
                            fit_cat_permuter, fit_iqr4s, hybrid_feature_plans, top_columns, update_stats_for_cols,
                            update_stats_for_view)

# Inference pieces, in cells (rows x features, times the estimators of a batch); measured on an 8-core
# CPU and an RTX 5090 / RTX PRO 6000.
CPU_CHUNK_CELLS_PER_THREAD = 1024
GPU_CHUNK_CELLS = 1 << 20
CPU_BATCH_CELLS = 0  # one estimator at a time: batching saves nothing once pieces fit the cache
BIG_TABLE_CELLS = 1 << 26  # CUDA: context tables from here share one uploaded table and their statistics, without copies
GPU_BATCH_CELLS = 1 << 22
QUERY_RESIDENT_BYTES = 1 << 30  # query blocks kept on the GPU between estimators, raw and views together
GPU_BATCH_ROWS = 200_000  # upper bound on B * n in the ICL stage under auto GPU batching
FP16_MIN_CELLS = 2048  # context rows x features of one estimator; RTX 5090 crossover 1600-3000 cells (2026-11-09)
CPU_MAX_CONTEXT = 20000
GPU_MAX_CONTEXT = 200_000  # base CUDA/ROCm cap under max_context="auto" (max_context=None is unlimited)
GPU_AUTO_CELL_BUDGET = 50_000_000  # target cells/member above GPU_MAX_CONTEXT (50M // m clamped to 200k..500k)
GPU_AUTO_MAX_ROWS = 500_000  # upper row bound under max_context="auto" (max_context=None stays unlimited)
HIER_MAX_CLASSES = 10  # the head's classes: above it, fit() builds balanced class hierarchies of native classifiers
HIER_N_TREES = 3  # independent hierarchies (random balanced class groupings), pooled by geometric mean
OOM_CONTEXT_ROWS = (500_000, 200_000, 100_000, 50_000, 20_000)  # last-resort context sizes after CUDA/ROCm OOM under "auto"


def _auto_gpu_max_context(n: int, m: int, n_estimators: int, device=None) -> int:
    """Adaptive GPU context budget under max_context='auto':
    - n <= GPU_MAX_CONTEXT (200k): returns GPU_MAX_CONTEXT (zero subsampling).
    - n > GPU_MAX_CONTEXT: scales with GPU VRAM so <28 GiB GPUs stay fast at 200k,
      28..56 GiB GPUs use 25M // m, and >=56 GiB GPUs use 50M // m (clamped 200k..500k) with
      75% complementary stratified bagging when n_estimators >= 2.
    Disable via LIGHTPFN_FUSE_DISABLE=cellbudget to revert to flat 200k."""
    if n <= GPU_MAX_CONTEXT or not fuse_enabled("cellbudget"):
        return GPU_MAX_CONTEXT
    budget = GPU_AUTO_CELL_BUDGET
    if device is not None and torch.cuda.is_available():
        try:
            total_gb = torch.cuda.get_device_properties(torch.device(device)).total_memory / (1024 ** 3)
            if total_gb < 28.0:
                return GPU_MAX_CONTEXT
            if total_gb < 56.0:
                budget = GPU_AUTO_CELL_BUDGET // 2
        except Exception:
            return GPU_MAX_CONTEXT
    cap = min(GPU_AUTO_MAX_ROWS, max(GPU_MAX_CONTEXT, budget // max(1, int(m))))
    if int(n_estimators) >= 2:
        return min(cap, max(GPU_MAX_CONTEXT, int(0.75 * n)))
    return min(cap, int(n))


def _merge_view_stats(raw_stats, iqr_stats, perm, view_t):
    """Combine (1, m, ...) raw and IQR stats into one (2, m, ...) shared stats dict indexed by view_t (B,)."""
    out = {k: torch.cat([raw_stats[k], iqr_stats[k]], 0) for k in ("mean", "std", "sorted", "cnt")}
    if "r_train" in raw_stats and "r_train" in iqr_stats:
        out["r_train"] = torch.stack([raw_stats["r_train"], iqr_stats["r_train"]], 0)
    out["perm"] = perm
    out["view"] = view_t
    return out


def _dynamic_gpu_group(n, m, n_members, net, device, batch_cells):
    """Estimators encoded together as one GPU batch, scaling with spare VRAM instead of a fixed cell cap."""
    if batch_cells != "auto":
        return max(1, min(n_members, int(batch_cells) // max(1, n * m)))
    if n_members <= 1 or n * m >= BIG_TABLE_CELLS:
        return 1
    cfg = getattr(net, "cfg", None)
    E = int(getattr(cfg, "col_dim", 128))
    icl_dim = int(getattr(cfg, "icl_dim", 256))
    # Per-member peak working bytes: fp16 cell buffer + norm scratch + fp32 ICL activations.
    est_bytes = n * m * E * 4 + n * icl_dim * 12
    budget = int(0.30 * cuda_spare_bytes(device))
    g = max(1, budget // max(1, est_bytes))
    max_rows = GPU_BATCH_ROWS
    try:
        if torch.cuda.get_device_properties(torch.device(device)).total_memory >= (40 << 30):
            max_rows = 3 * GPU_BATCH_ROWS
    except Exception:
        pass
    g = min(g, max(1, max_rows // max(1, n)), 16)
    return max(1, min(n_members, g))


def _gpu_query_rows(n_q, m, B, base_rows, default_rows, net, device, oom_rows=None):
    """Scale default query block size up on CUDA for narrow/large-query tables to cut launch overhead,
    bounded by spare VRAM so OOM retry stays untouched and explicit user chunk_rows/query_rows are honored."""
    if oom_rows is not None or base_rows != default_rows or n_q <= base_rows:
        return base_rows
    if kind(str(device).strip().lower()) != "cuda":
        return base_rows
    spare = cuda_spare_bytes(device)
    E = int(getattr(getattr(net, "cfg", None), "col_dim", 128))
    target_cells = 2_000_000 if spare >= (20 << 30) else 512_000
    cell_rows = target_cells // max(1, B * max(1, m))
    vram_rows = int(0.15 * spare) // max(1, B * max(1, m) * E * 4)
    eff = min(16384, n_q, cell_rows, vram_rows)
    eff = (eff // 512) * 512
    return max(base_rows, eff)


def call_copy(estimator):
    """A shallow copy of a fitted cache_context=False estimator for one prediction: the temporary context (and a
    smaller one after an out-of-memory) belongs to the call, so concurrent predictions do not share it."""
    worker = object.__new__(type(estimator))
    worker.__dict__.update(estimator.__dict__)
    worker.members_, worker._group_views_, worker._group_slices_, worker._host_memo = [], [], [], {}
    worker.__dict__.pop("ctx_", None)
    return worker


def retry_smaller_context(attempt, release, n_context, enabled):
    """attempt(None); on a CUDA/ROCm out-of-memory, if enabled, release() and attempt(rows) with the next size of
    OOM_CONTEXT_ROWS below the n_context rows that failed. The last error is raised unchanged."""
    sizes = [r for r in OOM_CONTEXT_ROWS if r < n_context] if enabled else []
    rows = None
    while True:
        try:
            return attempt(rows)
        except RuntimeError as exc:
            if not sizes or not _is_oom(exc):
                raise
            reason = str(exc).split("\n")[0]
        # Outside the except block: the traceback no longer holds the tensors of the failed attempt.
        previous, rows = (n_context if rows is None else rows), sizes.pop(0)
        warnings.warn(f"GPU out of memory with {previous} context rows ({reason}); retrying with {rows}. "
                      "Predictions use the smaller context; set max_context to choose the size yourself.",
                      RuntimeWarning, stacklevel=3)
        release()
        gc.collect()
        torch.cuda.empty_cache()


# query block sizes tried after a CUDA/ROCm out-of-memory while predicting from contexts kept by the fit
OOM_QUERY_ROWS = (512, 128, 32)


def _partly_offloaded(estimator):
    """Whether the fit ran out of GPU memory and left some contexts in host memory and the later ones on the GPU."""
    return {member[-1].dec_k.device.type for member in getattr(estimator, "members_", [])} == {"cpu", "cuda"}


def _offload_remaining_contexts(estimator):
    """Move the contexts still on the GPU to host memory too, so that predict holds one context at a time."""
    shared = {id(t) for member in estimator.members_ for t in member[-1].stats.values() if isinstance(t, torch.Tensor)}
    estimator._offload_contexts(0, shared)
    estimator._host_memo = {}
    if "ctx_" in estimator.__dict__:
        estimator._set_ctx_alias()


def retry_smaller_queries(estimator, attr, predict, enabled):
    """predict(estimator) for contexts kept by the fit; on a CUDA/ROCm out-of-memory, if enabled, predict(worker)
    again on a shallow copy whose query blocks (attr: "chunk_rows" or "query_rows") take the next size of
    OOM_QUERY_ROWS. When the fit left the contexts partly in host memory, the first retry moves the others there too
    and keeps the block size, with the same predictions. Each row's prediction does not depend on the block size
    beyond fp16 rounding (CUDA, 27.5M regressor: mean |difference| 0.1% of the target's std, RMSE unchanged; fp32
    3.5e-5). The size that worked is kept for the estimator's later predictions (estimator._oom_query_rows); the last
    error is raised unchanged."""
    worker, rows = estimator, getattr(estimator, "_oom_query_rows", None)
    if rows is not None and rows < getattr(estimator, attr):
        worker = _with_attr(estimator, attr, rows)
    sizes = [r for r in OOM_QUERY_ROWS if r < getattr(worker, attr)] if enabled else []
    while True:
        try:
            out = predict(worker)
            break
        except RuntimeError as exc:
            offload = enabled and _partly_offloaded(estimator)
            if not (sizes or offload) or not _is_oom(exc):
                raise
            reason = str(exc).split("\n")[0]
        # Outside the except block: the traceback no longer holds the tensors of the failed attempt.
        if offload:
            _offload_remaining_contexts(estimator)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        previous, rows = getattr(worker, attr), sizes.pop(0)
        warnings.warn(f"GPU out of memory predicting blocks of {previous} rows ({reason}); retrying with {rows}. "
                      "Same model (fp16 rounding may differ slightly); set a smaller "
                      f"{'chunk_rows' if attr == 'chunk_rows' else 'query_rows'} to avoid the retry.",
                      RuntimeWarning, stacklevel=3)
        if worker is estimator:
            worker = _with_attr(estimator, attr, rows)
        else:
            setattr(worker, attr, rows)
        gc.collect()
        torch.cuda.empty_cache()
    if worker is not estimator:
        estimator._oom_query_rows = getattr(worker, attr)
        estimator.n_precision_fallbacks_ = worker.n_precision_fallbacks_
    return out


def _with_attr(estimator, attr, value):
    """A shallow copy of a fitted estimator for one prediction (contexts shared, read only) with attr = value."""
    worker = object.__new__(type(estimator))
    worker.__dict__.update(estimator.__dict__)
    worker.__dict__.pop("ctx_", None)  # an alias of members_, which the estimator may move to host memory
    setattr(worker, attr, value)
    return worker


def _is_frame(X):
    return hasattr(X, "columns") and hasattr(X, "dtypes") and hasattr(X, "iloc")


def _is_categorical(dtype):
    import pandas as pd

    return (isinstance(dtype, pd.CategoricalDtype) or dtype == object or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype))


AUTO_MAX_LEVELS = 20


def _numpy_blocks(X, columns):
    """{dtype: (positions, 2-D array)}: the given DataFrame columns with a plain NumPy numeric dtype, one
    homogeneous array per dtype (bulk conversion instead of one pandas call per column)."""
    groups = {}
    dtypes = X.dtypes
    for j in columns:
        dtype = dtypes.iloc[j]
        if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
            groups.setdefault(dtype, []).append(j)
    return {dtype: (idx, X.iloc[:, idx].to_numpy(dtype=dtype)) for dtype, idx in groups.items()}


def _auto_column(v, max_levels):
    """auto_categorical of one column's values (a NumPy array; NaN and infinities ignored, as missing values)."""
    if v.dtype.kind not in "biuf":
        v = np.asarray(v, dtype=np.float64)
    if v.dtype.kind == "f":
        v = v[np.isfinite(v)]
        if not np.all(v == np.floor(v)):
            return False
    if not len(v):
        return False
    lo, hi = int(v.min()), int(v.max())
    if lo == hi:
        return False
    if hi - lo < max_levels:
        # Integer range proves the cardinality bound, without sorting binary/count columns.
        return True
    # Sparse integer codes can span an arbitrary range. Count exactly, stopping as soon as the
    # limit is exceeded; never sort a full 50k-row column merely to reject it.
    levels = set()
    for start in range(0, len(v), 256):
        levels.update(np.unique(v[start:start + 256]).tolist())
        if len(levels) > max_levels:
            break
    return len(levels) <= max_levels


def auto_categorical(X, max_levels=AUTO_MAX_LEVELS):
    """cat="auto": (m,) bool, DataFrame categorical dtypes plus numeric columns whose values (NaN and infinities
    ignored, as missing values) are all integers with 2..max_levels distinct values. A heuristic: integer-coded
    nominal columns are found, low-cardinality ordinal or count columns are taken as categorical too (the categorical adapter still sees
    their numerical value, so the cost of a false positive is small)."""
    if isinstance(max_levels, bool) or not isinstance(max_levels, Integral) or max_levels < 2:
        raise ValueError("max_levels must be an integer >= 2")
    frame = _is_frame(X)
    if not frame:
        X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("auto_categorical needs a 2-D array")
    out = np.zeros(X.shape[1], bool)
    if not frame:
        for j in range(X.shape[1]):
            out[j] = _auto_column(X[:, j], max_levels)
        return out
    dtypes = X.dtypes
    rest = []
    for j in range(X.shape[1]):
        if _is_categorical(dtypes.iloc[j]):
            out[j] = True
        else:
            rest.append(j)
    blocks = _numpy_blocks(X, rest)
    done = set()
    for dtype, (idx, A) in blocks.items():
        done.update(idx)
        if not len(A):
            continue
        # Vectorized screen per dtype block; columns whose integer range exceeds the bound need an exact
        # count and go through the per-column path, as do the empty and float columns with non-integers.
        if dtype.kind == "f":
            nan = ~np.isfinite(A)  # infinities are missing values, as in fit and predict
            ok = ((A == np.floor(A)) | nan).all(0) & (~nan).any(0)
            lo = np.where(nan, np.inf, A).min(0)
            hi = np.where(nan, -np.inf, A).max(0)
        else:
            ok = np.ones(A.shape[1], bool)
            lo, hi = A.min(0), A.max(0)
        for c, j in enumerate(idx):
            if not ok[c]:
                continue
            span = int(hi[c]) - int(lo[c])
            if span == 0:
                continue
            out[j] = True if span < max_levels else _auto_column(A[:, c], max_levels)
    for j in rest:
        if j not in done:
            # Nullable extension arrays need dropna() so pd.NA never reaches the numeric conversion.
            column = X.iloc[:, j].dropna()
            if _is_time(column.dtype):  # count levels on the ticks: tz-aware values do not convert to float
                column = column.astype("int64")
            out[j] = _auto_column(column.to_numpy(), max_levels)
    return out


# A column is shifted before the float32 cast when its spread is under 1/32 of its magnitude (epoch times, long IDs):
# float32 would spend at least 5 of its 24 bits on the common offset.
OFFSET_RATIO = 32


def _is_time(dtype):
    """datetime64 (naive or tz-aware) and timedelta64 columns, NumPy or Arrow backed."""
    return getattr(dtype, "kind", None) in ("M", "m")


def _column_offset(v):
    """The value to subtract from a numeric column (1-D NumPy array) before its float32 cast, or None to cast it as
    it is: float32 and narrower input, columns float32 holds exactly and columns with a wide spread are untouched."""
    if v.dtype.kind not in "iuf" or v.dtype.itemsize < 4 or v.dtype == np.float32:
        return None
    if v.dtype.kind == "f":
        v = v[np.isfinite(v)]
    if not len(v):
        return None
    lo, hi = v.min().item(), v.max().item()  # Python numbers: exact for integers
    if not 0 < hi - lo < max(abs(lo), abs(hi)) / OFFSET_RATIO:
        return None
    with np.errstate(invalid="ignore", over="ignore"):
        exact = np.array_equal(v.astype(np.float32).astype(v.dtype), v)
    return None if exact else lo


def _subtract(v, offset):
    """v - offset in float64, in integer arithmetic for integers (IDs beyond 2^53)."""
    if v.dtype.kind in "iu" and isinstance(offset, int):
        # In 32-bit halves: exact up to the final rounding, with no overflow anywhere in the int64/uint64 ranges.
        v = v.astype(np.uint64 if v.dtype.kind == "u" else np.int64)
        high = (v >> v.dtype.type(32)).astype(np.float64) - float(offset >> 32)
        low = (v & v.dtype.type(0xFFFFFFFF)).astype(np.float64) - float(offset & 0xFFFFFFFF)
        return high * 4294967296.0 + low
    return v.astype(np.float64) - offset


def _fit_origins(X):
    """{column position: (kind, origin)} of the DataFrame columns shifted before the float32 cast: datetime and
    timedelta columns ("M"/"m", earliest training value) and large-offset numeric columns ("offset")."""
    origins = {}
    for j, dtype in enumerate(X.dtypes):
        if _is_time(dtype):
            origins[j] = (dtype.kind, X.iloc[:, j].min())
        elif getattr(dtype, "kind", None) in ("i", "u", "f"):
            column = X.iloc[:, j]
            values = (column.to_numpy() if isinstance(dtype, np.dtype)
                      else column.dropna().to_numpy(dtype=dtype.numpy_dtype))
            offset = _column_offset(values)
            if offset is not None:
                origins[j] = ("offset", offset)
    return origins


def _encode_shifted(column, fitted):
    """A column shifted by its fit-time origin, then cast: seconds for datetime/timedelta columns (raw epoch ticks
    would merge values minutes apart). Missing values are NaN."""
    import pandas as pd

    kind = None if fitted is None else fitted[0]
    if (kind in ("M", "m") or _is_time(column.dtype)) and kind != getattr(column.dtype, "kind", None):
        raise ValueError(f"column {column.name!r}: datetime/timedelta columns must have the same type in fit and predict")
    origin = fitted[1]
    if kind == "offset":
        if getattr(column.dtype, "kind", None) in ("i", "u"):  # also nullable integers, never through float64
            wide = np.uint64 if column.dtype.kind == "u" else np.int64
            out = _subtract(column.fillna(0).to_numpy(dtype=wide), origin)
            out[column.isna().to_numpy()] = np.nan
        else:
            out = _subtract(pd.to_numeric(column).to_numpy(dtype=np.float64, na_value=np.nan), origin)
        return out.astype(np.float32)
    if pd.isna(origin):  # no value seen in fit
        return np.full(len(column), np.nan, dtype=np.float32)
    seconds = (column - origin).dt.total_seconds()
    return seconds.to_numpy(dtype=np.float64, na_value=np.nan).astype(np.float32)


def _inf_to_nan(X):
    """Infinite cells as missing values (NaN), which the network handles natively. The input is never modified:
    a copy is made only when it holds an infinity, found by scanning row blocks of about 16M cells."""
    if X.dtype.kind != "f" or not X.size:
        return X
    step = max(1, (1 << 24) // max(1, int(np.prod(X.shape[1:]))))
    out = None
    for s in range(0, len(X), step):
        inf = np.isinf(X[s:s + step])
        if inf.any():
            if out is None:
                out = np.array(X, copy=True)
            out[s:s + step][inf] = np.nan
    return X if out is None else out


def _numeric_array(X):
    """A 2-D non-DataFrame input as a numeric NumPy array (which may hold more precision than float32), else None:
    other shapes and types are left to input validation."""
    try:
        A = np.asarray(X)
    except (TypeError, ValueError):
        return None
    if A.ndim != 2:
        return None
    if A.dtype.kind in "mM":
        raise ValueError("datetime64/timedelta64 arrays are not supported: pass a DataFrame, or convert them to numbers")
    if A.dtype == object:
        try:
            A = A.astype(np.float64)
        except (TypeError, ValueError):
            return None
    return A


def _fit_array_origins(A):
    """_fit_origins of a numeric array (no time columns)."""
    if A is None or not len(A) or A.dtype.kind not in "iuf" or A.dtype.itemsize < 4 or A.dtype == np.float32:
        return {}
    # Screen all columns at once; only the narrow ones are examined one by one.
    lo = np.fmin.reduce(A, axis=0).astype(np.float64)
    hi = np.fmax.reduce(A, axis=0).astype(np.float64)
    with np.errstate(invalid="ignore"):
        narrow = np.flatnonzero(hi - lo <= np.maximum(np.abs(lo), np.abs(hi)) / OFFSET_RATIO)
    offsets = ((int(j), _column_offset(A[:, j])) for j in narrow)
    return {j: ("offset", offset) for j, offset in offsets if offset is not None}


def _apply_array_origins(X, A, origins):
    """X itself when no column is shifted, else a float64 copy of its numeric array A with the offsets subtracted."""
    if not origins or A is None or A.shape[1] <= max(origins):  # a wrong width is reported by input validation
        return X
    if any(kind != "offset" for kind, _ in origins.values()):
        raise ValueError("fit had datetime/timedelta columns: predict needs a DataFrame with the same types")
    out = np.array(A, dtype=np.float64)
    for j, (_, offset) in origins.items():
        out[:, j] = _subtract(A[:, j], offset)
    return out


def _encode_frame(X, categories, origins=None):
    """A DataFrame of float32 columns with the same names: categorical columns (category, string, object or
    bool dtype) become the ordinal codes of `categories` (column position -> categories seen in training),
    with missing and unseen values as NaN; the columns of `origins` (_fit_origins) are shifted by their origin,
    datetime and timedelta ones becoming seconds; the other columns are converted to numbers. origins=None
    (estimators pickled before the origins were stored) keeps their raw conversion."""
    import pandas as pd

    out = np.empty(X.shape, dtype=np.float32)
    numeric = [j for j in range(X.shape[1]) if j not in categories and j not in (origins or {})]
    blocks = _numpy_blocks(X, numeric)
    for idx, A in blocks.values():
        out[:, idx] = A
    done = {j for idx, _ in blocks.values() for j in idx}
    if len(done) == X.shape[1]:
        return pd.DataFrame(out, index=X.index, columns=X.columns, copy=False)
    for j, (_, column) in enumerate(X.items()):  # by position: duplicate names are allowed
        if j in categories:
            if isinstance(column.dtype, pd.CategoricalDtype):
                # The position of each category label in the fit categories, read through the integer codes:
                # get_indexer on the k labels instead of on every row (missing values have code -1).
                codes = column.array.codes
                lut = np.append(categories[j].get_indexer(column.dtype.categories), -1)
                codes = lut[codes]  # code -1 reads the appended -1
            else:
                codes = categories[j].get_indexer(column)
            codes = codes.astype(np.float32)
            codes[codes < 0] = np.nan
            out[:, j] = codes
        elif origins is not None and (j in origins or _is_time(column.dtype)):
            out[:, j] = _encode_shifted(column, origins.get(j))
        elif j not in done:
            out[:, j] = pd.to_numeric(column).to_numpy(dtype=np.float32, na_value=np.nan)
    return pd.DataFrame(out, index=X.index, columns=X.columns, copy=False)


def _finite_levels(categories):
    """Categories without numeric infinities: an infinite value is a missing one, so it never becomes a level (the
    string "inf" stays a level)."""
    inf = np.fromiter((isinstance(v, (float, np.floating)) and np.isinf(v) for v in categories), bool, len(categories))
    return categories[~inf] if inf.any() else categories


def _fit_categories(X):
    """{column position: categories} of the categorical columns of a training DataFrame, in pandas order (a
    category dtype keeps its own categories and order, unused ones included); numeric infinities are not levels."""
    import pandas as pd

    return {j: _finite_levels(dtype.categories if isinstance(dtype, pd.CategoricalDtype)
                              else X.iloc[:, j].astype("category").cat.categories)
            for j, dtype in enumerate(X.dtypes) if _is_categorical(dtype)}


def stratified_subsample(rng, y, n, min_per_class=5):
    """Exactly n of the len(y) > n rows: class proportions kept, and min(count, min_per_class) rows
    of every class, taken from the largest classes (with fewer classes guaranteed if the minimums
    alone would exceed n)."""
    classes, counts = np.unique(y, return_counts=True)
    if n < len(classes):
        raise ValueError("max_context must be at least the number of classes.")
    mins = np.minimum(counts, min_per_class)
    if mins.sum() > n:
        mins = np.minimum(counts, max(1, n // len(classes)))
    take = np.maximum(np.floor(counts * n / len(y)).astype(int), mins)
    while take.sum() > n:
        take[np.argmax(take - mins)] -= 1
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=k, replace=False) for c, k in zip(classes, take)])
    if len(idx) < n:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.concatenate([idx, rng.choice(rest, size=n - len(idx), replace=False)])
    return np.sort(idx)


def stratified_subsamples(rng, y, n, n_estimators, min_per_class=5):
    """n_estimators complementary stratified subsamples of size n from len(y) > n rows.

    Each member receives the exact stratified class counts of stratified_subsample, while rotating
    contiguous windows over each class's shuffled rows minimize overlap across members (0% overlap
    when n_estimators * n <= len(y), and 100% dataset coverage when n_estimators * n >= len(y)).
    """
    classes, counts = np.unique(y, return_counts=True)
    if n < len(classes):
        raise ValueError("max_context must be at least the number of classes.")
    mins = np.minimum(counts, min_per_class)
    if mins.sum() > n:
        mins = np.minimum(counts, max(1, n // len(classes)))
    take = np.maximum(np.floor(counts * n / len(y)).astype(int), mins)
    while take.sum() > n:
        take[np.argmax(take - mins)] -= 1
    take = apportion(take, counts, n)
    pools = [rng.permutation(np.flatnonzero(y == c)) for c in classes]
    out = []
    for e in range(n_estimators):
        parts = []
        for pool, k in zip(pools, take):
            L = len(pool)
            if k >= L:
                parts.append(pool)
            else:
                start = (e * int(k)) % L
                end = start + int(k)
                parts.append(pool[start:end] if end <= L else np.concatenate([pool[start:], pool[: end - L]]))
        out.append(np.sort(np.concatenate(parts)))
    return out


class _QueryChunks:
    """The test rows' blocks on the GPU, indexed by block: resident=True uploads each once and shares it between the
    estimators, otherwise each use uploads it again, so that chunk_rows bounds the memory."""

    def __init__(self, X, chunk_rows, device, resident, view=None):
        self.X, self.rows, self.device, self.view = X, chunk_rows, device, view
        self.blocks = {} if resident else None

    def __getitem__(self, i):
        if self.blocks is not None and i in self.blocks:
            return self.blocks[i]
        block = _to_gpu(self.X[i * self.rows : (i + 1) * self.rows], self.device)
        if self.view is not None:
            block = self.view.transform_gpu(block)
        if self.blocks is not None:
            self.blocks[i] = block
        return block


class LightPFNClassifier(ClassifierMixin, BaseEstimator):
    """Pretrained tabular in-context classifier with the scikit-learn estimator interface.

    Core parameters (the defaults are tuned for best out-of-the-box accuracy and speed):
    - device: "auto" (CUDA/ROCm, else Vulkan GPU, else CPU; LIGHTPFN_DEVICE overrides it), or "cuda[:i]",
      "vulkan[:i]", "cpu".
    - n_estimators: ensemble size (default 8). Members combine feature/label permutations, robust feature
      views, and categorical code bijections, pooled by geometric mean.
    - max_context: "auto" (200,000 on CUDA/ROCm, scaling up to 500,000 by VRAM and table width on
      28+ GiB GPUs with 75% complementary bagging and automatic OOM recovery; 20,000 on CPU/Vulkan),
      None (never subsample), or a positive integer.
    - random_state: RNG seed (default 0; keyword-only `seed` is kept as a compatibility alias).
    - cache_context: True keeps encoded contexts between fit() and predict(); False encodes on each predict.
    - multiclass: "decomp" (default) augments 3-10 class predictions with batched binary one-vs-rest and
      confused one-vs-one members (Wu-Lin-Weng coupling); "native" uses native multiclass only. Above 10
      classes, fit() builds 3 balanced class hierarchies (a group classifier per node, native multiclass
      classifiers of at most 10 classes at the leaves) sharing the network, pooled by geometric mean.
    - max_features (keyword-only): column budget, default 500. Wider tables keep the max_features columns with
      the highest univariate train-only relevance (ANOVA F screen); None keeps every column. Prefer None for
      raw pixel images and similar tables whose many columns matter jointly rather than one by one (Devnagari,
      1024 pixels, 46 classes: log loss 0.711 with every column against 0.775 with 500).

    Keyword-only options cover weight loading (model, checkpoint, repo_id, revision, cache_dir,
    local_files_only) and low-level execution overrides (precision, n_threads, chunk_rows, chunk_cells,
    batch_cells, fold, seed). X may be a NumPy array or pandas DataFrame with NaN and categorical/datetime
    columns; fit(cat="auto") also detects integer-coded categorical columns (2-20 levels).
    """

    def __init__(self, device="auto", n_estimators=8, max_context="auto", random_state=0,
                 cache_context=True, multiclass="decomp", *, max_features=MAX_FEATURES, model=None,
                 checkpoint=None, precision="auto", n_threads=None, chunk_rows=2048, chunk_cells="auto",
                 batch_cells="auto", fold=True, seed=None, repo_id=None, revision=None,
                 cache_dir=None, local_files_only=False):
        self.device = device
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.random_state = random_state
        self.cache_context = cache_context
        self.multiclass = multiclass
        self.max_features = max_features
        self.model = model
        self.checkpoint = checkpoint
        self.precision = precision
        self.n_threads = n_threads
        self.chunk_rows = chunk_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.fold = fold
        self.seed = seed
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        # A pretrained network is not optimized on sklearn's toy check datasets.
        tags.classifier_tags.poor_score = True
        return tags

    def _initialize_backend(self):
        key = (id(self.model), self.checkpoint, self.device, self.fold, self.repo_id,
               self.revision, self.cache_dir, self.local_files_only, source_state(self.model))
        # a pickle without the network (AutoGluon shared weights) keeps the key but not model_ and net_
        if getattr(self, "_backend_key", None) == key and getattr(self, "net_", None) is not None:
            return
        self._clear_fp16_net()
        self.device_ = resolve_device(self.device)
        if self.precision == "fp16" and kind(self.device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        torch_device = "cpu" if kind(self.device_) == "vulkan" else self.device_
        if self.model is not None and self.checkpoint is not None:
            raise ValueError("Provide either model or checkpoint, not both.")
        shared_net = None
        if isinstance(self.model, torch.nn.Module) and kind(self.device_) != "vulkan":
            # one inference copy per source network, device and folding, shared by the estimators built from it
            self.model_, shared_net = shared_inference_nets(self.model, torch_device, self.fold)
        elif self.model is not None:
            self.model_ = copy.deepcopy(self.model) if isinstance(self.model, torch.nn.Module) else self.model
        elif self.checkpoint is not None:
            self.model_ = load_model(self.checkpoint, torch_device)
        else:
            self.model_ = load_pretrained(repo_id=self.repo_id, revision=self.revision, device=torch_device,
                                         cache_dir=self.cache_dir, local_files_only=self.local_files_only)
        if isinstance(self.model_, torch.nn.Module) and shared_net is None:
            self.model_ = self.model_.to(torch_device).eval()
        # fold=True predicts with LightPFN.folded(), the same function with fewer memory passes
        self.cpu_net_ = None
        if kind(self.device_) == "vulkan":
            from .vulkan import VulkanLightPFN

            index = self.device_.partition(":")[2]
            try:
                self.net_ = VulkanLightPFN(self.model_, adapter=int(index) if index else None)
            except NotImplementedError as exc:
                import os
                from .device import DEVICE_ENV

                if not resolve_device_was_auto(self.device) or os.environ.get(DEVICE_ENV, "").strip():
                    raise
                warnings.warn(f"{exc}: falling back to CPU", RuntimeWarning, stacklevel=2)
                self.device_ = "cpu"
                self.net_ = self.model_.folded() if self.fold else self.model_
        elif shared_net is not None:
            self.net_ = shared_net
        else:
            self.net_ = self.model_.folded() if self.fold else self.model_
        self._backend_key = key

    def _validate_parameters(self):
        if self.precision not in ("auto", "fp32", "fp16"):
            raise ValueError('precision must be "auto", "fp32" or "fp16".')
        if self.multiclass not in ("native", "decomp"):
            raise ValueError('multiclass must be "native" or "decomp".')
        for name in ("n_estimators", "chunk_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.max_context not in ("auto", None) and (isinstance(self.max_context, bool)
                                                       or not isinstance(self.max_context, Integral)
                                                       or self.max_context < 1):
            raise ValueError("max_context must be 'auto', None, or a positive integer.")
        if self.max_features is not None and (isinstance(self.max_features, bool)
                                              or not isinstance(self.max_features, Integral)
                                              or self.max_features < 1):
            raise ValueError("max_features must be None or a positive integer.")
        if self.n_threads is not None and (isinstance(self.n_threads, bool) or
                not isinstance(self.n_threads, Integral) or self.n_threads < 1):
            raise ValueError("n_threads must be None or a positive integer.")
        for name in ("chunk_cells", "batch_cells"):
            value = getattr(self, name)
            if value == "auto" or (name == "chunk_cells" and value is None):
                continue
            minimum = 1 if name == "chunk_cells" else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be 'auto' or an integer >= {minimum}.")
        if not isinstance(self.fold, bool):
            raise ValueError("fold must be a boolean.")
        if not isinstance(self.cache_context, bool):
            raise ValueError("cache_context must be a boolean.")
        if self.seed is not None and self.random_state not in (0, None):
            raise ValueError("Use random_state or seed, not both.")

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted", False)

    def _auto(self, value, cpu, gpu):
        if value != "auto":
            return value
        return cpu if kind(self.fit_device_) == "cpu" else gpu

    def _chunk_cells(self):
        """Cells per piece of the cell stages: small pieces stay in the CPU cache (about 3x faster on
        wide tables), large pieces bound GPU memory. The predictions do not depend on it."""
        return self._auto(self.chunk_cells, CPU_CHUNK_CELLS_PER_THREAD * torch.get_num_threads(), GPU_CHUNK_CELLS)

    def _group(self, n, m, n_members=None):
        """Estimators encoded together as one batch, scaling dynamically with spare VRAM on CUDA/ROCm."""
        total = self.n_estimators if n_members is None else int(n_members)
        dev_kind = kind(self.fit_device_)
        if dev_kind == "cuda":
            return _dynamic_gpu_group(n, m, total, self.fit_net_, self._tensor_device(), self.batch_cells)
        bc = CPU_BATCH_CELLS if dev_kind == "cpu" else GPU_BATCH_CELLS
        g = (bc if self.batch_cells == "auto" else self.batch_cells) // max(1, n * m)
        if self.batch_cells == "auto" and dev_kind != "cpu":
            g = min(g, GPU_BATCH_ROWS // max(1, n))
        return max(1, min(total, g))

    @torch.inference_mode()
    def fit(self, X, y, cat="auto"):
        self._is_fitted = False
        self.n_precision_fallbacks_ = 0
        self._validate_parameters()
        auto = isinstance(cat, str) and cat == "auto"
        auto_X = X  # detect before float32 conversion can round fractional values to integers
        self.categories_ = {}
        self._frame_columns = X.columns.copy() if _is_frame(X) else None
        self.column_origins_ = {}
        with np.errstate(over="ignore"):  # values beyond float32 become infinite, then missing
            if _is_frame(X):
                # categories of the training rows, in pandas order (a category dtype keeps its own order)
                self.categories_ = _fit_categories(X)
                self.column_origins_ = _fit_origins(X)
                X = _encode_frame(X, self.categories_, self.column_origins_)
            else:
                A = _numeric_array(X)
                self.column_origins_ = _fit_array_origins(A)
                X = _apply_array_origins(X, A, self.column_origins_)
            X, y = validate_data(self, X, y, dtype=np.float32, ensure_all_finite=False)
        X = _inf_to_nan(X)  # an infinite cell is a missing one
        check_classification_targets(y)
        self.is_categorical_ = np.zeros(X.shape[1], bool)
        self.is_categorical_[list(self.categories_)] = True
        if isinstance(cat, str):
            if cat != "auto":
                raise ValueError('cat must be None, "auto" or a boolean mask.')
            cat = None
        elif cat is not None:
            cat = np.asarray(cat)
            if cat.shape != (X.shape[1],) or cat.dtype != np.bool_:
                raise ValueError("cat must be a boolean mask with one entry per feature.")
        if self.n_threads is not None:
            torch.set_num_threads(self.n_threads)
        self.classes_, y = np.unique(np.asarray(y), return_inverse=True)
        self.hier_ = None
        if not getattr(self, "_hier_node_", False):  # a hierarchy node holds its parent's network
            self._initialize_backend()
        # above the head's classes (at most HIER_MAX_CLASSES): balanced hierarchies of native classifiers
        hier = len(self.classes_) > min(HIER_MAX_CLASSES, self.net_.cfg.label_slots)
        if not hier and len(self.classes_) > self.net_.cfg.label_slots:
            raise ValueError("Number of classes exceeds the model's label slots.")
        self.cat_ = None
        adapter = getattr(self.net_.cfg, "cat_adapter", False)
        if auto and adapter:
            cat = auto_categorical(auto_X)
        if cat is None and adapter and self.is_categorical_.any():
            self.cat_ = self.is_categorical_
        elif cat is not None and cat.any():
            if adapter:
                self.cat_ = cat
            else:
                warnings.warn("cat does not enable native categorical handling without a categorical adapter; "
                              "columns are treated as numeric codes. Encode categories before fit.",
                              FutureWarning, stacklevel=2)
        self._active_cols_ = active_columns(X)
        if not getattr(self, "_hier_node_", False):
            self._n_active_in_ = X.shape[1] if self._active_cols_ is None else len(self._active_cols_)
        if self.max_features is not None:
            # column budget after dropping constant/all-NaN columns; indices stay in the input's column order
            cat_mask = self.cat_ if self.cat_ is not None else (cat if cat is not None else self.is_categorical_)
            top = top_columns(X, y, int(self.max_features), regression=False, cat=cat_mask, cols=self._active_cols_)
            if top is not None:
                self._active_cols_ = top
        X_act = X if self._active_cols_ is None else np.ascontiguousarray(X[:, self._active_cols_])
        if self.max_context is None:
            max_ctx = len(y)
        elif self.max_context == "auto":
            max_ctx = (_auto_gpu_max_context(len(y), X_act.shape[1], self.n_estimators, device=self.device_)
                       if kind(self.device_) == "cuda" else CPU_MAX_CONTEXT)
        else:
            max_ctx = int(self.max_context)
        if max_ctx < len(self.classes_):
            raise ValueError("max_context must be at least the number of classes.")
        if self.cat_ is None:
            self._active_cat_ = None
        else:
            acat = self.cat_ if self._active_cols_ is None else self.cat_[self._active_cols_]
            self._active_cat_ = acat if acat.any() else None
        random_state = self.seed if self.seed is not None else (0 if self.random_state is None else self.random_state)
        if isinstance(random_state, np.random.RandomState):
            random_state = random_state.randint(2**32)
        self._anchor_base_seed = (int(random_state) if isinstance(random_state, (int, np.integer)) else 0) & 0x7FFFFFFF
        self._context_seed_ = random_state
        if hier:
            self._fit_hier(X_act, y, random_state)
            self._is_fitted = True
            return self

        def attempt(rows):
            self._plan_context(X_act, y, max_ctx if rows is None else rows)

        retry_smaller_context(attempt, self._release_context, min(len(y), max_ctx), self._oom_retry_enabled())
        self._fit_decomp(X_act, y, random_state)
        self._is_fitted = True
        return self

    # ---- more than HIER_MAX_CLASSES classes: balanced class hierarchies of native classifiers ----

    def _hier_spec(self, classes, rng, K):
        """A random balanced hierarchy over classes (indices into classes_): groups of at most HIER_MAX_CLASSES
        at every node, drawn depth-first from rng; a one-class group is a sure branch."""
        C = len(classes)
        if C <= K:
            return ("leaf", classes)
        G = min(K, -(-C // K))
        perm = rng.permutation(C)
        groups = [np.sort(classes[idx]) for idx in np.array_split(perm, G)]
        kids = [("single", int(g[0])) if len(g) == 1 else self._hier_spec(g, rng, K) for g in groups]
        return ("node", groups, kids)

    def _hier_child(self, seed):
        """A native classifier for one node, on the parent's encoded and column-selected table. It holds the
        parent's own model_ and net_ (attached, never reloaded or copied, whatever the parent was built from),
        always caches its contexts, and is fitted either at fit() (cache_context=True) or inside predict (False)."""
        clf = LightPFNClassifier(device=self.device_, n_estimators=self.n_estimators, max_context=self.max_context,
                                 random_state=seed, cache_context=True, multiclass="native", max_features=None,
                                 precision=self.precision, n_threads=None, chunk_rows=self.chunk_rows,
                                 chunk_cells=self.chunk_cells, batch_cells=self.batch_cells, fold=self.fold)
        self._attach_backend(clf)
        clf._n_active_in_ = getattr(self, "_n_active_in_", None)
        return clf

    def _attach_backend(self, clf):
        """Give a node classifier the parent's network (the same objects). Its fit() never calls the loader
        (_initialize_backend, wrapped by AutoGluon's SharedWeights), so a node registers nothing there."""
        clf.device_, clf.model_, clf.net_ = self.device_, self.model_, self.net_
        clf.cpu_net_ = getattr(self, "cpu_net_", None)
        clf._hier_node_ = True

    def _hier_fit(self, spec, X, y, seed):
        cat = getattr(self, "_active_cat_", None)
        if spec[0] == "leaf":
            return ("leaf", spec[1], self._hier_child(seed).fit(X, y, cat=cat))
        _, groups, kids = spec
        gid = np.zeros(len(self.classes_), dtype=np.int64)
        for k, g in enumerate(groups):
            gid[g] = k
        root = self._hier_child(seed).fit(X, gid[y], cat=cat)
        children = []
        for g, kid in zip(groups, kids):
            if kid[0] == "single":
                children.append(kid)
            else:
                mask = np.isin(y, g)
                children.append(self._hier_fit(kid, X[mask], y[mask], seed))
        return ("node", groups, root, children)

    def _hier_pred(self, node, X):
        P = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        if node[0] == "single":
            P[:, node[1]] = 1.0
        elif node[0] == "leaf":
            clf = node[2]
            P[:, np.asarray(clf.classes_, dtype=np.int64)] = clf.predict_proba(X)
        else:
            _, groups, root, children = node
            pg = np.zeros((len(X), len(groups)), dtype=np.float64)
            pg[:, np.asarray(root.classes_, dtype=np.int64)] = root.predict_proba(X)
            for k, child in enumerate(children):
                P += pg[:, k : k + 1] * self._hier_pred(child, X)
        return P

    def _hier_fit_pred(self, spec, X, y, Xq, seed):
        """cache_context=False: fit and predict one node at a time, releasing each before the next (the same
        nodes and probabilities as _hier_fit followed by _hier_pred, with one node's contexts in memory)."""
        cat = getattr(self, "_active_cat_", None)
        P = np.zeros((len(Xq), len(self.classes_)), dtype=np.float64)
        if spec[0] == "single":
            P[:, spec[1]] = 1.0
            return P
        if spec[0] == "leaf":
            clf = self._hier_child(seed).fit(X, y, cat=cat)
            P[:, np.asarray(clf.classes_, dtype=np.int64)] = clf.predict_proba(Xq)
            return P
        _, groups, kids = spec
        gid = np.zeros(len(self.classes_), dtype=np.int64)
        for k, g in enumerate(groups):
            gid[g] = k
        root = self._hier_child(seed).fit(X, gid[y], cat=cat)
        pg = np.zeros((len(Xq), len(groups)), dtype=np.float64)
        pg[:, np.asarray(root.classes_, dtype=np.int64)] = root.predict_proba(Xq)
        del root
        for k, (g, kid) in enumerate(zip(groups, kids)):
            if kid[0] == "single":
                P[:, kid[1]] += pg[:, k]
            else:
                mask = np.isin(y, g)
                P += pg[:, k : k + 1] * self._hier_fit_pred(kid, X[mask], y[mask], Xq, seed)
        return P

    def _hier_estimators(self):
        """The fitted node classifiers (none for cache_context=False, whose nodes live only inside predict)."""
        out = []

        def walk(node):
            if node[0] == "leaf":
                out.append(node[2])
            elif node[0] == "node":
                out.append(node[2])
                for child in node[3]:
                    walk(child)

        hier = getattr(self, "hier_", None)
        if hier is not None and hier["fitted"]:
            for tree in hier["trees"]:
                walk(tree)
        return out

    def _fit_hier(self, X_act, y, random_state):
        """HIER_N_TREES random balanced hierarchies; with cache_context=False the parent alone keeps the training
        table (one _uncached_data, as for a flat fit) and the node classifiers are rebuilt inside predict."""
        self._release_context()
        self.decomp_ = None
        self._uncached_data = None
        self.max_context_ = len(y) if self.max_context is None else (
            (_auto_gpu_max_context(len(y), X_act.shape[1], self.n_estimators, device=self.device_)
             if kind(self.device_) == "cuda" else CPU_MAX_CONTEXT) if self.max_context == "auto"
            else int(self.max_context))
        self.fit_device_, self.fit_net_ = self.device_, self.net_
        self.precision_ = "fp32"
        seed = int(random_state) if isinstance(random_state, (int, np.integer)) else 0
        classes = np.arange(len(self.classes_), dtype=np.int64)
        # tree t: its own class grouping and its own node context draws, both from seed + 1009 * t
        seeds = [(seed + 1009 * t) & 0x7FFFFFFF for t in range(HIER_N_TREES)]
        K = min(HIER_MAX_CLASSES, self.net_.cfg.label_slots)  # the classes one node can hold
        if K < 2:
            raise ValueError("the model's label slots cannot hold a two-class node.")
        specs = [self._hier_spec(classes, np.random.default_rng(s), K) for s in seeds]
        self.hier_ = dict(trees=specs, seeds=seeds, seed=seed, fitted=False)
        if self.cache_context:
            self.hier_["trees"] = [self._hier_fit(spec, X_act, y, s) for spec, s in zip(specs, seeds)]
            self.hier_["fitted"] = True
            # fp16 when any node chose it, so that a move to CPU and back to the GPU (TabArena's set_device sets
            # the parent's precision_ back to fp16) restores it on the nodes that chose it, in _predict_hier
            for c in self._hier_estimators():
                c._hier_fit_precision_ = c.precision_
            if any(c.precision_ == "fp16" for c in self._hier_estimators()):
                self.precision_ = "fp16"
        else:
            self._uncached_data = (X_act.copy(), y.copy(), None)

    def _predict_hier(self, X):
        """Geometric mean over the hierarchies of P(group path) * P(class | leaf)."""
        log_sum = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        on_cuda_fp16 = kind(self.fit_device_) == "cuda" and self.precision_ == "fp16"
        for c in self._hier_estimators():
            c.precision_ = getattr(c, "_hier_fit_precision_", c.precision_) if on_cuda_fp16 else "fp32"
        for tree, s in zip(self.hier_["trees"], self.hier_["seeds"]):
            if self.hier_["fitted"]:
                P = self._hier_pred(tree, X)
            else:  # nodes built inside predict, one at a time
                X_fit, y_fit, _ = self._uncached_data
                P = self._hier_fit_pred(tree, X_fit, y_fit, X, s)
            log_sum += np.log(np.clip(P, 1e-12, 1.0))
        log_sum /= len(self.hier_["trees"])
        p = np.exp(log_sum - log_sum.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def _fit_decomp(self, X_act, y, random_state):
        """multiclass="decomp": compact state for batched binary OvR + top-confused OvO members.
        Holds zero GPU memory between fit() and predict_proba(); uses the same network and device."""
        self.decomp_ = None
        C = len(self.classes_)
        if self.multiclass != "decomp" or C < 3:
            return
        from . import multiclass as MC

        all_plans = MC.member_plans(y, C)
        if not all_plans:
            return
        n_pairs = sum(1 for p in all_plans if p[0] == "pair")
        if n_pairs <= MC.default_max_pairs(C):
            plans = all_plans
        elif self.members_ and isinstance(self.fit_net_, LightPFN):
            dec_k0 = self.members_[0][1].dec_k
            y0 = self.members_[0][1].y[0].detach().cpu().numpy()
            conf = MC.loo_confusion_from_keys(dec_k0, y0, C)
            plans = MC.select_plans(y, C, confusion=conf)
        elif kind(self.fit_device_) == "vulkan":
            conf = MC.loo_confusion_from_features(X_act, y, C)
            plans = MC.select_plans(y, C, confusion=conf)
        else:
            # cache_context=False with C >= 7: resolve lazily from member 0's dec_k on first predict so
            # pair selection is identical to cache_context=True.
            plans = None
        base_seed = int(random_state) if isinstance(random_state, (int, np.integer)) else 0
        # cache_context=False keeps the training table once, in _uncached_data (which TabArena moves to a sidecar)
        own = self._uncached_data is None
        self.decomp_ = dict(plans=plans, X=X_act.copy() if own else None, y=y.copy() if own else None,
                            seed=base_seed)

    def _oom_retry_enabled(self):
        """A smaller context after an out-of-memory only when the size was ours to choose, on CUDA/ROCm."""
        return self.max_context == "auto" and kind(self.device_) == "cuda"

    def _query_retry_enabled(self):
        """Smaller query blocks after an out-of-memory in a prediction from cached contexts, on CUDA/ROCm."""
        return kind(self.fit_device_) == "cuda"

    def _release_context(self):
        self.members_ = []
        self._group_views_ = []
        self._group_slices_ = []
        self._host_memo = {}

    def _plan_context(self, X_act, y, max_ctx, own=True):
        """Draw the estimators' plans for at most max_ctx context rows, then encode them (cache_context=True) or
        keep the inputs for predict; own=False when X_act and y are already private copies."""
        self.max_context_ = max_ctx
        m_act = X_act.shape[1]
        rng = np.random.default_rng(self._context_seed_)
        S = self.net_.cfg.label_slots
        row_sets = (stratified_subsamples(rng, y, max_ctx, self.n_estimators)
                    if len(y) > max_ctx else None)
        if m_act > WIDE_FEATURE_CAP and self.n_estimators >= 2:
            feat_plans = hybrid_feature_plans(
                rng, X_act, y, self.n_estimators, WIDE_FEATURE_CAP,
                cat=self._active_cat_,
                adaptive=fuse_enabled("adaptcap"),
                n_active_in=getattr(self, "_n_active_in_", None),
            )
            plans = [
                (np.arange(len(y)) if row_sets is None else row_sets[e],
                 feat_plans[e],
                 np.arange(S) if e == 0 else rng.permutation(S),
                 None)
                for e in range(self.n_estimators)
            ]
        else:
            plans = []
            for e in range(self.n_estimators):
                rows = np.arange(len(y)) if row_sets is None else row_sets[e]
                feats = np.arange(m_act) if e == 0 else rng.permutation(m_act)
                slots = np.arange(S) if e == 0 else rng.permutation(S)
                plans.append((rows, feats, slots, None))
        if self._active_cat_ is not None:
            # the row order of the categorical adapter's ordered statistics, per estimator, drawn after the
            # plans: the plain model's draws stay the same
            plans = [(rows, feats, slots, rng.permutation(len(rows))) for rows, feats, slots, _ in plans]
        self._cat_perm_ = fit_cat_permuter(X_act, self._active_cat_, self.n_estimators, rng)
        self._choose_backend(len(plans[0][0]), m_act)
        if self.precision == "fp16" and kind(self.fit_device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        self.precision_ = "fp16" if kind(self.fit_device_) == "cuda" and (
            self.precision == "fp16" or self.precision == "auto" and _fast_fp16(self.fit_device_) and
            len(plans[0][0]) * m_act >= FP16_MIN_CELLS) else "fp32"
        use_views = self.n_estimators >= 2 and fuse_enabled("views")
        if use_views:
            if self._active_cat_ is not None:
                cat_mask = self._active_cat_
            else:
                cat_mask = self.is_categorical_ if self._active_cols_ is None else self.is_categorical_[self._active_cols_]
            X_view_fit = X_act if row_sets is None else X_act[row_sets[self.n_estimators // 2]]
            self._iqr4s = fit_iqr4s(X_view_fit, cat_mask)
        else:
            self._iqr4s = _EMPTY_VIEW
        split = self.n_estimators // 2
        self._member_views = np.array([False] * split + [not self._iqr4s.empty] * (self.n_estimators - split), dtype=bool)
        self._group_views_ = []
        self._group_slices_ = []
        self.members_ = []
        self._host_memo = {}
        self._uncached_data = None
        if self.cache_context:
            self._build_members(X_act, y, plans)
        else:
            # Fold models need the context only once. Keep owned input arrays on the CPU;
            # predict builds and releases the encoded context, including after an error.
            # Skip row-union compaction when OOM context retry is enabled so a retry replans from full training data.
            if (row_sets is not None and not self._oom_retry_enabled()
                    and (self.multiclass != "decomp" or len(self.classes_) < 3)):
                union = np.unique(np.concatenate(row_sets))
                if len(union) < len(y):
                    X_keep, y_keep = np.ascontiguousarray(X_act[union]), y[union].copy()
                    plans = [(np.searchsorted(union, rows), feats, slots, order) for rows, feats, slots, order in plans]
                    self._uncached_data = (X_keep, y_keep, plans)
                else:
                    self._uncached_data = (X_act.copy(), y.copy(), plans) if own else (X_act, y, plans)
            else:
                self._uncached_data = (X_act.copy(), y.copy(), plans) if own else (X_act, y, plans)

    def _build_members(self, X, y, plans):
        try:
            self._encode_members(X, y, plans)
        except MemoryError as exc:
            if kind(self.fit_device_) != "vulkan":
                raise
            # Drop partial contexts and unsubmitted work before a retry or a later fit.
            msg = str(exc)
            exc.__traceback__ = None
            self.members_.clear()
            self._group_views_.clear()
            self._group_slices_.clear()
            eng = self.fit_net_.eng
            eng.ops.clear()
            eng.pending = 0.0
            eng.scratch.clear()
            eng.finish()
            self._use_cpu(msg)
            self._encode_members(X, y, plans)
        if kind(self.fit_device_) == "cuda":
            torch.cuda.synchronize(self.fit_device_)  # fit time includes the GPU work, not only its launch
        elif kind(self.fit_device_) == "vulkan":
            self.fit_net_.eng.finish()

    def _autocast(self):
        # No autocast context at all on the original fp32/CPU/Vulkan paths.
        return torch.autocast("cuda", dtype=torch.float16) if self.precision_ == "fp16" else nullcontext()

    def _clear_fp16_net(self):
        self.__dict__.pop("_fp16_net", None)
        self.__dict__.pop("_fp16_source", None)
        for clf in self._hier_estimators():
            clf._clear_fp16_net()

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_fp16_net", None)
        state.pop("_fp16_source", None)
        return state

    def _inference_net(self):
        """A lazy inference view: share all FP32 parameters except the Block projections.

        Casting once has the same rounding as autocast's FP32 -> FP16 cast. Keep the original
        network for retries and device moves. Direct eval-time weight mutation requires refit
        with a fresh model (as for the folded network itself). The view is cached per source
        network (_FP16_VIEWS): classifiers sharing one folded network share one view; a device
        move or a replaced parameter rebuilds it, an in-place weight edit does not.
        """
        net = self.fit_net_
        if (self.precision_ != "fp16" or kind(self.fit_device_) != "cuda" or
                not getattr(net, "is_folded", False) or not fuse_enabled("halfw")):
            return net
        if getattr(self, "_fp16_source", None) is not net:
            half = shared_fp16_view(net)
            self._fp16_net, self._fp16_source = half, net
        return self._fp16_net

    def _precision_fallback(self, block):
        self.n_precision_fallbacks_ += 1
        logging.getLogger("lightpfn").debug("Non-finite fp16 %s; retrying in fp32", block)

    def _encode_members(self, X, y, plans):
        with self._autocast():
            self._encode_members_impl(X, y, plans)

    def _view_obj(self):
        v = getattr(self, "_iqr4s", None)
        return _EMPTY_VIEW if v is None else v

    def _cat_perm_obj(self):
        p = getattr(self, "_cat_perm_", None)
        return _EMPTY_CAT_PERM if p is None else p

    def _active_cat_mask(self):
        return getattr(self, "_active_cat_", self.cat_)

    def _member_slices(self, plans, group, n_cells=0):
        """Split plans into homogeneous-width batches, keeping raw/iqr4s together in one 2-view GPU batch
        whenever all members fit in a single group (halves kernel launches on small/medium tables)."""
        n_plans = len(plans)
        views = getattr(self, "_member_views", None)
        has_views = views is not None and bool(views[:n_plans].any())
        split_views = has_views and (
            group < n_plans
            or (kind(self.fit_device_) == "cuda" and n_cells >= BIG_TABLE_CELLS)
        )
        widths = [len(p[1]) for p in plans]
        runs = []
        start = 0
        for i in range(1, n_plans):
            if widths[i] != widths[start] or (split_views and bool(views[i]) != bool(views[start])):
                runs.append((start, i))
                start = i
        runs.append((start, n_plans))
        out = []
        for a, b in runs:
            for g in range(a, b, group):
                out.append(slice(g, min(g + group, b)))
        return out

    def _prepare_shared_encode(self, net, X, y, plans, group):
        """Upload X/y once and compute column statistics (+ uint16 r_train) once per homogeneous view on CUDA."""
        view = self._view_obj()
        cperm = self._cat_perm_obj()
        views = getattr(self, "_member_views", None)
        has_iqr = not view.empty and views is not None and bool(views[:len(plans)].any())
        if kind(self.fit_device_) != "cuda":
            X_iqr = view.transform_np(X) if has_iqr else None
            return None, None, None, None, None, X_iqr
        full_rows = len(plans[0][0]) == len(X)
        if not full_rows:
            # On CUDA, avoid copying/transforming the full N-row table on CPU: _encode_group slices each
            # member's rows and applies view.transform_gpu_, cperm.transform_gpu, and stats_streaming on GPU.
            return None, None, None, None, None, None
        big = self._big_table(net, X, group)
        tdev = self._tensor_device()
        y_gpu = _to_gpu(y, tdev).long()
        if big:  # the IQR table replaces X_gpu in place after the raw members (_iqr_table)
            spare = cuda_spare_bytes(tdev)
            x_bytes = X.nbytes
            r_bytes = X.size * 2
            icl_bytes = self._icl_bytes(net, len(X))
            use_rtrain = fuse_enabled("rtrain")
            # Offload sorted to CPU RAM only when keeping it on GPU would crowd r_train + ICL (no fixed 4 GiB cap).
            offload_srt = fuse_enabled("offloadsorted") and (
                (x_bytes * 2 + (r_bytes if use_rtrain else 0) + icl_bytes) > 0.75 * spare
            )
            # For ultra-wide tables (e.g. 10M x 2000 = 74.5 GiB), keep X host-backed (zero copy) and stream slices.
            host_x = fuse_enabled("hostx") and (x_bytes + (r_bytes if use_rtrain else 0) + icl_bytes) > 0.78 * spare
            r_cpu = use_rtrain and host_x and (r_bytes + icl_bytes) > 0.75 * spare
            X_tbl = torch.from_numpy(_as_torch_array(X)) if host_x else _to_gpu(X, tdev)
            stats = net.cells.stats_streaming(
                X_tbl, tdev, offload_sorted=offload_srt, compute_r_train=use_rtrain, r_train_cpu=r_cpu,
            )
            return X_tbl, None, y_gpu, stats, None, None
        X_gpu = _to_gpu(X, tdev)
        X_iqr_gpu = view.transform_gpu(X_gpu) if has_iqr else None
        if (not fuse_enabled("sharestats") or not isinstance(self.fit_net_, LightPFN)
                or (not cperm.empty and group > 1)):
            return X_gpu, X_iqr_gpu, y_gpu, None, None, None
        use_rtrain = fuse_enabled("rtrain") and self._active_cat_mask() is None and X.size >= 4096
        raw_stats = net.cells.stats(X_gpu[None], compute_r_train=use_rtrain)
        iqr_stats = update_stats_for_view(net.cells, raw_stats, X_iqr_gpu, view) if has_iqr else None
        return X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, None

    def _big_table(self, net, X, group):
        return (X.size >= BIG_TABLE_CELLS and group == 1 and self._active_cat_mask() is None and fuse_enabled("bigtable")
                and fuse_enabled("sharestats") and isinstance(net, LightPFN))

    def _iqr_table(self, net, X_gpu, raw_stats):
        """Big tables: turn the raw table X_gpu and its stats into those of the IQR view, the raw ones being no longer
        needed. The new sorted columns overwrite the old ones when VRAM is short (the contexts that share them then
        move to host memory first)."""
        view = self._view_obj()
        tdev = self._tensor_device()
        if X_gpu.device.type == "cpu":
            # Host-backed ultra-wide table: copy only transformed columns on CPU (never mutate caller's X!).
            X_gpu = torch.from_numpy(view.transform_np(X_gpu.numpy()))
        else:
            view.transform_gpu_(X_gpu)
        srt = raw_stats["sorted"]
        srt_on_cpu = srt.device.type == "cpu"
        if srt_on_cpu:
            srt = srt.clone()
        else:
            need = srt.numel() * srt.element_size() + self._icl_bytes(net, X_gpu.shape[0])
            if cuda_spare_bytes(tdev) < 1.15 * need:
                self._offload_contexts(0)
            else:
                srt = srt.clone()
        self._host_memo = {}
        stats = dict(mean=raw_stats["mean"].clone(), std=raw_stats["std"].clone(), cnt=raw_stats["cnt"].clone(), sorted=srt)
        has_r = "r_train" in raw_stats
        if has_r:
            stats["r_train"] = raw_stats["r_train"]  # raw members are finished; reuse r_train buffer in place
            r_cpu = stats["r_train"].device.type == "cpu"
        step = max(1, (1 << 24) // max(1, X_gpu.shape[0]))
        for i in range(0, len(view.cols), step):
            cols_i = view.cols[i : i + step]
            idx_dev = torch.as_tensor(cols_i, device=X_gpu.device, dtype=torch.long)
            idx_tdev = idx_dev if X_gpu.device == torch.device(tdev) else idx_dev.to(tdev)
            idx_srt = idx_dev if X_gpu.device == srt.device else idx_dev.to(srt.device)
            part = net.cells.stats_streaming(
                X_gpu[:, idx_dev], tdev, offload_sorted=srt_on_cpu, compute_r_train=has_r,
                r_train_cpu=has_r and r_cpu,
            )
            stats["mean"][:, idx_tdev] = part["mean"]
            stats["std"][:, idx_tdev] = part["std"]
            stats["cnt"][:, idx_tdev] = part["cnt"]
            stats["sorted"][:, idx_srt] = part["sorted"]
            if has_r:
                idx_r = idx_dev if X_gpu.device == stats["r_train"].device else idx_dev.to(stats["r_train"].device)
                stats["r_train"].view(torch.int16)[:, idx_r] = part["r_train"].view(torch.int16)
        return X_gpu, stats

    def _icl_bytes(self, net, n):
        """Rough VRAM of one estimator's ICL stage: the fp32 rows and the fp16 decoder keys, plus chunk scratch."""
        return 6 * n * net.cfg.icl_dim + (4 << 30)

    def _offload_contexts(self, keep, shared_ids=None):
        """Move the encoded contexts to host memory, except the last `keep` (predict brings them back one at a time)."""
        # Only keep memo entries for tensors actually shared across future members so per-member GPU stats free at once.
        memo = dict(self._host_memo) if shared_ids else {}
        for i in range(len(self.members_) - keep):
            feats, ctx = self.members_[i]
            if ctx.dec_k.device.type == "cuda":
                self.members_[i] = (feats, _to_device(ctx, "cpu", memo=memo if shared_ids else None))
        self._host_memo = {k: v for k, v in memo.items() if k in shared_ids} if shared_ids else {}

    def _anchor_seeds(self, net, sl):
        if isinstance(net, LightPFN) and getattr(net.cfg, "icl_mode", "dense") in ("anchor", "hybrid_ha", "head_hybrid"):
            base = getattr(self, "_anchor_base_seed", 0)
            return tuple(base + i for i in range(sl.start, sl.stop))
        return None

    def _anchor_k(self, net, n_classes=None):
        """Effective ICL anchor count K for subquadratic anchor models, or None for default/dense."""
        if not (isinstance(net, LightPFN)
                and getattr(net.cfg, "icl_mode", "dense") in ("anchor", "hybrid_ha", "head_hybrid")):
            return None
        if os.environ.get("LIGHTPFN_ICL_ANCHORS"):
            return None  # honor explicit environment override
        if kind(self.fit_device_) != "cuda":
            return None
        base_k = int(net.cfg.icl_n_latents)
        nc = len(self.classes_) if n_classes is None else int(n_classes)
        return min(8192, 4 * base_k, max(2 * base_k, (base_k // 2) * nc))

    def _encode_group(self, net, part, gviews, X, y, X_gpu=None, X_iqr_gpu=None, y_gpu=None,
                      raw_stats=None, iqr_stats=None, X_iqr_np=None, sl=None):
        tdev = self._tensor_device()
        cperm = self._cat_perm_obj()
        start = 0 if sl is None else sl.start
        full_w = False
        kw = {}
        if X_gpu is not None:
            feats_t = torch.from_numpy(np.stack([feats for _, feats, _, _ in part])).long().to(tdev)
            full_w = feats_t.shape[1] == X_gpu.shape[1]
            if cperm.empty:
                if not gviews.any() and raw_stats is not None:
                    Xt = PermutedTable(X_gpu, feats_t, device=tdev)
                    kw["stats"] = dict(raw_stats, perm=feats_t)
                elif gviews.all() and iqr_stats is not None:
                    Xt = PermutedTable(X_iqr_gpu, feats_t, device=tdev)
                    kw["stats"] = dict(iqr_stats, perm=feats_t)
                elif (raw_stats is not None and iqr_stats is not None
                      and X_gpu.device.type == "cuda" and X_iqr_gpu is not None and X_iqr_gpu.device.type == "cuda"):
                    view_t = torch.from_numpy(gviews.astype(np.int64)).to(tdev)
                    Xt = PermutedTable(torch.stack([X_gpu, X_iqr_gpu], 0), feats_t, device=tdev, view=view_t)
                    kw["stats"] = _merge_view_stats(raw_stats, iqr_stats, feats_t, view_t)
                elif not gviews.any():
                    Xt = (X_gpu[:, feats_t.cpu()].transpose(0, 1).contiguous().to(tdev)
                          if X_gpu.device.type == "cpu" else X_gpu[:, feats_t].transpose(0, 1).contiguous())
                elif gviews.all():
                    Xt = (X_iqr_gpu[:, feats_t.cpu()].transpose(0, 1).contiguous().to(tdev)
                          if X_iqr_gpu.device.type == "cpu" else X_iqr_gpu[:, feats_t].transpose(0, 1).contiguous())
                else:
                    Xt = torch.stack([
                        ((X_iqr_gpu if is_iqr else X_gpu)[:, feats_t[i].cpu()].to(tdev)
                         if (X_iqr_gpu if is_iqr else X_gpu).device.type == "cpu"
                         else (X_iqr_gpu if is_iqr else X_gpu)[:, feats_t[i]])
                        for i, is_iqr in enumerate(gviews)
                    ], 0).contiguous()
            elif len(part) == 1:
                base = X_iqr_gpu if gviews[0] else X_gpu
                X_e = cperm.transform_gpu(base, start)
                Xt = X_e[:, feats_t[0]][None].contiguous()
                if full_w:
                    base_st = iqr_stats if gviews[0] else raw_stats
                    if base_st is not None:
                        st_e = base_st if start == 0 else update_stats_for_cols(net.cells, base_st, X_e, cperm.cols)
                        kw["stats"] = dict(st_e, perm=feats_t)
            else:
                Xt = torch.stack([
                    cperm.transform_gpu(X_iqr_gpu if is_iqr else X_gpu, start + bi)[:, feats_t[bi]]
                    for bi, is_iqr in enumerate(gviews)
                ], 0).contiguous()
            yt = y_gpu[None].expand(len(part), -1)
        elif kind(self.fit_device_) == "cuda":
            view = self._view_obj()
            acat = self._active_cat_mask()
            if len(part) == 1:
                rows, feats, _, _ = part[0]
                x_sub = _to_gpu(X[rows], tdev)
                if gviews[0] and not view.empty:
                    view.transform_gpu_(x_sub)
                if not cperm.empty:
                    x_sub = cperm.transform_gpu(x_sub, start)
                feats_t = torch.from_numpy(feats).long().to(tdev)
                x_sel = x_sub[:, feats_t].contiguous()
                del x_sub
                n_sub, m_sub = x_sel.shape
                if (n_sub * m_sub >= BIG_TABLE_CELLS and acat is None and isinstance(net, LightPFN)
                        and fuse_enabled("bigtable") and fuse_enabled("sharestats")):
                    spare = cuda_spare_bytes(tdev)
                    use_r = fuse_enabled("rtrain")
                    x_b, r_b, icl_b = x_sel.numel() * 4, x_sel.numel() * 2, self._icl_bytes(net, n_sub)
                    offload_srt = (fuse_enabled("offloadsorted")
                                   and (x_b * 2 + (r_b if use_r else 0) + icl_b) > 0.75 * spare)
                    kw["stats"] = net.cells.stats_streaming(
                        x_sel, tdev, offload_sorted=offload_srt, compute_r_train=use_r,
                    )
                Xt = x_sel[None]
                yt = _to_gpu(y[rows], tdev).long()[None]
            else:
                Xt = None
                for bi, ((rows, feats, _, _), is_iqr) in enumerate(zip(part, gviews)):
                    x_sub = _to_gpu(X[rows], tdev)
                    if is_iqr and not view.empty:
                        view.transform_gpu_(x_sub)
                    if not cperm.empty:
                        x_sub = cperm.transform_gpu(x_sub, start + bi)
                    feats_bi = torch.from_numpy(feats).long().to(tdev)
                    if Xt is None:
                        Xt = torch.empty((len(part), x_sub.shape[0], len(feats)), dtype=x_sub.dtype, device=tdev)
                    Xt[bi] = x_sub[:, feats_bi]
                    del x_sub
                yt = torch.from_numpy(np.stack([y[rows] for rows, _, _, _ in part])).long().to(tdev)
            feats_t = None
        else:
            Xt = torch.from_numpy(np.stack([
                cperm.transform_np((X_iqr_np if is_iqr else X)[rows], start + bi)[:, feats]
                for bi, ((rows, feats, _, _), is_iqr) in enumerate(zip(part, gviews))
            ])).to(tdev)
            yt = torch.from_numpy(np.stack([y[rows] for rows, _, _, _ in part])).long().to(tdev)
            feats_t = None
        st = torch.from_numpy(np.stack([slots for _, _, slots, _ in part])).long().to(tdev)
        if sl is not None:
            aseeds = self._anchor_seeds(net, sl)
            if aseeds is not None:
                kw["anchor_seed"] = aseeds
        ak = self._anchor_k(net)
        if ak is not None:
            kw["anchor_k"] = ak
        acat = self._active_cat_mask()
        if acat is not None:
            kw["cat"] = torch.from_numpy(np.stack([acat[feats] for _, feats, _, _ in part])).to(tdev)
            kw["cat_perm"] = torch.from_numpy(np.stack([order for _, _, _, order in part])).to(tdev)
        ctx = net.encode(Xt, yt, slots=st, n_classes=len(self.classes_), chunk_cells=self._chunk_cells(), **kw)
        if self.precision_ == "fp16":
            if not _context_isfinite(ctx):
                self._precision_fallback("context group")
                with torch.autocast("cuda", enabled=False):
                    ctx = self.fit_net_.encode(Xt, yt, slots=st, n_classes=len(self.classes_),
                                               chunk_cells=self._chunk_cells(), **kw)
            elif not fuse_enabled("halfkv"):
                ctx = _to_device(ctx, tdev, float32=True)
        feats = part[0][1] if len(part) == 1 else np.stack([feats for _, feats, _, _ in part])
        return feats, ctx

    def _encode_members_impl(self, X, y, plans):
        net = self._inference_net()
        n_ctx, m_act = len(plans[0][0]), X.shape[1]
        group = self._group(n_ctx, m_act)
        on_cuda = kind(self.fit_device_) == "cuda"
        if kind(self.fit_device_) == "vulkan":
            group = min(group, self.fit_net_.train_capacity(n_ctx, m_act))
        views = getattr(self, "_member_views", None)
        tdev = self._tensor_device()
        while True:
            X_gpu = X_iqr_gpu = y_gpu = raw_stats = iqr_stats = X_iqr_np = None
            try:
                X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(
                    net, X, y, plans, group)
                self.members_ = []
                self._group_views_ = []
                self._group_slices_ = []
                self._host_memo = {}
                big = X_gpu is not None and self._big_table(net, X, group)
                shared_ids = {id(t) for st in (raw_stats, iqr_stats) if st for t in st.values()}
                for sl in self._member_slices(plans, group, n_cells=n_ctx * m_act):
                    part = plans[sl]
                    gviews = np.zeros(len(part), dtype=bool) if views is None else views[sl]
                    if on_cuda and self.members_:
                        need_vram = (1.15 * self._icl_bytes(net, n_ctx) if big
                                     else 1.25 * (len(part) * n_ctx * m_act * getattr(net.cfg, "col_dim", 128) * 4
                                                  + self._icl_bytes(net, n_ctx)))
                        if cuda_spare_bytes(tdev) < need_vram:
                            self._offload_contexts(0, shared_ids)
                    if big and gviews.any() and X_iqr_gpu is None:
                        X_iqr_gpu, iqr_stats = self._iqr_table(net, X_gpu, raw_stats)
                        X_gpu, raw_stats = X_iqr_gpu, None
                        shared_ids = {id(t) for t in iqr_stats.values()} if iqr_stats else set()
                    member = None
                    retry_offload = False
                    try:
                        member = self._encode_group(
                            net, part, gviews, X, y, X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, X_iqr_np, sl=sl)
                    except RuntimeError as exc:
                        if not (on_cuda and _is_oom(exc) and group == 1 and self.members_
                                and any(c.dec_k.device.type == "cuda" for _, c in self.members_)):
                            raise
                        retry_offload = True
                    if retry_offload:  # outside except so the traceback releases failed GPU tensors before retry
                        self._offload_contexts(0, shared_ids)
                        gc.collect()
                        torch.cuda.empty_cache()
                        member = self._encode_group(
                            net, part, gviews, X, y, X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, X_iqr_np, sl=sl)
                    self.members_.append(member)
                    self._group_views_.append(gviews)
                    self._group_slices_.append(sl)
                self._host_memo = {}
                return
            except RuntimeError as exc:
                if not (on_cuda and _is_oom(exc) and group > 1):
                    raise
                del X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats
                self._release_context()
            group = max(1, group // 2)
            gc.collect()
            torch.cuda.empty_cache()

    def _choose_backend(self, n, m):
        """The network and device of this fit: the classifier's, or the CPU when a Vulkan device chosen by
        "auto" cannot hold one estimator's caches and scratch buffers."""
        self.fit_device_, self.fit_net_ = self.device_, self.net_
        if kind(self.device_) == "vulkan" and self.net_.train_capacity(n, m) < 1:
            self._use_cpu(f"{n} x {m} training cells exceed a Vulkan cache/scratch buffer limit; "
                          "lower max_context or use device='cpu'")

    def _use_cpu(self, msg):
        if not resolve_device_was_auto(self.device):
            raise MemoryError(msg)
        warnings.warn(msg + ": running this fit on the CPU", RuntimeWarning, stacklevel=3)
        if self.cpu_net_ is None:
            self.cpu_net_ = self.model_.folded() if self.fold else self.model_
        self.fit_device_, self.fit_net_ = "cpu", self.cpu_net_

    def _tensor_device(self):
        return "cpu" if kind(self.fit_device_) == "vulkan" else self.fit_device_

    @torch.inference_mode()
    def predict_proba(self, X):
        check_is_fitted(self)
        X = self._encode_query(X)
        return self._predict_proba_encoded(X)

    def _encode_query(self, X):
        """Query rows as the float32 table the network sees (categories and integer origins of the fit)."""
        if _is_frame(X) and self._frame_columns is not None and not self._frame_columns.equals(X.columns):
            # Check before ordinal encoding: integer names are not checked by sklearn,
            # and a reordered numeric column must never use another column's categories.
            raise ValueError("The feature names must match those passed during fit, in the same order.")
        origins = getattr(self, "column_origins_", None)
        with np.errstate(over="ignore"):  # values beyond float32 become infinite, then missing
            if _is_frame(X) and X.shape[1] == len(self.is_categorical_):
                X = _encode_frame(X, self.categories_, origins)
            elif not _is_frame(X) and origins is not None:
                X = _apply_array_origins(X, _numeric_array(X), origins)
            X = validate_data(self, X, reset=False, dtype=np.float32, ensure_all_finite=False)
        return _inf_to_nan(X)

    def _predict_proba_encoded(self, X):
        active_cols = getattr(self, "_active_cols_", None)
        if active_cols is not None:
            X = np.ascontiguousarray(X[:, active_cols])
        if getattr(self, "hier_", None) is not None:
            return self._predict_hier(X)
        if self._uncached_data is None:
            return retry_smaller_queries(self, "chunk_rows", lambda worker: worker._predict_proba_once(X),
                                         self._query_retry_enabled())
        X_full, y_full, plans = self._uncached_data
        worker, replanned = call_copy(self), []
        fallbacks = worker.n_precision_fallbacks_

        def attempt(rows):
            if rows is not None:
                replanned.append(rows)
                worker._plan_context(X_full, y_full, rows, own=False)
            return worker._predict_proba_once(X)

        out = retry_smaller_context(attempt, worker._release_context, len(plans[0][0]), self._oom_retry_enabled())
        self.n_precision_fallbacks_ += worker.n_precision_fallbacks_ - fallbacks
        if getattr(worker, "decomp_", None) is not None and getattr(self, "decomp_", None) is not None:
            if self.decomp_["plans"] is None and worker.decomp_["plans"] is not None:
                self.decomp_["plans"] = worker.decomp_["plans"]
        if replanned:  # keep the smaller context that worked
            self._plan_context(X_full, y_full, replanned[-1], own=False)
        return out

    def _predict_proba_once(self, X):
        dec_k_box = []
        if self._uncached_data is not None and self._one_pass(len(X)):
            P = self._predict_one_pass(X, dec_k_box)
        elif self._uncached_data is not None and kind(self.fit_device_) != "vulkan":
            P = self._predict_uncached_streaming(X, dec_k_box)
        else:
            try:
                if self._uncached_data is not None:
                    self._build_members(*self._uncached_data)
                P = self._predict_encoded(X)
            finally:
                if self._uncached_data is not None:
                    self.members_.clear()
                    self._group_views_.clear()
                    self._group_slices_.clear()
        dec_k0 = dec_k_box[0] if dec_k_box else None
        if getattr(self, "decomp_", None) is not None:
            P = self._predict_decomp(X, P, dec_k0=dec_k0)
        return P

    def _predict_decomp(self, X_test, P_native, dec_k0=None):
        """Batched GPU/CPU execution of multiclass='decomp' (OvR + bucketed top-confused OvO)."""
        from . import multiclass as MC

        decomp = self.decomp_
        X_tr, y_tr, base_seed = decomp["X"], decomp["y"], decomp["seed"]
        if X_tr is None:  # cache_context=False: the one training table is _uncached_data
            if self._uncached_data is None:
                raise RuntimeError("cache_context=False estimator has no training table to predict from.")
            X_tr, y_tr = self._uncached_data[0], self._uncached_data[1]
        C = len(self.classes_)
        plans = decomp["plans"]
        if plans is None:
            if dec_k0 is not None:
                dk, y0 = dec_k0
                conf = MC.loo_confusion_from_keys(dk, y0, C)
            elif self.members_ and isinstance(self.fit_net_, LightPFN):
                dk = self.members_[0][1].dec_k
                y0 = self.members_[0][1].y[0].detach().cpu().numpy()
                conf = MC.loo_confusion_from_keys(dk, y0, C)
            else:
                conf = MC.loo_confusion_from_features(X_tr, y_tr, C)
            plans = MC.select_plans(y_tr, C, confusion=conf)
            decomp["plans"] = plans
        if not plans:
            return P_native

        n_test = len(X_test)
        m_act = X_tr.shape[1]
        eff_max_ctx = int(getattr(self, "max_context_", len(y_tr)))
        on_cuda = kind(self.fit_device_) == "cuda"
        tdev = self._tensor_device()
        acat = self._active_cat_mask()
        acat_t = torch.from_numpy(_as_torch_array(acat)).to(tdev) if acat is not None else None
        member_proba = [None] * len(plans)

        ovr_items = [(j, p) for j, p in enumerate(plans) if p[0] == "ovr"]
        pair_plans = [(j, p) for j, p in enumerate(plans) if p[0] == "pair"]

        with self._autocast():
            net = self._inference_net()
            is_torch_net = isinstance(net, LightPFN)
            S = net.cfg.label_slots
            has_anchor = (is_torch_net
                          and getattr(net.cfg, "icl_mode", "dense") in ("anchor", "hybrid_ha", "head_hybrid"))
            # Auxiliary binary decomp members use the standard binary adaptive K (2*base_k on CUDA, e.g. 4096).
            ak_bin = self._anchor_k(net, n_classes=2)
            cells = self._chunk_cells()

            # Upload X_tr / X_test once on CUDA when they comfortably fit in spare VRAM.
            X_tr_gpu = None
            X_te_gpu = None
            spare = 0
            onepass_cells = cells
            if on_cuda and is_torch_net:
                spare = cuda_spare_bytes(tdev)
                if X_tr.nbytes <= int(0.25 * spare):
                    X_tr_gpu = _to_gpu(X_tr, tdev)
                if X_test.nbytes <= min(QUERY_RESIDENT_BYTES, int(0.15 * spare)):
                    X_te_gpu = _to_gpu(X_test, tdev)
                if cells is not None:
                    E_c = int(getattr(net.cfg, "col_dim", 128))
                    onepass_cells = max(cells, min(16 << 20, int(0.30 * spare) // max(1, 8 * E_c)))

            def _cat_perm_batch(p_ids, n_rows, n_train_sub=None):
                if n_train_sub is None:
                    arr = np.stack([
                        np.random.default_rng((base_seed + 7919 * (j + 1)) & 0x7FFFFFFF).permutation(n_rows)
                        for j in p_ids
                    ])
                else:
                    rows_p = []
                    for j, nb in zip(p_ids, n_train_sub):
                        p = np.random.default_rng((base_seed + 7919 * (j + 1)) & 0x7FFFFFFF).permutation(nb)
                        if nb < n_rows:
                            p = np.concatenate([p, np.arange(nb, n_rows, dtype=p.dtype)])
                        rows_p.append(p)
                    arr = np.stack(rows_p)
                return torch.from_numpy(arr).to(tdev)

            def _run_binary_batch(Xt_fn, yt_t, plan_indices, n_rows, stats_fn=None, Xq_perm=None, q_rows=None,
                                  n_train_list=None, return_gpu=False, run_net=None):
                """Run B binary members on query subset q_rows (None = all rows) with group-halving OOM retry.
                When n_train_list is given (padded variable-length bucket <= pad_max_n), runs exact masked
                encode_predict_logits with zero row trimming and optional deferred GPU->CPU sync."""
                active_net = net if run_net is None else run_net
                B_tot = len(plan_indices)
                n_q = n_test if q_rows is None else len(q_rows)
                if n_q == 0:
                    empty = torch.empty(0, device=tdev, dtype=torch.float32) if return_gpu else np.empty(0, dtype=np.float32)
                    return ([empty] * B_tot, None) if return_gpu else [empty] * B_tot
                q_idx_gpu = (torch.from_numpy(q_rows).long().to(tdev)
                             if (q_rows is not None and X_te_gpu is not None) else None)
                X_q_src = X_test if q_rows is None else X_test[q_rows]
                if on_cuda and is_torch_net and self.batch_cells == "auto" and n_rows * m_act < BIG_TABLE_CELLS:
                    E_g = int(getattr(net.cfg, "col_dim", 128))
                    icl_d = int(getattr(net.cfg, "icl_dim", 256))
                    est_b = n_rows * m_act * E_g * 4 + n_rows * icl_d * 12
                    g = max(1, min(B_tot, int(0.30 * spare) // max(1, est_b), max(1, GPU_BATCH_ROWS // max(1, n_rows)), 16))
                else:
                    g = self._group(n_rows, m_act, n_members=B_tot)
                if kind(self.fit_device_) == "vulkan":
                    g = min(g, self.fit_net_.train_capacity(n_rows, m_act))
                out_probs = [None] * B_tot
                ok_flags = []
                while True:
                    ok_flags.clear()
                    try:
                        for b0 in range(0, B_tot, g):
                            b1 = min(B_tot, b0 + g)
                            B_cur = b1 - b0
                            p_ids = plan_indices[b0:b1]
                            nt_sub = None if n_train_list is None else n_train_list[b0:b1]
                            if nt_sub is not None and B_cur == 1:
                                n_cur = int(nt_sub[0])
                                Xt = Xt_fn(b0, b1)[:, :n_cur].contiguous()
                                yt_b = yt_t[b0:b1, :n_cur].contiguous()
                                nt_arg = None
                            elif nt_sub is not None and len(set(nt_sub)) == 1:
                                n_cur = int(nt_sub[0])
                                Xt = Xt_fn(b0, b1)[:, :n_cur].contiguous()
                                yt_b = yt_t[b0:b1, :n_cur].contiguous()
                                nt_arg = None
                            else:
                                n_cur = n_rows
                                Xt = Xt_fn(b0, b1)
                                yt_b = yt_t[b0:b1]
                                nt_arg = None if nt_sub is None else torch.tensor(nt_sub, device=tdev, dtype=torch.long)
                            st_b = torch.arange(S, device=tdev)[None].expand(B_cur, -1).contiguous()
                            kw = dict(slots=st_b, n_classes=2)
                            if stats_fn is not None:
                                kw["stats"] = stats_fn(b0, b1)
                            if has_anchor:
                                kw["anchor_seed"] = tuple((base_seed + 7919 * (j + 1)) & 0x7FFFFFFF for j in p_ids)
                            if ak_bin is not None:
                                kw["anchor_k"] = ak_bin
                            if acat_t is not None:
                                kw["cat"] = acat_t[None].expand(B_cur, -1).contiguous()
                                kw["cat_perm"] = _cat_perm_batch(p_ids, n_cur, nt_sub if nt_arg is not None else None)
                            if nt_arg is not None:
                                kw["n_train_per_task"] = nt_arg
                            q_rows_eff = _gpu_query_rows(
                                n_q, m_act, B_cur, self.chunk_rows, 2048, net, self.fit_device_,
                                getattr(self, "_oom_query_rows", None),
                            )
                            can_onepass = (
                                on_cuda and is_torch_net and fuse_enabled("onepass")
                                and 0 < n_q <= q_rows_eff
                                and (onepass_cells is None or B_cur * (n_cur + n_q) * m_act <= onepass_cells)
                            )
                            if can_onepass:
                                if X_te_gpu is not None:
                                    xte_b = X_te_gpu if q_idx_gpu is None else X_te_gpu.index_select(0, q_idx_gpu)
                                else:
                                    xte_b = _to_gpu(X_q_src, tdev)
                                if Xq_perm is not None:
                                    Xq = PermutedTable(xte_b, Xq_perm[:B_cur], device=tdev)
                                else:
                                    Xq = xte_b[None].expand(B_cur, -1, -1).contiguous()
                                logits = active_net.encode_predict_logits(Xt, yt_b, Xq, **kw)
                                if return_gpu and self.precision_ == "fp16":
                                    ok_flags.append(torch.isfinite(logits).all())
                                    p1_t = torch.softmax(logits.float(), -1)[..., 1]
                                    for k_i in range(B_cur):
                                        out_probs[b0 + k_i] = p1_t[k_i]
                                else:
                                    if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                                        self._precision_fallback("decomp one-pass")
                                        with torch.autocast("cuda", enabled=False):
                                            logits = self.fit_net_.encode_predict_logits(Xt, yt_b, Xq, **kw)
                                    p1_t = torch.softmax(logits.float(), -1)[..., 1]
                                    p1 = p1_t if return_gpu else p1_t.cpu().numpy()
                                    for k_i in range(B_cur):
                                        out_probs[b0 + k_i] = p1[k_i]
                            elif nt_arg is not None:
                                # Padded variable-length bucket with large n_q: chunk query rows on one-pass so
                                # predictions remain 100% untrimmed and row-independent.
                                q_step = q_rows_eff
                                if onepass_cells is not None:
                                    max_q = (onepass_cells // max(1, B_cur * m_act)) - n_cur
                                    if max_q >= 1:
                                        q_step = min(q_step, max_q)
                                    else:
                                        q_step = min(q_step, max(1, self.chunk_rows // 4))
                                p_t = torch.empty((B_cur, n_q), device=tdev, dtype=torch.float32)
                                for i0 in range(0, n_q, q_step):
                                    i1 = min(n_q, i0 + q_step)
                                    if X_te_gpu is not None:
                                        xte_c = (X_te_gpu[i0:i1] if q_idx_gpu is None
                                                 else X_te_gpu.index_select(0, q_idx_gpu[i0:i1]))
                                    else:
                                        xte_c = _to_gpu(X_q_src[i0:i1], tdev)
                                    Xq_c = xte_c[None].expand(B_cur, -1, -1).contiguous()
                                    logits = active_net.encode_predict_logits(Xt, yt_b, Xq_c, **kw)
                                    if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                                        self._precision_fallback("decomp one-pass chunk")
                                        with torch.autocast("cuda", enabled=False):
                                            logits = self.fit_net_.encode_predict_logits(Xt, yt_b, Xq_c, **kw)
                                    p_t[:, i0:i1] = torch.softmax(logits.float(), -1)[..., 1]
                                p_out = p_t if return_gpu else p_t.cpu().numpy()
                                for k_i in range(B_cur):
                                    out_probs[b0 + k_i] = p_out[k_i]
                            else:
                                ctx = active_net.encode(Xt, yt_b, chunk_cells=cells, **kw)
                                if self.precision_ == "fp16":
                                    if not _context_isfinite(ctx):
                                        self._precision_fallback("decomp context")
                                        with torch.autocast("cuda", enabled=False):
                                            ctx = self.fit_net_.encode(Xt, yt_b, chunk_cells=cells, **kw)
                                    elif not fuse_enabled("halfkv"):
                                        ctx = _to_device(ctx, tdev, float32=True)
                                p_buf = (torch.empty((B_cur, n_q), device=tdev, dtype=torch.float32)
                                         if return_gpu else np.empty((B_cur, n_q), dtype=np.float32))
                                try:
                                    for i0 in range(0, n_q, q_rows_eff):
                                        i1 = min(n_q, i0 + q_rows_eff)
                                        if on_cuda:
                                            if X_te_gpu is not None:
                                                xte_c = (X_te_gpu[i0:i1] if q_idx_gpu is None
                                                         else X_te_gpu.index_select(0, q_idx_gpu[i0:i1]))
                                            else:
                                                xte_c = _to_gpu(X_q_src[i0:i1], tdev)
                                            if Xq_perm is not None and is_torch_net:
                                                Xq_c = PermutedTable(xte_c, Xq_perm[:B_cur], device=tdev)
                                            else:
                                                Xq_c = xte_c[None].expand(B_cur, -1, -1).contiguous()
                                        else:
                                            Xq_c = torch.from_numpy(
                                                np.broadcast_to(X_q_src[i0:i1], (B_cur, i1 - i0, m_act)).copy()
                                            ).to(tdev)
                                        logits = active_net.predict_logits(ctx, Xq_c, cells)
                                        if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                                            self._precision_fallback("decomp chunk")
                                            with torch.autocast("cuda", enabled=False):
                                                logits = self.fit_net_.predict_logits(ctx, Xq_c, cells)
                                        p1_c = torch.softmax(logits.float(), -1)[..., 1]
                                        p_buf[:, i0:i1] = p1_c if return_gpu else p1_c.cpu().numpy()
                                finally:
                                    del ctx
                                for k_i in range(B_cur):
                                    out_probs[b0 + k_i] = p_buf[k_i]
                        return (out_probs, ok_flags) if return_gpu else out_probs
                    except RuntimeError as exc:
                        if not (on_cuda and _is_oom(exc) and g > 1):
                            raise
                    g = max(1, g // 2)
                    gc.collect()
                    torch.cuda.empty_cache()

            # 1. Batched OvR: all C classes share X_ovr and its column statistics (+ uint16 r_train).
            if ovr_items:
                if len(y_tr) > eff_max_ctx:
                    ovr_rng = np.random.default_rng((base_seed + 104729) & 0x7FFFFFFF)
                    ovr_rows = stratified_subsample(ovr_rng, y_tr, eff_max_ctx, min_per_class=MC.MIN_CLASS_ROWS)
                    X_ovr_np = X_tr[ovr_rows]
                    y_ovr_base = y_tr[ovr_rows]
                else:
                    ovr_rows = None
                    X_ovr_np = X_tr
                    y_ovr_base = y_tr
                n_ovr = len(y_ovr_base)
                ovr_ids = [j for j, _ in ovr_items]
                y_ovr_t = torch.from_numpy(
                    np.stack([(y_ovr_base == p[1]).astype(np.int64) for _, p in ovr_items])
                ).to(tdev)
                if on_cuda and is_torch_net:
                    if ovr_rows is None and X_tr_gpu is not None:
                        X_ovr_gpu = X_tr_gpu
                    elif ovr_rows is not None and X_tr_gpu is not None:
                        X_ovr_gpu = X_tr_gpu.index_select(0, torch.from_numpy(ovr_rows).to(tdev))
                    else:
                        X_ovr_gpu = _to_gpu(X_ovr_np, tdev)
                    use_r = fuse_enabled("rtrain") and acat is None and X_ovr_np.size >= 4096
                    if X_ovr_np.size >= BIG_TABLE_CELLS and acat is None:
                        x_b, r_b, icl_b = X_ovr_np.nbytes, X_ovr_np.size * 2, self._icl_bytes(net, n_ovr)
                        offload_srt = fuse_enabled("offloadsorted") and (x_b * 2 + (r_b if use_r else 0) + icl_b) > 0.75 * spare
                        ovr_stats = net.cells.stats_streaming(X_ovr_gpu, tdev, offload_sorted=offload_srt,
                                                              compute_r_train=use_r)
                    else:
                        ovr_stats = net.cells.stats(X_ovr_gpu[None], compute_r_train=use_r)
                    ident_perm = torch.arange(m_act, device=tdev, dtype=torch.long)[None].expand(len(ovr_items), -1).contiguous()
                    ovr_probs = _run_binary_batch(
                        lambda b0, b1: PermutedTable(X_ovr_gpu, ident_perm[b0:b1], device=tdev),
                        y_ovr_t, ovr_ids, n_ovr,
                        stats_fn=lambda b0, b1: dict(ovr_stats, perm=ident_perm[b0:b1]),
                        Xq_perm=ident_perm,
                    )
                    del ovr_stats, ident_perm
                    if X_ovr_gpu is not X_tr_gpu:
                        del X_ovr_gpu
                else:
                    ovr_probs = _run_binary_batch(
                        lambda b0, b1: torch.from_numpy(
                            np.broadcast_to(X_ovr_np, (b1 - b0, n_ovr, m_act)).copy()
                        ).to(tdev),
                        y_ovr_t, ovr_ids, n_ovr,
                    )
                for idx_p, prob in zip(ovr_ids, ovr_probs):
                    member_proba[idx_p] = prob

            # 2. Bucketed batched OvO: on CUDA, pairs <= pad_max_n use exact-masked padded batching (ZERO row
            # trimming, 3-4x fewer GPU passes on imbalanced classes, deferred GPU->CPU sync); larger pairs use
            # length-matched bucketing. Active-query filtering (P_native[i]+P_native[k] >= 0.01) stays row-independent.
            if pair_plans:
                pair_rng = np.random.default_rng((base_seed + 224737) & 0x7FFFFFFF)
                P_nat_c = np.clip(P_native, MC.EPS, None)
                pair_items = []
                for j, plan in pair_plans:
                    rows_p, y_p = MC.member_data(y_tr, plan)
                    if len(rows_p) > eff_max_ctx:
                        rows_p, y_p = MC._stratified_binary_trim(pair_rng, rows_p, y_p, eff_max_ctx)
                    pair_items.append((j, rows_p, y_p))
                max_b = 8 if (on_cuda and is_torch_net) else 1
                icl_mode = getattr(net.cfg, "icl_mode", "dense") if is_torch_net else "dense"
                can_pad_ovo = (on_cuda and is_torch_net and fuse_enabled("onepass")
                               and icl_mode in ("hybrid_ha", "dense", "anchor"))
                if can_pad_ovo:
                    pad_max_n = (int(net.icl._effective_anchors(ak_bin))
                                 if icl_mode in ("hybrid_ha", "anchor") else 4096)
                    small_pairs = [it for it in pair_items if len(it[1]) <= pad_max_n]
                    large_pairs = [it for it in pair_items if len(it[1]) > pad_max_n]
                    buckets = [(b, True) for b in MC.bucket_pairs_padded(small_pairs, max_batch=max_b)]
                    buckets += [(b, False) for b in MC.bucket_pairs(
                        large_pairs, pair_rng, max_batch=max_b,
                        ratio=1.0 if self.max_context is None else MC.PAIR_BUCKET_RATIO,
                    )]
                else:
                    buckets = [(b, False) for b in MC.bucket_pairs(
                        pair_items, pair_rng, max_batch=max_b,
                        ratio=1.0 if self.max_context is None else MC.PAIR_BUCKET_RATIO,
                    )]
                active_masks = {}
                for j, plan in pair_plans:
                    _, ci, ck = plan
                    mask = (P_native[:, ci] + P_native[:, ck]) >= MC.PAIR_QUERY_MIN_MASS
                    if mask.any():
                        active_masks[j] = mask
                    else:
                        member_proba[j] = (P_nat_c[:, ci] / (P_nat_c[:, ci] + P_nat_c[:, ck])).astype(np.float32)

                def _build_bucket_inputs(active_bucket, is_padded):
                    lens = [len(item[1]) for item in active_bucket]
                    n_max = max(lens)
                    needs_pad = is_padded and (min(lens) < n_max)
                    if not needs_pad:
                        y_b_t = torch.from_numpy(np.stack([item[2] for item in active_bucket])).long().to(tdev)
                        if X_tr_gpu is not None:
                            row_mat = torch.from_numpy(np.stack([item[1] for item in active_bucket])).long().to(tdev)
                            Xt_fn = lambda b0, b1, rm=row_mat: X_tr_gpu[rm[b0:b1]].contiguous()
                        else:
                            rows_list = [item[1] for item in active_bucket]
                            Xt_fn = lambda b0, b1, rl=rows_list: torch.from_numpy(
                                np.stack([X_tr[r] for r in rl[b0:b1]])
                            ).to(tdev)
                        return Xt_fn, y_b_t, n_max, None
                    B_act = len(active_bucket)
                    y_pad = np.zeros((B_act, n_max), dtype=np.int64)
                    idx_pad = np.zeros((B_act, n_max), dtype=np.int64)
                    for bi, (_, r_arr, y_arr) in enumerate(active_bucket):
                        nb = len(r_arr)
                        y_pad[bi, :nb] = y_arr
                        idx_pad[bi, :nb] = r_arr
                    y_b_t = torch.from_numpy(y_pad).to(tdev)
                    if X_tr_gpu is not None:
                        idx_t = torch.from_numpy(idx_pad).to(tdev)
                        nt_t = torch.tensor(lens, device=tdev, dtype=torch.long)
                        pad_mask = torch.arange(n_max, device=tdev)[None] >= nt_t[:, None]

                        def Xt_fn(b0, b1, it=idx_t, pm=pad_mask):
                            out = X_tr_gpu[it[b0:b1]].contiguous()
                            out.masked_fill_(pm[b0:b1, :, None], float("nan"))
                            return out
                    else:
                        def Xt_fn(b0, b1, ab=active_bucket):
                            arr = np.full((b1 - b0, n_max, m_act), np.nan, dtype=X_tr.dtype)
                            for bi, (_, r_arr, _) in enumerate(ab[b0:b1]):
                                arr[bi, :len(r_arr)] = X_tr[r_arr]
                            return torch.from_numpy(arr).to(tdev)
                    return Xt_fn, y_b_t, n_max, lens

                # Defer GPU->CPU transfer across all OvO buckets so CUDA executes them asynchronously.
                pending_gpu = []
                all_ok = []
                for bucket, is_padded in buckets:
                    active_bucket = [item for item in bucket if item[0] in active_masks]
                    if not active_bucket:
                        continue
                    b_ids = [item[0] for item in active_bucket]
                    union_mask = np.zeros(n_test, dtype=bool)
                    for idx_p in b_ids:
                        union_mask |= active_masks[idx_p]
                    q_rows = None if union_mask.all() else np.flatnonzero(union_mask)
                    Xt_fn, y_b_t, n_b, nt_list = _build_bucket_inputs(active_bucket, is_padded)
                    if on_cuda and is_torch_net:
                        b_probs_gpu, ok_b = _run_binary_batch(
                            Xt_fn, y_b_t, b_ids, n_b, q_rows=q_rows, n_train_list=nt_list, return_gpu=True,
                        )
                        pending_gpu.append((active_bucket, is_padded, b_ids, q_rows, b_probs_gpu, ok_b))
                        if ok_b:
                            all_ok.extend(ok_b)
                    else:
                        b_probs = _run_binary_batch(Xt_fn, y_b_t, b_ids, n_b, q_rows=q_rows, n_train_list=nt_list)
                        pending_gpu.append((active_bucket, is_padded, b_ids, q_rows, b_probs, None))

                # Single sync for all deferred fp16 finiteness checks; re-run only a rare non-finite bucket in fp32.
                if all_ok and not bool(torch.stack(all_ok).all()):
                    for pi, (active_bucket, is_padded, b_ids, q_rows, b_probs_gpu, ok_b) in enumerate(pending_gpu):
                        if ok_b and not bool(torch.stack(ok_b).all()):
                            self._precision_fallback("decomp one-pass")
                            Xt_fn, y_b_t, n_b, nt_list = _build_bucket_inputs(active_bucket, is_padded)
                            old_prec = self.precision_
                            self.precision_ = "fp32"
                            try:
                                with torch.autocast("cuda", enabled=False):
                                    b_probs_fp32 = _run_binary_batch(
                                        Xt_fn, y_b_t, b_ids, n_b, q_rows=q_rows, n_train_list=nt_list,
                                        run_net=self.fit_net_,
                                    )
                            finally:
                                self.precision_ = old_prec
                            pending_gpu[pi] = (active_bucket, is_padded, b_ids, q_rows, b_probs_fp32, None)

                for _, _, b_ids, q_rows, b_probs, _ in pending_gpu:
                    for idx_p, prob_raw in zip(b_ids, b_probs):
                        prob = prob_raw.cpu().numpy() if isinstance(prob_raw, torch.Tensor) else prob_raw
                        mask_p = active_masks[idx_p]
                        if q_rows is None and mask_p.all():
                            member_proba[idx_p] = prob
                        else:
                            _, ci, ck = plans[idx_p]
                            full_p = (P_nat_c[:, ci] / (P_nat_c[:, ci] + P_nat_c[:, ck])).astype(np.float32)
                            if q_rows is None:
                                full_p[mask_p] = prob[mask_p]
                            else:
                                sel = mask_p[q_rows]
                                full_p[q_rows[sel]] = prob[sel]
                            member_proba[idx_p] = full_p
            del X_tr_gpu, X_te_gpu
        return MC.combine(P_native, plans, member_proba).astype(P_native.dtype, copy=False)

    def _one_pass(self, n_test):
        """cache_context=False on CUDA/ROCm: encode and predict together when no piece would be chunked
        (small tables, where kernel launches dominate the time)."""
        X, _, plans = self._uncached_data
        if kind(self.fit_device_) != "cuda" or not fuse_enabled("onepass") or n_test < 1 or n_test > self.chunk_rows:
            return False
        if not hasattr(self.fit_net_, "encode_predict_logits") or getattr(self.fit_net_, "reg", None) is not None:
            return False
        if len(plans[0][0]) < len(X):
            return False  # subsampled contexts route through _predict_uncached_streaming (GPU per-member prep + OOM halving)
        group = self._group(len(plans[0][0]), X.shape[1])
        cells = self._chunk_cells()
        return cells is None or group * (len(plans[0][0]) + n_test) * X.shape[1] <= cells

    def _accumulate_logits(self, acc, logits, row_slice=None):
        """Accumulate member predictions in float64 (geometric mean in log-probability space)."""
        geo = getattr(self, "aggregation", "geometric") == "geometric"
        vals = (torch.log_softmax(logits.float(), -1) if geo else torch.softmax(logits.float(), -1)).cpu().numpy()
        target = acc if row_slice is None else acc[row_slice]
        for v in vals:  # one estimator at a time, in float64
            target += v

    def _finalize_proba(self, acc, n_members):
        if getattr(self, "aggregation", "geometric") == "geometric":
            logp = acc / n_members
            p = np.exp(logp - logp.max(1, keepdims=True))
            return p / p.sum(1, keepdims=True)
        # float32 softmax rows sum to 1 only within ~1e-7, which sklearn's log_loss flags
        return acc / acc.sum(1, keepdims=True)

    def _predict_one_pass(self, X, dec_k_box=None):
        """predict_proba of an uncached fit through LightPFN.encode_predict_logits: the same estimators,
        groups and float64 averaging as _build_members + _predict_encoded, without storing the contexts."""
        Xc, y, plans = self._uncached_data
        n_ctx, m_act = len(plans[0][0]), Xc.shape[1]
        group = self._group(n_ctx, m_act)
        tdev = self._tensor_device()
        view = self._view_obj()
        views = getattr(self, "_member_views", None)
        has_iqr = not view.empty and views is not None and bool(views[:len(plans)].any())
        cperm = self._cat_perm_obj()
        acat = self._active_cat_mask()
        full_rows = n_ctx == len(Xc)
        use_gpu_prep = full_rows and (has_iqr or not cperm.empty or len(plans) >= 1)
        Xc_gpu = _to_gpu(Xc, tdev) if use_gpu_prep else None
        Xc_iqr_gpu = view.transform_gpu(Xc_gpu) if (Xc_gpu is not None and has_iqr) else None
        X_gpu = _to_gpu(X, tdev) if use_gpu_prep else None
        X_iqr_gpu = view.transform_gpu(X_gpu) if (X_gpu is not None and has_iqr) else None
        y_gpu = _to_gpu(y, tdev).long() if use_gpu_prep else None
        Xc_iqr = view.transform_np(Xc) if (not use_gpu_prep and has_iqr) else None
        X_iqr = view.transform_np(X) if (not use_gpu_prep and has_iqr) else None
        need_dec_k0 = (getattr(self, "decomp_", None) is not None and self.decomp_["plans"] is None)
        P = np.zeros((len(X), len(self.classes_)))
        with self._autocast():
            net = self._inference_net()
            raw_stats = iqr_stats = None
            if use_gpu_prep and cperm.empty and fuse_enabled("sharestats") and isinstance(self.fit_net_, LightPFN):
                raw_stats = net.cells.stats(Xc_gpu[None])
                iqr_stats = update_stats_for_view(net.cells, raw_stats, Xc_iqr_gpu, view) if has_iqr else None
            for sl in self._member_slices(plans, group, n_cells=n_ctx * m_act):
                part = plans[sl]
                gviews = np.zeros(len(part), dtype=bool) if views is None else views[sl]
                kw = dict(n_classes=len(self.classes_))
                if use_gpu_prep:
                    feats_t = torch.from_numpy(np.stack([feats for _, feats, _, _ in part])).long().to(tdev)
                    if cperm.empty:
                        if not gviews.any() and raw_stats is not None:
                            Xt = PermutedTable(Xc_gpu, feats_t, device=tdev)
                            Xq = PermutedTable(X_gpu, feats_t, device=tdev)
                            kw["stats"] = dict(raw_stats, perm=feats_t)
                        elif gviews.all() and iqr_stats is not None:
                            Xt = PermutedTable(Xc_iqr_gpu, feats_t, device=tdev)
                            Xq = PermutedTable(X_iqr_gpu, feats_t, device=tdev)
                            kw["stats"] = dict(iqr_stats, perm=feats_t)
                        elif raw_stats is not None and iqr_stats is not None:
                            view_t = torch.from_numpy(gviews.astype(np.int64)).to(tdev)
                            Xt = PermutedTable(torch.stack([Xc_gpu, Xc_iqr_gpu], 0), feats_t, device=tdev, view=view_t)
                            Xq = PermutedTable(torch.stack([X_gpu, X_iqr_gpu], 0), feats_t, device=tdev, view=view_t)
                            kw["stats"] = _merge_view_stats(raw_stats, iqr_stats, feats_t, view_t)
                        elif not gviews.any():
                            Xt = Xc_gpu[:, feats_t].transpose(0, 1).contiguous()
                            Xq = X_gpu[:, feats_t].transpose(0, 1).contiguous()
                        elif gviews.all():
                            Xt = Xc_iqr_gpu[:, feats_t].transpose(0, 1).contiguous()
                            Xq = X_iqr_gpu[:, feats_t].transpose(0, 1).contiguous()
                        else:
                            Xt = torch.stack([(Xc_iqr_gpu if is_iqr else Xc_gpu)[:, feats_t[bi]]
                                              for bi, is_iqr in enumerate(gviews)], 0).contiguous()
                            Xq = torch.stack([(X_iqr_gpu if is_iqr else X_gpu)[:, feats_t[bi]]
                                              for bi, is_iqr in enumerate(gviews)], 0).contiguous()
                    else:
                        Xt = torch.stack([
                            cperm.transform_gpu(Xc_iqr_gpu if is_iqr else Xc_gpu, sl.start + bi)[:, feats_t[bi]]
                            for bi, is_iqr in enumerate(gviews)
                        ], 0).contiguous()
                        Xq = torch.stack([
                            cperm.transform_gpu(X_iqr_gpu if is_iqr else X_gpu, sl.start + bi)[:, feats_t[bi]]
                            for bi, is_iqr in enumerate(gviews)
                        ], 0).contiguous()
                    yt = y_gpu[None].expand(len(part), -1)
                else:
                    Xt = torch.from_numpy(np.stack([
                        cperm.transform_np((Xc_iqr if is_iqr else Xc)[rows], sl.start + bi)[:, feats]
                        for bi, ((rows, feats, _, _), is_iqr) in enumerate(zip(part, gviews))
                    ])).to(tdev)
                    yt = torch.from_numpy(np.stack([y[rows] for rows, _, _, _ in part])).long().to(tdev)
                    Xq = torch.from_numpy(np.stack([
                        cperm.transform_np(X_iqr if is_iqr else X, sl.start + bi)[:, feats]
                        for bi, ((_, feats, _, _), is_iqr) in enumerate(zip(part, gviews))
                    ])).to(tdev)
                st = torch.from_numpy(np.stack([slots for _, _, slots, _ in part])).long().to(tdev)
                kw["slots"] = st
                aseeds = self._anchor_seeds(net, sl)
                if aseeds is not None:
                    kw["anchor_seed"] = aseeds
                ak = self._anchor_k(net)
                if ak is not None:
                    kw["anchor_k"] = ak
                if acat is not None:
                    kw["cat"] = torch.from_numpy(np.stack([acat[feats] for _, feats, _, _ in part])).to(tdev)
                    kw["cat_perm"] = torch.from_numpy(np.stack([order for _, _, _, order in part])).to(tdev)
                want_dk = need_dec_k0 and sl.start == 0
                res = net.encode_predict_logits(Xt, yt, Xq, return_dec_k=want_dk, **kw)
                logits, dk = res if want_dk else (res, None)
                if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                    self._precision_fallback("one-pass group")
                    with torch.autocast("cuda", enabled=False):
                        res = self.fit_net_.encode_predict_logits(Xt, yt, Xq, return_dec_k=want_dk, **kw)
                        logits, dk = res if want_dk else (res, None)
                if want_dk and dk is not None and dec_k_box is not None:
                    dec_k_box.append((dk[0].detach(), y[part[0][0]]))
                self._accumulate_logits(P, logits)
        return self._finalize_proba(P, len(plans))

    def _predict_group_chunks(self, net, feats, gviews, ctx, X, P, X_chunks_gpu=None, X_iqr_chunks_gpu=None,
                              X_iqr=None, sl=None, q_rows=None):
        tdev = self._tensor_device()
        step_rows = self.chunk_rows if q_rows is None else q_rows
        feats_2d = np.atleast_2d(feats)
        feats_t = torch.from_numpy(feats_2d).long().to(tdev) if X_chunks_gpu is not None else None
        cperm = self._cat_perm_obj()
        start = 0 if sl is None else sl.start
        all_raw = not gviews.any()
        all_iqr = bool(gviews.all())
        ctx_view = (ctx.stats.get("view") if isinstance(getattr(ctx, "stats", None), dict) else None)
        can_perm_tbl = (
            X_chunks_gpu is not None and cperm.empty
            and (all_raw or all_iqr or (ctx_view is not None and X_iqr_chunks_gpu is not None))
            and isinstance(net, LightPFN) and isinstance(getattr(ctx, "stats", None), dict)
            and "perm" in ctx.stats
        )
        for idx, i in enumerate(range(0, len(X), step_rows)):
            if X_chunks_gpu is not None:
                if not cperm.empty:
                    Xt = torch.stack([
                        cperm.transform_gpu(X_iqr_chunks_gpu[idx] if is_iqr else X_chunks_gpu[idx], start + bi)[:, feats_t[bi]]
                        for bi, is_iqr in enumerate(gviews)
                    ], 0).contiguous()
                elif can_perm_tbl:
                    if all_raw or all_iqr:
                        base_c = X_iqr_chunks_gpu[idx] if all_iqr else X_chunks_gpu[idx]
                        Xt = PermutedTable(base_c, feats_t, device=tdev)
                    else:
                        base_2 = torch.stack([X_chunks_gpu[idx], X_iqr_chunks_gpu[idx]], 0)
                        Xt = PermutedTable(base_2, feats_t, device=tdev, view=ctx_view)
                elif all_raw:
                    Xt = X_chunks_gpu[idx][:, feats_t].transpose(0, 1).contiguous()
                elif all_iqr:
                    Xt = X_iqr_chunks_gpu[idx][:, feats_t].transpose(0, 1).contiguous()
                else:
                    Xt = torch.stack([(X_iqr_chunks_gpu[idx] if is_iqr else X_chunks_gpu[idx])[:, feats_t[bi]]
                                      for bi, is_iqr in enumerate(gviews)], 0).contiguous()
            else:
                Xt = torch.from_numpy(np.stack([
                    cperm.transform_np((X_iqr if is_iqr else X)[i : i + step_rows], start + bi)[:, f]
                    for bi, (f, is_iqr) in enumerate(zip(feats_2d, gviews))
                ])).to(tdev)
            logits = net.predict_logits(ctx, Xt, self._chunk_cells())
            if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                self._precision_fallback("prediction chunk")
                with torch.autocast("cuda", enabled=False):
                    logits = self.fit_net_.predict_logits(ctx, Xt, self._chunk_cells())
            self._accumulate_logits(P, logits, slice(i, i + step_rows))

    def _query_chunks(self, X, use_gpu, need_iqr, chunk_rows=None):
        """(raw, IQR-view) query blocks on the GPU, or None: resident when all of them fit QUERY_RESIDENT_BYTES."""
        if not use_gpu:
            return None, None
        tdev = self._tensor_device()
        step = self.chunk_rows if chunk_rows is None else chunk_rows
        resident = X.nbytes * (2 if need_iqr else 1) <= QUERY_RESIDENT_BYTES
        raw = _QueryChunks(X, step, tdev, resident)
        iqr = _QueryChunks(X, step, tdev, resident, self._view_obj()) if need_iqr else None
        return raw, iqr

    def _predict_uncached_streaming(self, X, dec_k_box=None):
        """cache_context=False beyond one-pass: encode one estimator group, predict all test chunks,
        and release its context before the next group (1/n_groups peak cache VRAM), with group-halving OOM retry."""
        Xc, y, plans = self._uncached_data
        n_ctx, m_act = len(plans[0][0]), Xc.shape[1]
        group = self._group(n_ctx, m_act)
        view = self._view_obj()
        cperm = self._cat_perm_obj()
        views = getattr(self, "_member_views", None)
        has_iqr = not view.empty and views is not None and bool(views[:len(plans)].any())
        on_cuda = kind(self.fit_device_) == "cuda"
        need_dec_k0 = (getattr(self, "decomp_", None) is not None and self.decomp_["plans"] is None)
        while True:
            P = np.zeros((len(X), len(self.classes_)))
            try:
                with self._autocast():
                    net = self._inference_net()
                    X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(
                        net, Xc, y, plans, group)
                    big = X_gpu is not None and self._big_table(net, Xc, group)
                    q_rows = _gpu_query_rows(len(X), m_act, group, self.chunk_rows, 2048, net,
                                             self.fit_device_, getattr(self, "_oom_query_rows", None))
                    X_chunks_gpu, X_iqr_chunks_gpu = self._query_chunks(X, on_cuda, has_iqr, chunk_rows=q_rows)
                    X_iqr = view.transform_np(X) if (X_chunks_gpu is None and has_iqr) else None
                    for sl in self._member_slices(plans, group, n_cells=n_ctx * m_act):
                        part = plans[sl]
                        gviews = np.zeros(len(part), dtype=bool) if views is None else views[sl]
                        if big and gviews.any() and X_iqr_gpu is None:
                            X_iqr_gpu, iqr_stats = self._iqr_table(net, X_gpu, raw_stats)
                            X_gpu, raw_stats = X_iqr_gpu, None
                        feats, ctx = self._encode_group(
                            net, part, gviews, Xc, y, X_gpu, X_iqr_gpu, y_gpu, raw_stats, iqr_stats, X_iqr_np, sl=sl)
                        if need_dec_k0 and sl.start == 0 and dec_k_box is not None:
                            dec_k_box.append((ctx.dec_k[0].detach(), y[part[0][0]]))
                        self._predict_group_chunks(net, feats, gviews, ctx, X, P, X_chunks_gpu, X_iqr_chunks_gpu,
                                                   X_iqr, sl=sl, q_rows=q_rows)
                        del ctx
                return self._finalize_proba(P, len(plans))
            except RuntimeError as exc:
                if not (on_cuda and _is_oom(exc) and group > 1):
                    raise
            group = max(1, group // 2)
            gc.collect()
            torch.cuda.empty_cache()

    def _predict_encoded(self, X):
        with self._autocast():
            return self._predict_encoded_impl(X)

    def _group_views_list(self):
        gv = getattr(self, "_group_views_", None)
        if gv and len(gv) == len(self.members_):
            return gv
        return [np.zeros(len(np.atleast_2d(feats)), dtype=bool) for feats, _ in self.members_]

    def _group_slices_list(self):
        gs = getattr(self, "_group_slices_", None)
        if gs and len(gs) == len(self.members_):
            return gs
        out, cur = [], 0
        for feats, _ in self.members_:
            k = len(np.atleast_2d(feats))
            out.append(slice(cur, cur + k))
            cur += k
        return out

    def _predict_encoded_impl(self, X):
        net = self._inference_net()
        view = self._view_obj()
        gviews_list = self._group_views_list()
        gslices_list = self._group_slices_list()
        need_iqr = any(bool(g.any()) for g in gviews_list)
        P = np.zeros((len(X), len(self.classes_)))
        on_cuda = kind(self.fit_device_) == "cuda"
        tdev = self._tensor_device()
        B_max = max((len(np.atleast_2d(feats)) for feats, _ in self.members_), default=1)
        q_rows = _gpu_query_rows(len(X), X.shape[1], B_max, self.chunk_rows, 2048, net,
                                 self.fit_device_, getattr(self, "_oom_query_rows", None))
        X_chunks_gpu, X_iqr_chunks_gpu = self._query_chunks(X, on_cuda, need_iqr, chunk_rows=q_rows)
        X_iqr = view.transform_np(X) if (X_chunks_gpu is None and need_iqr) else None
        n_members = 0
        memo = {}
        for (feats, ctx), gviews, sl in zip(self.members_, gviews_list, gslices_list):
            n_members += len(np.atleast_2d(feats))
            if on_cuda and ctx.dec_k.device.type == "cpu":  # offloaded by the fit
                shared = {id(t) for t in ctx.stats.values()}
                memo = {k: v for k, v in memo.items() if k in shared}  # the statistics of the previous estimator
                srt = ctx.stats.get("sorted")
                keep_srt_cpu = (isinstance(srt, torch.Tensor) and srt.device.type == "cpu"
                                and srt.numel() * srt.element_size() > int(0.40 * cuda_spare_bytes(tdev)))
                if keep_srt_cpu:
                    memo[id(srt)] = (srt, srt)  # keep sorted table on CPU only when VRAM is tight
                ctx = _to_device(ctx, tdev, memo=memo)
            self._predict_group_chunks(net, feats, gviews, ctx, X, P, X_chunks_gpu, X_iqr_chunks_gpu,
                                       X_iqr, sl=sl, q_rows=q_rows)
        return self._finalize_proba(P, n_members)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(1)]

    @torch.inference_mode()  # the network and contexts were built in inference mode
    def to(self, device):
        """Move a fitted classifier (network and encoded training contexts) to a PyTorch device, "cpu" or
        "cuda[:i]", and return it. The constructor's device parameter is unchanged; the next fit
        resolves it again. A classifier on the Vulkan backend cannot be moved: refit it instead."""
        check_is_fitted(self)
        requested = str(device).strip().lower()
        if kind(self.device_) == "vulkan" or kind(requested) == "vulkan":
            raise ValueError("Vulkan contexts live in GPU buffers; refit with the device you need.")
        if kind(requested) not in ("cpu", "cuda"):
            raise ValueError("to() supports only 'cpu' or 'cuda[:i]'.")
        device = resolve_device(requested)
        self._clear_fp16_net()
        if getattr(self, "hier_", None) is not None:
            # the network moves once (a private copy when shared); the nodes move only their contexts and are
            # re-attached to the parent's moved network. Nodes rebuilt inside predict follow device_.
            same = self.net_ is self.model_
            self.model_ = owned_for_move(self.model_).to(device)
            self.net_ = self.model_ if same else owned_for_move(self.net_).to(device)
            self.device_ = self.fit_device_ = device
            self.fit_net_ = self.net_
            for clf in self._hier_estimators():
                clf._move_contexts(device)
                self._attach_backend(clf)
                clf.fit_device_, clf.fit_net_ = device, self.net_
            if kind(device) == "cpu":
                self.precision_ = "fp32"
            self._backend_key = None
            return self
        # a network shared with other estimators (shared_inference_nets) is copied, never moved in place
        same = self.net_ is self.model_
        self.model_ = owned_for_move(self.model_).to(device)
        self.net_ = self.model_ if same else owned_for_move(self.net_).to(device)
        self._move_contexts(device)
        self.device_ = self.fit_device_ = device
        self.fit_net_ = self.net_
        self._backend_key = None
        return self

    def _move_contexts(self, device):
        """Encoded contexts to device (float32 on the CPU, whose path has no fp16)."""
        self.members_ = [(feats, _to_device(ctx, device, float32=kind(device) == "cpu" and self.precision_ == "fp16"))
                         for feats, ctx in self.members_]
        if kind(device) == "cpu":
            self.precision_ = "fp32"


def _as_torch_array(arr):
    """Ensure arr is writeable with non-negative strides (copies read-only or reversed views, including 1-row)."""
    if not arr.flags.writeable or any(s < 0 for s in arr.strides):
        return np.array(arr, order="C", copy=True)
    return arr


def _to_gpu(arr, device):
    return torch.from_numpy(_as_torch_array(arr)).to(device)


def _to_device(obj, device, float32=False, memo=None):
    """memo (optional dict): tensors already moved, {id: (source, copy)}, so that tensors shared by several objects
    are copied once."""
    if isinstance(obj, torch.Tensor):
        if memo is not None and id(obj) in memo:
            return memo[id(obj)][1]
        out = obj.to(device=device, dtype=torch.float32 if float32 and obj.is_floating_point() else obj.dtype)
        if memo is not None:
            memo[id(obj)] = (obj, out)
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{f.name: _to_device(getattr(obj, f.name), device, float32, memo)
                                           for f in dataclasses.fields(obj) if f.init})
    if isinstance(obj, dict):
        return {k: _to_device(v, device, float32, memo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device, float32, memo) for v in obj)
    return obj


def _fast_fp16(device):
    """auto uses fp16 only where tensor cores / packed fp16 make it fast: NVIDIA compute capability 7.0+
    (and the P100, 6.0) or any ROCm GPU (gfx9+, all with packed fp16). Explicit precision="fp16" skips this."""
    if torch.version.hip is not None:
        return True
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    return major >= 7 or (major, minor) == (6, 0)


def _floating_tensors(obj, path=()):
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        yield path, obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _floating_tensors(getattr(obj, f.name), path + (f.name,))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _floating_tensors(value, path + (key,))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _floating_tensors(value, path + (i,))


def _context_isfinite(ctx):
    checks = []
    cpu_ok = True
    activations = {}
    for path, tensor in _floating_tensors(ctx):
        # These two metadata arrays deliberately use +inf for missing values/padding.
        # Neither is an activation produced by autocast.
        if path == ("stats", "sorted"):
            pos = torch.arange(tensor.shape[-1], device=tensor.device)
            cnt = ctx.stats["cnt"].to(tensor.device)
            step = max(1, (1 << 26) // max(1, tensor.shape[-1]))  # columns at a time: the masks of a big table add up
            for j in range(0, tensor.shape[-2], step):
                part = tensor[..., j : j + step, :]
                padding = pos >= cnt[..., j : j + step, None]
                ok = (torch.isfinite(part) | (padding & torch.isposinf(part))).all()
                if ok.device.type == "cpu":
                    cpu_ok = cpu_ok and bool(ok)
                else:
                    checks.append(ok)
            continue
        elif path == ("extra", "cat_table", "keys"):
            valid = torch.isfinite(tensor) | torch.isposinf(tensor)
        elif tensor.device.type == "cuda":
            if tensor.numel():
                activations.setdefault((tensor.device, tensor.dtype), []).append(tensor)
            continue
        else:
            valid = torch.isfinite(tensor)
        ok = valid.all()
        if ok.device.type == "cpu":
            cpu_ok = cpu_ok and bool(ok)
        else:
            checks.append(ok)
    if not cpu_ok:
        return False
    if activations:
        # The infinity norm is finite exactly when every activation is finite.
        # Multi-tensor reductions avoid three kernel launches per cache tensor;
        # float64 regression target units keep their dtype throughout the check.
        norms = [norm for group in activations.values() for norm in torch._foreach_norm(group, float("inf"))]
        checks.append(torch.isfinite(torch.stack(norms)).all())
    # Only the final boolean crosses to the host, once per estimator group.
    return bool(torch.stack(checks).all()) if checks else True


def resolve_device_was_auto(device):
    return device is None or str(device).strip().lower() == "auto"
