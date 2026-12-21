"""Quantile regression with cached context and range-checked mixed precision.

Members combine feature permutations, distinct categorical ordered-statistics permutations and symmetric
target views: cycling (y, log(y), -y, -log(y)) for positive targets with sample skewness >= log_skew,
otherwise (y, -y). Member quantile curves are mapped back to original target units and averaged.
Decoder moments use float32 and target units float64; CPU and Vulkan inference use float32.
On Vulkan, category statistics, target normalization and quantile head readout run on the host;
cell embeddings, categorical-statistics projections, column/row stages, ICL and decoder attention run on the GPU.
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
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_consistent_length, check_is_fitted, column_or_1d

from .device import kind, resolve_device
from .model._triton_ops import _is_oom
from .model.layers import cuda_spare_bytes, fuse_enabled
from .model.lightpfn import LightPFN, PermutedTable
from .model.regression import TAUS
from .precision import owned_for_move, shared_fp16_view, shared_inference_nets, source_state
from .views import (MAX_FEATURES, _EMPTY_CAT_PERM, _EMPTY_VIEW, active_columns, fit_cat_permuter, fit_iqr4s,
                            top_columns, quantile_stratified_subsamples, update_stats_for_cols, update_stats_for_view,
                            validate_feature_views)
from .sklearn import (
    BIG_TABLE_CELLS,
    CPU_BATCH_CELLS,
    CPU_CHUNK_CELLS_PER_THREAD,
    FP16_MIN_CELLS,
    GPU_BATCH_CELLS,
    GPU_BATCH_ROWS,
    GPU_CHUNK_CELLS,
    _apply_array_origins,
    _as_torch_array,
    _auto_gpu_max_context,
    _context_isfinite,
    _merge_view_stats,
    _dynamic_gpu_group,
    _gpu_query_rows,
    _encode_frame,
    _inf_to_nan,
    _fast_fp16,
    _fit_array_origins,
    _fit_categories,
    _fit_origins,
    _is_frame,
    _numeric_array,
    _to_device,
    _to_gpu,
    auto_categorical,
    call_copy,
    resolve_device_was_auto,
    retry_smaller_context,
    retry_smaller_queries,
)

CPU_REG_MAX_CONTEXT = 50000


def _fp32_cache(obj):
    """Promote autocast caches for retries, preserving float64 target mean/scale exactly."""
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.dtype in (torch.float16, torch.bfloat16) else obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{f.name: _fp32_cache(getattr(obj, f.name))
                                           for f in dataclasses.fields(obj) if f.init})
    if isinstance(obj, dict):
        return {k: _fp32_cache(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_fp32_cache(v) for v in obj)
    return obj


def load_regression_model(path, device="cpu"):
    """The EMA weights of a training checkpoint, or a weights file, with the quantiles head; None otherwise
    (a v2 checkpoint, or a model without the head)."""
    from .checkpoint import load_model

    ck = torch.load(path, map_location="cpu", weights_only=True) if str(path).endswith(".pt") else None
    if ck is not None and "unique_blocks" in ck.get("config", {}):
        return None
    model = load_model(path, device)
    return model if model.reg is not None else None


def _reduce_member_means_gpu(q_norm, y_mean, y_scale, modes, y_range):
    """Exact trapezoidal mean reduction of unsorted (B, M, 999) normalized quantiles on GPU.

    Since 0.001*q[0] + trapz(q, dx=0.001) + 0.001*q[-1] == 0.001*(sum(q) + 0.5*(min(q) + max(q)))
    is linear across members and invariant to permutation (also after monotone flip / clip(exp(.))),
    this matches predict_quantiles() + trapezoid to machine precision without sorting or copying
    (B, M, 999) float64 to the host. Returns (M,) float64 sum across members in this group.
    """
    M = q_norm.shape[1]
    dev = q_norm.device
    lin_idx, lin_sign = [], []
    log_idx, log_sign = [], []
    for i, mode in enumerate(modes):
        if mode == "id":
            lin_idx.append(i); lin_sign.append(1.0)
        elif mode == "flip":
            lin_idx.append(i); lin_sign.append(-1.0)
        elif mode == "log":
            log_idx.append(i); log_sign.append(1.0)
        else:
            log_idx.append(i); log_sign.append(-1.0)
    with torch.autocast(dev.type, enabled=False):
        acc = torch.zeros(M, device=dev, dtype=torch.float64)
        if lin_idx:
            idx = torch.tensor(lin_idx, device=dev, dtype=torch.long)
            sgn = torch.tensor(lin_sign, device=dev, dtype=torch.float64)[:, None]
            qs = q_norm.index_select(0, idx)
            m_norm = 0.001 * (qs.sum(-1, dtype=torch.float64) + 0.5 * (qs.amin(-1).double() + qs.amax(-1).double()))
            ym = y_mean.index_select(0, idx)[:, None]
            ys = y_scale.index_select(0, idx)[:, None]
            acc = acc + ((ym + ys * m_norm) * sgn).sum(0)
        if log_idx:
            lo, hi = y_range
            span = hi - lo
            clip_lo, clip_hi = max(lo - span, 0.0), hi + span
            idx = torch.tensor(log_idx, device=dev, dtype=torch.long)
            sgn = torch.tensor(log_sign, device=dev, dtype=torch.float64)[:, None, None]
            qs = q_norm.index_select(0, idx).double()
            ym = y_mean.index_select(0, idx)[:, None, None]
            ys = y_scale.index_select(0, idx)[:, None, None]
            v = (ym + ys * qs) * sgn
            ev = torch.exp(v.clamp(-700.0, 700.0)).clamp(clip_lo, clip_hi)
            m_log = 0.001 * (ev.sum(-1) + 0.5 * (ev.amin(-1) + ev.amax(-1)))
            acc = acc + m_log.sum(0)
    return acc.cpu().numpy()


def _invert_accumulate_gpu(q_group, modes, y_range, acc=None):
    """Invert (B, M, 999) float64 quantiles to target units on GPU and accumulate into (M, 999) float64."""
    dev = q_group.device
    lo, hi = y_range
    span = hi - lo
    clip_lo, clip_hi = max(lo - span, 0.0), hi + span
    with torch.autocast(dev.type, enabled=False):
        for i, mode in enumerate(modes):
            qi = q_group[i]
            if mode == "id":
                v = qi
            elif mode == "flip":
                v = -qi.flip(-1)
            elif mode == "log":
                v = torch.exp(qi.clamp(-700.0, 700.0)).clamp(clip_lo, clip_hi)
            else:
                v = torch.exp((-qi.flip(-1)).clamp(-700.0, 700.0)).clamp(clip_lo, clip_hi)
            if acc is None:
                acc = v.clone()
            else:
                acc.add_(v)
    return acc


def _finalize_quantiles_gpu(acc, n_members, clip_zero=False):
    with torch.autocast(acc.device.type, enabled=False):
        acc.div_(float(n_members))
        q = torch.sort(acc, dim=1).values
        if clip_zero:
            q.clamp_min_(0.0)
    return q


def _trapezoid_mean_gpu(q):
    """Exact GPU equivalent of .001*q[:,0] + np.trapezoid(q, dx=.001, axis=1) + .001*q[:,-1]."""
    with torch.autocast(q.device.type, enabled=False):
        return (0.001 * (q.sum(-1) + 0.5 * (q[:, 0] + q[:, -1]))).cpu().numpy()


class V15Regressor:
    def __init__(self, model, device="cpu", max_context=50000, seed=0, query_rows=4096, chunk_cells="auto",
                 n_estimators=4, precision="auto", log_skew=1.0, cache_context=True, batch_cells="auto",
                 feature_views="auto", icl_anchors="auto", oom_retry=False, max_features=None):
        if max_features is not None and (isinstance(max_features, bool) or not isinstance(max_features, Integral)
                                         or max_features < 1):
            raise ValueError("max_features must be None or a positive integer")
        self.max_features = max_features
        if getattr(model, "reg", None) is None or (
                max_context not in (None, "auto")
                and (isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1)):
            raise ValueError('a model with the quantiles head and max_context ("auto", None, or positive int) are required')
        if not isinstance(query_rows, int) or query_rows < 1:
            raise ValueError("query_rows must be a positive integer")
        if not (chunk_cells is None or isinstance(chunk_cells, str) and chunk_cells == "auto"
                or isinstance(chunk_cells, int) and not isinstance(chunk_cells, bool) and chunk_cells > 0):
            raise ValueError('chunk_cells must be "auto", a positive integer or None')
        if not (isinstance(batch_cells, str) and batch_cells == "auto"
                or isinstance(batch_cells, Integral) and not isinstance(batch_cells, bool) and batch_cells >= 0):
            raise ValueError('batch_cells must be "auto" or an integer >= 0')
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if log_skew is not None and (isinstance(log_skew, bool) or not isinstance(log_skew, (int, float))
                                     or np.isnan(log_skew)):
            raise ValueError("log_skew must be a number or None")
        if not isinstance(cache_context, bool):
            raise ValueError("cache_context must be a boolean")
        if icl_anchors not in ("auto", "fixed") and (
                isinstance(icl_anchors, bool) or not isinstance(icl_anchors, Integral)
                or icl_anchors < 2):
            raise ValueError('icl_anchors must be "auto", "fixed", or an integer >= 2.')
        self.feature_views = validate_feature_views(feature_views)
        self.icl_anchors = icl_anchors
        self.cache_context = cache_context
        self.oom_retry = oom_retry
        self.log_skew = log_skew
        self.n_estimators = int(n_estimators)
        self.precision = precision
        self.model = model
        self.device = torch.device(device) if isinstance(device, torch.device) or (
            isinstance(device, str) and kind(device.strip().lower()) in ("cpu", "cuda", "mps")) else device
        self.max_context, self.seed, self.query_rows = max_context, seed, query_rows
        self.chunk_cells, self.batch_cells = chunk_cells, batch_cells

    def _tensor_device(self):
        dev = getattr(self, "fit_device_", self.device)
        return torch.device("cpu" if dev is None or kind(str(dev).strip().lower()) in ("vulkan", "auto") else dev)

    def _autocast(self):
        if self.precision_ == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        # Preserve the old CPU wrapper's disabled-autocast semantics even inside a caller's AMP scope.
        tdev = self._tensor_device().type
        return (torch.autocast(tdev, enabled=False)
                if torch.is_autocast_enabled(tdev) else nullcontext())

    def _inference_net(self):
        if kind(getattr(self, "fit_device_", self.device)) == "vulkan":
            return self._vk_net
        if self.precision_ != "fp16" or not fuse_enabled("halfw"):
            return self.model
        if not hasattr(self, "_fp16_net"):
            self._fp16_net = shared_fp16_view(self.model)
        return self._fp16_net

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_fp16_net", None)
        state.pop("_vk_net", None)
        state.pop("_vk_key", None)
        return state

    def _precision_fallback(self, block):
        self.n_precision_fallbacks_ += 1
        logging.getLogger("lightpfn").debug("Non-finite fp16 %s; retrying in fp32", block)

    def _chunk_cells(self):
        """Same frontend budget as LightPFNClassifier; None disables chunking."""
        if self.chunk_cells != "auto":
            return self.chunk_cells
        dev = getattr(self, "fit_device_", None) or self.device
        return CPU_CHUNK_CELLS_PER_THREAD * torch.get_num_threads() if kind(str(dev).strip().lower()) == "cpu" else GPU_CHUNK_CELLS

    def _group(self, n, m, n_members=None):
        """Members encoded together as one batch, scaling dynamically with spare VRAM on CUDA/ROCm."""
        total = self._members if n_members is None else int(n_members)
        dev = getattr(self, "fit_device_", None) or self.device
        dev_kind = kind(str(dev).strip().lower())
        if dev_kind == "cuda":
            return _dynamic_gpu_group(n, m, total, self.model, self._tensor_device(), self.batch_cells)
        is_cpu = dev_kind == "cpu"
        bc = (CPU_BATCH_CELLS if is_cpu else GPU_BATCH_CELLS) if self.batch_cells == "auto" else self.batch_cells
        g = bc // max(1, n * m)
        if self.batch_cells == "auto" and not is_cpu:
            g = min(g, GPU_BATCH_ROWS // max(1, n))
        g = max(1, min(total, g))
        if dev_kind == "vulkan":
            g = max(1, min(g, self._vk_net.train_capacity(n, m)))
        return g

    def _eff_query_rows(self, n_q, m, B):
        return _gpu_query_rows(
            n_q, m, B, self.query_rows, 4096, self.model,
            getattr(self, "fit_device_", None) or self.device,
            getattr(self, "_oom_query_rows", None),
        )

    def _validate_x(self, X):
        origins = getattr(self, "column_origins_", None)
        if _is_frame(X) and self._frame_columns is not None and not self._frame_columns.equals(X.columns):
            raise ValueError("The feature names must match those passed during fit, in the same order.")
        with np.errstate(over="ignore"):  # values beyond float32 become infinite, then missing
            if not _is_frame(X) and origins is not None:
                X = _apply_array_origins(X, _numeric_array(X), origins)
            if _is_frame(X):
                X = _encode_frame(X, self.categories_, origins).to_numpy(dtype=np.float32, copy=True)
            X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != getattr(self, "_in_width_", len(self.cat_)) or not len(X):
            raise ValueError("invalid regression X: a non-empty 2-D array of the fitted width")
        X = _inf_to_nan(X)  # an infinite cell is a missing one
        cols = getattr(self, "_active_cols_", None)
        # the only place query columns are selected: every encoded-table path starts here
        return X if cols is None else np.ascontiguousarray(X[:, cols])

    def _use_cpu(self, msg):
        if not resolve_device_was_auto(self.device):
            raise MemoryError(msg)
        warnings.warn(msg + ": running this fit on the CPU", RuntimeWarning, stacklevel=2)
        self.fit_device_ = "cpu"
        self.model = self.model.cpu()

    def _cat_perms(self, n):
        """Deterministic per-member row permutations for ordered categorical statistics (zero O(n) pickle state)."""
        if not self.cat_.any():
            return None
        cp_rng = np.random.default_rng(self._cat_perm_seed)
        return np.stack([cp_rng.permutation(n) for _ in range(self._members)])

    @torch.no_grad()
    def fit(self, X, y, cat=None):
        """cat: None, "auto" or (m,) bool, the categorical columns used by the adapter.
        DataFrame categories are encoded with the fit-time levels; unseen levels become NaN."""
        if self.precision not in ("auto", "fp32", "fp16"):
            raise ValueError('precision must be "auto", "fp32" or "fp16".')
        self.device_ = self.fit_device_ = (
            "cpu" if (isinstance(self.device, torch.device) and self.device.type == "cpu")
            else resolve_device(self.device)
        )
        if self.precision == "fp16" and kind(self.device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        if isinstance(cat, str):
            if cat != "auto":
                raise ValueError('cat must be None, "auto" or a boolean mask')
            cat = auto_categorical(X) if self.model.cfg.cat_adapter else None
        self.categories_ = {}
        self._frame_columns = X.columns.copy() if _is_frame(X) else None
        self.column_origins_ = {}
        with np.errstate(over="ignore"):  # values beyond float32 become infinite, then missing
            if _is_frame(X):
                self.categories_ = _fit_categories(X)
                self.column_origins_ = _fit_origins(X)
                X = _encode_frame(X, self.categories_, self.column_origins_).to_numpy(dtype=np.float32, copy=True)
            else:
                A = _numeric_array(X)
                self.column_origins_ = _fit_array_origins(A)
                X = _apply_array_origins(X, A, self.column_origins_)
            X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] < 1 or y.shape != (len(X),) or not len(y) or not np.isfinite(y).all():
            raise ValueError("finite regression targets must match X")
        X = _inf_to_nan(X)  # an infinite cell is a missing one
        self.cat_ = np.zeros(X.shape[1], bool) if cat is None else np.asarray(cat, bool)
        if self.cat_.shape != (X.shape[1],):
            raise ValueError("invalid categorical mask")
        # column budget (max_features): drop constant/all-NaN columns before the train-only univariate
        # chance-corrected screen so constant low-index columns never crowd out informative columns;
        # max_features=None preserves every input column unchanged.
        self._in_width_ = X.shape[1]
        if getattr(self, "max_features", None) is not None:
            active = active_columns(X)
            top = top_columns(X, y, int(self.max_features), regression=True, cat=self.cat_, cols=active)
            self._active_cols_ = top if top is not None else active
        else:
            self._active_cols_ = None
        if self._active_cols_ is not None:
            X = np.ascontiguousarray(X[:, self._active_cols_])
            self.cat_ = self.cat_[self._active_cols_]
        # Resolve max_context="auto" on the post-filter active width so constant columns do not shrink the budget.
        if self.max_context == "auto":
            self.max_context = (_auto_gpu_max_context(len(y), X.shape[1], self.n_estimators, device=self.device_)
                                if kind(self.device_) == "cuda" else CPU_REG_MAX_CONTEXT)
        # Adjusted Fisher-Pearson sample skewness, as pandas.Series.skew(), on the full training target.
        centered = y - y.mean()
        m2 = np.mean(centered ** 2)
        skew = (np.sqrt(len(y) * (len(y) - 1)) / (len(y) - 2) * np.mean(centered ** 3) / m2**1.5
                if len(y) >= 3 and m2 > 0 else 0.0)
        self.skew_ = float(skew)
        self.y_range_ = (float(y.min()), float(y.max()))
        self._clip_zero_ = bool(y.min() == 0.0 and float((y == 0.0).mean()) >= 0.005)
        use_log = self.log_skew is not None and y.min() > 0 and skew >= self.log_skew
        self._use_log_ = use_log
        self.n_precision_fallbacks_ = 0

        eff_max_ctx = len(y) if self.max_context is None else self.max_context

        def attempt(rows):
            if rows is not None:
                self.max_context = rows
            self._plan(X, y)

        retry_smaller_context(attempt, self._release_context, min(len(y), eff_max_ctx), self._oom_retry_enabled())
        return self

    def _oom_retry_enabled(self):
        return getattr(self, "oom_retry", False) and kind(self.device_) == "cuda"

    def _release_context(self):
        self.members_ = []
        self._group_views_ = []
        self._group_slices_ = []
        self._host_memo = {}
        self.__dict__.pop("ctx_", None)

    def _query_retry_enabled(self):
        """Smaller query blocks after an out-of-memory in a prediction from cached contexts, on CUDA/ROCm."""
        return kind(str(getattr(self, "fit_device_", self.device))) == "cuda"

    def _with_context_retry(self, compute):
        """compute(engine). An uncached fit builds its context inside it, on a copy private to the call, and may
        redo the plans with fewer rows."""
        if getattr(self, "_uncached_data", None) is None:
            return retry_smaller_queries(self, "query_rows", compute, self._query_retry_enabled())
        worker, y_fit = call_copy(self), getattr(self, "_uncached_y", None)
        X_fit = worker._uncached_data[0]
        fallbacks, replanned = worker.n_precision_fallbacks_, []

        def attempt(rows):
            if rows is not None:
                replanned.append(rows)
                worker.max_context = rows
                worker._plan(X_fit, y_fit)
            return retry_smaller_queries(worker, "query_rows", compute, worker._query_retry_enabled())

        out = retry_smaller_context(attempt, worker._release_context, worker._n_ctx(X_fit),
                                    y_fit is not None and self._oom_retry_enabled())
        self.n_precision_fallbacks_ += worker.n_precision_fallbacks_ - fallbacks
        if replanned:  # keep the smaller context that worked
            self.max_context = replanned[-1]
            self._plan(X_fit, y_fit)
        return out

    def _plan(self, X, y):
        """Draw the members for at most max_context rows, then encode them (cache_context=True) or keep the inputs."""
        rng = np.random.default_rng(self.seed)
        self._members = int(self.n_estimators)
        use_log = self._use_log_
        eff_max_ctx = len(y) if self.max_context is None else self.max_context
        if len(y) > eff_max_ctx:
            raw_sets = quantile_stratified_subsamples(rng, y, eff_max_ctx, self._members)
            # Keep full X/y when uncached + OOM retry enabled so a context-shrinking retry replans from full data.
            if not getattr(self, "cache_context", True) and self._oom_retry_enabled():
                X_fit, y_fit = X, y
                self._row_sets = raw_sets
            else:
                union = np.unique(np.concatenate(raw_sets))
                X_fit, y_fit = X[union], y[union]
                self._row_sets = [np.searchsorted(union, rs) for rs in raw_sets]
            n_ctx = int(len(raw_sets[0]))
        else:
            X_fit, y_fit = X, y
            self._row_sets = None
            n_ctx = len(y)
        self.__dict__.pop("_fp16_net", None)
        self.__dict__.pop("ctx_", None)
        self.members_ = []
        self._uncached_data = None
        self._uncached_y = None
        self.model.eval()
        self.second_ = None if self.n_estimators == 1 else ("log" if use_log else "flip")
        cycle = ("id", "log", "flip", "nlog") if use_log else ("id", "flip")
        self.transforms_ = tuple(cycle[e % len(cycle)] for e in range(self.n_estimators))
        m = X_fit.shape[1]
        self._feats = np.stack([np.arange(m, dtype=np.int64) if e == 0 else rng.permutation(m)
                                for e in range(self._members)])
        self._cat_perm_seed = int(rng.integers(0, 2**63 - 1)) if self.cat_.any() else None
        self._cat_perm_ = fit_cat_permuter(X_fit, self.cat_, self._members, rng)
        use_views = getattr(self, "feature_views", "auto") == "auto" and self._members >= 2 and fuse_enabled("views")
        if use_views:
            X_view_fit = X_fit if self._row_sets is None else X_fit[self._row_sets[self._members // 2]]
            self._iqr4s = fit_iqr4s(X_view_fit, self.cat_)
        else:
            self._iqr4s = _EMPTY_VIEW
        split = self._members // 2
        self._member_views = np.array([False] * split + [not self._iqr4s.empty] * (self._members - split), dtype=bool)
        self._group_views_ = []
        self._group_slices_ = []
        if kind(self.device_) == "vulkan":
            from .device import DEVICE_ENV
            from .vulkan import VulkanLightPFN

            index = self.device_.partition(":")[2]
            if getattr(self, "_vk_key", None) != (id(self.model), self.device_):
                try:
                    self._vk_net = VulkanLightPFN(self.model, adapter=int(index) if index else None)
                    self._vk_key = (id(self.model), self.device_)
                except NotImplementedError as exc:
                    if not resolve_device_was_auto(self.device) or os.environ.get(DEVICE_ENV, "").strip():
                        raise
                    warnings.warn(f"{exc}: falling back to CPU", RuntimeWarning, stacklevel=2)
                    self.device_ = self.fit_device_ = "cpu"
                    self.model = self.model.cpu()
            if kind(self.fit_device_) == "vulkan" and self._vk_net.train_capacity(n_ctx, m) < 1:
                self._use_cpu(f"{n_ctx} x {m} training cells exceed a Vulkan "
                              "cache/scratch buffer limit; lower max_context or use device='cpu'")
        self.precision_ = "fp16" if kind(self.fit_device_) == "cuda" and (
            self.precision == "fp16" or self.precision == "auto" and _fast_fp16(self.fit_device_) and
            n_ctx * m >= FP16_MIN_CELLS) else "fp32"
        log_y = np.log(y_fit) if use_log else None
        tmap = {"id": y_fit, "flip": -y_fit, "log": log_y, "nlog": None if log_y is None else -log_y}
        if self._row_sets is None:
            ys = np.stack([tmap[mode] for mode in self.transforms_])
        else:
            ys = np.stack([tmap[mode][self._row_sets[e]] for e, mode in enumerate(self.transforms_)])
        if not getattr(self, "cache_context", True):
            # Fold models need the context only once: keep flat NumPy inputs, encode in predict (_uncached_blocks).
            self._uncached_data = (X_fit.copy(), ys)
            if self._oom_retry_enabled():
                self._uncached_y = y_fit.copy()  # the targets, to redo the plans after an out-of-memory
            return
        self._build_members(X_fit, ys)

    def _view_obj(self):
        v = getattr(self, "_iqr4s", None)
        return _EMPTY_VIEW if v is None else v

    def _cat_perm_obj(self):
        p = getattr(self, "_cat_perm_", None)
        return _EMPTY_CAT_PERM if p is None else p

    def _n_ctx(self, X):
        rs = getattr(self, "_row_sets", None)
        return len(X) if rs is None else len(rs[0])

    def _anchor_k(self, net, n):
        """Effective ICL anchor count K for subquadratic anchor models, or None for default/dense."""
        if not (isinstance(net, LightPFN)
                and getattr(net.cfg, "icl_mode", "dense") in ("anchor", "hybrid_ha", "head_hybrid")):
            return None
        mode = getattr(self, "icl_anchors", "auto")
        base_k = int(net.cfg.icl_n_latents)
        if mode == "fixed":
            return base_k
        if mode != "auto":
            return int(mode)
        if os.environ.get("LIGHTPFN_ICL_ANCHORS"):
            return None
        if kind(self.fit_device_) != "cuda":
            return None
        return max(base_k, 4096) if n > 2048 else base_k

    def _finalize_quantiles(self, acc):
        q = np.sort(acc / self._members, axis=1)
        if getattr(self, "_clip_zero_", False):
            q = np.maximum(q, 0.0)
        return q

    def _group_slices(self, group, n_cells=0):
        """Keep raw/iqr4s together in one 2-view GPU batch whenever all members fit in one group."""
        views = getattr(self, "_member_views", None)
        has_views = views is not None and bool(views.any())
        split_views = has_views and (
            group < self._members
            or (kind(str(getattr(self, "fit_device_", self.device))) == "cuda" and n_cells >= BIG_TABLE_CELLS)
        )
        if not split_views:
            return [slice(g, min(g + group, self._members)) for g in range(0, self._members, group)]
        split = int(np.flatnonzero(views)[0])
        out = [slice(g, min(g + group, split)) for g in range(0, split, group)]
        out.extend(slice(g, min(g + group, self._members)) for g in range(split, self._members, group))
        return out

    def _big_table(self, net, X, group):
        return (X.size >= BIG_TABLE_CELLS and group == 1 and not self.cat_.any() and fuse_enabled("bigtable")
                and fuse_enabled("sharestats") and isinstance(net, LightPFN))

    def _icl_bytes(self, net, n):
        return 6 * n * net.cfg.icl_dim + (4 << 30)

    def _offload_contexts(self, keep, shared_ids=None):
        memo = dict(getattr(self, "_host_memo", {})) if shared_ids else {}
        for i in range(len(self.members_) - keep):
            feats, modes, ctx = self.members_[i]
            if ctx.dec_k.device.type == "cuda":
                self.members_[i] = (feats, modes, _to_device(ctx, "cpu", memo=memo if shared_ids else None))
        self._host_memo = {k: v for k, v in memo.items() if k in shared_ids} if shared_ids else {}

    def _iqr_table(self, net, X_gpu, raw_stats):
        view = self._view_obj()
        tdev = self._tensor_device()
        if X_gpu.device.type == "cpu":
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
            stats["r_train"] = raw_stats["r_train"]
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

    def _prepare_shared_encode(self, X, group):
        """Upload X once and compute column statistics (+ uint16 r_train) once per homogeneous view on CUDA."""
        view = self._view_obj()
        cperm = self._cat_perm_obj()
        has_iqr = not view.empty and getattr(self, "_member_views", np.zeros(1, bool)).any()
        if kind(self.fit_device_) != "cuda":
            X_iqr = view.transform_np(X) if has_iqr else None
            return None, None, None, None, X_iqr
        if getattr(self, "_row_sets", None) is not None:
            # On CUDA with subsampled row sets, avoid full-table CPU transform_np: _group_tensors slices each
            # member's rows and runs view.transform_gpu_, cperm.transform_gpu, and stats_streaming on GPU.
            return None, None, None, None, None
        tdev = self._tensor_device()
        net = self._inference_net()
        if self._big_table(net, X, group):
            spare = cuda_spare_bytes(tdev)
            x_bytes = X.nbytes
            r_bytes = X.size * 2
            icl_bytes = self._icl_bytes(net, len(X))
            use_rtrain = fuse_enabled("rtrain")
            # Offload sorted to CPU RAM only when keeping it on GPU would crowd r_train + ICL (no fixed 4 GiB cap).
            offload_srt = fuse_enabled("offloadsorted") and (
                (x_bytes * 2 + (r_bytes if use_rtrain else 0) + icl_bytes) > 0.75 * spare
            )
            host_x = fuse_enabled("hostx") and (x_bytes + (r_bytes if use_rtrain else 0) + icl_bytes) > 0.78 * spare
            r_cpu = use_rtrain and host_x and (r_bytes + icl_bytes) > 0.75 * spare
            X_tbl = torch.from_numpy(_as_torch_array(X)) if host_x else _to_gpu(X, tdev)
            raw_stats = net.cells.stats_streaming(
                X_tbl, tdev, offload_sorted=offload_srt, compute_r_train=use_rtrain, r_train_cpu=r_cpu,
            )
            return X_tbl, None, raw_stats, None, None
        X_gpu = _to_gpu(X, tdev)
        X_iqr_gpu = view.transform_gpu(X_gpu) if has_iqr else None
        if not fuse_enabled("sharestats") or (not cperm.empty and group > 1):
            return X_gpu, X_iqr_gpu, None, None, None
        use_rtrain = fuse_enabled("rtrain") and not self.cat_.any() and X.size >= 4096
        raw_stats = self.model.cells.stats(X_gpu[None], compute_r_train=use_rtrain)
        iqr_stats = update_stats_for_view(self.model.cells, raw_stats, X_iqr_gpu, view) if has_iqr else None
        return X_gpu, X_iqr_gpu, raw_stats, iqr_stats, None

    def _gather_view_batch(self, feats, gviews, X_np, X_iqr_np=None, X_gpu=None, X_iqr_gpu=None,
                           idx=None, use_rows=False, allow_perm_tbl=False, view_t=None):
        tdev = self._tensor_device()
        cperm = self._cat_perm_obj()
        start = 0 if idx is None else idx.start
        all_raw = not gviews.any()
        all_iqr = bool(gviews.all())
        if X_gpu is not None:
            feats_t = torch.from_numpy(feats).long().to(tdev)
            if not cperm.empty:
                parts = [cperm.transform_gpu(X_iqr_gpu if is_iqr else X_gpu, start + bi)[:, feats_t[bi]]
                         for bi, is_iqr in enumerate(gviews)]
                return torch.stack(parts, 0).contiguous(), None
            if allow_perm_tbl:
                if all_raw or all_iqr:
                    return PermutedTable(X_iqr_gpu if all_iqr else X_gpu, feats_t, device=tdev), feats_t
                if view_t is not None and X_iqr_gpu is not None:
                    return PermutedTable(torch.stack([X_gpu, X_iqr_gpu], 0), feats_t, device=tdev, view=view_t), feats_t
            if all_raw:
                return X_gpu[:, feats_t].transpose(0, 1).contiguous(), feats_t
            if all_iqr:
                return X_iqr_gpu[:, feats_t].transpose(0, 1).contiguous(), feats_t
            parts = [(X_iqr_gpu if is_iqr else X_gpu)[:, feats_t[i]] for i, is_iqr in enumerate(gviews)]
            return torch.stack(parts, 0).contiguous(), feats_t
        rs = getattr(self, "_row_sets", None) if use_rows else None
        parts = []
        for bi, (f, is_iqr) in enumerate(zip(feats, gviews)):
            base = X_iqr_np if is_iqr else X_np
            if rs is not None:
                base = base[rs[start + bi]]
            parts.append(cperm.transform_np(base, start + bi)[:, f])
        return torch.from_numpy(np.stack(parts)).to(tdev), None

    def _group_tensors(self, X, ys, idx, X_gpu=None, X_iqr_gpu=None, raw_stats=None, iqr_stats=None,
                       X_iqr_np=None, cat_perms=None):
        tdev = self._tensor_device()
        cperm = self._cat_perm_obj()
        feats = self._feats[idx]
        modes = self.transforms_[idx]
        views = getattr(self, "_member_views", None)
        gviews = np.zeros(len(feats), dtype=bool) if views is None else views[idx]
        kw = dict(regression=True)
        net = self._inference_net()
        all_raw = not gviews.any()
        all_iqr = bool(gviews.all())
        if X_gpu is not None and cperm.empty and (
                (all_raw and raw_stats is not None) or (all_iqr and iqr_stats is not None)):
            feats_t = torch.from_numpy(feats).long().to(tdev)
            Xt = PermutedTable(X_iqr_gpu if all_iqr else X_gpu, feats_t, device=tdev)
            kw["stats"] = dict(iqr_stats if all_iqr else raw_stats, perm=feats_t)
        elif (X_gpu is not None and cperm.empty and raw_stats is not None and iqr_stats is not None
              and X_gpu.device.type == "cuda" and X_iqr_gpu is not None and X_iqr_gpu.device.type == "cuda"):
            feats_t = torch.from_numpy(feats).long().to(tdev)
            view_t = torch.from_numpy(gviews.astype(np.int64)).to(tdev)
            Xt = PermutedTable(torch.stack([X_gpu, X_iqr_gpu], 0), feats_t, device=tdev, view=view_t)
            kw["stats"] = _merge_view_stats(raw_stats, iqr_stats, feats_t, view_t)
        elif X_gpu is not None and not cperm.empty and len(feats) == 1:
            feats_t = torch.from_numpy(feats).long().to(tdev)
            base = X_iqr_gpu if gviews[0] else X_gpu
            X_e = cperm.transform_gpu(base, idx.start)
            Xt = X_e[:, feats_t[0]][None].contiguous()
            base_st = iqr_stats if gviews[0] else raw_stats
            if base_st is not None:
                st_e = base_st if idx.start == 0 else update_stats_for_cols(self.model.cells, base_st, X_e, cperm.cols)
                kw["stats"] = dict(st_e, perm=feats_t)
            feats_t = None
        elif X_gpu is None and kind(self.fit_device_) == "cuda":
            view = self._view_obj()
            rs = getattr(self, "_row_sets", None)
            if len(feats) == 1:
                x_raw = X if rs is None else X[rs[idx.start]]
                x_sub = _to_gpu(x_raw, tdev)
                if gviews[0] and not view.empty:
                    view.transform_gpu_(x_sub)
                if not cperm.empty:
                    x_sub = cperm.transform_gpu(x_sub, idx.start)
                feats_t = torch.from_numpy(feats[0]).long().to(tdev)
                x_sel = x_sub[:, feats_t].contiguous()
                del x_sub
                n_sub, m_sub = x_sel.shape
                if (n_sub * m_sub >= BIG_TABLE_CELLS and not self.cat_.any() and isinstance(net, LightPFN)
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
            else:
                Xt = None
                for bi, (f, is_iqr) in enumerate(zip(feats, gviews)):
                    x_raw = X if rs is None else X[rs[idx.start + bi]]
                    x_sub = _to_gpu(x_raw, tdev)
                    if is_iqr and not view.empty:
                        view.transform_gpu_(x_sub)
                    if not cperm.empty:
                        x_sub = cperm.transform_gpu(x_sub, idx.start + bi)
                    feats_bi = torch.from_numpy(f).long().to(tdev)
                    if Xt is None:
                        Xt = torch.empty((len(feats), x_sub.shape[0], len(f)), dtype=x_sub.dtype, device=tdev)
                    Xt[bi] = x_sub[:, feats_bi]
                    del x_sub
            feats_t = None
        else:
            Xt, feats_t = self._gather_view_batch(feats, gviews, X, X_iqr_np, X_gpu, X_iqr_gpu,
                                                  idx=idx, use_rows=True)
            if feats_t is not None:
                if all_raw and raw_stats is not None:
                    kw["stats"] = dict(raw_stats, perm=feats_t)
                elif all_iqr and iqr_stats is not None:
                    kw["stats"] = dict(iqr_stats, perm=feats_t)
        yt = torch.as_tensor(ys[idx], device=tdev)
        if getattr(getattr(self.model, "cfg", None), "icl_mode", "dense") in ("anchor", "hybrid_ha", "head_hybrid"):
            base = (int(self.seed) if isinstance(self.seed, (int, np.integer)) else 0) & 0x7FFFFFFF
            kw["anchor_seed"] = tuple(base + i for i in range(idx.start, idx.stop))
        ak = self._anchor_k(net, self._n_ctx(X))
        if ak is not None:
            kw["anchor_k"] = ak
        if self.cat_.any():
            kw["cat"] = torch.from_numpy(np.stack([self.cat_[f] for f in feats])).to(tdev)
            kw["cat_perm"] = torch.from_numpy(cat_perms[idx]).to(tdev)
        return feats, modes, gviews, Xt, yt, kw

    def _encode_group(self, X, ys, idx, X_gpu=None, X_iqr_gpu=None, raw_stats=None, iqr_stats=None,
                      X_iqr_np=None, cat_perms=None):
        feats, modes, gviews, Xt, yt, kw = self._group_tensors(
            X, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
        kw["chunk_cells"] = self._chunk_cells()
        with self._autocast():
            ctx = self._inference_net().encode(Xt, yt, **kw)
        if self.precision_ == "fp16":
            if not _context_isfinite(ctx):
                self._precision_fallback("context group")
                with torch.autocast("cuda", enabled=False):
                    ctx = self.model.encode(Xt, yt, **kw)
            elif not fuse_enabled("halfkv"):
                ctx = _fp32_cache(ctx)
        return feats, modes, gviews, ctx

    def _set_ctx_alias(self):
        if len(self.members_) == 1:
            self.ctx_ = self.members_[0][2]
        elif self.members_:
            self.ctx_ = [c for _, _, c in self.members_]
        else:
            self.__dict__.pop("ctx_", None)

    def _encode_members(self, X, ys):
        n, m = self._n_ctx(X), X.shape[1]
        group = self._group(n, m)
        cat_perms = self._cat_perms(n)
        net = self._inference_net()
        tdev = self._tensor_device()
        on_cuda = kind(str(self.fit_device_)) == "cuda"
        views = getattr(self, "_member_views", None)
        while True:
            X_gpu = X_iqr_gpu = raw_stats = iqr_stats = X_iqr_np = None
            try:
                X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(X, group)
                self.members_ = []
                self._group_views_ = []
                self._group_slices_ = []
                self._host_memo = {}
                big = X_gpu is not None and self._big_table(net, X, group)
                shared_ids = {id(t) for st in (raw_stats, iqr_stats) if st for t in st.values()}
                for idx in self._group_slices(group, n_cells=n * m):
                    gviews = np.zeros(len(self._feats[idx]), dtype=bool) if views is None else views[idx]
                    if on_cuda and self.members_:
                        need_vram = (1.15 * self._icl_bytes(net, n) if big
                                     else 1.25 * (len(self._feats[idx]) * n * m * getattr(net.cfg, "col_dim", 128) * 4
                                                  + self._icl_bytes(net, n)))
                        if cuda_spare_bytes(tdev) < need_vram:
                            self._offload_contexts(0, shared_ids)
                    if big and gviews.any() and X_iqr_gpu is None:
                        X_iqr_gpu, iqr_stats = self._iqr_table(net, X_gpu, raw_stats)
                        X_gpu, raw_stats = X_iqr_gpu, None
                        shared_ids = {id(t) for t in iqr_stats.values()} if iqr_stats else set()
                    feats = modes = ctx = None
                    retry_offload = False
                    try:
                        feats, modes, gviews, ctx = self._encode_group(
                            X, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                    except RuntimeError as exc:
                        if not (on_cuda and _is_oom(exc) and group == 1 and self.members_
                                and any(c.dec_k.device.type == "cuda" for _, _, c in self.members_)):
                            raise
                        retry_offload = True
                    if retry_offload:  # outside except so the traceback releases failed GPU tensors before retry
                        self._offload_contexts(0, shared_ids)
                        gc.collect()
                        torch.cuda.empty_cache()
                        feats, modes, gviews, ctx = self._encode_group(
                            X, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                    self.members_.append((feats, modes, ctx))
                    self._group_views_.append(gviews)
                    self._group_slices_.append(idx)
                self._host_memo = {}
                self._set_ctx_alias()
                return
            except RuntimeError as exc:
                if not (on_cuda and _is_oom(exc) and group > 1):
                    raise
                del X_gpu, X_iqr_gpu, raw_stats, iqr_stats
                self._release_context()
            group = max(1, group // 2)
            gc.collect()
            torch.cuda.empty_cache()

    def _build_members(self, X, ys):
        try:
            self._encode_members(X, ys)
        except MemoryError as exc:
            if kind(self.fit_device_) != "vulkan":
                raise
            msg = str(exc)
            exc.__traceback__ = None
            self.members_.clear()
            self._group_views_.clear()
            self._group_slices_.clear()
            self.__dict__.pop("ctx_", None)
            eng = self._vk_net.eng
            eng.ops.clear()
            eng.pending = 0.0
            eng.scratch.clear()
            eng.finish()
            self._use_cpu(msg)
            self._encode_members(X, ys)
        if kind(self.fit_device_) == "vulkan":
            self._vk_net.eng.finish()

    def _invert_member(self, q_i, mode):
        """Map one member's (M, 999) quantiles back to original target units."""
        if mode == "id":
            return q_i
        if mode == "flip":
            return -q_i[:, ::-1]
        lo, hi = self.y_range_
        span = hi - lo
        vals = -q_i[:, ::-1] if mode == "nlog" else q_i
        return np.clip(np.exp(np.clip(vals, -700, 700)), max(lo - span, 0.0), hi + span)

    def _can_perm_query(self, ctx):
        return (kind(str(getattr(self, "fit_device_", self.device))) == "cuda"
                and isinstance(self.model, LightPFN)
                and isinstance(getattr(ctx, "stats", None), dict)
                and "perm" in ctx.stats)

    def _ctx_view(self, ctx):
        return ctx.stats.get("view") if isinstance(getattr(ctx, "stats", None), dict) else None

    def _predict_group_chunk(self, feats, modes, gviews, ctx, X_chunk, Xq_gpu=None, Xq_iqr_gpu=None,
                             X_iqr_chunk=None, idx=None):
        query, _ = self._gather_view_batch(feats, gviews, X_chunk, X_iqr_chunk, Xq_gpu, Xq_iqr_gpu,
                                           idx=idx, allow_perm_tbl=self._can_perm_query(ctx), view_t=self._ctx_view(ctx))
        with self._autocast():
            q = self._inference_net().predict_quantiles(ctx, query, self._chunk_cells())
        if self.precision_ == "fp16" and not torch.isfinite(q).all():
            self._precision_fallback("prediction chunk")
            with torch.autocast("cuda", enabled=False):
                q = self.model.predict_quantiles(ctx, query, self._chunk_cells())
        q_np = q.cpu().numpy()
        del q
        acc = np.zeros((len(X_chunk), len(TAUS)), dtype=np.float64)
        for i, mode in enumerate(modes):
            acc += self._invert_member(q_np[i], mode)
        return acc

    def _predict_group_chunk_gpu(self, feats, modes, gviews, ctx, X_chunk, Xq_gpu=None, Xq_iqr_gpu=None,
                                 X_iqr_chunk=None, idx=None, acc=None):
        """GPU quantile inversion + accumulation across members (avoids (B, M, 999) float64 D2H + CPU sort)."""
        query, _ = self._gather_view_batch(feats, gviews, X_chunk, X_iqr_chunk, Xq_gpu, Xq_iqr_gpu,
                                           idx=idx, allow_perm_tbl=self._can_perm_query(ctx), view_t=self._ctx_view(ctx))
        with self._autocast():
            q = self._inference_net().predict_quantiles(ctx, query, self._chunk_cells())
        if self.precision_ == "fp16" and not torch.isfinite(q).all():
            self._precision_fallback("prediction chunk")
            with torch.autocast("cuda", enabled=False):
                q = self.model.predict_quantiles(ctx, query, self._chunk_cells())
        return _invert_accumulate_gpu(q, modes, self.y_range_, acc)

    def _predict_group_chunk_mean(self, feats, modes, gviews, ctx, X_chunk, Xq_gpu=None, Xq_iqr_gpu=None,
                                  X_iqr_chunk=None, idx=None):
        """Fast GPU scalar mean reduction for a cached context group (zero sort, zero 999-quantile D2H)."""
        query, _ = self._gather_view_batch(feats, gviews, X_chunk, X_iqr_chunk, Xq_gpu, Xq_iqr_gpu,
                                           idx=idx, allow_perm_tbl=self._can_perm_query(ctx), view_t=self._ctx_view(ctx))
        with self._autocast():
            q_norm = self._inference_net().predict_quantiles(ctx, query, self._chunk_cells(), normalized=True, sort=False)
        if self.precision_ == "fp16" and not torch.isfinite(q_norm).all():
            self._precision_fallback("prediction chunk")
            with torch.autocast("cuda", enabled=False):
                q_norm = self.model.predict_quantiles(ctx, query, self._chunk_cells(), normalized=True, sort=False)
        return _reduce_member_means_gpu(q_norm, ctx.extra["mean"], ctx.extra["scale"], modes, self.y_range_)

    def _one_pass(self, n, n_test, m):
        """cache_context=False on CUDA/ROCm: encode and predict together when no piece would be chunked."""
        cells = self._chunk_cells()
        group = self._group(n, m)
        return (kind(self.fit_device_) == "cuda" and fuse_enabled("onepass") and 0 < n_test <= self.query_rows
                and (cells is None or group * (n + n_test) * m <= cells))

    def _uncached_blocks(self, X_np):
        Xc, ys = self._uncached_data
        n, m = self._n_ctx(Xc), Xc.shape[1]
        tdev = self._tensor_device()
        on_cuda = kind(self.fit_device_) == "cuda"
        use_gpu_q = on_cuda and fuse_enabled("gpured")
        clip_zero = bool(getattr(self, "_clip_zero_", False))
        group = self._group(n, m)
        view = self._view_obj()
        has_iqr = not view.empty and getattr(self, "_member_views", np.zeros(1, bool)).any()
        if self._one_pass(n, len(X_np), m):
            X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(Xc, group)
            Xq_gpu = _to_gpu(X_np, tdev) if X_gpu is not None else None
            Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if (Xq_gpu is not None and has_iqr) else None
            Xq_iqr_np = view.transform_np(X_np) if (Xq_gpu is None and has_iqr) else None
            cat_perms = self._cat_perms(n)
            acc_gpu = None
            acc = None if use_gpu_q else np.zeros((len(X_np), len(TAUS)), dtype=np.float64)
            for idx in self._group_slices(group, n_cells=n * m):
                feats, modes, gviews, Xt, yt, kw = self._group_tensors(
                    Xc, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                kw.pop("regression", None)
                Xq, _ = self._gather_view_batch(feats, gviews, X_np, Xq_iqr_np, Xq_gpu, Xq_iqr_gpu,
                                                idx=idx, allow_perm_tbl=isinstance(Xt, PermutedTable),
                                                view_t=Xt.view if isinstance(Xt, PermutedTable) else None)
                with self._autocast():
                    q = self._inference_net().encode_predict_quantiles(Xt, yt, Xq, **kw)
                if self.precision_ == "fp16" and not torch.isfinite(q).all():
                    self._precision_fallback("one-pass group")
                    with torch.autocast("cuda", enabled=False):
                        q = self.model.encode_predict_quantiles(Xt, yt, Xq, **kw)
                if use_gpu_q:
                    acc_gpu = _invert_accumulate_gpu(q, modes, self.y_range_, acc_gpu)
                    del q
                else:
                    q_np = q.cpu().numpy()
                    del q
                    for i, mode in enumerate(modes):
                        acc += self._invert_member(q_np[i], mode)
            if use_gpu_q:
                yield _finalize_quantiles_gpu(acc_gpu, self._members, clip_zero=clip_zero).cpu().numpy()
            else:
                yield self._finalize_quantiles(acc)
            return
        if group >= self._members or kind(self.fit_device_) == "vulkan":
            # Single group (or Vulkan): encode, stream query chunks, release immediately.
            self._build_members(Xc, ys)
            try:
                yield from self._cached_blocks(X_np)
            finally:
                self.members_ = []
                self._group_views_ = []
                self._group_slices_ = []
                self.__dict__.pop("ctx_", None)
            return
        # Multi-group streaming on large tables: keep only one group's encoded context in VRAM at a time.
        while True:
            X_gpu = X_iqr_gpu = raw_stats = iqr_stats = X_iqr_np = None
            try:
                X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(Xc, group)
                cat_perms = self._cat_perms(n)
                net = self._inference_net()
                views = getattr(self, "_member_views", None)
                big = X_gpu is not None and self._big_table(net, Xc, group)
                stream_gpu_q = use_gpu_q and len(X_np) <= 16384
                acc_gpu = torch.zeros((len(X_np), len(TAUS)), device=tdev, dtype=torch.float64) if stream_gpu_q else None
                acc = None if stream_gpu_q else np.zeros((len(X_np), len(TAUS)), dtype=np.float64)
                qr = self._eff_query_rows(len(X_np), m, group)
                for idx in self._group_slices(group, n_cells=n * m):
                    gviews_s = np.zeros(len(self._feats[idx]), dtype=bool) if views is None else views[idx]
                    if big and gviews_s.any() and X_iqr_gpu is None:
                        X_iqr_gpu, iqr_stats = self._iqr_table(net, X_gpu, raw_stats)
                        X_gpu, raw_stats = X_iqr_gpu, None
                    feats, modes, gviews, ctx = self._encode_group(
                        Xc, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                    try:
                        need_iqr = bool(gviews.any())
                        for i in range(0, len(X_np), qr):
                            X_chunk = X_np[i:i + qr]
                            Xq_gpu = _to_gpu(X_chunk, tdev) if on_cuda else None
                            Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if (Xq_gpu is not None and need_iqr) else None
                            X_iqr_chunk = view.transform_np(X_chunk) if (Xq_gpu is None and need_iqr) else None
                            if stream_gpu_q:
                                self._predict_group_chunk_gpu(
                                    feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_chunk,
                                    idx=idx, acc=acc_gpu[i:i + qr])
                            else:
                                acc[i:i + qr] += self._predict_group_chunk(
                                    feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_chunk, idx=idx)
                    finally:
                        del ctx
                break
            except RuntimeError as exc:
                if not (on_cuda and _is_oom(exc) and group > 1):
                    raise
                del X_gpu, X_iqr_gpu, raw_stats, iqr_stats
            group = max(1, group // 2)
            gc.collect()
            torch.cuda.empty_cache()
        for i in range(0, len(X_np), qr):
            if stream_gpu_q:
                yield _finalize_quantiles_gpu(acc_gpu[i:i + qr], self._members, clip_zero=clip_zero).cpu().numpy()
            else:
                yield self._finalize_quantiles(acc[i:i + qr])

    def _group_views_list(self):
        gv = getattr(self, "_group_views_", None)
        if gv and len(gv) == len(self.members_):
            return gv
        return [np.zeros(len(feats), dtype=bool) for feats, _, _ in self.members_]

    def _group_slices_list(self):
        gs = getattr(self, "_group_slices_", None)
        if gs and len(gs) == len(self.members_):
            return gs
        out, cur = [], 0
        for feats, _, _ in self.members_:
            k = len(feats)
            out.append(slice(cur, cur + k))
            cur += k
        return out

    def _restore_ctx_gpu(self, ctx, memo):
        """Move an offloaded CPU context back to CUDA while keeping huge sorted tables on CPU if VRAM is tight."""
        anchor = ctx.y if ctx.dec_k is None else ctx.dec_k
        if kind(self.fit_device_) != "cuda" or anchor.device.type != "cpu":
            return ctx, memo
        shared = {id(t) for t in ctx.stats.values()}
        memo = {k: v for k, v in memo.items() if k in shared}
        srt = ctx.stats.get("sorted")
        tdev = self._tensor_device()
        if (isinstance(srt, torch.Tensor) and srt.device.type == "cpu"
                and srt.numel() * srt.element_size() > int(0.40 * cuda_spare_bytes(tdev))):
            memo[id(srt)] = (srt, srt)
        return _to_device(ctx, tdev, memo=memo), memo

    def _quantile_blocks(self, X):
        """Yield one NumPy query block, without retaining the preceding blocks."""
        return self._quantile_blocks_encoded(self._validate_x(X))

    def _quantile_blocks_encoded(self, X_np):
        if getattr(self, "_uncached_data", None) is not None:
            yield from self._uncached_blocks(X_np)
            return
        if not getattr(self, "members_", None):
            raise ValueError("fit the regressor first")
        yield from self._cached_blocks(X_np)

    def _cached_blocks(self, X_np):
        tdev = self._tensor_device()
        on_cuda = kind(self.fit_device_) == "cuda"
        use_gpu_q = on_cuda and fuse_enabled("gpured")
        clip_zero = bool(getattr(self, "_clip_zero_", False))
        view = self._view_obj()
        gviews_list = self._group_views_list()
        gslices_list = self._group_slices_list()
        need_iqr = any(bool(g.any()) for g in gviews_list)
        B_max = max((len(feats) for feats, _, _ in self.members_), default=1)
        qr = self._eff_query_rows(len(X_np), X_np.shape[1], B_max)
        any_offloaded = on_cuda and any(ctx.dec_k.device.type == "cpu" for _, _, ctx in self.members_)
        if any_offloaded:
            stream_gpu_q = use_gpu_q and len(X_np) <= 16384
            acc_gpu = torch.zeros((len(X_np), len(TAUS)), device=tdev, dtype=torch.float64) if stream_gpu_q else None
            acc = None if stream_gpu_q else np.zeros((len(X_np), len(TAUS)), dtype=np.float64)
            memo = {}
            for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                ctx_g, memo = self._restore_ctx_gpu(ctx, memo)
                need_i = bool(gviews.any())
                for i in range(0, len(X_np), qr):
                    X_chunk = X_np[i:i + qr]
                    Xq_gpu = _to_gpu(X_chunk, tdev)
                    Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if need_i else None
                    if stream_gpu_q:
                        self._predict_group_chunk_gpu(
                            feats, modes, gviews, ctx_g, X_chunk, Xq_gpu, Xq_iqr_gpu, None,
                            idx=idx, acc=acc_gpu[i:i + qr])
                    else:
                        acc[i:i + qr] += self._predict_group_chunk(
                            feats, modes, gviews, ctx_g, X_chunk, Xq_gpu, Xq_iqr_gpu, None, idx=idx)
                del ctx_g
            for i in range(0, len(X_np), qr):
                if stream_gpu_q:
                    yield _finalize_quantiles_gpu(acc_gpu[i:i + qr], self._members, clip_zero=clip_zero).cpu().numpy()
                else:
                    yield self._finalize_quantiles(acc[i:i + qr])
            return
        for i in range(0, len(X_np), qr):
            X_chunk = X_np[i:i + qr]
            Xq_gpu = _to_gpu(X_chunk, tdev) if on_cuda else None
            Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if (Xq_gpu is not None and need_iqr) else None
            X_iqr_chunk = view.transform_np(X_chunk) if (Xq_gpu is None and need_iqr) else None
            if use_gpu_q:
                acc_gpu = None
                for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                    acc_gpu = self._predict_group_chunk_gpu(
                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_chunk, idx=idx, acc=acc_gpu)
                yield _finalize_quantiles_gpu(acc_gpu, self._members, clip_zero=clip_zero).cpu().numpy()
            else:
                acc = np.zeros((len(X_chunk), len(TAUS)), dtype=np.float64)
                for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                    acc += self._predict_group_chunk(
                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_chunk, idx=idx)
                yield self._finalize_quantiles(acc)

    def _query_chunk(self, X_chunk, need_iqr):
        """(raw GPU, IQR GPU, IQR NumPy) forms of a query block for _gather_view_batch on this device."""
        view = self._view_obj()
        if kind(str(self.fit_device_)) != "cuda":
            return None, None, view.transform_np(X_chunk) if need_iqr else None
        Xq = _to_gpu(X_chunk, self._tensor_device())
        return Xq, view.transform_gpu(Xq) if need_iqr else None, None

    def _predict_mean_scalar(self, X_np):
        """Exact scalar mean across cached, one-pass, and multi-group uncached streaming (CUDA; CPU without
        clip_zero)."""
        tdev = self._tensor_device()
        view = self._view_obj()
        clip_zero = bool(getattr(self, "_clip_zero_", False))
        has_iqr = not view.empty and getattr(self, "_member_views", np.zeros(1, bool)).any()
        if getattr(self, "_uncached_data", None) is not None:
            Xc, ys = self._uncached_data
            n, m = self._n_ctx(Xc), Xc.shape[1]
            group = self._group(n, m)
            if self._one_pass(n, len(X_np), m):
                X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(Xc, group)
                Xq_gpu = _to_gpu(X_np, tdev) if X_gpu is not None else None
                Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if (Xq_gpu is not None and has_iqr) else None
                Xq_iqr_np = view.transform_np(X_np) if (Xq_gpu is None and has_iqr) else None
                cat_perms = self._cat_perms(n)
                acc_q = None
                acc = None if clip_zero else np.zeros(len(X_np), dtype=np.float64)
                for idx in self._group_slices(group, n_cells=n * m):
                    feats, modes, gviews, Xt, yt, kw = self._group_tensors(
                        Xc, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                    kw.pop("regression", None)
                    Xq, _ = self._gather_view_batch(feats, gviews, X_np, Xq_iqr_np, Xq_gpu, Xq_iqr_gpu,
                                                    idx=idx, allow_perm_tbl=isinstance(Xt, PermutedTable),
                                                    view_t=Xt.view if isinstance(Xt, PermutedTable) else None)
                    if clip_zero:
                        with self._autocast():
                            q = self._inference_net().encode_predict_quantiles(Xt, yt, Xq, **kw)
                        if self.precision_ == "fp16" and not torch.isfinite(q).all():
                            self._precision_fallback("one-pass group")
                            with torch.autocast("cuda", enabled=False):
                                q = self.model.encode_predict_quantiles(Xt, yt, Xq, **kw)
                        acc_q = _invert_accumulate_gpu(q, modes, self.y_range_, acc_q)
                        del q
                    else:
                        with self._autocast():
                            q_norm, ym, ys_ = self._inference_net().encode_predict_quantiles(
                                Xt, yt, Xq, normalized=True, sort=False, **kw)
                        if self.precision_ == "fp16" and not torch.isfinite(q_norm).all():
                            self._precision_fallback("one-pass group")
                            with torch.autocast("cuda", enabled=False):
                                q_norm, ym, ys_ = self.model.encode_predict_quantiles(
                                    Xt, yt, Xq, normalized=True, sort=False, **kw)
                        acc += _reduce_member_means_gpu(q_norm, ym, ys_, modes, self.y_range_)
                if clip_zero:
                    return _trapezoid_mean_gpu(_finalize_quantiles_gpu(acc_q, self._members, clip_zero=True))
                return acc / self._members
            if clip_zero and len(X_np) > 16384:
                integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
                return np.concatenate([.001 * q[:, 0] + integrate(q, dx=.001, axis=1) + .001 * q[:, -1]
                                       for q in self._uncached_blocks(X_np)])
            # Uncached streaming (single or multi-group): encode one group at a time, reduce scalar mean on GPU.
            on_cuda_s = kind(str(self.fit_device_)) == "cuda"
            while True:
                X_gpu = X_iqr_gpu = raw_stats = iqr_stats = X_iqr_np = None
                try:
                    X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np = self._prepare_shared_encode(Xc, group)
                    cat_perms = self._cat_perms(n)
                    net = self._inference_net()
                    views = getattr(self, "_member_views", None)
                    big = X_gpu is not None and self._big_table(net, Xc, group)
                    acc_q = torch.zeros((len(X_np), len(TAUS)), device=tdev, dtype=torch.float64) if clip_zero else None
                    acc = None if clip_zero else np.zeros(len(X_np), dtype=np.float64)
                    qr_s = self._eff_query_rows(len(X_np), m, group)
                    for idx in self._group_slices(group, n_cells=n * m):
                        gviews_s = np.zeros(len(self._feats[idx]), dtype=bool) if views is None else views[idx]
                        if big and gviews_s.any() and X_iqr_gpu is None:
                            X_iqr_gpu, iqr_stats = self._iqr_table(net, X_gpu, raw_stats)
                            X_gpu, raw_stats = X_iqr_gpu, None
                        feats, modes, gviews, ctx = self._encode_group(
                            Xc, ys, idx, X_gpu, X_iqr_gpu, raw_stats, iqr_stats, X_iqr_np, cat_perms)
                        try:
                            need_iqr = bool(gviews.any())
                            for i in range(0, len(X_np), qr_s):
                                X_chunk = X_np[i:i + qr_s]
                                Xq_gpu, Xq_iqr_gpu, X_iqr_q = self._query_chunk(X_chunk, need_iqr)
                                if clip_zero:
                                    self._predict_group_chunk_gpu(
                                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, None,
                                        idx=idx, acc=acc_q[i:i + qr_s])
                                else:
                                    acc[i:i + qr_s] += self._predict_group_chunk_mean(
                                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_q, idx=idx)
                        finally:
                            del ctx
                    if clip_zero:
                        return _trapezoid_mean_gpu(_finalize_quantiles_gpu(acc_q, self._members, clip_zero=True))
                    return acc / self._members
                except RuntimeError as exc:
                    if not (on_cuda_s and _is_oom(exc) and group > 1):
                        raise
                    del X_gpu, X_iqr_gpu, raw_stats, iqr_stats
                group = max(1, group // 2)
                gc.collect()
                torch.cuda.empty_cache()
        if not getattr(self, "members_", None):
            raise ValueError("fit the regressor first")
        gviews_list = self._group_views_list()
        gslices_list = self._group_slices_list()
        need_iqr = any(bool(g.any()) for g in gviews_list)
        on_cuda = kind(str(self.fit_device_)) == "cuda"
        B_max = max((len(feats) for feats, _, _ in self.members_), default=1)
        qr_m = self._eff_query_rows(len(X_np), X_np.shape[1], B_max)
        if on_cuda and any(ctx.dec_k.device.type == "cpu" for _, _, ctx in self.members_):  # offloaded by the fit
            if clip_zero and len(X_np) > 16384:
                integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
                return np.concatenate([.001 * q[:, 0] + integrate(q, dx=.001, axis=1) + .001 * q[:, -1]
                                       for q in self._cached_blocks(X_np)])
            acc_q = torch.zeros((len(X_np), len(TAUS)), device=tdev, dtype=torch.float64) if clip_zero else None
            acc = None if clip_zero else np.zeros(len(X_np), dtype=np.float64)
            memo = {}
            for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                ctx_g, memo = self._restore_ctx_gpu(ctx, memo)
                need_i = bool(gviews.any())
                for i in range(0, len(X_np), qr_m):
                    X_chunk = X_np[i:i + qr_m]
                    Xq_gpu = _to_gpu(X_chunk, tdev)
                    Xq_iqr_gpu = view.transform_gpu(Xq_gpu) if need_i else None
                    if clip_zero:
                        self._predict_group_chunk_gpu(
                            feats, modes, gviews, ctx_g, X_chunk, Xq_gpu, Xq_iqr_gpu, None,
                            idx=idx, acc=acc_q[i:i + qr_m])
                    else:
                        acc[i:i + qr_m] += self._predict_group_chunk_mean(
                            feats, modes, gviews, ctx_g, X_chunk, Xq_gpu, Xq_iqr_gpu, None, idx=idx)
                del ctx_g
            if clip_zero:
                return _trapezoid_mean_gpu(_finalize_quantiles_gpu(acc_q, self._members, clip_zero=True))
            return acc / self._members
        out = np.empty(len(X_np), dtype=np.float64)
        for i in range(0, len(X_np), qr_m):
            X_chunk = X_np[i:i + qr_m]
            Xq_gpu, Xq_iqr_gpu, X_iqr_q = self._query_chunk(X_chunk, need_iqr)
            if clip_zero:
                acc_q = None
                for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                    acc_q = self._predict_group_chunk_gpu(
                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, None, idx=idx, acc=acc_q)
                out[i:i + qr_m] = _trapezoid_mean_gpu(
                    _finalize_quantiles_gpu(acc_q, self._members, clip_zero=True))
            else:
                acc = np.zeros(len(X_chunk), dtype=np.float64)
                for (feats, modes, ctx), gviews, idx in zip(self.members_, gviews_list, gslices_list):
                    acc += self._predict_group_chunk_mean(
                        feats, modes, gviews, ctx, X_chunk, Xq_gpu, Xq_iqr_gpu, X_iqr_q, idx=idx)
                out[i:i + qr_m] = acc / self._members
        return out

    @torch.no_grad()
    def predict_quantiles(self, X, quantiles=None):
        return self._with_context_retry(lambda engine: engine._predict_quantiles_once(X, quantiles))

    def _predict_quantiles_once(self, X, quantiles):
        if quantiles is None:
            return np.concatenate(list(self._quantile_blocks(X)))
        levels = np.asarray(quantiles, dtype=np.float64)
        if levels.ndim != 1 or not np.isfinite(levels).all() or np.any((levels < 0) | (levels > 1)):
            raise ValueError("quantile levels must be in [0,1]")
        taus = TAUS.double().numpy()
        return np.concatenate([np.array([np.interp(levels, taus, row) for row in q])
                               for q in self._quantile_blocks(X)])

    @torch.no_grad()
    def predict(self, X):
        return self._with_context_retry(lambda engine: engine._predict_once(X))

    def _predict_once(self, X):
        return self._predict_encoded_once(self._validate_x(X))

    @torch.no_grad()
    def _predict_encoded(self, Xe):
        return self._with_context_retry(lambda engine: engine._predict_encoded_once(Xe))

    def _predict_encoded_once(self, Xe):
        # the scalar path (no 999-quantile sort or copy); on the CPU only without the zero clipping, which needs them
        where = kind(str(getattr(self, "fit_device_", self.device)))
        if fuse_enabled("gpured") and (where == "cuda" or where == "cpu" and not getattr(self, "_clip_zero_", False)):
            return self._predict_mean_scalar(Xe)
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        return np.concatenate([.001 * q[:, 0] + integrate(q, dx=.001, axis=1) + .001 * q[:, -1]
                               for q in self._quantile_blocks_encoded(Xe)])


def _check_input(X):
    """scikit-learn's input errors (sparse, complex, 1-D, empty) for an array or DataFrame; returns its shape."""
    if not _is_frame(X):
        return check_array(X, dtype=None, ensure_all_finite=False, estimator="LightPFNRegressor").shape
    if any(getattr(dtype, "kind", None) == "c" for dtype in X.dtypes):
        raise ValueError("Complex data not supported")
    if not all(X.shape):
        check_array(np.empty(X.shape), estimator="LightPFNRegressor")
    return X.shape


class LightPFNRegressor(RegressorMixin, BaseEstimator):
    """Pretrained tabular in-context quantile regressor with the scikit-learn estimator interface.

    Core parameters (matching LightPFNClassifier; defaults tuned for best out-of-the-box accuracy):
    - device: "auto" (CUDA/ROCm, else Vulkan GPU, else CPU; LIGHTPFN_DEVICE overrides it), or "cuda[:i]",
      "vulkan[:i]", "cpu".
    - n_estimators: ensemble size (default 8). Members combine feature permutations, robust feature views,
      categorical code bijections, and symmetric/log target views.
    - max_context: "auto" (200,000 on CUDA/ROCm, scaling up to 500,000 by VRAM and active table width on
      28+ GiB GPUs with 75% complementary bagging and automatic OOM recovery; 50,000 on CPU/Vulkan),
      None (never subsample), or a positive integer.
    - random_state: RNG seed (default 0).
    - cache_context: True keeps encoded contexts between fit() and predict(); False encodes on each predict.
    - max_features (keyword-only): column budget, default 500. Drops constant/all-NaN columns and on wider
      tables keeps the max_features columns with the highest chance-corrected train-only relevance; None
      keeps every column.

    predict_quantiles(X) returns 999 levels (.001..0.999) or interpolates caller-supplied levels in [0, 1];
    predict(X) returns the integrated predictive mean. Keyword-only options cover weight loading (model,
    checkpoint, repo_id, revision, cache_dir, local_files_only) and low-level execution overrides
    (precision, n_threads, query_rows, chunk_cells, batch_cells, fold, log_skew).
    """

    def __init__(self, device="auto", n_estimators=8, max_context="auto", random_state=0,
                 cache_context=True, *, max_features=MAX_FEATURES, model=None, checkpoint=None,
                 precision="auto", n_threads=None, query_rows=4096, chunk_cells="auto",
                 batch_cells="auto", fold="auto", log_skew=1.0, repo_id=None,
                 revision=None, cache_dir=None, local_files_only=False):
        self.device = device
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.random_state = random_state
        self.cache_context = cache_context
        self.max_features = max_features
        self.model = model
        self.checkpoint = checkpoint
        self.precision = precision
        self.n_threads = n_threads
        self.query_rows = query_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.fold = fold
        self.log_skew = log_skew
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only

    def __sklearn_is_fitted__(self):
        # model_ and max_context_ survive a failed fit; only a published base regressor makes it fitted
        return "regressor_" in self.__dict__

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.regressor_tags.poor_score = True
        return tags

    def _initialize_backend(self):
        """Load the data-independent network once, also usable by AutoGluon SharedWeights.

        A weightless AutoGluon pickle retains the key but needs the network rebuilt.
        Fitted contexts belong to each estimator, never to the shared network.
        """
        from .checkpoint import load_model, load_pretrained
        from .device import kind, resolve_device

        if self.model is not None and self.checkpoint is not None:
            raise ValueError("Provide either model or checkpoint, not both.")
        # Same device policy as the classifier: auto (or LIGHTPFN_DEVICE) tries CUDA/ROCm, then Vulkan, then CPU.
        # On Vulkan the torch network stays on the CPU and V15Regressor builds its Vulkan copy at fit.
        device = resolve_device(self.device)
        torch_device = "cpu" if kind(device) == "vulkan" else device
        key = (id(self.model), self.checkpoint, device, self.fold, self.repo_id,
               self.revision, self.cache_dir, self.local_files_only,
               os.environ.get("LIGHTPFN_WEIGHTS_DIR"), source_state(self.model))
        if getattr(self, "_backend_key", None) == key and getattr(self, "model_", None) is not None:
            return
        if isinstance(self.model, torch.nn.Module) and kind(device) != "vulkan":
            # one inference copy per source network, device and folding, shared by the estimators built from it
            use_fold = (kind(device) == "cuda") if self.fold == "auto" else bool(self.fold)
            self.model_ = shared_inference_nets(self.model, torch_device, use_fold)[1]
            self.device_ = device
            self._backend_key = key
            return
        if self.model is not None:
            model = copy.deepcopy(self.model).to(torch_device).eval()
        elif self.checkpoint is not None:
            model = load_model(self.checkpoint, torch_device)
        else:
            model = load_pretrained(task="regressor", repo_id=self.repo_id, revision=self.revision,
                                    device=torch_device, cache_dir=self.cache_dir,
                                    local_files_only=self.local_files_only)
        if kind(device) == "vulkan" and getattr(model.cfg, "icl_mode", "dense") != "dense":
            from .device import DEVICE_ENV

            msg = (f"Vulkan backend supports icl_mode='dense' only, got {model.cfg.icl_mode!r}; "
                   "use device='cpu' or device='cuda'")
            if not resolve_device_was_auto(self.device) or os.environ.get(DEVICE_ENV, "").strip():
                raise NotImplementedError(msg)
            warnings.warn(f"{msg}: falling back to CPU", RuntimeWarning, stacklevel=2)
            device = "cpu"
        use_fold = (kind(device) == "cuda") if self.fold == "auto" else bool(self.fold)
        self.model_, self.device_ = model.folded() if use_fold and kind(device) != "vulkan" else model, device
        self._backend_key = key

    def fit(self, X, y, cat="auto"):
        self.__dict__.pop("regressor_", None)
        if self.n_threads is not None:
            if isinstance(self.n_threads, bool) or not isinstance(self.n_threads, Integral) or self.n_threads < 1:
                raise ValueError("n_threads must be a positive integer or None")
            torch.set_num_threads(self.n_threads)
        if self.fold != "auto" and not isinstance(self.fold, bool):
            raise ValueError("fold must be 'auto' or a boolean")
        if self.max_context not in ("auto", None) and (isinstance(self.max_context, bool)
                                                       or not isinstance(self.max_context, Integral)
                                                       or self.max_context < 1):
            raise ValueError("max_context must be 'auto', None, or a positive integer")
        if self.max_features is not None and (isinstance(self.max_features, bool)
                                              or not isinstance(self.max_features, Integral)
                                              or self.max_features < 1):
            raise ValueError("max_features must be None or a positive integer")
        if y is None:
            raise ValueError("LightPFNRegressor requires y to be passed, but the target y is None")
        _, n_cols_in = _check_input(X)
        y = column_or_1d(y, warn=True)  # a one-column y is flattened with a DataConversionWarning
        if np.iscomplexobj(y):
            raise ValueError("Complex data not supported")
        check_consistent_length(X, y)
        self._initialize_backend()
        max_ctx = len(y) if self.max_context is None else ("auto" if self.max_context == "auto" else int(self.max_context))
        seed = 0 if self.random_state is None else self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(2**32)
        # auto stays auto only when still on Vulkan, so a fit too large for Vulkan buffers falls back to CPU
        eng_dev = "auto" if (resolve_device_was_auto(self.device) and kind(self.device_) == "vulkan") else self.device_
        engine = V15Regressor(self.model_, device=eng_dev,
                              max_context=max_ctx, seed=seed,
                              query_rows=self.query_rows, chunk_cells=self.chunk_cells,
                              batch_cells=self.batch_cells,
                              n_estimators=self.n_estimators, precision=self.precision, log_skew=self.log_skew,
                              cache_context=self.cache_context, feature_views="auto",
                              icl_anchors="auto", oom_retry=self.max_context == "auto",
                              max_features=self.max_features)
        engine.fit(X, y, cat=cat)
        self.max_context_ = engine.max_context
        self.regressor_ = engine
        self.n_features_in_ = n_cols_in
        self.__dict__.pop("feature_names_in_", None)
        if _is_frame(X) and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _move_engine(self, engine, device):
        from .device import kind
        from .sklearn import _to_device

        engine.model = self.model_
        engine.device = torch.device(device)
        engine.device_ = engine.fit_device_ = device
        if getattr(engine, "members_", None):  # cache_context=False keeps NumPy inputs instead
            is_cpu = kind(device) == "cpu"
            engine.members_ = [
                (feats, modes, _to_device(_fp32_cache(ctx) if is_cpu else ctx, device))
                for feats, modes, ctx in engine.members_
            ]
            engine._set_ctx_alias()
        engine.__dict__.pop("_fp16_net", None)
        if kind(device) == "cpu":
            engine.precision_ = "fp32"

    def to(self, device):
        """Move this estimator's network and fitted contexts to an explicit torch device."""
        from .device import kind, resolve_device

        device = resolve_device(device)
        if kind(device) == "vulkan":
            raise ValueError("to() moves between torch devices; refit with device='vulkan' to use Vulkan.")
        check_is_fitted(self, "regressor_")
        if kind(self.regressor_.fit_device_) == "vulkan":
            raise ValueError("Vulkan contexts live in GPU buffers; refit with the device you need.")
        # a network shared with other estimators (shared_inference_nets) is copied, never moved in place
        self.model_ = owned_for_move(self.model_).to(device)
        self._move_engine(self.regressor_, device)
        self.device_ = self.device = device
        self._backend_key = None
        return self

    @property
    def second_(self):
        check_is_fitted(self, "regressor_")
        return self.regressor_.second_

    @property
    def transforms_(self):
        check_is_fitted(self, "regressor_")
        return self.regressor_.transforms_

    @property
    def precision_(self):
        check_is_fitted(self, "regressor_")
        return self.regressor_.precision_

    @property
    def n_precision_fallbacks_(self):
        check_is_fitted(self, "regressor_")
        return self.regressor_.n_precision_fallbacks_

    def _check_query(self, X):
        check_is_fitted(self, "regressor_")
        width = _check_input(X)[1]
        if width != self.n_features_in_:
            raise ValueError(f"X has {width} features, but LightPFNRegressor is expecting "
                             f"{self.n_features_in_} features as input.")

    def predict(self, X):
        self._check_query(X)
        out = self.regressor_.predict(X)
        self.max_context_ = self.regressor_.max_context
        return out

    def predict_quantiles(self, X, quantiles=None):
        self._check_query(X)
        out = self.regressor_.predict_quantiles(X, quantiles)
        self.max_context_ = self.regressor_.max_context
        return out
