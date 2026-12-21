"""LightPFN classifier: cell embedding -> column stage -> row stage -> in-context learning -> decoder.

The technical report describes the architecture in full. In short:
  cells    per-column statistics of the training rows turn each value into a z-score, an ECDF rank
           and a NaN flag; cells are grouped with circular feature shifts and embedded with learnable
           Fourier features (TabPFN-3.5), which avoids the low-rank collapse of a scalar linear
           embedding (LimiX-2M)
  column   per-column ISAB whose inducing points attend to the training cells only, with the label
           embedding added to the training cells (target-aware, TabICLv2)
  row      per-row transformer over the features with CLS tokens and RoPE; the CLS outputs are
           concatenated into the row representation (TabICLv2)
  ICL      transformer over rows: training rows (plus learned thinking rows) attend to each other,
           test rows attend to the training rows only, with multi-query attention (TabPFN-3.5) and
           learned log-n softmax scaling (TabPFN-3)
  decoder  attention of test rows over the one-hot training labels (TabPFN-3 retrieval decoder)

`forward` runs `encode` (everything that depends on the training rows, returned as a Context) and
then `predict_logits` (test rows only), so the cached inference path is the training path.
"""

import copy
import gc
import os
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from . import _triton_ops as _triton
from . import layers as _layers
from .catstats import N_COUNT, combined_stats, context_stats, query_stats
from .layers import (Block, FoldedRMSNorm, HedgehogBlock, HybridHeadBlock, ISABBlock, OrthogonalEmbedding,
                                 SDPA_MAX_BATCH, SoftmaxScaling, _stream_key, apply_rope_tables, checkpoint_training,
                                 cuda_spare_bytes, flash_sdpa_lse, fold_norm, fuse_enabled, interleave_rotary, rope,
                                 rope_tables)
from .regression import RegressionModules, normalize_targets

# Row stages fold RoPE into per-position key/query weights (rotbmm) when m * E * E is at most ROTBMM_MAX_MEE
# (up to ~3900 feature tokens at E=128). It was 4M (m <= 244 at E=128): above it wide tables rotated the keys of
# every block elementwise, 23-28% slower on the 27.5M (RX 7900 XT, D3 tables with 256-1558 features, AUC and
# logloss within run-to-run fp16 noise, 2026-11-29). Rotated weights are cached per (m, dtype, device), at most
# 4 entries and ROT_CACHE_BYTES in all per module (an entry is m * E * 1024 * 2 bytes for the 27.5M row stage).
ROTBMM_MAX_MEE = 64_000_000
ROT_CACHE_BYTES = 256 << 20


def _batch_t(x):
    """x.transpose(0, 1) as a bmm operand: cuBLAS reads the batch-strided view directly (same result, no copy,
    ~10% faster on an RTX PRO 6000); hipBLAS is slower on it at m=50 (RX 7900 XT), so ROCm keeps the copy."""
    xt = x.transpose(0, 1)
    return xt.contiguous() if (torch.version.hip or not x.is_cuda or not fuse_enabled("bmmview")) else xt


def _rot_cache_put(cache, key, entry, nbytes):
    """LRU insert bounded by 4 entries and ROT_CACHE_BYTES; an entry larger than the budget is not kept."""
    if nbytes > ROT_CACHE_BYTES:
        return
    cache[key] = (entry, nbytes)
    while len(cache) > 4 or sum(b for _, b in cache.values()) > ROT_CACHE_BYTES:
        cache.popitem(last=False)


@dataclass
class Config:
    """Opt-in architecture ablations; default parameters/state names are r2-exact.

    Budget recipes at the default widths (trainable parameters, buffers excluded):
      B1 cell_embed='rbf', icl_ff_reallocation=4: 4,777,024.
      B2 ccmm=True, icl_ff_reallocation=5: 4,776,784.
      B3 row_mode='summary': 4,777,072 (no extra parameters).
      B4 row_refine=True, row_mode='summary', icl_drop_blocks=1: 4,603,088.
    One last-MLP hidden unit costs 2*icl_dim parameters (512 at default width).
    B4 uses R=3 independent rounds plus final broadcast: +372,032 parameters,
    funded by removing one 546,016-parameter ICL block (8 -> 7). Other depths/
    widths require an explicit budget choice; there is no automatic reallocation.
    In particular, row_refine does not implicitly change row_mode or ICL depth.
    """

    col_dim: int = 64
    col_blocks: int = 2
    col_heads: int = 4
    n_inducing: int = 64
    row_blocks: int = 3
    row_heads: int = 4
    n_cls: int = 4  # ICL width = n_cls * col_dim
    icl_blocks: int = 8
    icl_heads: int = 8
    icl_kv_heads_test: int = 1
    n_thinking: int = 16
    ff_factor: int = 2
    n_freq: int = 16
    n_ecdf_freq: int = 4
    group_offsets: tuple = (0, 1, 3)
    label_slots: int = 16  # max classes; training maps classes to random slots so all are trained
    decoder_heads: int = 4
    rope_base: float = 10000.0
    cell_embed: str = "fourier"  # B1: "rbf", 64 fixed uniform kernels, sigma=1
    ccmm: bool = False  # B2: training-only mask token and rank-bin readout
    ccmm_mask_fraction: float = 0.15  # observed test cells, per task; structured masks round up
    row_mode: str = "self_attention"  # B3: "summary"
    row_refine: bool = False  # B4: refinement -> independent column stage -> compression
    row_refine_rounds: int = 3
    icl_drop_blocks: int = 0  # explicit budget reallocation, e.g. 1 for B4
    icl_ff_reallocation: int = 0  # hidden units removed from the LAST retained ICL MLP
    # Categorical adapter (Kumo Tabular's separate cell embedding for categorical columns + CatBoost-style
    # ordered target statistics, lightpfn/model/catstats.py): +6,384 parameters at the default widths. It
    # starts as the identity (copies of the numerical Fourier weights, zero statistics projections) and
    # only acts on columns marked categorical; encode() without a cat mask is the plain model.
    cat_adapter: bool = False
    cat_smooth: float = 1.0  # prior strength of the target statistics, in rows
    # "quantiles": adds the regression head of lightpfn/model/regression.py (+~170k parameters at the default
    # widths); classification stays available, with initial tensors equal to the model without it.
    head: str = "classification"
    grad_checkpoint: bool | str = False  # False, True (all), "cell", "stage", "stage_cell", "auto" (thresholded)
    train_chunk_cells: int = 262_144     # dynamic row/col chunk budget for stage/auto checkpointing
    ckpt_cells_threshold: int = 0        # "auto": checkpoint cell stages above this B*N*M (0 = auto by col_dim)
    ckpt_refine_threshold: int = 0       # "auto": checkpoint refine above this B*N*M (0 = 2x cell threshold)
    ckpt_icl_rows_threshold: int = 0     # "auto": checkpoint ICL blocks above this B*N (0 = 16k dense / 80k subquad)
    # Column tokens every `token_stride` features (v2 ablation, 2026-11-11): token t embeds the features
    # stride*t + group_offsets (circular), so the cell stages see ceil(m / stride) tokens. 1 = one token per
    # feature (the released models). This is the inference default; training passes a stride per micro-batch.
    token_stride: int = 1
    # Subquadratic ICL attention modes (opt-in, default "dense" is bit-identical to released models):
    #   "dense"    O(n^2) standard all-to-all context self-attention.
    #   "anchor"   O(n*K) hub-and-spoke: thinking + K stratified data anchors attend to all n rows; spokes & queries
    #              attend to the hub. Exact dense when n <= K; 0 extra parameters.
    #   "latent"   O(n*K) persistent-latent ISAB with shared Block weights across Gather and Broadcast.
    #   "isab"     O(n*K) decoupled Gather + Broadcast ISABBlock with shared MLP (size-matched via icl_drop_blocks).
    #   "hedgehog"  O(n*F*D) bidirectional positive-exponential kernel linear attention with O(1) state.
    #   "hybrid_ha"   O(n) layer-interleaved Hedgehog (100%-coverage global state) + Anchor-Rot (sharp softmax).
    #   "head_hybrid" O(n) mixed-head blocks: keeps sharp Softmax heads on ALL layers + 2 global Hedgehog heads.
    icl_mode: str = "dense"
    icl_n_latents: int = 128
    icl_anchor_rotate: bool = False  # for "anchor"/"hybrid_ha"/"head_hybrid": disjoint stratified K-row windows
    icl_hedgehog_dim: int = 128      # for "hybrid_ha"/"head_hybrid": Hedgehog feature dim F (even >= 2)
    icl_hedgehog_heads: int = 2      # for "head_hybrid": number of global Hedgehog heads per hybrid block
    icl_hybrid_layers: tuple[int, ...] = ()  # for "hybrid_ha"/"head_hybrid": block indices (empty = automatic)

    def __post_init__(self):
        self.icl_hybrid_layers = tuple(self.icl_hybrid_layers)
        if self.icl_mode not in ("dense", "anchor", "latent", "isab", "hedgehog", "hybrid_ha", "head_hybrid"):
            raise ValueError("icl_mode must be dense, anchor, latent, isab, hedgehog, hybrid_ha, or head_hybrid")
        if isinstance(self.icl_n_latents, bool) or not isinstance(self.icl_n_latents, int) or self.icl_n_latents < 2:
            raise ValueError("icl_n_latents must be an integer >= 2")
        if self.icl_mode == "hedgehog" and self.icl_n_latents % 2 != 0:
            raise ValueError("icl_n_latents must be even for icl_mode='hedgehog'")
        if (isinstance(self.icl_hedgehog_dim, bool) or not isinstance(self.icl_hedgehog_dim, int)
                or self.icl_hedgehog_dim < 2 or self.icl_hedgehog_dim % 2 != 0):
            raise ValueError("icl_hedgehog_dim must be an even integer >= 2")
        if self.icl_mode == "head_hybrid":
            if (isinstance(self.icl_hedgehog_heads, bool) or not isinstance(self.icl_hedgehog_heads, int)
                    or not 1 <= self.icl_hedgehog_heads < self.icl_heads):
                raise ValueError("icl_hedgehog_heads must be in 1..icl_heads-1 for icl_mode='head_hybrid'")
            n_sm = self.icl_heads - self.icl_hedgehog_heads
            if self.icl_kv_heads_test < n_sm and n_sm % self.icl_kv_heads_test != 0:
                raise ValueError("icl_kv_heads_test must divide (icl_heads - icl_hedgehog_heads) or be >= it for head_hybrid")
        if self.icl_mode == "head_hybrid":
            if (isinstance(self.icl_hedgehog_heads, bool) or not isinstance(self.icl_hedgehog_heads, int)
                    or not 1 <= self.icl_hedgehog_heads < self.icl_heads):
                raise ValueError("icl_hedgehog_heads must be in 1..icl_heads-1 for icl_mode='head_hybrid'")
            n_sm = self.icl_heads - self.icl_hedgehog_heads
            if self.icl_kv_heads_test < n_sm and n_sm % self.icl_kv_heads_test != 0:
                raise ValueError("icl_kv_heads_test must divide (icl_heads - icl_hedgehog_heads) or be >= it for head_hybrid")
        if self.head not in ("classification", "quantiles"):
            raise ValueError("head must be classification or quantiles")
        if self.grad_checkpoint not in (False, True, "cell", "stage", "stage_cell", "auto"):
            raise ValueError("grad_checkpoint must be False, True, 'cell', 'stage', 'stage_cell', or 'auto'")
        if isinstance(self.train_chunk_cells, bool) or not isinstance(self.train_chunk_cells, int) or self.train_chunk_cells < 1:
            raise ValueError("train_chunk_cells must be a positive integer")
        for attr in ("ckpt_cells_threshold", "ckpt_refine_threshold", "ckpt_icl_rows_threshold"):
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{attr} must be a non-negative integer")
        check_stride(self.token_stride, self.group_offsets)
        if self.cell_embed not in ("fourier", "rbf"):
            raise ValueError("cell_embed must be fourier or rbf")
        if self.cat_adapter and self.cell_embed != "fourier":
            raise ValueError("cat_adapter needs the fourier cell embedding")
        if not self.cat_smooth > 0:
            raise ValueError("cat_smooth must be positive")
        if self.row_mode not in ("self_attention", "summary"):
            raise ValueError("row_mode must be self_attention or summary")
        if not 0 <= self.ccmm_mask_fraction <= 1:
            raise ValueError("ccmm_mask_fraction must be in [0, 1]")
        if self.row_refine_rounds < 1:
            raise ValueError("row_refine_rounds must be positive")
        if not 0 <= self.icl_drop_blocks < self.icl_blocks:
            raise ValueError("icl_drop_blocks must leave at least one ICL block")
        if not 0 <= self.icl_ff_reallocation < self.icl_dim * self.ff_factor:
            raise ValueError("icl_ff_reallocation must leave a nonempty ICL MLP")

    @property
    def icl_dim(self):
        return self.n_cls * self.col_dim


def check_stride(stride, offsets):
    """Every feature must be a group member of some token: the offsets cover all residues modulo stride."""
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("token_stride must be a positive integer")
    if {o % stride for o in offsets} != set(range(stride)):
        raise ValueError(f"token_stride {stride} leaves features without a token with group_offsets {tuple(offsets)}")
    return stride


def token_sum(feats, stride):
    """(B, n, m, F) per-feature tensors -> (B, n, ceil(m / stride), F): sum over the features of each token's
    block (stride*t .. stride*t + stride - 1). Used for the categorical statistics, which are zero on
    numerical and padded columns and enter the cells through linear maps."""
    if feats is None or stride == 1:
        return feats
    B, n, m, width = feats.shape
    T = -(-m // stride)
    return F.pad(feats, (0, 0, 0, T * stride - m)).view(B, n, T, stride, width).sum(3)


def token_count(d, stride):
    """Feature counts (B,) -> token counts; None stays None."""
    return d if d is None or stride == 1 else (d + stride - 1) // stride


@dataclass
class Context:
    """Everything prediction needs from the training rows."""

    stats: dict
    col_kv: list
    icl_kv: list
    dec_k: torch.Tensor
    y: torch.Tensor
    slots: torch.Tensor
    d: torch.Tensor | None
    n_classes: int
    extra: dict = field(default_factory=dict)
    col_refine_kv: list | None = None


class PermutedTable:
    """Columns perm (B, m) of a shared table base (n, m) or multi-view base (V, n, m) with view (B,), seen as the
    (B, n, m) tensor without copying base. base may live on GPU or on CPU (host-backed for ultra-wide tables that
    exceed GPU VRAM, moving only each requested row slice to `device`). Works for any B >= 1 with base's stats."""

    def __init__(self, base, perm, device=None, view=None):
        self.base, self.perm, self.view = base, perm, view
        n_rows = base.shape[1] if view is not None else base.shape[0]
        self.shape = torch.Size((perm.shape[0], n_rows, perm.shape[1]))
        self.device = base.device if device is None else torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = base.dtype

    def __len__(self):
        return int(self.shape[0])

    def numel(self):
        return int(self.shape.numel())

    def rows(self, row_slice):
        if self.view is None:
            if self.base.device == self.device:
                return self.base[row_slice]
            idx = row_slice.cpu() if isinstance(row_slice, torch.Tensor) else row_slice
            sub = self.base[idx]
            return sub.to(self.device, non_blocking=sub.is_pinned())
        if self.base.device == self.device:
            return self.base[:, row_slice]
        idx = row_slice.cpu() if isinstance(row_slice, torch.Tensor) else row_slice
        sub = self.base[:, idx]
        return sub.to(self.device, non_blocking=sub.is_pinned())

    def rows_batch(self, row_slice):
        """Always (V, nr, m_base) on self.device (V = 1 for single-view tables)."""
        r = self.rows(row_slice)
        return r[None] if self.view is None else r

    def materialize(self):
        """Dense (B, n, m) tensor on self.device (used only by rare categorical-adapter fallback paths)."""
        r = self.rows(slice(None))
        B = self.shape[0]
        if self.view is None:
            return torch.stack([r[:, self.perm[b]] for b in range(B)], 0)
        return torch.stack([r[self.view[b], :, self.perm[b]] for b in range(B)], 0)

    def slice_rows(self, row_slice):
        return PermutedTable(self.rows(row_slice), self.perm, device=self.device, view=self.view)

    def concat_rows(self, other):
        r0 = self.rows(slice(None))
        r1 = other.rows(slice(None)).to(self.dtype)
        return PermutedTable(torch.cat([r0, r1], dim=-2), self.perm, device=self.device, view=self.view)


def _refine_chunk_rows(N_tot, m, E, device):
    """Row chunk size for RowRefinement.forward_mne: 512k cells (VRAM-clamped) avoids tiny launch-bound chunks
    at wide m (e.g. m=500 -> 1024 rows instead of 128) while staying safe on 8 GB GPUs."""
    if N_tot * m <= 65_536:
        return min(N_tot, SDPA_MAX_BATCH)
    cell_budget = 524_288
    if device.type == "cuda":
        vram_cells = int(0.20 * cuda_spare_bytes(device)) // max(1, 8 * E)
        cell_budget = max(65_536, min(cell_budget, vram_cells))
    step = max(64, (cell_budget // max(1, m)) // 32 * 32)
    return min(N_tot, SDPA_MAX_BATCH, step)


def _kv_mb_to_bm(kv, m, B):
    if B == 1:
        return kv
    return [tuple(t.unflatten(0, (m, B)).transpose(0, 1).flatten(0, 1).contiguous() for t in pair) for pair in kv]


def _kv_bm_to_mb(kv, B, m):
    if B == 1:
        return kv
    return [tuple(t.unflatten(0, (B, m)).transpose(0, 1).flatten(0, 1).contiguous() for t in pair) for pair in kv]


class CellEmbedder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        G = len(cfg.group_offsets)
        self.offsets = cfg.group_offsets
        self.n_ecdf_freq = cfg.n_ecdf_freq
        self.cell_embed = cfg.cell_embed
        if cfg.cell_embed == "fourier":
            self.freq = nn.Parameter(torch.randn(G, cfg.n_freq) * 2.0)
            self.fourier = nn.Linear(2 * cfg.n_freq, cfg.col_dim, bias=False)
        else:
            # RaBEL's verified sweep favors 64 uniform kernels and fixed sigma=1.
            # The range is adapted to LightPFN's already soft-clipped z scores.
            self.register_buffer("rbf_centers", torch.linspace(-5.0, 5.0, 64))
            self.rbf = nn.Linear(64, cfg.col_dim, bias=False)
        self.meta = nn.Linear(G * (2 + 2 * cfg.n_ecdf_freq), cfg.col_dim, bias=False)
        self.norm = nn.LayerNorm(cfg.col_dim)
        if cfg.cat_adapter:
            # Categorical group members use their own frequencies and projection (Kumo Tabular); copies
            # of the numerical ones (init_cat_adapter) make the adapter start as the plain model.
            self.cat_freq = nn.Parameter(self.freq.detach().clone())
            self.cat_fourier = nn.Linear(2 * cfg.n_freq, cfg.col_dim, bias=False)
            self.cat_fourier.weight.data.copy_(self.fourier.weight.data)

    @staticmethod
    def _midranks_u16(vals, idx, c, valid_t, pos_row=None, zero_i32=None):
        """Exact tie-aware training mid-ranks (n, k) uint16 from sorted (k, n) vals/idx."""
        k, n = vals.shape
        dev = vals.device
        if pos_row is None:
            pos_row = torch.arange(n, device=dev, dtype=torch.int32)
        if zero_i32 is None:
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32)
        diff_prev = torch.ones((k, n), device=dev, dtype=torch.bool)
        if n > 1:
            diff_prev[:, 1:] = vals[:, 1:] != vals[:, :-1]
        lo = torch.where(diff_prev, pos_row[None], zero_i32).cummax(dim=-1).values
        diff_next = torch.ones((k, n), device=dev, dtype=torch.bool)
        if n > 1:
            diff_next[:, :-1] = vals[:, :-1] != vals[:, 1:]
        hi_rev = torch.where(diff_next.flip(-1), pos_row[None], zero_i32).cummax(dim=-1).values.flip(-1)
        hi = n - hi_rev
        denom = c[:, None].clamp(min=1).float()
        r_sorted = ((lo.float() + hi.float()) * (0.5 / denom)).clamp(0.0, 1.0)
        r_sorted = torch.where(c[:, None] > 0, r_sorted, 0.5)
        r_orig = torch.empty_like(r_sorted)
        r_orig.scatter_(1, idx, r_sorted)
        r_orig = torch.where(valid_t, r_orig, 0.5)
        return torch.round(r_orig.t() * 65535.0).to(torch.uint16)

    @staticmethod
    @torch.no_grad()
    def stats(x_train, compute_r_train=False):
        """Column statistics of the training rows (NaN ignored). x_train: (B, n, m).
        With compute_r_train=True and B == 1, also derives exact uint16 training mid-ranks (n, m)
        directly from the sort so multi-estimator passes skip searchsorted completely."""
        B, n, m = x_train.shape
        dev = x_train.device
        want_r = bool(compute_r_train and B == 1 and n > 0 and m > 0)
        # Chunk across columns on large tables so sort's int64 indices stay bounded (<~64 MB).
        if B * n * m > 8_000_000 and m > 1:
            step = max(1, 8_000_000 // max(1, B * n))
            mean = torch.empty(B, m, device=dev, dtype=torch.float32)
            std = torch.empty(B, m, device=dev, dtype=torch.float32)
            cnt = torch.empty(B, m, device=dev, dtype=torch.long)
            srt = torch.empty(B, m, n, device=dev, dtype=torch.float32)
            r_train = torch.empty(n, m, device=dev, dtype=torch.uint16) if want_r else None
            pos_row = torch.arange(n, device=dev, dtype=torch.int32) if want_r else None
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32) if want_r else None
            for j in range(0, m, step):
                j1 = min(m, j + step)
                x = x_train[:, :, j:j1].float()
                valid = ~torch.isnan(x)
                c = valid.sum(1)
                x0 = torch.where(valid, x, 0.0)
                mu = x0.sum(1) / c.clamp(min=1)
                var = (torch.where(valid, x - mu[:, None], 0.0) ** 2).sum(1) / (c - 1).clamp(min=1)
                mean[:, j:j1] = mu
                std[:, j:j1] = var.sqrt()
                cnt[:, j:j1] = c
                vals, idx = torch.where(valid, x, float("inf")).transpose(1, 2).sort(-1)
                srt[:, j:j1] = vals
                if want_r:
                    r_train[:, j:j1] = CellEmbedder._midranks_u16(vals[0], idx[0], c[0], valid[0].t(), pos_row, zero_i32)
            out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
            if want_r:
                out["r_train"] = r_train
            return out
        x = x_train.float()
        valid = ~torch.isnan(x)
        cnt = valid.sum(1)  # (B, m)
        x0 = torch.where(valid, x, 0.0)
        mean = x0.sum(1) / cnt.clamp(min=1)
        var = (torch.where(valid, x - mean[:, None], 0.0) ** 2).sum(1) / (cnt - 1).clamp(min=1)
        std = var.sqrt()
        vals, idx = torch.where(valid, x, float("inf")).transpose(1, 2).sort(-1)
        srt = vals.contiguous()  # (B, m, n)
        out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
        if want_r:
            out["r_train"] = CellEmbedder._midranks_u16(vals[0], idx[0], cnt[0], valid[0].t())
        return out

    @staticmethod
    @torch.no_grad()
    def stats_streaming(x_source, device, offload_sorted=False, compute_r_train=True, r_train_cpu=False):
        """Memory-bounded column statistics for a single big table (n, m) or (1, n, m) on GPU or CPU.

        Computes mean/std/cnt on `device`, places `sorted` on pinned CPU RAM when `offload_sorted=True`
        (freeing 4*n*m bytes of VRAM during fit), and optionally derives exact tie-aware training mid-ranks
        `r_train` (n, m) uint16 directly from the sort in O(n) so streaming training passes skip searchsorted.
        """
        dev = torch.device(device)
        x2d = x_source[0] if x_source.ndim == 3 else x_source
        n, m = x2d.shape
        step = max(1, 8_000_000 // max(1, n))
        mean = torch.empty(1, m, device=dev, dtype=torch.float32)
        std = torch.empty(1, m, device=dev, dtype=torch.float32)
        cnt = torch.empty(1, m, device=dev, dtype=torch.long)
        srt_dev = torch.device("cpu") if offload_sorted else dev
        # Never pin multi-GiB CPU buffers: cudaHostAlloc/mlock can trigger container OOM on huge wide tables.
        pin_srt = offload_sorted and dev.type == "cuda" and (n * m * 4) < (1 << 30)
        srt = torch.empty(1, m, n, device=srt_dev, dtype=torch.float32, pin_memory=pin_srt)
        r_train = None
        if compute_r_train:
            r_dev = torch.device("cpu") if r_train_cpu else dev
            pin_r = r_train_cpu and dev.type == "cuda" and (n * m * 2) < (1 << 30)
            r_train = torch.empty(n, m, device=r_dev, dtype=torch.uint16, pin_memory=pin_r)
            pos_row = torch.arange(n, device=dev, dtype=torch.int32)
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32)
        for j in range(0, m, step):
            j1 = min(m, j + step)
            k = j1 - j
            x_col = x2d[:, j:j1]
            x = (x_col.to(dev, dtype=torch.float32, non_blocking=x_col.is_pinned())
                 if x_col.device != dev else x_col.float())
            valid = ~torch.isnan(x)
            c = valid.sum(0)
            x0 = torch.where(valid, x, 0.0)
            mu = x0.sum(0) / c.clamp(min=1)
            var = (torch.where(valid, x - mu[None], 0.0) ** 2).sum(0) / (c - 1).clamp(min=1)
            mean[0, j:j1] = mu
            std[0, j:j1] = var.sqrt()
            cnt[0, j:j1] = c
            vals, idx = torch.where(valid, x, float("inf")).t().sort(-1)  # (k, n)
            if offload_sorted:
                srt[0, j:j1].copy_(vals, non_blocking=pin_srt)
            else:
                srt[0, j:j1] = vals
            if compute_r_train:
                diff_prev = torch.ones((k, n), device=dev, dtype=torch.bool)
                if n > 1:
                    diff_prev[:, 1:] = vals[:, 1:] != vals[:, :-1]
                lo = torch.where(diff_prev, pos_row[None], zero_i32).cummax(dim=-1).values
                diff_next = torch.ones((k, n), device=dev, dtype=torch.bool)
                if n > 1:
                    diff_next[:, :-1] = vals[:, :-1] != vals[:, 1:]
                hi_rev = torch.where(diff_next.flip(-1), pos_row[None], zero_i32).cummax(dim=-1).values.flip(-1)
                hi = n - hi_rev
                denom = c[:, None].clamp(min=1).float()
                r_sorted = ((lo.float() + hi.float()) * (0.5 / denom)).clamp(0.0, 1.0)
                r_sorted = torch.where(c[:, None] > 0, r_sorted, 0.5)
                r_orig = torch.empty_like(r_sorted)
                r_orig.scatter_(1, idx, r_sorted)
                r_orig = torch.where(valid.t(), r_orig, 0.5)
                r_u16 = torch.round(r_orig.t() * 65535.0).to(torch.uint16)
                if r_train_cpu:
                    r_train[:, j:j1].copy_(r_u16, non_blocking=pin_r)
                else:
                    r_train[:, j:j1] = r_u16
        out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
        if compute_r_train:
            out["r_train"] = r_train
        return out

    @staticmethod
    def _normalize_plain(x, st):
        x = x.float()
        nan = torch.isnan(x)
        z = (x - st["mean"][:, None]) / (st["std"][:, None] + 1e-6)
        z = torch.where(nan | (st["std"][:, None] == 0), 0.0, 5.0 * torch.tanh(z / 5.0))
        q = torch.where(nan, 0.0, x).transpose(1, 2).contiguous()  # (B, m, n)
        srt = st["sorted"]
        q_s = q.to(srt.device) if srt.device != q.device else q
        if srt.shape[0] == 1 and q_s.shape[0] > 1:
            B, m, nq = q_s.shape
            q_flat = q_s.transpose(0, 1).contiguous().view(1, m, B * nq)
            lo = torch.searchsorted(srt, q_flat, right=False).view(m, B, nq).transpose(0, 1)
            hi = torch.searchsorted(srt, q_flat, right=True).view(m, B, nq).transpose(0, 1)
        else:
            lo = torch.searchsorted(srt, q_s, right=False)
            hi = torch.searchsorted(srt, q_s, right=True)
        if lo.device != q.device:
            lo, hi = lo.to(q.device), hi.to(q.device)
        cnt = st["cnt"][..., None]
        r = ((lo + hi).float() / 2 / cnt.clamp(min=1)).clamp(0, 1)
        r = torch.where(cnt > 0, r, 0.5).transpose(1, 2)
        r = torch.where(nan, 0.5, r)
        return z, r, nan.float()

    @staticmethod
    def normalize(x, st):
        """Returns z-score (soft-clipped), ECDF mid-rank in [0, 1] and NaN flag, each (B, n, m)."""
        if isinstance(x, PermutedTable):
            B, n, m = x.shape
            z1, r1, nan1 = CellEmbedder._normalize_plain(x.rows_batch(slice(None)), st)
            pe = x.perm[:, None].expand(B, n, m)
            if x.view is not None:
                return tuple(torch.gather(t[x.view], 2, pe) for t in (z1, r1, nan1))
            return tuple(torch.gather(t.expand(B, n, -1), 2, pe) for t in (z1, r1, nan1))
        if "perm" in st:
            p = st["perm"]  # (B, m) column permutation into shared base stats (V, m, ...)
            B, n, m = x.shape
            inv = torch.argsort(p, dim=1)
            x_base = torch.gather(x, 2, inv[:, None].expand(B, n, m))
            if "view" in st and st["sorted"].shape[0] > 1:
                v_idx = st["view"]
                z_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                r_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                n_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                for v in range(st["sorted"].shape[0]):
                    sel = (v_idx == v).nonzero(as_tuple=False).flatten()
                    if sel.numel() == 0:
                        continue
                    st_v = {k: st[k][v : v + 1] for k in ("mean", "std", "sorted", "cnt")}
                    zv, rv, nv = CellEmbedder._normalize_plain(x_base[sel], st_v)
                    z_out[sel], r_out[sel], n_out[sel] = zv, rv, nv
                z, r, nan = z_out, r_out, n_out
            else:
                z, r, nan = CellEmbedder._normalize_plain(x_base, st)
            pe = p[:, None].expand(B, n, m)
            return tuple(torch.gather(t, 2, pe) for t in (z, r, nan))
        return CellEmbedder._normalize_plain(x, st)

    @staticmethod
    def _sel_stats(st, idx, v=None):
        if v is None:
            return {k: st[k][:, idx if st[k].device == idx.device else idx.to(st[k].device)]
                    for k in ("mean", "std", "sorted", "cnt")}
        return {k: st[k][v : v + 1, idx if st[k].device == idx.device else idx.to(st[k].device)]
                for k in ("mean", "std", "sorted", "cnt")}

    def embed_slice_triton(self, x, st, row_slice, col_start, col_end, catg, dt, *,
                           layout="bnme", lbl=None, out_buf=None, nx_buf=None, eps_rms=None, do_rms=False,
                           pre_zrn=None):
        """Fused Triton CellEmbedder directly from raw x (tensor or PermutedTable) -> bnme / bmne / mbne."""
        B, _, m = x.shape
        lazy = isinstance(x, PermutedTable)
        col_end = m if col_end is None else min(col_end, m)
        T_sub = col_end - col_start
        if pre_zrn is not None:
            z_u, r_u, nan_u, perm, view = pre_zrn
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=col_start, col_end=col_end, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=perm, view=view,
            )
        x_sub = x.rows_batch(row_slice) if lazy else x[:, row_slice]
        if col_start == 0 and col_end == m:
            if lazy:
                z_u, r_u, nan_u = self._normalize_plain(x_sub, st)
                perm, view = x.perm, x.view
            else:
                z_u, r_u, nan_u = self.normalize(x_sub, st)
                perm, view = None, None
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=0, col_end=m, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=perm, view=view,
            )
        if lazy and B > 1:
            z_u, r_u, nan_u = self._normalize_plain(x_sub, st)
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=col_start, col_end=col_end, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=x.perm, view=x.view,
            )
        src_cols = (torch.arange(T_sub + 3, device=x.device) + col_start) % m
        x_u = x_sub[:, :, x.perm[0, src_cols]] if lazy else x_sub[:, :, src_cols]
        if "perm" not in st:
            z_u, r_u, nan_u = self._normalize_plain(x_u, self._sel_stats(st, src_cols))
        elif B == 1:
            v0 = int(st["view"][0]) if ("view" in st and st["sorted"].shape[0] > 1) else None
            z_u, r_u, nan_u = self._normalize_plain(x_u, self._sel_stats(st, st["perm"][0, src_cols], v=v0))
        else:
            p_u = st["perm"][:, src_cols]
            vl = st["view"].tolist() if ("view" in st and st["sorted"].shape[0] > 1) else None
            parts = [self._normalize_plain(x_u[b : b + 1], self._sel_stats(st, p_u[b], v=None if vl is None else int(vl[b])))
                     for b in range(B)]
            z_u, r_u, nan_u = (torch.cat([t[i] for t in parts], 0) for i in range(3))
        cat_m = None if catg is None else catg[:, 0, src_cols, 0].expand(B, T_sub + 3)
        return _triton.fused_cell_embed_zrn(
            z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
            col_start=0, col_end=T_sub, layout=layout,
            out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms,
        )

    def embed_slice(self, x, st, d=None, row_slice=slice(None), col_start=0, col_end=None, catg=None, stride=1):
        """Cell embeddings (B, nr, T_sub, E) for rows row_slice and tokens [col_start, col_end),
        normalizing only the raw columns referenced by those tokens (avoids materializing grouped)."""
        B, _, m = x.shape
        if (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_cell_embed(self, dt, d, catg, stride, allow_cat=True):
                ce = m if col_end is None else min(col_end, m)
                nr_est = (x.shape[1] if row_slice == slice(None)
                          else len(range(*row_slice.indices(x.shape[1]))) if isinstance(row_slice, slice)
                          else len(row_slice))
                if B * nr_est * (ce - col_start) >= 4096:
                    return self.embed_slice_triton(x, st, row_slice, col_start, ce, catg, dt, layout="bnme")
        lazy = isinstance(x, PermutedTable)
        x_sub = x.rows_batch(row_slice) if lazy else x[:, row_slice]
        nr = x_sub.shape[1]
        idx_all = self.group_index(d, B, m, x.device, stride)
        T_total = idx_all.shape[1]
        col_end = T_total if col_end is None else min(col_end, T_total)
        idx = idx_all[:, col_start:col_end]
        T_sub, G = idx.shape[1:]
        if col_start == 0 and col_end == T_total:
            if lazy:  # x_sub is already in the order of the base stats
                pe = x.perm[:, None].expand(B, nr, m)
                z1, r1, nan1 = self._normalize_plain(x_sub, st)
                if x.view is not None:
                    z_u, r_u, nan_u = (torch.gather(t[x.view], 2, pe) for t in (z1, r1, nan1))
                else:
                    z_u, r_u, nan_u = (torch.gather(t.expand(B, nr, -1), 2, pe) for t in (z1, r1, nan1))
            else:
                z_u, r_u, nan_u = self.normalize(x_sub, st)
            inv = idx
        else:
            uniq, inv = torch.unique(idx, return_inverse=True)
            if lazy:
                if B == 1:
                    v0 = 0 if x.view is None else int(x.view[0])
                    x_u = x_sub[v0 : v0 + 1, :, x.perm[0, uniq]]
                elif x.view is not None:
                    vl = x.view.tolist()
                    x_u = torch.stack([x_sub[int(vl[b]), :, x.perm[b, uniq]] for b in range(B)], 0)
                else:
                    x_u = torch.stack([x_sub[0, :, x.perm[b, uniq]] for b in range(B)], 0)
            else:
                x_u = x_sub[:, :, uniq]
            if "perm" not in st:
                st_u = self._sel_stats(st, uniq)
                z_u, r_u, nan_u = self._normalize_plain(x_u, st_u)
            elif B == 1:
                v0 = int(st["view"][0]) if ("view" in st and st["sorted"].shape[0] > 1) else None
                st_u = self._sel_stats(st, st["perm"][0, uniq], v=v0)
                z_u, r_u, nan_u = self._normalize_plain(x_u, st_u)
            else:
                p_u = st["perm"][:, uniq]
                vl = st["view"].tolist() if ("view" in st and st["sorted"].shape[0] > 1) else None
                parts = [self._normalize_plain(x_u[b : b + 1], self._sel_stats(st, p_u[b], v=None if vl is None else int(vl[b])))
                         for b in range(B)]
                z_u, r_u, nan_u = (torch.cat([t[i] for t in parts], 0) for i in range(3))
        gidx = inv.view(B, 1, T_sub * G).expand(B, nr, T_sub * G)
        z, r, nan = (torch.gather(t, 2, gidx).view(B, nr, T_sub, G) for t in (z_u, r_u, nan_u))
        cg = None if catg is None else catg[:, :, col_start:col_end]
        return self.embed(z, r, nan, catg=cg)

    def group_index(self, d, B, m, device, stride=1):
        """Features of every token's group, (B, T, G) with T = ceil(m / stride) tokens (stride 1: T = m)."""
        j = torch.arange(0, m, stride, device=device)[None]
        d = torch.full((B, 1), m, device=device) if d is None else d.to(device)[:, None]
        return torch.stack([torch.where(j < d, (j + o) % d, j) for o in self.offsets], -1)

    def group_mask(self, cat, d=None, stride=1):
        """cat: (B, m) bool categorical columns -> (B, 1, T, G): which members of each token's group are."""
        B, m = cat.shape
        idx = self.group_index(d, B, m, cat.device, stride)
        return torch.gather(cat, 1, idx.view(B, -1)).view(B, 1, idx.shape[1], -1)

    def grouped(self, x, st, d=None, mask=None, mask_token=None, stride=1):
        """z, ECDF rank and NaN flag of the group members of every token, each (B, n, T, G)."""
        B, n, m = x.shape
        if mask is not None and stride != 1:
            raise ValueError("cell masking needs token_stride 1")
        if mask is None:
            z, r, nan = self.normalize(x, st)
        else:
            if mask.shape != x.shape or mask.dtype != torch.bool or mask_token is None:
                raise ValueError("cell masking needs a bool mask matching x and a mask token")
            # Neutralize BEFORE circular grouping: otherwise a hidden value leaks into
            # the embeddings of its neighbors through the grouped z/ECDF/NaN features.
            z, r, nan = self.normalize(x.masked_fill(mask, 0.0), st)
            z, r, nan = (t.masked_fill(mask, 0.0) for t in (z, r, nan))
        idx = self.group_index(d, B, m, x.device, stride)
        T, G = idx.shape[1:]
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            # Gather on flattened (B*n, m) so the base tensor has dim 0 = B*n >= 2 (no B==1 guard on _base).
            gidx = idx.view(B, 1, T * G).expand(B, n, T * G).reshape(B * n, T * G)
            return tuple(torch.gather(t.reshape(B * n, m), 1, gidx).view(B, n, T, G) for t in (z, r, nan))
        gidx = idx.view(B, 1, T * G).expand(B, n, T * G)
        return tuple(torch.gather(t, 2, gidx).view(B, n, T, G) for t in (z, r, nan))

    def forward(self, x, st, d=None, mask=None, mask_token=None, catg=None, stride=1):
        if (mask is None and not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
                and x.numel() >= _triton.triton_min_cells()):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_cell_embed(self, dt, d, catg, stride, allow_cat=True):
                B, _, m = x.shape
                if isinstance(x, PermutedTable):
                    z, r, nan = self._normalize_plain(x.rows_batch(slice(None)), st)
                    perm, view = x.perm, x.view
                else:
                    z, r, nan = self.normalize(x, st)
                    perm, view = None, None
                cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
                return _triton.fused_cell_embed_zrn(z, r, nan, self, dt, cat_mask=cat_m, layout="bnme", perm=perm, view=view)
        out = self.embed(*self.grouped(x, st, d, mask, mask_token, stride), catg=catg)
        if mask is not None:
            out = torch.where(mask[..., None], mask_token.to(out.dtype), out)
        return out

    def embed(self, z, r, nan, catg=None):
        """Cell embeddings (B, n, m, E) from grouped features; cells are independent, so any slice
        of rows or columns of the features gives the same slice of the embeddings. catg (B, 1, m, G)
        (cat_adapter): categorical group members, embedded with the categorical Fourier weights."""
        return checkpoint_training(self, self._embed, z, r, nan, catg)

    def _embed_num(self, z, r, nan):
        if self.cell_embed == "fourier":
            ang = z[..., None] * self.freq  # (..., G, F), fp32
            value = self.fourier(torch.cat([ang.sin().sum(-2), ang.cos().sum(-2)], -1))  # (..., 2F) -> E
        else:
            kernels = torch.exp(-0.5 * (z[..., None] - self.rbf_centers).square())
            value = self.rbf(kernels.sum(-2))
        k = torch.pi * 2.0 ** torch.arange(self.n_ecdf_freq, device=z.device)
        rang = r[..., None] * k
        meta = torch.cat([z, nan, rang.sin().flatten(-2), rang.cos().flatten(-2)], -1)
        return self.norm(value + self.meta(meta))

    def _embed_cat(self, z, r, nan, catg):
        # Numerical members exactly as without the adapter, categorical ones through their own
        # weights: a table without categorical columns gets the plain embedding, bit for bit.
        freq = torch.where(catg[..., None], self.cat_freq, self.freq)
        ang = z[..., None] * freq
        s, c = ang.sin(), ang.cos()
        cm = catg[..., None]
        num = torch.cat([s.masked_fill(cm, 0.0).sum(-2), c.masked_fill(cm, 0.0).sum(-2)], -1)
        cat = torch.cat([s.masked_fill(~cm, 0.0).sum(-2), c.masked_fill(~cm, 0.0).sum(-2)], -1)
        value = self.fourier(num) + self.cat_fourier(cat)
        k = torch.pi * 2.0 ** torch.arange(self.n_ecdf_freq, device=z.device)
        rang = r[..., None] * k
        meta = torch.cat([z, nan, rang.sin().flatten(-2), rang.cos().flatten(-2)], -1)
        return self.norm(value + self.meta(meta))

    def _embed(self, z, r, nan, catg=None):
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            shape = z.shape[:-1]
            G = z.shape[-1]
            zf, rf, nanf = z.reshape(-1, G), r.reshape(-1, G), nan.reshape(-1, G)
            if catg is None:
                out = self._embed_num(zf, rf, nanf).view(*shape, -1)
            else:
                cf = catg.expand(*shape, G).reshape(-1, G)
                out = self._embed_cat(zf, rf, nanf, cf).view(*shape, -1)
        elif catg is None:
            out = self._embed_num(z, r, nan)
        else:
            out = self._embed_cat(z, r, nan, catg)
        if (not self.training and not torch.is_grad_enabled() and out.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")):
            out = out.to(torch.get_autocast_dtype("cuda"))
        return out


class CatStatsEmbed(nn.Module):
    """Embeds the category statistics of catstats.py: the class deviations through the label embedding of
    the column stage (so they live where the column stage adds the training labels, whatever the class ->
    slot map) and a projection, plus the count features. Both projections start at zero."""

    def __init__(self, cfg):
        super().__init__()
        self.ts = nn.Linear(cfg.col_dim, cfg.col_dim, bias=False)
        self.cnt = nn.Linear(N_COUNT, cfg.col_dim, bias=False)
        nn.init.zeros_(self.ts.weight)
        nn.init.zeros_(self.cnt.weight)

    def forward(self, feats, labels):
        """feats (B, n, m, C + N_COUNT), labels (B, C, E) label embeddings of the classes."""
        return checkpoint_training(self, self._forward, feats, labels)

    def _forward(self, feats, labels):
        C = labels.shape[1]
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            B, N, mc, Fw = feats.shape
            ff = feats.reshape(B, N * mc, Fw)
            ts = torch.einsum("bsc,bce->bse", ff[..., :C].to(labels.dtype), labels)
            return (self.ts(ts) + self.cnt(ff[..., C:].to(self.cnt.weight.dtype))).view(B, N, mc, -1)
        ts = torch.einsum("bnmc,bce->bnme", feats[..., :C].to(labels.dtype), labels)
        return self.ts(ts) + self.cnt(feats[..., C:].to(self.cnt.weight.dtype))


class ColumnStage(nn.Module):
    """ISAB over the rows of each column. Inducing points read the training cells only, so their
    states (col_kv) are all that test rows need."""

    def __init__(self, cfg):
        super().__init__()
        E = cfg.col_dim
        self.y_emb = OrthogonalEmbedding(cfg.label_slots, E)
        self.inducing = nn.ParameterList(nn.Parameter(torch.randn(cfg.n_inducing, E) * 0.02) for _ in range(cfg.col_blocks))
        self.ind_blocks = nn.ModuleList(Block(E, cfg.col_heads, cfg.ff_factor) for _ in range(cfg.col_blocks))
        self.cell_blocks = nn.ModuleList(Block(E, cfg.col_heads, cfg.ff_factor) for _ in range(cfg.col_blocks))

    def context(self, cells, y_slots, label=None):
        """label (B, n, E): the label embedding of the rows in place of y_emb(y_slots) (regression)."""
        B, n, m, E = cells.shape
        if label is None:
            label = self.y_emb(y_slots)
            if not self.training and not torch.is_grad_enabled() and cells.is_cuda and cells.dtype == torch.float16:
                label = label.to(cells.dtype)
        else:
            label = label.to(cells.dtype)
        x = (cells + label[:, :, None]).transpose(1, 2).reshape(B * m, n, E)
        if B * n * m >= _triton.triton_min_cells() and self._can_triton_context_mne(x):
            x = x.contiguous()
            x, col_kv = self.context_mne(x)
            return x.view(B, m, n, E).transpose(1, 2), col_kv
        col_kv = []
        for ind, ib, cb in zip(self.inducing, self.ind_blocks, self.cell_blocks):
            if (not self.training and not torch.is_grad_enabled() and fuse_enabled("colnorm")
                    and type(ib.norm_kv) is FoldedRMSNorm and type(cb.norm_q) is FoldedRMSNorm
                    and ib.norm_kv.eps == cb.norm_q.eps):
                nx = ib.norm_kv(x)
                h = ib(ind.expand(B * m, -1, -1), *ib.attn.keys_values(nx))
                kh, vh = cb.keys_values(h)
                x = x + cb.attn.attend(nx, kh, vh)
                x = x + cb.mlp(cb.norm_ff(x))
            else:
                h = ib(ind.expand(B * m, -1, -1), *ib.keys_values(x))
                kh, vh = cb.keys_values(h)
                x = cb(x, kh, vh)
            col_kv.append((kh, vh))
        return x.view(B, m, n, E).transpose(1, 2), col_kv

    def _can_triton_mne(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16)
                and x.shape[-1] in (64, 128) and bool(self.cell_blocks)
                and all(type(cb.norm_q) is FoldedRMSNorm and type(cb.norm_ff) is FoldedRMSNorm
                        and cb.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        and cb.attn.q.bias is None and cb.attn.out.bias is None
                        and cb.mlp.fc1.bias is None and cb.mlp.fc2.bias is None
                        and not hasattr(cb.attn, "q_norm") and cb.attn.scaling is None
                        for cb in self.cell_blocks)
                and _triton.triton_enabled("triton_col")
                and not _triton.any_broken("col_attn_out_res_rmsnorm", "mlp_res_rmsnorm", "rmsnorm_3d",
                                           "qproj_split", "out4d_res_rmsnorm"))

    def _can_triton_context_mne(self, x):
        return (self._can_triton_mne(x) and fuse_enabled("colnorm")
                and not _triton.is_broken("kvproj_split")
                and all(type(ib.norm_kv) is FoldedRMSNorm and ib.norm_kv.eps == cb.norm_q.eps
                        and ib.attn.kv.bias is None and not hasattr(ib.attn, "k_norm")
                        and ib.attn.n_heads == cb.attn.n_heads and ib.attn.head_dim in (16, 32)
                        for ib, cb in zip(self.ind_blocks, self.cell_blocks)))

    def query_mne(self, x_mne, col_kv, *, nx_mne=None, blocks=None, q_buf=None, has_nx=False, return_nx=False):
        """Run cell_blocks in place on (Bm, N, E) fp16/bf16 (contiguous or strided) using fused Triton kernels."""
        Bm, N, E = x_mne.shape
        blks = self.cell_blocks if blocks is None else blocks
        if not blks:
            if return_nx:
                if not has_nx:
                    nx_mne = self.cell_blocks[0].norm_q(x_mne) if self.cell_blocks else x_mne
                return x_mne, nx_mne
            return x_mne
        H = blks[0].attn.n_heads
        D = E // H
        if nx_mne is None or nx_mne.shape != x_mne.shape or nx_mne.dtype != x_mne.dtype:
            nx_mne = torch.empty((Bm, N, E), device=x_mne.device, dtype=x_mne.dtype)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x_mne, blks[0].norm_q.eps, out=nx_mne)
        last = len(blks) - 1
        for bi, (cb, (kh, vh)) in enumerate(zip(blks, col_kv)):
            LK = kh.shape[2]
            if LK in (16, 32, 64) and D in (16, 32) and kh.stride(-1) == 1 and vh.stride(-1) == 1:
                _triton.col_attn_out_res_rmsnorm(
                    x_mne, nx_mne, kh, vh, cb.attn.q, cb.attn.out, cb.norm_ff.eps,
                    H, D, x_out=x_mne, nx_out=nx_mne,
                )
            else:
                if q_buf is None or q_buf.shape != (Bm, H, N, D) or q_buf.dtype != x_mne.dtype:
                    q_buf = torch.empty((Bm, H, N, D), device=x_mne.device, dtype=x_mne.dtype)
                _triton.qproj_split(nx_mne, cb.attn.q, q_buf, H, D)
                k_ = kh if kh.dtype == q_buf.dtype else kh.to(q_buf.dtype)
                v_ = vh if vh.dtype == q_buf.dtype else vh.to(q_buf.dtype)
                o4 = _layers.sdpa(q_buf, k_, v_)
                _triton.out4d_res_rmsnorm(o4, x_mne, cb.attn.out, cb.norm_ff.eps, H, D, x_out=x_mne, nx_out=nx_mne)
            need_next = bi < last or return_nx
            next_eps = blks[bi + 1].norm_q.eps if bi < last else blks[0].norm_q.eps
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, cb.mlp.fc1, cb.mlp.fc2, next_eps,
                                    do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
        return (x_mne, nx_mne) if return_nx else x_mne

    def context_mne(self, x_mne, *, nx_mne=None, has_nx=False, return_nx=False):
        """Run ind_blocks + cell_blocks in place on (Bm, N, E) fp16/bf16 (already label-added) using Triton."""
        Bm, N, E = x_mne.shape
        dt = x_mne.dtype
        H = self.cell_blocks[0].attn.n_heads
        D = E // H
        if nx_mne is None or nx_mne.shape != x_mne.shape or nx_mne.dtype != dt:
            nx_mne = torch.empty((Bm, N, E), device=x_mne.device, dtype=dt)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x_mne, self.cell_blocks[0].norm_q.eps, out=nx_mne)
        k_buf = torch.empty((Bm, H, N, D), device=x_mne.device, dtype=dt)
        v_buf = torch.empty((Bm, H, N, D), device=x_mne.device, dtype=dt)
        q_buf = None
        col_kv = []
        last = len(self.cell_blocks) - 1
        for bi, (ind, ib, cb) in enumerate(zip(self.inducing, self.ind_blocks, self.cell_blocks)):
            _triton.kvproj_split(nx_mne, ib.attn.kv, k_buf, v_buf, H, D)
            h = ib(ind.expand(Bm, -1, -1), k_buf, v_buf)
            kh, vh = cb.keys_values(h)
            col_kv.append((kh, vh))
            LK = kh.shape[2]
            if LK in (16, 32, 64) and D in (16, 32) and kh.stride(-1) == 1 and vh.stride(-1) == 1:
                _triton.col_attn_out_res_rmsnorm(
                    x_mne, nx_mne, kh, vh, cb.attn.q, cb.attn.out, cb.norm_ff.eps,
                    H, D, x_out=x_mne, nx_out=nx_mne,
                )
            else:
                if q_buf is None:
                    q_buf = torch.empty((Bm, H, N, D), device=x_mne.device, dtype=dt)
                _triton.qproj_split(nx_mne, cb.attn.q, q_buf, H, D)
                k_ = kh if kh.dtype == dt else kh.to(dt)
                v_ = vh if vh.dtype == dt else vh.to(dt)
                o4 = _layers.sdpa(q_buf, k_, v_)
                _triton.out4d_res_rmsnorm(o4, x_mne, cb.attn.out, cb.norm_ff.eps, H, D, x_out=x_mne, nx_out=nx_mne)
            need_next = bi < last or return_nx
            next_eps = self.cell_blocks[bi + 1].norm_q.eps if bi < last else self.cell_blocks[0].norm_q.eps
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, cb.mlp.fc1, cb.mlp.fc2, next_eps,
                                    do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
        del k_buf, v_buf, q_buf
        return (x_mne, col_kv, nx_mne) if return_nx else (x_mne, col_kv)

    def context_query_mne(self, x_mne, n, *, nx_mne=None, has_nx=False, return_nx=False, col_mask=None):
        """Run one-pass context_query in place on contiguous (Bm, N, E) fp16/bf16 using fused Triton kernels."""
        Bm, N, E = x_mne.shape
        dt = x_mne.dtype
        H = self.cell_blocks[0].attn.n_heads
        D = E // H
        if nx_mne is None or nx_mne.shape != x_mne.shape or nx_mne.dtype != dt:
            nx_mne = torch.empty((Bm, N, E), device=x_mne.device, dtype=dt)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x_mne, self.cell_blocks[0].norm_q.eps, out=nx_mne)
        k_buf = torch.empty((Bm, H, n, D), device=x_mne.device, dtype=dt)
        v_buf = torch.empty((Bm, H, n, D), device=x_mne.device, dtype=dt)
        q_buf = None
        last = len(self.cell_blocks) - 1
        for bi, (ind, ib, cb) in enumerate(zip(self.inducing, self.ind_blocks, self.cell_blocks)):
            _triton.kvproj_split(nx_mne[:, :n], ib.attn.kv, k_buf, v_buf, H, D)
            h = ib(ind.expand(Bm, -1, -1), k_buf, v_buf, mask=col_mask)
            kh, vh = cb.keys_values(h)
            LK = kh.shape[2]
            if LK in (16, 32, 64) and D in (16, 32) and kh.stride(-1) == 1 and vh.stride(-1) == 1:
                _triton.col_attn_out_res_rmsnorm(
                    x_mne, nx_mne, kh, vh, cb.attn.q, cb.attn.out, cb.norm_ff.eps,
                    H, D, x_out=x_mne, nx_out=nx_mne,
                )
            else:
                if q_buf is None:
                    q_buf = torch.empty((Bm, H, N, D), device=x_mne.device, dtype=dt)
                _triton.qproj_split(nx_mne, cb.attn.q, q_buf, H, D)
                k_ = kh if kh.dtype == dt else kh.to(dt)
                v_ = vh if vh.dtype == dt else vh.to(dt)
                o4 = _layers.sdpa(q_buf, k_, v_)
                _triton.out4d_res_rmsnorm(o4, x_mne, cb.attn.out, cb.norm_ff.eps, H, D, x_out=x_mne, nx_out=nx_mne)
            need_next = bi < last or return_nx
            next_eps = self.cell_blocks[bi + 1].norm_q.eps if bi < last else self.cell_blocks[0].norm_q.eps
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, cb.mlp.fc1, cb.mlp.fc2, next_eps,
                                    do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
        del k_buf, v_buf, q_buf
        return (x_mne, nx_mne) if return_nx else x_mne

    def query(self, cells, col_kv):
        B, n, m, E = cells.shape
        x = cells.transpose(1, 2).reshape(B * m, n, E)
        if B * n * m >= _triton.triton_min_cells() and self._can_triton_mne(x):
            x = x.contiguous()
            x = self.query_mne(x, col_kv)
            return x.view(B, m, n, E).transpose(1, 2)
        for cb, (kh, vh) in zip(self.cell_blocks, col_kv):
            x = cb(x, kh, vh)
        return x.view(B, m, n, E).transpose(1, 2)

    def _context_query_blocks(self, x, ctx_marker, col_mask=None):
        n = ctx_marker.shape[0]
        Bm = x.shape[0]
        for ind, ib, cb in zip(self.inducing, self.ind_blocks, self.cell_blocks):
            h = ib(ind.expand(Bm, -1, -1), *ib.keys_values(x[:, :n].contiguous()), mask=col_mask)
            x = cb(x, *cb.keys_values(h))
        return x

    def context_query(self, cells, n, y_slots, label=None, ind_mask=None):
        """context() of the first n rows of cells followed by query() of the others, in one pass:
        the inducing points read the first n rows only, and the cell blocks treat rows independently."""
        B, N, m, E = cells.shape
        if label is None:
            label = self.y_emb(y_slots)
            if not self.training and not torch.is_grad_enabled() and cells.is_cuda and cells.dtype == torch.float16:
                label = label.to(cells.dtype)
        else:
            label = label.to(cells.dtype)
        x = torch.cat([cells[:, :n] + label[:, :, None], cells[:, n:]], 1).transpose(1, 2).reshape(B * m, N, E)
        if not x.is_contiguous() or (getattr(self, "_compile_clean", False) and x._base is not None):
            x = x.clone(memory_format=torch.contiguous_format)
        col_mask = (None if ind_mask is None
                    else ind_mask[:, None, None, None, :].expand(B, m, 1, 1, n).reshape(B * m, 1, 1, n))
        if B * N * m >= _triton.triton_min_cells() and self._can_triton_context_mne(x):
            x = self.context_query_mne(x, n, col_mask=col_mask)
            return x.view(B, m, N, E).transpose(1, 2)
        x = self._context_query_blocks(x, torch.empty(n, device=cells.device, dtype=torch.bool), col_mask=col_mask)
        return x.view(B, m, N, E).transpose(1, 2)


def _weight_key(w):
    """Cache key for a weight tensor: tracks both storage address and in-place version (inference-mode safe)."""
    return (w.data_ptr(), -1 if w.is_inference() else w._version)


def _rot_bmm_weight(w, cos, sin, n_heads, head_dim, dtype, kv=False):
    """Fold per-feature interleaved RoPE rotations into a projection weight: (m, E, E) or (m, E, 2*E).

    Computed in fp32 before casting to `dtype`, turning separate projection + multi-kernel RoPE passes
    into one fused contiguous `torch.bmm` over features j = 0..m-1.
    """
    m = cos.shape[0]
    E = n_heads * head_dim
    if kv:
        wk = _rot_bmm_weight(w[:E], cos, sin, n_heads, head_dim, dtype, False)
        wv = w[E:].T.to(dtype)[None].expand(m, -1, -1)
        return torch.cat([wk, wv], dim=-1).contiguous()
    w4 = w.float().view(n_heads, head_dim // 2, 2, E)
    w0, w1 = w4[:, :, 0, :], w4[:, :, 1, :]
    c, s = cos.float()[:, None, :, None], sin.float()[:, None, :, None]
    wrot = torch.stack([w0[None] * c - w1[None] * s, w0[None] * s + w1[None] * c], dim=3).reshape(m, E, E)
    return wrot.transpose(1, 2).to(dtype).contiguous()


class RowStage(nn.Module):
    """Transformer over the features of each row; CLS tokens (no rotation) collect the row."""

    def __init__(self, cfg):
        super().__init__()
        self.n_cls, self.rope_base = cfg.n_cls, cfg.rope_base
        self.rope_interleaved = False  # set by LightPFN.folded()
        self.mode = cfg.row_mode
        self.cls = nn.Parameter(torch.randn(cfg.n_cls, cfg.col_dim) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_blocks))

    def _clear_rot_cache(self):
        self.__dict__.pop("_rot_cache", None)

    def _apply(self, fn, recurse=True):
        self._clear_rot_cache()
        return super()._apply(fn, recurse)

    def train(self, mode=True):
        self._clear_rot_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_rot_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_rot_cache", None)
        return state

    def _rot_weights(self, m, dtype, device):
        key = (m, dtype, device, _stream_key(device),
               tuple(_weight_key(b.attn.kv.weight) for b in self.blocks))
        cache = self.__dict__.setdefault("_rot_cache", OrderedDict())
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit[0]
        H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, device, False)
        W = torch.cat([_rot_bmm_weight(b.attn.kv.weight, cos, sin, H, D, dtype, kv=True)
                       for b in self.blocks], dim=-1).contiguous()
        _rot_cache_put(cache, key, W, W.numel() * W.element_size())
        return W

    def _rope(self, t):
        C = self.n_cls
        return torch.cat([t[:, :, :C], rope(t[:, :, C:], None, self.rope_base, self.rope_interleaved)], dim=2)

    def _can_triton_gather_row(self, dt):
        return (self.n_cls == 4 and bool(self.blocks)
                and dt in (torch.float16, torch.bfloat16)
                and self.blocks[0].attn.head_dim in (16, 32)
                and all(type(b.norm_q) is FoldedRMSNorm and type(b.norm_kv) is FoldedRMSNorm
                        and type(b.norm_ff) is FoldedRMSNorm and b.norm_q.eps == b.norm_kv.eps
                        and not hasattr(b.attn, "q_norm") and b.attn.scaling is None
                        and b.attn.out.bias is None and b.mlp.fc1.bias is None and b.mlp.fc2.bias is None
                        and b.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        for b in self.blocks)
                and _triton.triton_enabled("triton_row")
                and not _triton.any_broken("gather_attn_q4", "out_res_rmsnorm", "mlp_res_rmsnorm"))

    def _run_gather_row_q4(self, kv_all, N, dt):
        """Run all summary RowStage blocks directly on kv_all (m, N, 2*nb*E) via gather_attn_q4."""
        C = self.n_cls
        E = self.cls.shape[-1]
        nb = len(self.blocks)
        s_part = None
        ns = None
        for bi, blk in enumerate(self.blocks):
            if bi == 0:
                s0 = self.cls.to(dt)[None]  # (1, 4, E)
                ns0 = blk.norm_q(s0)
                k_s, v_s = blk.attn.keys_values(ns0)
                q_s = blk.attn.split(blk.attn.q(ns0))
                q_s = q_s.expand(N, -1, -1, -1)
                k_s = k_s.expand(N, -1, -1, -1)
                v_s = v_s.expand(N, -1, -1, -1)
                s_in = self.cls.to(dt).expand(N, C, E).contiguous()
            else:
                k_s, v_s = blk.attn.keys_values(ns)
                q_s = blk.attn.split(blk.attn.q(ns))
                s_in = s_part
            o_g = _triton.gather_attn_q4(q_s, kv_all, k_col_off=(2 * bi) * E, v_col_off=(2 * bi + 1) * E,
                                         ks=k_s, vs=v_s)
            s_part, ns_ff = _triton.out_res_rmsnorm(o_g, s_in, blk.attn.out, blk.norm_ff.eps,
                                                    x_out=None if bi == 0 else s_part, nx_out=ns)
            if bi < nb - 1:
                s_part, ns = _triton.mlp_res_rmsnorm(ns_ff, s_part, blk.mlp.fc1, blk.mlp.fc2,
                                                     self.blocks[bi + 1].norm_q.eps,
                                                     do_norm=True, x_out=s_part, nx_out=ns_ff)
            else:
                s_part = _triton.mlp_res_rmsnorm(ns_ff, s_part, blk.mlp.fc1, blk.mlp.fc2, None,
                                                 do_norm=False, x_out=s_part)
        return s_part

    def forward_mne(self, x_mne, mask=None, *, cn=None):
        """Summary RowStage directly on (m, N, E) fp16/bf16 (contiguous or strided; no N<->m transpose)."""
        m, N, E = x_mne.shape
        C = self.n_cls
        dt = x_mne.dtype
        H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
        nb = len(self.blocks)
        if cn is None:
            cn = self.blocks[0].norm_kv(x_mne).to(dt)
        elif cn.dtype != dt:
            cn = cn.to(dt)
        cn_bmm = (cn if (cn.stride(1) == E and cn.stride(2) == 1
                         and not torch.version.hip and fuse_enabled("bmmview"))
                  else cn.contiguous())
        s_part = self.cls.to(dt).expand(N, C, E)
        if m <= 1024 and m * E * E <= ROTBMM_MAX_MEE and fuse_enabled("rotbmm") and self.rope_interleaved:
            W_all = self._rot_weights(m, dt, x_mne.device)
            if mask is None and m <= 160 and self._can_triton_gather_row(dt):
                kv_all = torch.bmm(cn_bmm, W_all)
                s_part = self._run_gather_row_q4(kv_all, N, dt)
                return s_part.reshape(1, N, C * E)
            if fuse_enabled("rowkvbuf"):
                kv_buf = cn.new_empty(C + m, N, W_all.shape[-1])
                torch.bmm(cn_bmm, W_all, out=kv_buf[C:])
                kv_all = kv_buf.chunk(2 * nb, dim=-1)
                for bi, blk in enumerate(self.blocks):
                    k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                    k = kv_all[2 * bi].view(C + m, N, H, D).permute(1, 2, 0, 3)
                    v = kv_all[2 * bi + 1].view(C + m, N, H, D).permute(1, 2, 0, 3)
                    k[:, :, :C] = k_s
                    v[:, :, :C] = v_s
                    s_part = blk(s_part, k, v, mask)
                return s_part.reshape(1, N, C * E)
            kv_all = torch.bmm(cn_bmm, W_all).chunk(2 * nb, dim=-1)
            for bi, blk in enumerate(self.blocks):
                k_c = kv_all[2 * bi].view(m, N, H, D).permute(1, 2, 0, 3)
                v_c = kv_all[2 * bi + 1].view(m, N, H, D).permute(1, 2, 0, 3)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                s_part = blk(s_part, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mask)
            return s_part.reshape(1, N, C * E)
        if self.rope_interleaved and _triton.triton_enabled("triton_row") and D in (16, 32, 64, 128):
            cos, sin = rope_tables(m, D, self.rope_base, torch.float32, x_mne.device, False)
            cos, sin = cos.contiguous(), sin.contiguous()
            k_buf = cn.new_empty(N, H, C + m, D)
            v_buf = cn.new_empty(N, H, C + m, D)
            for blk in self.blocks:
                kv_c = blk.attn.kv(cn)  # (m, N, 2*E)
                _triton.rope_perm_kv(kv_c, cos, sin, k_buf[:, :, C:], v_buf[:, :, C:], 0, E)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                k_buf[:, :, :C] = k_s
                v_buf[:, :, :C] = v_s
                s_part = blk(s_part, k_buf, v_buf, mask)
            return s_part.reshape(1, N, C * E)
        return self.forward(x_mne.transpose(0, 1)[None], None, False)

    def forward(self, cells, d=None, has_padding=None, return_cells=False):
        B, n, m, E = cells.shape
        C = self.n_cls
        mask = None
        # Training supplies the exact decision from CPU metadata. Other callers
        # retain the original automatic padding detection.
        if d is not None and (bool((d < m).any()) if has_padding is None else has_padding):
            valid = torch.arange(m, device=cells.device)[None] < d.to(cells.device)[:, None]  # (B, m)
            valid = torch.cat([torch.ones(B, C, dtype=torch.bool, device=cells.device), valid], 1)
            mask = valid[:, None, None, None, :].expand(B, n, 1, 1, C + m).reshape(B * n, 1, 1, C + m)
        if (self.mode == "summary" and not return_cells and not self.training
                and not torch.is_grad_enabled() and cells.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("rowsum")):
            cells_flat = cells.reshape(B * n, m, E)
            summary = self.cls.to(cells.dtype).expand(B * n, C, E)
            shared_norm = all(type(b.norm_kv) is FoldedRMSNorm and b.norm_kv.eps == self.blocks[0].norm_kv.eps
                              for b in self.blocks)
            if (shared_norm and self.rope_interleaved and fuse_enabled("rotbmm") and self.blocks
                    and B * n >= 256 and m >= 2 and m * E * E <= ROTBMM_MAX_MEE):
                dt = torch.get_autocast_dtype("cuda")
                W_all = self._rot_weights(m, dt, cells.device)
                H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
                nb, N = len(self.blocks), B * n
                step = min(SDPA_MAX_BATCH, max(256, (1 << 29) // max(1, m * nb * E * 2)))
                parts = []
                use_q4 = (mask is None and m <= 160 and B * n * m >= _triton.triton_min_cells()
                          and self._can_triton_gather_row(dt))
                for i in range(0, N, step):
                    i1 = min(N, i + step)
                    ni = i1 - i
                    cn = self.blocks[0].norm_kv(cells_flat[i:i1]).to(dt)
                    s_part = summary[i:i1]
                    mi = None if mask is None else mask[i:i1]
                    if use_q4:
                        kv_all = torch.bmm(_batch_t(cn), W_all)
                        parts.append(self._run_gather_row_q4(kv_all, ni, dt))
                        continue
                    if fuse_enabled("rowkvbuf"):
                        # The cell keys/values go straight into rows C: of one buffer whose first C rows take each
                        # block's summary keys/values: no per-block concatenation copy of the m cell keys.
                        kv_buf = cn.new_empty(C + m, ni, W_all.shape[-1])
                        torch.bmm(_batch_t(cn), W_all, out=kv_buf[C:])
                        kv_all = kv_buf.chunk(2 * nb, dim=-1)
                        for bi, blk in enumerate(self.blocks):
                            k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                            k = kv_all[2 * bi].view(C + m, ni, H, D).permute(1, 2, 0, 3)
                            v = kv_all[2 * bi + 1].view(C + m, ni, H, D).permute(1, 2, 0, 3)
                            k[:, :, :C] = k_s
                            v[:, :, :C] = v_s
                            s_part = blk(s_part, k, v, mi)
                        parts.append(s_part)
                        continue
                    kv_all = torch.bmm(_batch_t(cn), W_all).chunk(2 * nb, dim=-1)
                    for bi, blk in enumerate(self.blocks):
                        k_c = kv_all[2 * bi].view(m, ni, H, D).permute(1, 2, 0, 3)
                        v_c = kv_all[2 * bi + 1].view(m, ni, H, D).permute(1, 2, 0, 3)
                        k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                        s_part = blk(s_part, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mi)
                    parts.append(s_part)
                return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)).reshape(B, n, C * E)
            cells_norm = self.blocks[0].norm_kv(cells_flat) if shared_norm else None
            for blk in self.blocks:
                cn = cells_norm if shared_norm else blk.norm_kv(cells_flat)
                k_c, v_c = blk.attn.keys_values(cn)
                k_c = rope(k_c, None, self.rope_base, self.rope_interleaved)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(summary))
                summary = blk(summary, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mask)
            return summary.reshape(B, n, C * E)
        x = torch.cat([self.cls.to(cells.dtype).expand(B * n, C, E), cells.reshape(B * n, m, E)], dim=1)
        q_dtype = (torch.get_autocast_dtype(cells.device.type)
                   if torch.is_autocast_enabled(cells.device.type) else cells.dtype)
        tables = rope_tables(m, self.blocks[0].attn.head_dim, self.rope_base, q_dtype, cells.device,
                             self.rope_interleaved) if self.blocks else None
        if x.shape[0] > SDPA_MAX_BATCH:
            parts = []
            for i in range(0, x.shape[0], SDPA_MAX_BATCH):
                mi = None if mask is None else mask[i : i + SDPA_MAX_BATCH]
                parts.append(self._run_blocks(x[i : i + SDPA_MAX_BATCH], tables, mi))
            x = torch.cat(parts, dim=0)
        else:
            x = self._run_blocks(x, tables, mask)
        rows = x[:, :C].reshape(B, n, C * E)
        if return_cells:
            return rows, x[:, C:].reshape(B, n, m, E)
        return rows

    def _run_blocks(self, x, tables, mask):
        C = self.n_cls
        q_rt = (tables, self.rope_interleaved, C)
        for blk in self.blocks:
            if self.mode == "self_attention":
                k, v = blk.keys_values(x)
                x = blk(x, apply_rope_tables(k, tables, self.rope_interleaved, C), v, mask, q_rope_tables=q_rt)
            else:
                # Only C queries: cells stay fixed; summaries also attend to each other.
                k, v = blk.keys_values(x)
                summary = blk(x[:, :C], apply_rope_tables(k, tables, self.rope_interleaved, C), v, mask)
                x = torch.cat([summary, x[:, C:]], dim=1)
        return x


class RowRefinement(nn.Module):
    """Temporary summaries, independent broadcast/gather weights per round, final broadcast.

    Each row is processed independently. Feature attention is O(m*K), K=4;
    summaries are discarded before the second column stage and final compression.
    """

    def __init__(self, cfg):
        super().__init__()
        self.rope_base = cfg.rope_base
        self.rope_interleaved = False  # set by LightPFN.folded()
        self.summary = nn.Parameter(torch.randn(4, cfg.col_dim) * 0.02)
        self.broadcast = nn.ModuleList(
            Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_refine_rounds + 1))
        self.gather = nn.ModuleList(
            Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_refine_rounds))

    def _clear_rot_cache(self):
        self.__dict__.pop("_rot_cache", None)

    def _apply(self, fn, recurse=True):
        self._clear_rot_cache()
        return super()._apply(fn, recurse)

    def train(self, mode=True):
        self._clear_rot_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_rot_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_rot_cache", None)
        return state

    def _rot_weights(self, m, dtype, device):
        ptrs = (tuple(_weight_key(b.attn.q.weight) for b in self.broadcast),
                tuple(_weight_key(g.attn.kv.weight) for g in self.gather))
        key = (m, dtype, device, _stream_key(device), ptrs)
        cache = self.__dict__.setdefault("_rot_cache", OrderedDict())
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit[0]
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, device, False)
        Wq0 = _rot_bmm_weight(self.broadcast[0].attn.q.weight, cos, sin, H, D, dtype, kv=False)
        W3 = [torch.cat([_rot_bmm_weight(g.attn.kv.weight, cos, sin, H, D, dtype, kv=True),
                         _rot_bmm_weight(b.attn.q.weight, cos, sin, H, D, dtype, kv=False)], dim=-1).contiguous()
              for g, b in zip(self.gather, self.broadcast[1:])]
        entry = (Wq0, W3)
        nbytes = (Wq0.numel() + sum(w.numel() for w in W3)) * Wq0.element_size()
        _rot_cache_put(cache, key, entry, nbytes)
        return entry

    def _run_blocks_rotbmm(self, x, mask, Wq0, W3, dt):
        N, m, E = x.shape
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        bc0 = self.broadcast[0]
        ks0, vs0 = bc0.keys_values(self.summary.to(x.dtype)[None])
        ks0, vs0 = ks0.expand(N, -1, -1, -1), vs0.expand(N, -1, -1, -1)
        nx = bc0.norm_q(x).to(dt)
        q0 = torch.bmm(_batch_t(nx), Wq0).view(m, N, H, D).permute(1, 2, 0, 3)
        o = F.scaled_dot_product_attention(q0, ks0.to(q0.dtype), vs0.to(q0.dtype))
        x = x + bc0.attn.out(o.transpose(1, 2).reshape(N, m, E))
        x = x + bc0.mlp(bc0.norm_ff(x))
        s = self.summary.to(x.dtype).expand(N, -1, -1)
        for ga, bc, W_all in zip(self.gather, self.broadcast[1:], W3):
            nx = ga.norm_kv(x).to(dt)
            k_g, v_g, q_b = torch.bmm(_batch_t(nx), W_all).chunk(3, dim=-1)
            s = ga(s, k_g.view(m, N, H, D).permute(1, 2, 0, 3), v_g.view(m, N, H, D).permute(1, 2, 0, 3), mask)
            ks, vs = bc.keys_values(s)
            q_b = q_b.view(m, N, H, D).permute(1, 2, 0, 3)
            o = F.scaled_dot_product_attention(q_b, ks.to(q_b.dtype), vs.to(q_b.dtype))
            x = x + bc.attn.out(o.transpose(1, 2).reshape(N, m, E))
            x = x + bc.mlp(bc.norm_ff(x))
        return x

    def _run_blocks(self, x, s, tables, mask):
        q_rt = (tables, self.rope_interleaved, 0)
        for i, broadcast in enumerate(self.broadcast):
            x = broadcast(x, *broadcast.keys_values(s), q_rope_tables=q_rt)
            if i < len(self.gather):
                gather = self.gather[i]
                k, v = gather.keys_values(x)
                s = gather(s, apply_rope_tables(k, tables, self.rope_interleaved), v, mask)
        return x

    def _can_triton_mne(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16)
                and self.rope_interleaved and self.summary.shape[0] == 4
                and x.shape[-1] in (64, 128) and len(self.broadcast) == len(self.gather) + 1
                and self.broadcast[0].attn.head_dim in (16, 32, 64, 128)
                and all(type(g.norm_kv) is FoldedRMSNorm and type(b.norm_q) is FoldedRMSNorm
                        and type(b.norm_ff) is FoldedRMSNorm and g.norm_kv.eps == b.norm_q.eps
                        for g, b in zip(self.gather, self.broadcast[1:]))
                and type(self.broadcast[0].norm_q) is FoldedRMSNorm
                and type(self.broadcast[0].norm_ff) is FoldedRMSNorm
                and all(not hasattr(b.attn, "q_norm") and b.attn.scaling is None
                        and b.attn.q.bias is None and b.attn.out.bias is None
                        and b.mlp.fc1.bias is None and b.mlp.fc2.bias is None
                        and b.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        for b in self.broadcast)
                and _triton.triton_enabled("triton_refine")
                and not _triton.any_broken("bcast_out_res_rmsnorm_k4", "bcast_attn_k4",
                                           "mlp_res_rmsnorm", "rmsnorm_3d", "out_res_rmsnorm"))

    def _can_triton_gather_block(self, ga):
        return (type(ga.norm_q) is FoldedRMSNorm and type(ga.norm_ff) is FoldedRMSNorm
                and not hasattr(ga.attn, "q_norm") and ga.attn.scaling is None
                and ga.attn.out.bias is None and ga.mlp.fc1.bias is None and ga.mlp.fc2.bias is None
                and ga.mlp.fc1.weight.shape[0] in (64, 128, 256)
                and _triton.triton_enabled("triton_row")
                and not _triton.any_broken("gather_attn_q4", "out_res_rmsnorm", "mlp_res_rmsnorm"))

    def forward_mne(self, x_mne, mask=None, *, nx_mne=None, o_buf=None, has_nx=False):
        """In-place RowRefinement on (m, N, E) fp16/bf16 (contiguous or strided) with fused Triton kernels.

        Uses rotbmm for m <= 1024 (fits L2/ROT_CACHE) and single GEMM + in-register RoPE for wide m > 1024
        (e.g. m = 2000, zero rot_cache overhead). Eliminates o_buf via bcast_out_res_rmsnorm_k4 and replaces
        low-Lq FlashAttention gather with gather_attn_q4 for m <= 160.
        """
        m, N, E = x_mne.shape
        dt = x_mne.dtype
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        if (nx_mne is None or nx_mne.shape != x_mne.shape or nx_mne.dtype != dt
                or not nx_mne.is_contiguous()):
            nx_mne = torch.empty((m, N, E), device=x_mne.device, dtype=dt)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x_mne, self.broadcast[0].norm_q.eps, out=nx_mne)
        use_fused_bcast = D in (16, 32)
        if not use_fused_bcast and (o_buf is None or o_buf.shape != x_mne.shape or o_buf.dtype != dt):
            o_buf = torch.empty((m, N, E), device=x_mne.device, dtype=dt)
        use_rotbmm = m <= 1024 and m * E * E <= ROTBMM_MAX_MEE and fuse_enabled("rotbmm")
        bc0 = self.broadcast[0]
        ks0, vs0 = bc0.keys_values(self.summary.to(dt)[None])
        n_rounds = len(self.gather)
        if use_rotbmm:
            Wq0, W3 = self._rot_weights(m, dt, x_mne.device)
            q0 = torch.bmm(nx_mne, Wq0)
            if use_fused_bcast:
                _triton.bcast_out_res_rmsnorm_k4(q0, ks0, vs0, x_mne, bc0.attn.out, bc0.norm_ff.eps,
                                                 q_col_off=0, x_out=x_mne, nx_out=nx_mne)
                del q0
            else:
                _triton.bcast_attn_k4(q0, ks0, vs0, q_col_off=0, out=o_buf)
                del q0
                _triton.out_res_rmsnorm(o_buf, x_mne, bc0.attn.out, bc0.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc0.mlp.fc1, bc0.mlp.fc2,
                                    self.gather[0].norm_kv.eps if n_rounds else None,
                                    do_norm=bool(n_rounds), x_out=x_mne, nx_out=nx_mne)
            use_q4_gather = (mask is None and m <= 160 and D in (16, 32)
                             and all(self._can_triton_gather_block(g) for g in self.gather))
            s = self.summary.to(dt).expand(N, -1, -1)
            ns = None
            for ri, (ga, bc, W_all) in enumerate(zip(self.gather, self.broadcast[1:], W3)):
                kvq = torch.bmm(nx_mne, W_all)
                if use_q4_gather:
                    if ri == 0:
                        qs = ga.attn.split(ga.attn.q(ga.norm_q(self.summary.to(dt)[None]))).expand(N, -1, -1, -1)
                        s_in = s.contiguous()
                    else:
                        qs = ga.attn.split(ga.attn.q(ns if ns is not None else ga.norm_q(s)))
                        s_in = s
                    o_g = _triton.gather_attn_q4(qs, kvq, k_col_off=0, v_col_off=E)
                    s, ns_ff = _triton.out_res_rmsnorm(o_g, s_in, ga.attn.out, ga.norm_ff.eps,
                                                       x_out=None if ri == 0 else s, nx_out=ns)
                    if type(bc.norm_kv) is FoldedRMSNorm:
                        s, ns = _triton.mlp_res_rmsnorm(ns_ff, s, ga.mlp.fc1, ga.mlp.fc2, bc.norm_kv.eps,
                                                        do_norm=True, x_out=s, nx_out=ns_ff)
                        ks, vs = bc.attn.keys_values(ns)
                        if not (ri + 1 < n_rounds and self.gather[ri + 1].norm_q.eps == bc.norm_kv.eps):
                            ns = None
                    else:
                        s = _triton.mlp_res_rmsnorm(ns_ff, s, ga.mlp.fc1, ga.mlp.fc2, None, do_norm=False, x_out=s)
                        ks, vs = bc.keys_values(s)
                        ns = None
                else:
                    k_g = kvq[:, :, :E].view(m, N, H, D).permute(1, 2, 0, 3)
                    v_g = kvq[:, :, E : 2 * E].view(m, N, H, D).permute(1, 2, 0, 3)
                    s = ga(s, k_g, v_g, mask)
                    ks, vs = bc.keys_values(s)
                if use_fused_bcast:
                    _triton.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x_mne, bc.attn.out, bc.norm_ff.eps,
                                                     q_col_off=2 * E, x_out=x_mne, nx_out=nx_mne)
                    del kvq
                else:
                    _triton.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, out=o_buf)
                    del kvq
                    _triton.out_res_rmsnorm(o_buf, x_mne, bc.attn.out, bc.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
                need_next = ri < n_rounds - 1
                next_eps = self.gather[ri + 1].norm_kv.eps if need_next else None
                _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc.mlp.fc1, bc.mlp.fc2, next_eps,
                                        do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
            return x_mne
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, x_mne.device, False)
        cos, sin = cos.contiguous(), sin.contiguous()
        q0 = F.linear(nx_mne, bc0.attn.q.weight if bc0.attn.q.weight.dtype == dt else bc0.attn.q.weight.to(dt))
        if use_fused_bcast:
            _triton.bcast_out_res_rmsnorm_k4(q0, ks0, vs0, x_mne, bc0.attn.out, bc0.norm_ff.eps,
                                             q_col_off=0, x_out=x_mne, nx_out=nx_mne, cos=cos, sin=sin)
            del q0
        else:
            _triton.bcast_attn_k4(q0, ks0, vs0, q_col_off=0, out=o_buf, cos=cos, sin=sin)
            del q0
            _triton.out_res_rmsnorm(o_buf, x_mne, bc0.attn.out, bc0.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
        _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc0.mlp.fc1, bc0.mlp.fc2,
                                self.gather[0].norm_kv.eps if n_rounds else None,
                                do_norm=bool(n_rounds), x_out=x_mne, nx_out=nx_mne)
        s = self.summary.to(dt).expand(N, -1, -1)
        k_g = x_mne.new_empty(N, H, m, D)
        v_g = x_mne.new_empty(N, H, m, D)
        for ri, (ga, bc) in enumerate(zip(self.gather, self.broadcast[1:])):
            w_kvq = _triton.cached_kvq_weight(ga.attn.kv.weight, bc.attn.q.weight)
            if w_kvq.dtype != dt:
                w_kvq = w_kvq.to(dt)
            kvq = F.linear(nx_mne, w_kvq)
            _triton.rope_perm_kv(kvq, cos, sin, k_g, v_g, 0, E)
            s = ga(s, k_g, v_g, mask)
            ks, vs = bc.keys_values(s)
            if use_fused_bcast:
                _triton.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x_mne, bc.attn.out, bc.norm_ff.eps,
                                                 q_col_off=2 * E, x_out=x_mne, nx_out=nx_mne, cos=cos, sin=sin)
                del kvq
            else:
                _triton.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, out=o_buf, cos=cos, sin=sin)
                del kvq
                _triton.out_res_rmsnorm(o_buf, x_mne, bc.attn.out, bc.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
            need_next = ri < n_rounds - 1
            next_eps = self.gather[ri + 1].norm_kv.eps if need_next else None
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc.mlp.fc1, bc.mlp.fc2, next_eps,
                                    do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
        return x_mne

    def forward(self, cells, d=None, has_padding=None):
        B, n, m, E = cells.shape
        x = cells.contiguous().view(B * n, m, E)
        mask = None
        if d is not None and (bool((d < m).any()) if has_padding is None else has_padding):
            valid = torch.arange(m, device=cells.device)[None] < d.to(cells.device)[:, None]
            mask = valid[:, None, None, None, :].expand(B, n, 1, 1, m).reshape(B * n, 1, 1, m)
        if B * n * m >= 4096 and m >= 2 and self._can_triton_mne(x):
            N = x.shape[0]
            step = _refine_chunk_rows(N, m, E, cells.device)
            if N <= step:
                xm = x.transpose(0, 1).contiguous()
                self.forward_mne(xm, mask)
                return xm.transpose(0, 1).reshape(B, n, m, E)
            parts = []
            for i in range(0, N, step):
                xm = x[i : i + step].transpose(0, 1).contiguous()
                mi = None if mask is None else mask[i : i + step]
                self.forward_mne(xm, mi)
                parts.append(xm.transpose(0, 1).contiguous())
            return torch.cat(parts, dim=0).reshape(B, n, m, E)
        if (not self.training and not torch.is_grad_enabled() and cells.is_cuda
                and torch.is_autocast_enabled("cuda") and self.rope_interleaved and fuse_enabled("rotbmm")
                and B * n >= 256 and m >= 2 and m * E * E <= ROTBMM_MAX_MEE
                and len(self.broadcast) == len(self.gather) + 1
                and all(type(g.norm_kv) is FoldedRMSNorm and type(b.norm_q) is FoldedRMSNorm
                        and g.norm_kv.eps == b.norm_q.eps
                        for g, b in zip(self.gather, self.broadcast[1:]))
                and all(not hasattr(b.attn, "q_norm") and b.attn.scaling is None for b in self.broadcast)):
            dt = torch.get_autocast_dtype("cuda")
            Wq0, W3 = self._rot_weights(m, dt, cells.device)
            N = x.shape[0]
            step = min(SDPA_MAX_BATCH, max(256, (1 << 29) // max(1, m * E * 3)))
            if N <= step:
                x = self._run_blocks_rotbmm(x, mask, Wq0, W3, dt)
            else:
                parts = [self._run_blocks_rotbmm(x[i : i + step], None if mask is None else mask[i : i + step],
                                                 Wq0, W3, dt)
                         for i in range(0, N, step)]
                x = torch.cat(parts, dim=0)
            return x.reshape(B, n, m, E)
        s = self.summary.to(cells.dtype).expand(B * n, -1, -1)
        q_dtype = (torch.get_autocast_dtype(cells.device.type)
                   if torch.is_autocast_enabled(cells.device.type) else cells.dtype)
        tables = rope_tables(m, self.broadcast[0].attn.head_dim, self.rope_base, q_dtype, cells.device,
                             self.rope_interleaved)
        if x.shape[0] > SDPA_MAX_BATCH:
            parts = []
            for i in range(0, x.shape[0], SDPA_MAX_BATCH):
                mi = None if mask is None else mask[i : i + SDPA_MAX_BATCH]
                parts.append(self._run_blocks(x[i : i + SDPA_MAX_BATCH], s[i : i + SDPA_MAX_BATCH], tables, mi))
            x = torch.cat(parts, dim=0)
        else:
            x = self._run_blocks(x, s, tables, mask)
        return x.reshape(B, n, m, E)


def _stratified_anchor_perm(B, n, K, device, y_order=None, training=False, anchor_seed=None):
    """GPU-native, zero-sync stratified row permutation for anchor-hub ICL.

    Groups rows by class (classification) or target value (regression) with random intra-class order,
    then maps position p to target rank ~= frac(p * phi) * n using exact 32-bit golden-ratio arithmetic
    (double argsort) so every contiguous K-row window has low-discrepancy class or quantile stratification, including cyclic windows.
    Deterministic at inference (fixed CPU generator seed 0, or explicit per-member anchor_seed for batch-size
    invariance across estimator groupings).
    """
    if training:
        u = torch.rand((B, n), device=device, dtype=torch.float32)
    elif anchor_seed is None:
        gen = torch.Generator(device="cpu").manual_seed(0)
        u = torch.rand((B, n), generator=gen, dtype=torch.float32).to(device)
    else:
        seeds = (anchor_seed,) * B if isinstance(anchor_seed, int) else tuple(anchor_seed)
        if len(seeds) != B:
            raise ValueError(f"anchor_seed length {len(seeds)} != batch size {B}")
        u = torch.stack([
            torch.rand((n,), generator=torch.Generator(device="cpu").manual_seed(int(s)), dtype=torch.float32)
            for s in seeds
        ], dim=0).to(device)
    if y_order is not None:
        if y_order.is_floating_point():
            key = y_order.float() + u * 1e-6
        else:
            key = y_order.float() + u * 0.999
        base = torch.argsort(key, dim=1)
    else:
        base = torch.argsort(u, dim=1)
    # Exact int64 golden-ratio Kronecker sequence: rank_of_pos[p] ~= frac(p * phi) * n for all n < 2^32.
    # Double argsort puts rank frac(p * phi) at position p, so every contiguous K-window (and cyclic roll)
    # covers all classes/quantiles uniformly even when n is not a multiple of K.
    pos = torch.arange(n, device=device, dtype=torch.int64)
    frac_key = (pos * 2654435769) & 0xFFFFFFFF  # round(((sqrt(5) - 1) / 2) * 2^32)
    rank_of_pos = torch.argsort(torch.argsort(frac_key))
    perm = base[:, rank_of_pos]
    inv = torch.argsort(perm, dim=1)
    return perm, inv


ICL_STREAM_BYTES = 1 << 30  # LowmemICLStream from this size of the fp32 ICL rows (~500k rows of the 27.5M model)


class LowmemICLStream:
    """The hybrid_ha context of ICLStage for n > K rows with one fp32 buffer of the rows (B, T + n, D) as the only
    O(n * dim) state. The rows (with their label embedding) arrive in context order, chunk by chunk, and go straight
    to their permuted place: neither the encoder rows nor their fp32 copy ever exist whole. The anchor rotation
    moves the rows in place, the blocks overwrite their input (Block.anchor_ctx_inplace,
    HedgehogBlock.forward_inplace), and the normalized output is gathered back into context order in chunks that a
    caller can turn directly into decoder keys (finish(row_fn)). Same operations per row as the branch of
    ICLStage.context."""

    def __init__(self, icl, y_slots, y_order, K, anchor_seed, n):
        self.icl, self.y_slots, self.K, self.n = icl, y_slots, K, n
        order_key = y_slots if y_order is None else y_order
        perm, self.inv = _stratified_anchor_perm(order_key.shape[0], n, K, order_key.device, order_key,
                                                 training=False, anchor_seed=anchor_seed)
        del perm
        self.x, self.filled = None, 0

    def add(self, r, label=None):
        """r (B, c, D): the next c rows of the context; label (B, c, D): their label embedding (regression)."""
        icl, (B, c, D) = self.icl, r.shape
        T, i = icl.thinking.shape[0], self.filled
        dtype = torch.float32 if r.dtype == torch.float16 else r.dtype  # the fp32 residual stream of context()
        if self.x is None:
            self.x = r.new_empty(B, T + self.n, D, dtype=dtype)
            self.x[:, :T] = icl.thinking.to(dtype)
        rows = r.to(dtype) + (icl.y_emb(self.y_slots[:, i : i + c]) if label is None else label.to(dtype))
        pos = self.inv[:, i : i + c] + T
        for b in range(B):
            self.x[b].index_copy_(0, pos[b], rows[b])
        self.filled = i + c

    def finish(self, row_fn=None):
        """Run the blocks. Returns (out, icl_kv): out is the normalized rows (B, n, D), or, with row_fn, the rows
        of row_fn(normalized chunk (B, c, D)) -> (B, H, c, d), as one (B, H, n, d)."""
        icl, K, n, x = self.icl, self.K, self.n, self.x
        self.x = None
        assert self.filled == n
        B, T, D = x.shape[0], icl.thinking.shape[0], x.shape[-1]
        hub_len = T + K
        icl_kv = []
        n_anchor = 0
        for blk in icl.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state_rows(x)
                x = blk.forward_inplace(x, *st)
                icl_kv.append(st)
            else:
                hub_start = (n_anchor * K) % n if (icl.anchor_rotate and n_anchor > 0) else 0
                n_anchor += 1
                x, k_hub, v_hub = blk.anchor_ctx_inplace(x, hub_len, hub_start=hub_start, n_thinking=T)
                k_hub = k_hub[:, : icl.kv_heads_test].contiguous()
                v_hub = v_hub[:, : icl.kv_heads_test].contiguous()
                icl_kv.append((k_hub, v_hub))
        idx = self.inv  # logical hub rotation never physically shifts data rows in x
        step = max(_layers.ICL_CHUNK_MIN_ROWS, _layers.ICL_CHUNK_TOKENS // max(1, B))
        out = None
        for i in range(0, n, step):
            h = icl.norm(torch.gather(x[:, T:], 1, idx[:, i : i + step, None].expand(-1, -1, D)))
            if row_fn is None:
                if out is None:
                    out = h.new_empty(B, n, h.shape[-1])
                out[:, i : i + step] = h
            else:
                k = row_fn(h).transpose(1, 2)  # (B, c, H, d), the row order of the projection
                if out is None:
                    out = k.new_empty(B, n, *k.shape[2:])
                out[:, i : i + step] = k
        return (out if row_fn is None else out.transpose(1, 2)), icl_kv


class ICLStage(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.icl_dim
        self.mode = cfg.icl_mode
        self.n_latents = cfg.icl_n_latents
        self.anchor_rotate = cfg.icl_anchor_rotate
        self.kv_heads_test = cfg.icl_kv_heads_test
        self.y_emb = OrthogonalEmbedding(cfg.label_slots, D)
        self.thinking = nn.Parameter(torch.randn(cfg.n_thinking, D) * 0.02)
        if self.mode in ("latent", "isab"):
            self.latents = nn.Parameter(torch.randn(cfg.icl_n_latents, D) * 0.02)
        depth = cfg.icl_blocks - cfg.icl_drop_blocks
        self.hybrid_layers = ()
        if self.mode == "isab":
            self.blocks = nn.ModuleList(
                ISABBlock(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                          ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        elif self.mode == "hedgehog":
            self.blocks = nn.ModuleList(
                HedgehogBlock(D, cfg.icl_heads, cfg.ff_factor, feat_dim=cfg.icl_n_latents,
                              ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        elif self.mode == "hybrid_ha":
            if cfg.icl_hybrid_layers:
                h_layers = tuple(sorted(set(cfg.icl_hybrid_layers)))
            elif depth <= 4:
                h_layers = (0,)
            elif depth <= 8:
                h_layers = (0, depth // 2)
            else:
                h_layers = (0, depth // 3, (2 * depth) // 3)
            if any(i < 0 or i >= depth for i in h_layers):
                raise ValueError(f"icl_hybrid_layers {h_layers} out of range for depth {depth}")
            self.hybrid_layers = h_layers
            h_set = set(h_layers)
            self.blocks = nn.ModuleList(
                (HedgehogBlock(D, cfg.icl_heads, cfg.ff_factor, feat_dim=cfg.icl_hedgehog_dim,
                               ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                 if i in h_set else
                 Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                       ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0)))
                for i in range(depth))
        elif self.mode == "head_hybrid":
            if cfg.icl_hybrid_layers:
                h_layers = tuple(sorted(set(cfg.icl_hybrid_layers)))
            elif depth >= 3:
                h_layers = tuple(range(1, depth - 1, 2))  # depth 7 -> (1, 3, 5); keeps layer 0 & last 100% sharp
            else:
                h_layers = (depth - 1,)
            if any(i < 0 or i >= depth for i in h_layers):
                raise ValueError(f"icl_hybrid_layers {h_layers} out of range for depth {depth}")
            self.hybrid_layers = h_layers
            h_set = set(h_layers)
            self.blocks = nn.ModuleList(
                (HybridHeadBlock(D, cfg.icl_heads, cfg.ff_factor, n_hedgehog_heads=cfg.icl_hedgehog_heads,
                                 feat_dim=cfg.icl_hedgehog_dim,
                                 ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                 if i in h_set else
                 Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                       ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0)))
                for i in range(depth))
        else:
            self.blocks = nn.ModuleList(
                Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                      ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        self.norm = nn.RMSNorm(D)
        hub_len = cfg.n_thinking + cfg.icl_n_latents
        for blk in self.blocks:
            blk._icl_kv_heads = cfg.icl_kv_heads_test
            blk._icl_hub_len = hub_len

    def _effective_anchors(self, anchor_k=None):
        if anchor_k is not None:
            return max(2, int(anchor_k))
        if not self.training:
            env = os.environ.get("LIGHTPFN_ICL_ANCHORS")
            if env:
                return max(2, int(env))
        return self.n_latents

    def context(self, r, y_slots, label=None, y_order=None, *, anchor_seed=None, anchor_k=None):
        if self.mode == "hybrid_ha":
            K = self._effective_anchors(anchor_k)
            if self.lowmem_context(r.shape[1], anchor_k=anchor_k):
                return self._hybrid_anchor_context_lowmem(r, label, y_slots, y_order, K, anchor_seed)
        if not self.training and r.dtype == torch.float16:
            r = r.float()  # keep the ICL residual stream in fp32 (tiny vs cell stages)
        B, n, D = r.shape
        T = self.thinking.shape[0]
        label = self.y_emb(y_slots) if label is None else label.to(r.dtype)
        x_ctx = r + label
        if self.mode == "latent":
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            icl_kv = []
            for blk in self.blocks:
                kv_all = blk.keys_values(torch.cat([z, x_ctx], dim=1))
                z = blk(z, *kv_all)
                kz, vz = blk.keys_values(z)
                x_ctx = blk(x_ctx, kz, vz)
                icl_kv.append((kz.contiguous(), vz.contiguous()))
            return self.norm(x_ctx), icl_kv
        if self.mode == "isab":
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            icl_kv = []
            for blk in self.blocks:
                z = blk.gather(z, x_ctx)
                kz, vz = blk.bcast_kv(z)
                x_ctx = blk.broadcast(x_ctx, kz, vz)
                icl_kv.append((kz.contiguous(), vz.contiguous()))
            return self.norm(x_ctx), icl_kv
        if self.mode == "hedgehog":
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                st = blk.build_state(x)
                x = blk(x, *st)
                icl_kv.append(st)
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "hybrid_ha":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                n_anchor = 0
                for blk in self.blocks:
                    if isinstance(blk, HedgehogBlock):
                        st = blk.build_state(x)
                        x = blk(x, *st)
                        icl_kv.append(st)
                    else:
                        if self.anchor_rotate and n_anchor > 0:
                            x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                        n_anchor += 1
                        x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and n_anchor > 1:
                    h = torch.roll(h, (n_anchor - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                if isinstance(blk, HedgehogBlock):
                    st = blk.build_state(x)
                    x = blk(x, *st)
                    icl_kv.append(st)
                else:
                    x, k, v = blk.forward_self(x)
                    if not self.training:
                        k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v))
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "head_hybrid":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                for li, blk in enumerate(self.blocks):
                    if self.anchor_rotate and li > 0:
                        x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                    if isinstance(blk, HybridHeadBlock):
                        x, (k_hub, v_hub, kv_st, k_mean) = blk.forward_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub, kv_st, k_mean))
                    else:
                        x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and len(self.blocks) > 1:
                    h = torch.roll(h, (len(self.blocks) - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                if isinstance(blk, HybridHeadBlock):
                    x, (k, v, kv_st, k_mean) = blk.forward_ctx(x, None)
                    if not self.training:
                        k = k[:, : self.kv_heads_test].contiguous()
                        v = v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v, kv_st, k_mean))
                else:
                    x, k, v = blk.forward_self(x)
                    if not self.training:
                        k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v))
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "anchor":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                for li, blk in enumerate(self.blocks):
                    if self.anchor_rotate and li > 0:
                        x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                    x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                    if not self.training:
                        k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                        v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and len(self.blocks) > 1:
                    h = torch.roll(h, (len(self.blocks) - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
        # Default "dense" (and "anchor" when n <= K: exact dense attention)
        x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
        icl_kv = []
        for blk in self.blocks:
            x, k, v = blk.forward_self(x)
            if not self.training:  # the cache keeps only the heads test rows read
                k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
            icl_kv.append((k, v))
        return self.norm(x[:, T:]), icl_kv

    def _hybrid_anchor_context_lowmem(self, r, label, y_slots, y_order, K, anchor_seed):
        """Inference hybrid_ha context for n > K with O(n * dim) memory: the same operations per row as the
        branch in context(), but the permuted residual stream is built chunk by chunk in one buffer (no fp32 copy of
        the rows, label embedding or their sum), the anchor rotation copies into one new buffer instead of roll +
        cat, the blocks overwrite their input chunk by chunk (Block.anchor_ctx_inplace,
        HedgehogBlock.forward_inplace), and the final roll and inverse permutation are one gather.
        LIGHTPFN_FUSE_DISABLE=iclchunk restores the branch."""
        B, n, D = r.shape
        T = self.thinking.shape[0]
        dtype = torch.float32 if r.dtype == torch.float16 else r.dtype  # the fp32 residual stream of context()
        order_key = y_slots if y_order is None else y_order
        perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=False, anchor_seed=anchor_seed)
        x = r.new_empty(B, T + n, D, dtype=dtype)
        x[:, :T] = self.thinking.to(dtype)
        # x[:, T:] = (r.float() + label)[perm]: the same elementwise operations, per chunk of permuted rows
        step = max(_layers.ICL_CHUNK_MIN_ROWS, _layers.ICL_CHUNK_TOKENS // max(1, B))
        for i in range(0, n, step):
            p = perm[:, i : i + step]
            rc = torch.gather(r, 1, p[:, :, None].expand(-1, -1, D)).to(dtype)
            lc = (self.y_emb(torch.gather(y_slots, 1, p)) if label is None
                  else torch.gather(label, 1, p[:, :, None].expand(-1, -1, D)).to(dtype))
            x[:, T + i : T + i + p.shape[1]] = rc + lc
            del rc, lc
        del perm
        hub_len = T + K
        icl_kv = []
        n_anchor = 0
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state_rows(x)
                x = blk.forward_inplace(x, *st)
                icl_kv.append(st)
            else:
                hub_start = (n_anchor * K) % n if (self.anchor_rotate and n_anchor > 0) else 0
                n_anchor += 1
                x, k_hub, v_hub = blk.anchor_ctx_inplace(x, hub_len, hub_start=hub_start, n_thinking=T)
                k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                icl_kv.append((k_hub, v_hub))
        h = torch.gather(x[:, T:], 1, inv[:, :, None].expand(B, n, D))
        del x
        return self.norm(h), icl_kv

    def stream_context(self, B, n, *, anchor_k=None):
        """Whether the encoder hands its rows to a LowmemICLStream: only when the fp32 rows of the ICL are large. Below
        that the plain lowmem context is as memory-safe and slightly faster (no scatter, no in-place rotation)."""
        return self.lowmem_context(n, anchor_k=anchor_k) and 4 * B * n * self.thinking.shape[1] >= ICL_STREAM_BYTES

    def lowmem_context(self, n, *, anchor_k=None):
        """Whether context() of n rows takes the low-memory path (see context)."""
        return (self.mode == "hybrid_ha" and n > self._effective_anchors(anchor_k) and not self.training
                and not torch.is_grad_enabled() and fuse_enabled("iclchunk")
                and all(isinstance(b, (Block, HedgehogBlock)) for b in self.blocks))

    def _query_triton_chained(self, x, icl_kv):
        """In-place chained Triton ICL query: eliminates per-block residual clones and fuses each block's
        residual-add + next-block RMSNorm into one res_add_rmsnorm_f32_f16 kernel."""
        dt = torch.get_autocast_dtype("cuda")
        blks = self.blocks
        nb = len(blks)
        kv_h = self.kv_heads_test
        nx = None
        for bi, (blk, kv) in enumerate(zip(blks, icl_kv)):
            if isinstance(blk, HedgehogBlock):
                x = blk(x, kv[0], kv[1])
                nx = None
                continue
            a = blk.attn
            if nx is None:
                nx = _triton.rmsnorm_f32_to_f16(x, blk.norm_q.eps, dt)
            q = blk._icl_q_proj(nx, kv[0].shape[2])
            k, v = kv[0][:, :kv_h], kv[1][:, :kv_h]
            if k.dtype != q.dtype:
                k = k.to(q.dtype)
            if v.dtype != q.dtype:
                v = v.to(q.dtype)
            if kv_h == 1 and fuse_enabled("mqa"):
                o4 = _layers.sdpa(q, k.expand(-1, a.n_heads, -1, -1), v.expand(-1, a.n_heads, -1, -1))
            elif a.n_heads % kv_h == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                o4 = F.scaled_dot_product_attention(q, k.contiguous(), v.contiguous(), enable_gqa=True)
            else:
                r = a.n_heads // kv_h
                o4 = _layers.sdpa(q, k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1))
            Bo, H, Lo, Do = o4.shape
            delta1 = a.out(o4.transpose(1, 2).reshape(Bo, Lo, H * Do))
            x, nx_ff = _triton.res_add_rmsnorm_f32_f16(x, delta1, blk.norm_ff.eps, do_norm=True)
            delta2 = blk.mlp.fc2(_triton.gelu_inplace(blk.mlp.fc1(nx_ff)))
            nxt_ok = (bi + 1 < nb and type(blks[bi + 1]) is Block and blks[bi + 1]._can_triton_icl(x))
            if nxt_ok:
                x, nx = _triton.res_add_rmsnorm_f32_f16(x, delta2, blks[bi + 1].norm_q.eps, do_norm=True)
            else:
                x = _triton.res_add_rmsnorm_f32_f16(x, delta2, None, do_norm=False)
                nx = None
        return self.norm(x)

    def query(self, r, icl_kv):
        fresh = not self.training and r.dtype == torch.float16
        x = r.float() if fresh else r
        if self.mode == "latent":
            for blk, (kz, vz) in zip(self.blocks, icl_kv):
                x = blk(x, kz, vz)
            return self.norm(x)
        if self.mode == "isab":
            for blk, (kz, vz) in zip(self.blocks, icl_kv):
                x = blk.broadcast(x, kz, vz)
            return self.norm(x)
        if self.mode == "hedgehog":
            for blk, (kv_state, k_mean) in zip(self.blocks, icl_kv):
                x = blk(x, kv_state, k_mean)
            return self.norm(x)
        if (self.mode in ("hybrid_ha", "dense", "anchor") and not self.training and not torch.is_grad_enabled()
                and x.is_contiguous() and self.blocks
                and all(isinstance(b, HedgehogBlock) or (type(b) is Block and b._can_triton_icl(x))
                        for b in self.blocks)):
            return self._query_triton_chained(x if fresh else x.clone(), icl_kv)
        if self.mode == "hybrid_ha":
            for blk, kv in zip(self.blocks, icl_kv):
                if isinstance(blk, HedgehogBlock):
                    x = blk(x, kv[0], kv[1])
                else:
                    x = blk(x, kv[0], kv[1], kv_heads=self.kv_heads_test)
            return self.norm(x)
        if self.mode == "head_hybrid":
            for blk, kv in zip(self.blocks, icl_kv):
                if isinstance(blk, HybridHeadBlock):
                    x = blk.forward_qry(x, kv[0], kv[1], kv[2], kv[3], kv_heads=self.kv_heads_test)
                else:
                    x = blk(x, kv[0], kv[1], kv_heads=self.kv_heads_test)
            return self.norm(x)
        for blk, (k, v) in zip(self.blocks, icl_kv):
            x = blk(x, k, v, kv_heads=self.kv_heads_test)
        return self.norm(x)

    def _run_context_query_blocks(self, x, ctx_marker):
        # x is concatenated outside so x.shape[1] is a single SymInt (s_tot) and ctx_marker.shape[0]
        # is a single SymInt (L = T + n); their slices sum back to s_tot, avoiding Inductor CantSplit.
        L = ctx_marker.shape[0]
        for blk in self.blocks:
            k, v = blk.keys_values(x[:, :L].contiguous())
            x = blk.forward_split(x, None, k, v, self.kv_heads_test)
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            k_all, v_all = blk.keys_values(x_ctx)
            x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_latent_context_query_blocks(self, z, x, ctx_marker):
        n = ctx_marker.shape[0]
        for blk in self.blocks:
            if self.mode == "isab":
                z = blk.gather(z, x[:, :n].contiguous())
                kz, vz = blk.bcast_kv(z)
                x = blk.broadcast(x, kz, vz)
            else:
                kv_all = blk.keys_values(torch.cat([z, x[:, :n].contiguous()], dim=1))
                z = blk(z, *kv_all)
                kz, vz = blk.keys_values(z)
                x = blk(x, kz, vz)
        h = self.norm(x)
        return h[:, :n], h[:, n:]

    def _run_hedgehog_context_query_blocks(self, x, ctx_marker):
        L = ctx_marker.shape[0]
        for blk in self.blocks:
            st = blk.build_state(x[:, :L].contiguous())
            x = blk(x, *st)
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_hybrid_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        n_anchor = 0
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x_ctx)
                x_ctx = blk(x_ctx, *st)
                x_qry = blk(x_qry, *st)
            else:
                if self.anchor_rotate and n_anchor > 0:
                    x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
                n_anchor += 1
                k_all, v_all = blk.keys_values(x_ctx)
                x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _context_query_triton_chained(self, x, L, ctx_valid=None, attn_mask=None, ctx_lens=None):
        """Unified Triton-chained hybrid/dense context+query ICL pass: keeps [ctx, qry] in one contiguous
        fp32 buffer across all blocks, halving norms/Q/out/MLP launches and chaining res_add_rmsnorm_f32_f16."""
        dt = torch.get_autocast_dtype("cuda")
        kv_h = self.kv_heads_test
        B, S_tot, E = x.shape
        blks = self.blocks
        nb = len(blks)
        nx = None
        nk = L if ctx_lens is None else ctx_lens
        for bi, blk in enumerate(blks):
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x[:, :L].contiguous(), valid_mask=ctx_valid)
                x = blk(x, *st)
                nx = None
                continue
            a = blk.attn
            if nx is None:
                nx = _triton.rmsnorm_f32_to_f16(x, blk.norm_q.eps, dt)
            kv = a.kv(nx[:, :L])
            if not kv.is_contiguous():
                kv = kv.contiguous()
            k, v = _triton.kv_split_2d(kv, a.n_heads, a.head_dim, k_col_off=0, v_col_off=E)
            q = blk._icl_q_proj(nx, nk)
            q_ctx = q[:, :, :L].contiguous()
            q_qry = q[:, :, L:].contiguous()
            o_ctx = _layers.sdpa(q_ctx, k, v, attn_mask)
            kq, vq = k[:, :kv_h], v[:, :kv_h]
            if kv_h == 1 and fuse_enabled("mqa"):
                o_qry = _layers.sdpa(q_qry, kq.expand(-1, a.n_heads, -1, -1),
                                     vq.expand(-1, a.n_heads, -1, -1), attn_mask)
            elif a.n_heads % kv_h == 0 and B <= SDPA_MAX_BATCH:
                o_qry = F.scaled_dot_product_attention(q_qry, kq.contiguous(), vq.contiguous(),
                                                       attn_mask=attn_mask, enable_gqa=True)
            else:
                r = a.n_heads // kv_h
                o_qry = _layers.sdpa(q_qry, kq.repeat_interleave(r, dim=1),
                                     vq.repeat_interleave(r, dim=1), attn_mask)
            o4 = torch.cat([o_ctx, o_qry], dim=2)
            delta1 = a.out(o4.transpose(1, 2).reshape(B, S_tot, E))
            x, nx_ff = _triton.res_add_rmsnorm_f32_f16(x, delta1, blk.norm_ff.eps, do_norm=True)
            delta2 = blk.mlp.fc2(_triton.gelu_inplace(blk.mlp.fc1(nx_ff)))
            nxt_ok = (bi + 1 < nb and type(blks[bi + 1]) is Block and blks[bi + 1]._can_triton_icl(x))
            if nxt_ok:
                x, nx = _triton.res_add_rmsnorm_f32_f16(x, delta2, blks[bi + 1].norm_q.eps, do_norm=True)
            else:
                x = _triton.res_add_rmsnorm_f32_f16(x, delta2, None, do_norm=False)
                nx = None
        return self.norm(x)

    def _run_hybrid_dense_context_query_blocks(self, x_ctx, x_qry, ctx_valid=None, ctx_mask=None, ctx_lens=None):
        T = self.thinking.shape[0]
        if not self.training and not torch.is_grad_enabled():
            L = x_ctx.shape[1]
            x = torch.cat([x_ctx, x_qry], dim=1)
            attn_mask = ctx_mask
            if ctx_mask is not None and x.is_cuda and torch.is_autocast_enabled("cuda"):
                dt_ac = torch.get_autocast_dtype("cuda")
                if dt_ac in (torch.float16, torch.bfloat16):
                    attn_mask = torch.zeros(ctx_mask.shape, device=x.device, dtype=dt_ac).masked_fill_(
                        ~ctx_mask, float("-inf"))
            if (x.is_contiguous() and self.blocks
                    and all(isinstance(b, HedgehogBlock)
                            or (type(b) is Block and b._can_triton_icl(x)
                                and type(b.norm_kv) is FoldedRMSNorm and b.norm_q.eps == b.norm_kv.eps)
                            for b in self.blocks)):
                h = self._context_query_triton_chained(x, L, ctx_valid=ctx_valid,
                                                       attn_mask=attn_mask, ctx_lens=ctx_lens)
                return h[:, T:L], h[:, L:]
            kv_h = self.kv_heads_test
            nk = L if ctx_lens is None else ctx_lens
            for blk in self.blocks:
                if isinstance(blk, HedgehogBlock):
                    st = blk.build_state(x[:, :L].contiguous(), valid_mask=ctx_valid)
                    x = blk(x, *st)
                elif (type(blk.norm_q) is FoldedRMSNorm and type(blk.norm_kv) is FoldedRMSNorm
                      and blk.norm_q.eps == blk.norm_kv.eps):
                    nx = blk.norm_q(x)
                    a = blk.attn
                    k, v = a.keys_values(nx[:, :L])
                    q = a.split(a.q(nx))
                    if hasattr(a, "q_norm"):
                        q = a.q_norm(q)
                    if a.scaling is not None:
                        q = a.scaling(q, nk)
                    if k.dtype != q.dtype:
                        k = k.to(q.dtype)
                    if v.dtype != q.dtype:
                        v = v.to(q.dtype)
                    q_ctx = q[:, :, :L].contiguous()
                    q_qry = q[:, :, L:].contiguous()
                    if kv_h == 1 and fuse_enabled("mqa") and (q.is_cuda or L >= 1024):
                        o_qry = _layers.sdpa(q_qry, k[:, :1].expand(-1, a.n_heads, -1, -1),
                                             v[:, :1].expand(-1, a.n_heads, -1, -1), attn_mask)
                    elif q.is_cuda and a.n_heads % kv_h == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                        o_qry = F.scaled_dot_product_attention(q_qry, k[:, :kv_h].contiguous(),
                                                               v[:, :kv_h].contiguous(), attn_mask=attn_mask,
                                                               enable_gqa=True)
                    else:
                        r = a.n_heads // kv_h
                        o_qry = _layers.sdpa(q_qry, k[:, :kv_h].repeat_interleave(r, dim=1),
                                             v[:, :kv_h].repeat_interleave(r, dim=1), attn_mask)
                    o = torch.cat([_layers.sdpa(q_ctx, k, v, attn_mask), o_qry], dim=2)
                    Bo, H, Lo, Do = o.shape
                    x = x + a.out(o.transpose(1, 2).reshape(Bo, Lo, H * Do))
                    x = x + blk.mlp(blk.norm_ff(x))
                else:
                    k, v = blk.keys_values(x[:, :L].contiguous())
                    x = blk.forward_split(x, L, k, v, kv_h, mask=attn_mask, n_keys=ctx_lens)
            h = self.norm(x)
            return h[:, T:L], h[:, L:]
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x_ctx, valid_mask=ctx_valid)
                x_ctx = blk(x_ctx, *st)
                x_qry = blk(x_qry, *st)
            else:
                k, v = blk.keys_values(x_ctx)
                x_ctx = blk(x_ctx, k, v, mask=ctx_mask, n_keys=ctx_lens)
                x_qry = blk(x_qry, k, v, mask=ctx_mask, kv_heads=self.kv_heads_test, n_keys=ctx_lens)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_context_query_blocks_ckpt(self, x, ctx_marker):
        from torch.utils.checkpoint import checkpoint
        for blk in self.blocks:
            x = checkpoint(blk.icl_step_dense, x, ctx_marker, use_reentrant=False, preserve_rng_state=False)
        L = ctx_marker.shape[0]
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_anchor_context_query_blocks_ckpt(self, x_ctx, x_qry, hub_marker):
        from torch.utils.checkpoint import checkpoint
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            x_ctx, x_qry = checkpoint(blk.icl_step_anchor, x_ctx, x_qry, hub_marker,
                                      use_reentrant=False, preserve_rng_state=False)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_latent_context_query_blocks_ckpt(self, z, x, ctx_marker):
        from torch.utils.checkpoint import checkpoint
        for blk in self.blocks:
            z, x = checkpoint(blk.icl_step_latent, z, x, ctx_marker, use_reentrant=False, preserve_rng_state=False)
        n = ctx_marker.shape[0]
        h = self.norm(x)
        return h[:, :n], h[:, n:]

    def _run_hedgehog_context_query_blocks_ckpt(self, x, ctx_marker):
        from torch.utils.checkpoint import checkpoint
        for blk in self.blocks:
            x = checkpoint(blk.icl_step_cat, x, ctx_marker, use_reentrant=False, preserve_rng_state=False)
        L = ctx_marker.shape[0]
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_hybrid_anchor_context_query_blocks_ckpt(self, x_ctx, x_qry, hub_marker):
        from torch.utils.checkpoint import checkpoint
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        n_anchor = 0
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                x_ctx, x_qry = checkpoint(blk.icl_step_pair, x_ctx, x_qry, use_reentrant=False, preserve_rng_state=False)
            else:
                if self.anchor_rotate and n_anchor > 0:
                    x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
                n_anchor += 1
                x_ctx, x_qry = checkpoint(blk.icl_step_anchor, x_ctx, x_qry, hub_marker,
                                          use_reentrant=False, preserve_rng_state=False)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            if isinstance(blk, HybridHeadBlock):
                x_ctx, x_qry = blk.forward_pair_anchor(x_ctx, x_qry, hub_len, self.kv_heads_test)
            else:
                k_all, v_all = blk.keys_values(x_ctx)
                x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_dense_context_query_blocks(self, x_ctx, x_qry):
        T = self.thinking.shape[0]
        for blk in self.blocks:
            if isinstance(blk, HybridHeadBlock):
                x_ctx, x_qry = blk.forward_pair_dense(x_ctx, x_qry, self.kv_heads_test)
            else:
                k, v = blk.keys_values(x_ctx)
                x_ctx = blk(x_ctx, k, v)
                x_qry = blk(x_qry, k, v, kv_heads=self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_anchor_context_query_blocks_ckpt(self, x_ctx, x_qry, hub_marker):
        from torch.utils.checkpoint import checkpoint
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            x_ctx, x_qry = checkpoint(blk.icl_step_anchor, x_ctx, x_qry, hub_marker,
                                      use_reentrant=False, preserve_rng_state=False)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_dense_context_query_blocks_ckpt(self, x_ctx, x_qry):
        from torch.utils.checkpoint import checkpoint
        T = self.thinking.shape[0]
        for blk in self.blocks:
            if isinstance(blk, HybridHeadBlock):
                x_ctx, x_qry = checkpoint(blk.icl_step_dense, x_ctx, x_qry, use_reentrant=False, preserve_rng_state=False)
            else:
                def _dense_pair(xc, xq, _blk=blk):
                    k, v = _blk.keys_values(xc)
                    return _blk(xc, k, v), _blk(xq, k, v, kv_heads=self.kv_heads_test)
                x_ctx, x_qry = checkpoint(_dense_pair, x_ctx, x_qry, use_reentrant=False, preserve_rng_state=False)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_hybrid_dense_context_query_blocks_ckpt(self, x_ctx, x_qry):
        from torch.utils.checkpoint import checkpoint
        T = self.thinking.shape[0]
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                x_ctx, x_qry = checkpoint(blk.icl_step_pair, x_ctx, x_qry, use_reentrant=False, preserve_rng_state=False)
            else:
                def _dense_pair(xc, xq, _blk=blk):
                    k, v = _blk.keys_values(xc)
                    return _blk(xc, k, v), _blk(xq, k, v, kv_heads=self.kv_heads_test)
                x_ctx, x_qry = checkpoint(_dense_pair, x_ctx, x_qry, use_reentrant=False, preserve_rng_state=False)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def context_query(self, r, n, y_slots, label=None, y_order=None, *, ckpt_icl=False, anchor_seed=None, anchor_k=None,
                      n_train_per_task=None):
        """(context(r[:, :n])[0], query(r[:, n:], its cache)) in one pass: the first n rows and
        the thinking tokens attend to each other, the other rows to them through the cached heads.
        n_train_per_task (optional, (B,) long): exact valid training row counts <= n for padded dense batches."""
        if not self.training and r.dtype == torch.float16:
            r = r.float()
        B, _, D = r.shape
        T = self.thinking.shape[0]
        label = self.y_emb(y_slots) if label is None else label.to(r.dtype)
        x_ctx = r[:, :n] + label
        # Clone query slice so stride[0] == n_qry*D (not N*D when B==1) and _base is None for torch.compile.
        x_qry = r[:, n:].clone(memory_format=torch.contiguous_format) if self.training else r[:, n:]
        if n_train_per_task is not None:
            if self.mode not in ("hybrid_ha", "dense", "anchor") or (
                    self.mode in ("hybrid_ha", "anchor") and n > self._effective_anchors(anchor_k)):
                raise ValueError("n_train_per_task in ICLStage.context_query requires dense or n <= anchor_k")
            nt = n_train_per_task.to(device=r.device, dtype=torch.long)
            row_valid = torch.arange(n, device=r.device)[None] < nt[:, None]
            ctx_valid = torch.cat([torch.ones(B, T, device=r.device, dtype=torch.bool), row_valid], dim=1)
            ctx_mask = ctx_valid[:, None, None, :]
            ctx_lens = nt + T
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            return self._run_hybrid_dense_context_query_blocks(x_ctx, x_qry, ctx_valid=ctx_valid,
                                                               ctx_mask=ctx_mask, ctx_lens=ctx_lens)
        if self.mode in ("latent", "isab"):
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            x = torch.cat([x_ctx, x_qry], dim=1)
            fn = self._run_latent_context_query_blocks_ckpt if ckpt_icl else self._run_latent_context_query_blocks
            return fn(z, x, torch.empty(n, device=r.device, dtype=torch.bool))
        if self.mode == "hedgehog":
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx, x_qry], dim=1)
            fn = self._run_hedgehog_context_query_blocks_ckpt if ckpt_icl else self._run_hedgehog_context_query_blocks
            h_ctx, h_qry = fn(x, torch.empty(T + n, device=r.device, dtype=torch.bool))
            return h_ctx[:, T:], h_qry
        if self.mode == "hybrid_ha":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = (self._run_hybrid_anchor_context_query_blocks_ckpt if ckpt_icl
                      else self._run_hybrid_anchor_context_query_blocks)
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                n_anchor = len(self.blocks) - len(self.hybrid_layers)
                if self.anchor_rotate and n_anchor > 1:
                    h_ctx = torch.roll(h_ctx, (n_anchor - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            fn = (self._run_hybrid_dense_context_query_blocks_ckpt if ckpt_icl
                  else self._run_hybrid_dense_context_query_blocks)
            return fn(x_ctx, x_qry)
        if self.mode == "head_hybrid":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = (self._run_head_hybrid_anchor_context_query_blocks_ckpt if ckpt_icl
                      else self._run_head_hybrid_anchor_context_query_blocks)
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                if self.anchor_rotate and len(self.blocks) > 1:
                    h_ctx = torch.roll(h_ctx, (len(self.blocks) - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            fn = (self._run_head_hybrid_dense_context_query_blocks_ckpt if ckpt_icl
                  else self._run_head_hybrid_dense_context_query_blocks)
            return fn(x_ctx, x_qry)
        if self.mode == "anchor":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = self._run_anchor_context_query_blocks_ckpt if ckpt_icl else self._run_anchor_context_query_blocks
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                if self.anchor_rotate and len(self.blocks) > 1:
                    h_ctx = torch.roll(h_ctx, (len(self.blocks) - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
        x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx, x_qry], dim=1)
        fn = self._run_context_query_blocks_ckpt if ckpt_icl else self._run_context_query_blocks
        h_ctx, h_qry = fn(x, torch.empty(T + n, device=r.device, dtype=torch.bool))
        return h_ctx[:, T:], h_qry


class RetrievalDecoder(nn.Module):
    """p(class | test row) = attention-weighted average of the one-hot training labels, averaged
    over heads; logits are its log. Any number of classes up to the head dim."""

    # Training only, opt-in (train.py --bf16-moments): regression moments with a bf16 SDPA. The variance is
    # E[z^2] - E[z]^2 read from a bf16 output (8-bit mantissa), so the decoder sd has a rounding floor of about
    # 1e-2..1e-1 in z units where the local mean is far from 0 and the noise is low (runs/genopt_20261125/
    # RESULTS.md). The default keeps the fp32 moments of every released model.
    train_bf16_moments = False

    def __init__(self, cfg):
        super().__init__()
        D, H = cfg.icl_dim, cfg.decoder_heads
        self.n_heads, self.head_dim = H, D // H
        assert cfg.label_slots <= self.head_dim
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.scaling = SoftmaxScaling(H, self.head_dim)

    def keys(self, h_train, keep_fp32=False):
        if not self.training and h_train.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                k = self.keys(h_train.float())
            if not keep_fp32 and fuse_enabled("halfdec"):
                k = k.to(torch.get_autocast_dtype("cuda"))
            return k
        B, N, _ = h_train.shape
        return self.k(h_train).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

    def _one_hot(self, y, dtype):
        """F.one_hot(y, head_dim).to(dtype) without its int64 intermediate (8 bytes per entry)."""
        return torch.zeros(*y.shape, self.head_dim, dtype=dtype, device=y.device).scatter_(-1, y[..., None], 1.0)

    def forward(self, k, y, h_test, n_classes, key_mask=None, n_keys=None):
        # Inference AMP keeps projections, scaling, mean and log in fp32; classification SDPA uses
        # fp16 tensor cores when halfdec is enabled (10x+ faster at 100k context, with fp32 fallback).
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        nk = k.shape[2] if n_keys is None else n_keys
        if not self.training and h_test.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            use_half = fuse_enabled("halfdec")
            with torch.autocast("cuda", enabled=False):
                B, M, _ = h_test.shape
                q = self.q(h_test.float()).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
                q = self.scaling(q, nk)
                if use_half:
                    dt = torch.get_autocast_dtype("cuda")
                    v = self._one_hot(y, dt)[:, None].expand(-1, self.n_heads, -1, -1)
                    p = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v, attn_mask=attn_mask).float().mean(1)[..., :n_classes]
                else:
                    v = self._one_hot(y, torch.float32)[:, None].expand(-1, self.n_heads, -1, -1)
                    p = F.scaled_dot_product_attention(q, k.float(), v, attn_mask=attn_mask).float().mean(1)[..., :n_classes]
                return torch.log(p.clamp(min=1e-5) + 3e-5)
        B, M, _ = h_test.shape
        q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.scaling(q, nk)
        # one-hot values padded to the head dim so fused attention kernels apply
        v = F.one_hot(y, self.head_dim).to(q.dtype)[:, None].expand(-1, self.n_heads, -1, -1)
        p = F.scaled_dot_product_attention(q, k.to(q.dtype), v, attn_mask=attn_mask).float().mean(1)[..., :n_classes]
        return torch.log(p.clamp(min=1e-5) + 3e-5)

    def moments(self, k, z, h_test):
        """Attention-weighted mean and standard deviation of the context targets z (B, N), averaged over
        heads: (B, M, 1) each. One SDPA call with values [z, z^2] (as the one-hot labels of forward).
        Under CUDA inference autocast, keeps projections, scaling and SDPA in fp32 up to 4096 context rows
        (negligible cost, exact on small low-noise tables), and for N > 4096 with halfdec enabled packs
        shifted basis channels [(z - c_j), (z - c_j)^2] into the unused head_dim padding of v so a single
        fp16 FlashAttention call achieves near-fp32 variance accuracy without m2 - mean^2 cancellation."""
        if not self.training and h_test.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            kc = min(30, (self.head_dim - 2) // 2)
            use_half = fuse_enabled("halfdec") and k.shape[2] > 4096 and kc >= 16
            with torch.autocast("cuda", enabled=False):
                B, M, _ = h_test.shape
                q = self.q(h_test.float()).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
                q = self.scaling(q, k.shape[2])
                zf = z.float()
                if use_half:
                    dt = torch.get_autocast_dtype("cuda")
                    zmin = zf.amin(-1, keepdim=True)
                    zmax = zf.amax(-1, keepdim=True)
                    lo = zmin.amin().clamp(-4.0, 4.0)
                    hi = zmax.amax().clamp(-4.0, 4.0)
                    c = lo + (hi - lo) * torch.linspace(0.0, 1.0, kc, device=z.device, dtype=torch.float32)
                    zabs = torch.maximum(zmin.abs(), zmax.abs())
                    s1 = (zabs / 16384.0).clamp_min(1.0)
                    s2 = (zabs.square() / 16384.0).clamp_min(1.0)
                    dmax = torch.maximum((zmax - c[None, :]).abs(), (zmin - c[None, :]).abs())
                    sc = (dmax / 16384.0).clamp_min(1.0)[:, None, :]
                    sc2 = (dmax.square() / 16384.0).clamp_min(1.0)[:, None, :]
                    if _triton.triton_enabled("triton_dec") and self.head_dim in (64, 128):
                        v = _triton.pack_reg_moments_v(zf, c, s1, s2, sc, sc2, self.head_dim, dt)
                        v = v[:, None].expand(-1, self.n_heads, -1, -1)
                    else:
                        z2 = zf * zf
                        dz = zf[..., None] - c
                        dz2 = dz * dz
                        v = torch.cat([zf[..., None] / s1[..., None], z2[..., None] / s2[..., None],
                                       dz / sc, dz2 / sc2], -1)
                        if v.shape[-1] < self.head_dim:
                            v = F.pad(v, (0, self.head_dim - v.shape[-1]))
                        v = v[:, None].expand(-1, self.n_heads, -1, -1).to(dt)
                    out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v).float().mean(1)
                    mu0 = out[..., :1] * s1[:, None]
                    m20 = out[..., 1:2] * s2[:, None]
                    idx = (mu0 - c).abs().argmin(-1, keepdim=True)
                    d1 = torch.gather(out[..., 2 : 2 + kc] * sc, -1, idx)
                    d2 = torch.gather(out[..., 2 + kc : 2 + 2 * kc] * sc2, -1, idx)
                    in_range = (mu0 >= lo - 0.25) & (mu0 <= hi + 0.25)
                    mean = torch.where(in_range, c[idx] + d1, mu0)
                    var = torch.where(in_range, d2 - d1.square(), m20 - mu0.square())
                    return mean, var.clamp_min(1e-6).sqrt()
                z2 = zf * zf
                v = torch.stack([zf, z2], -1)
                v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
                out = F.scaled_dot_product_attention(q, k.float(), v).mean(1)
                mean, m2 = out[..., :1], out[..., 1:2]
                return mean, (m2 - mean.square()).clamp_min(1e-6).sqrt()
        if (self.train_bf16_moments and self.training and h_test.device.type == "cuda"
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            # bf16 has the fp32 range: no value scaling is needed (unlike the fp16 inference path above).
            B, M, _ = h_test.shape
            q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
            q = self.scaling(q, k.shape[2])
            zf = z.float()
            v = torch.stack([zf, zf * zf], -1).to(q.dtype)
            v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
            out = F.scaled_dot_product_attention(q, k.to(q.dtype), v).float().mean(1)
            mean, m2 = out[..., :1], out[..., 1:2]
            return mean, (m2 - mean.square()).clamp_min(1e-6).sqrt()
        B, M, _ = h_test.shape
        q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.scaling(q, k.shape[2])
        z = z.float()
        v = torch.stack([z, z * z], -1)
        v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
        with torch.autocast(h_test.device.type, enabled=False):
            out = F.scaled_dot_product_attention(q.float(), k.float(), v).mean(1)
        mean = out[..., :1]
        return mean, (out[..., 1:2] - mean.square()).clamp_min(1e-6).sqrt()


_BUF_MIN_RETRY_BYTES = 32 << 20  # smaller cell buffers rarely OOM alone; keep low for 8 GB GPUs


def _is_cuda_oom(exc):
    oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


class LightPFN(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.cells = CellEmbedder(cfg)
        self.col = ColumnStage(cfg)
        self.row = RowStage(cfg)
        self.icl = ICLStage(cfg)
        self.decoder = RetrievalDecoder(cfg)
        if cfg.row_refine:
            self.refine = RowRefinement(cfg)
            self.col_refine = ColumnStage(cfg)  # independent, target-aware, train-only cache
        if cfg.ccmm:
            self.ccmm_mask_token = nn.Parameter(torch.randn(cfg.col_dim) * 0.02)
            self.ccmm_head = nn.Sequential(nn.LayerNorm(cfg.col_dim), nn.Linear(cfg.col_dim, 32))
        if cfg.cat_adapter:
            self.cat_stats = CatStatsEmbed(cfg)
        self.reg = None
        if cfg.head == "quantiles":
            # Its own random stream (seeded by one draw inside fork_rng; the global CPU stream is restored):
            # every other initial tensor equals the classification model's at the same seed.
            with torch.random.fork_rng(devices=[]):
                # manual_seed() would also reset CUDA generators, which this CPU-only fork does not save.
                torch.random.default_generator.manual_seed(int(torch.randint(0, 2**62, (1,)).item()))
                self.reg = RegressionModules(cfg)
        self._stage_ckpt = cfg.grad_checkpoint in ("stage", "stage_cell", "auto")
        cell_ckpt = cfg.grad_checkpoint in (True, "cell")
        # For "stage"/"stage_cell"/"auto", checkpointing wraps OUTSIDE compiled stages/ICL blocks so
        # torch.compile never traces nested higher-order checkpoint ops.
        icl_ckpt = cfg.grad_checkpoint is True
        for name, module in self.named_modules():
            if isinstance(module, (Block, ISABBlock, HedgehogBlock, HybridHeadBlock, CellEmbedder, CatStatsEmbed)):
                module.grad_checkpoint = icl_ckpt if name.startswith("icl.") else cell_ckpt

    def adapter_parameters(self):
        """The parameters of the categorical adapter (empty without it)."""
        if not self.cfg.cat_adapter:
            return []
        return [self.cells.cat_freq, self.cells.cat_fourier.weight, *self.cat_stats.parameters()]

    @torch.no_grad()
    def init_cat_adapter(self):
        """Make the adapter the identity on the current weights (after loading a plain checkpoint)."""
        self.cells.cat_freq.copy_(self.cells.freq)
        self.cells.cat_fourier.weight.copy_(self.cells.fourier.weight)
        for p in self.cat_stats.parameters():
            p.zero_()

    def _stride(self, stride):
        """The token stride of a call: explicit, else Config.token_stride; at inference the environment variable
        LIGHTPFN_TOKEN_STRIDE replaces the Config value (evaluation of one checkpoint at several strides)."""
        if stride is None:
            stride = self.cfg.token_stride
            if not self.training and os.environ.get("LIGHTPFN_TOKEN_STRIDE"):
                stride = int(os.environ["LIGHTPFN_TOKEN_STRIDE"])
        return check_stride(stride, self.cfg.group_offsets)

    def _cat_inputs(self, X_train, y_train, d, slots, n_classes, cat, generator=None, perm=None, z=None, stride=1,
                    compact=False):
        """Grouped categorical mask, context statistics, their table and the class label embeddings, or
        None when the adapter is off or no column is categorical. z (B, n): regression, normalized targets
        (statistics of the mean target, read through the weight of the regression label embedding).
        compact=True keeps only the mc categorical columns (no zero-padded full (B, n, m, F) tensor)."""
        if cat is None or not self.cfg.cat_adapter:
            return None
        cat = cat.to(X_train.device).bool()
        if d is not None:
            cat = cat & (torch.arange(cat.shape[1], device=cat.device)[None] < d.to(cat.device)[:, None])
        if not bool(cat.any()):
            return None
        X_cat = X_train.materialize() if isinstance(X_train, PermutedTable) else X_train
        if z is not None:
            feats, table = context_stats(X_cat, z[..., None], cat, 1, self.cfg.cat_smooth, perm, generator,
                                         compact=compact)
            labels = self.reg.col_label.weight.T[None].expand(X_train.shape[0], -1, -1)  # (B, 1, E)
        else:
            feats, table = context_stats(X_cat, y_train, cat, n_classes, self.cfg.cat_smooth, perm, generator,
                                         compact=compact)
            labels = self.col.y_emb.weight[slots[:, :n_classes]]  # (B, C, E): class -> its label embedding
        out = dict(catg=self.cells.group_mask(cat, d, stride), table=table, labels=labels, compact=compact)
        if compact:
            tok = table["cols"] // stride
            out.update(feats=feats, tok=tok, tok_cpu=tok.cpu(), valid_cpu=table["valid"].cpu())
        else:
            out["feats"] = token_sum(feats, stride)
        return out

    def _add_cat_stats(self, cells, ci, row_slice, col_start, col_end):
        """Add categorical-statistics embeddings for rows row_slice and tokens [col_start, col_end)."""
        if ci is None:
            return cells
        if not ci.get("compact"):
            return cells + self.cat_stats(ci["feats"][:, row_slice, col_start:col_end], ci["labels"]).to(cells.dtype)
        in_slice = ci["valid_cpu"] & (ci["tok_cpu"] >= col_start) & (ci["tok_cpu"] < col_end)
        active = in_slice.any(0).nonzero(as_tuple=False).flatten()
        if active.numel() == 0:
            return cells
        B, nr, T_sub, E = cells.shape
        k_idx = active.to(cells.device)
        emb = self.cat_stats(ci["feats"][:, row_slice, k_idx], ci["labels"]).to(cells.dtype)
        mask = in_slice[:, active].to(cells.device)
        if not bool(in_slice[:, active].all()):
            emb = emb * mask[:, None, :, None]
        local_tok = (ci["tok"][:, k_idx] - col_start).clamp(0, T_sub - 1)
        return cells.scatter_add(2, local_tok[:, None, :, None].expand(B, nr, len(active), E), emb)

    @torch.no_grad()
    def folded(self):
        """A copy for prediction only that computes the same function faster: RMSNorm weights folded
        into the linear layers that read them, and the query/key dims of the rotary blocks interleaved
        so RoPE is one complex multiply. Outputs match the original up to float rounding; the copy is
        not meant for training or for saving as a checkpoint."""
        if getattr(self, "is_folded", False):
            return self
        m = copy.deepcopy(self).eval()
        m.is_folded = True
        for blk in (b for b in m.modules() if isinstance(b, (Block, HedgehogBlock, HybridHeadBlock))):
            blk.norm_q = fold_norm(blk.norm_q, blk.attn.q)
            blk.norm_kv = fold_norm(blk.norm_kv, blk.attn.kv)
            blk.norm_ff = fold_norm(blk.norm_ff, blk.mlp.fc1)
        for blk in (b for b in m.modules() if isinstance(b, ISABBlock)):
            blk.gather_norm_q = fold_norm(blk.gather_norm_q, blk.gather_attn.q)
            blk.gather_norm_kv = fold_norm(blk.gather_norm_kv, blk.gather_attn.kv)
            blk.bcast_norm_q = fold_norm(blk.bcast_norm_q, blk.bcast_attn.q)
            blk.bcast_norm_kv = fold_norm(blk.bcast_norm_kv, blk.bcast_attn.kv)
            blk.norm_ff = fold_norm(blk.norm_ff, blk.mlp.fc1)
        if m.reg is None:  # its output only feeds the decoder (the regression head also reads it)
            m.icl.norm = fold_norm(m.icl.norm, m.decoder.q, m.decoder.k)
        rotary = [m.row] + ([m.refine] if self.cfg.row_refine else [])
        for stage in rotary:
            for blk in (b for b in stage.modules() if isinstance(b, Block)):
                interleave_rotary(blk)
            stage.rope_interleaved = True
        for scaling in (s for s in m.modules() if isinstance(s, SoftmaxScaling)):
            scaling._clear_base_cache()
        return m

    def encode(self, X_train, y_train, d=None, slots=None, n_classes=None, has_padding=None, chunk_cells=None,
               cat=None, cat_perm=None, regression=False, stride=None, stats=None, anchor_seed=None, anchor_k=None):
        """X_train: (B, n, m) float with NaN, y_train: (B, n) labels 0..C-1, d: (B,) true feature
        counts when features are zero-padded, slots: (B, label_slots) class -> label slot map.
        n_classes: total number of classes C. The default, max(y_train) + 1, is wrong when the
        highest classes have no training row: callers that know C must pass it (the sklearn
        wrapper and the training loop do). chunk_cells (inference): run the cell stages on about
        that many cells at a time, which keeps them in the CPU cache; the result is the same.
        cat: (B, m) bool categorical columns, used by the categorical adapter (ignored without it).
        cat_perm: (B, n) the row order of its ordered statistics; default: random from the global RNG in
        training mode, otherwise one fixed order, so inference is deterministic.
        regression (Config.head="quantiles"): y_train (B, n) finite float targets; the Context then holds the
        normalized targets as y and their mean and scale in extra; predict with predict_quantiles.
        stride: column tokens every `stride` features (Config.token_stride when None); the Context keeps it.
        stats: optional precomputed CellEmbedder.stats dict (shared across estimators on identical rows).
        anchor_k: optional inference override for the number of ICL anchors (None uses LIGHTPFN_ICL_ANCHORS or cfg)."""
        stride = self._stride(stride)
        if regression:
            return self._encode_regression(X_train, y_train, d, has_padding, chunk_cells, cat, cat_perm, stride,
                                           stats=stats, anchor_seed=anchor_seed, anchor_k=anchor_k)
        B = X_train.shape[0]
        n_classes = int(y_train.max()) + 1 if n_classes is None else n_classes
        if n_classes > self.cfg.label_slots:
            raise ValueError(f"{n_classes} classes, the model supports {self.cfg.label_slots}")
        if slots is None:
            slots = torch.arange(self.cfg.label_slots, device=X_train.device).expand(B, -1)
        y_slots = torch.gather(slots, 1, y_train)
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        gen = None if self.training else torch.Generator().manual_seed(0)
        compact = chunk_cells is not None
        ci = self._cat_inputs(X_train, y_train, d, slots, n_classes, cat, gen, cat_perm, stride=stride,
                              compact=compact)
        dt = token_count(d, stride)
        if chunk_cells is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("chunk_cells is for inference: it writes into a shared buffer that autograd cannot track")
            n = X_train.shape[1]
            sink = None
            if self.icl.stream_context(X_train.shape[0], n, anchor_k=anchor_k):
                sink = LowmemICLStream(self.icl, y_slots, None, self.icl._effective_anchors(anchor_k), anchor_seed, n)
            rows, col_kv, col_refine_kv = self._train_rows_chunked(X_train, stats, y_slots, d, has_padding, chunk_cells, ci,
                                                                   stride=stride, sink=None if sink is None else sink.add)
            if sink is not None:
                dec_k, icl_kv = sink.finish(self.decoder.keys)
                extra = dict(has_padding=has_padding, stride=stride)
                if ci is not None:
                    extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
                return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                               col_kv, icl_kv, dec_k, y_train, slots, d, n_classes, extra=extra,
                               col_refine_kv=col_refine_kv)
        else:
            cells = self.cells(X_train, stats, d, catg=None if ci is None else ci["catg"], stride=stride)
            if ci is not None:
                cells = cells + self.cat_stats(ci["feats"], ci["labels"]).to(cells.dtype)
            col, col_kv = self.col.context(cells, y_slots)
            col_refine_kv = None
            if self.cfg.row_refine:
                col = self.refine(col, dt, has_padding)
                col, col_refine_kv = self.col_refine.context(col, y_slots)
            rows = self.row(col, dt, has_padding)
        h, icl_kv = self.icl.context(rows, y_slots, anchor_seed=anchor_seed, anchor_k=anchor_k)
        extra = dict(has_padding=has_padding, stride=stride)
        if ci is not None:
            extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
        return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                       col_kv, icl_kv, self.decoder.keys(h), y_train, slots, d, n_classes,
                       extra=extra, col_refine_kv=col_refine_kv)

    def _encode_regression(self, X_train, y_train, d, has_padding, chunk_cells, cat, cat_perm, stride=1, stats=None,
                           anchor_seed=None, anchor_k=None):
        if self.reg is None:
            raise ValueError("regression needs a model with Config head='quantiles'")
        z, mean, scale = normalize_targets(y_train)
        zc = z[..., None]
        labels = (self.reg.col_label(zc), None if self.reg.refine_label is None else self.reg.refine_label(zc))
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        gen = None if self.training else torch.Generator().manual_seed(0)
        compact = chunk_cells is not None
        ci = self._cat_inputs(X_train, None, d, None, 1, cat, gen, cat_perm, z=z, stride=stride, compact=compact)
        dt = token_count(d, stride)
        if chunk_cells is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("chunk_cells is for inference: it writes into a shared buffer that autograd cannot track")
            n = X_train.shape[1]
            sink = None
            if self.icl.stream_context(X_train.shape[0], n, anchor_k=anchor_k):
                stream = LowmemICLStream(self.icl, None, z, self.icl._effective_anchors(anchor_k), anchor_seed, n)

                def sink(r):
                    i = stream.filled
                    stream.add(r + self.reg.task.to(r.dtype), self.reg.icl_label(zc[:, i : i + r.shape[1]]))
            rows, col_kv, col_refine_kv = self._train_rows_chunked(X_train, stats, None, d, has_padding, chunk_cells,
                                                                   ci, labels, stride, sink=sink)
            if sink is not None:
                half = fuse_enabled("halfdec")
                dec_k, icl_kv = stream.finish(lambda h: self.decoder.keys(h, keep_fp32=not half))
                extra = dict(has_padding=has_padding, regression=True, mean=mean, scale=scale, stride=stride)
                if ci is not None:
                    extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
                return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                               col_kv, icl_kv, dec_k, z, None, d, 0, extra=extra, col_refine_kv=col_refine_kv)
        else:
            cells = self.cells(X_train, stats, d, catg=None if ci is None else ci["catg"], stride=stride)
            if ci is not None:
                cells = cells + self.cat_stats(ci["feats"], ci["labels"]).to(cells.dtype)
            col, col_kv = self.col.context(cells, None, labels[0])
            col_refine_kv = None
            if self.cfg.row_refine:
                col = self.refine(col, dt, has_padding)
                col, col_refine_kv = self.col_refine.context(col, None, labels[1])
            rows = self.row(col, dt, has_padding)
        extra = dict(has_padding=has_padding, regression=True, mean=mean, scale=scale, stride=stride)
        if ci is not None:
            extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
        stats_out = {k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats
        h, icl_kv = self.icl.context(rows + self.reg.task.to(rows.dtype), None, self.reg.icl_label(zc), y_order=z,
                                     anchor_seed=anchor_seed, anchor_k=anchor_k)
        return Context(stats_out, col_kv, icl_kv, self.decoder.keys(h, keep_fp32=not fuse_enabled("halfdec")), z, None,
                       d, 0, extra=extra, col_refine_kv=col_refine_kv)

    @staticmethod
    def _stream_buf_limit(device):
        env = os.environ.get("LIGHTPFN_STREAM_BUF_BYTES")
        if env is not None:
            return int(env)
        if device.type != "cuda" or not fuse_enabled("stream"):
            return 1 << 60
        if not fuse_enabled("bufretry"):
            free, total = torch.cuda.mem_get_info(device)
            return int(free * (0.45 if total >= (48 << 30) else 0.35))
        # The one-buffer path is tried whenever the buffer fits within frac (default 80%) of spare VRAM,
        # without an artificial 40 GiB ceiling on 80-192 GB GPUs; any OOM inside falls back to streaming.
        frac = float(os.environ.get("LIGHTPFN_STREAM_BUF_FRAC", "0.8"))
        return int(cuda_spare_bytes(device) * frac)

    def _train_rows_chunked(self, X, stats, y_slots, d, has_padding, chunk_cells, ci=None, labels=(None, None),
                            stride=1, sink=None):
        """The cell stages of encode by pieces: column stages on groups of whole columns (tokens), row stages
        on groups of whole rows. On large GPU tables where the (B, n, m, E) buffer would exceed the VRAM budget,
        streams row chunks with exact FP32 online-softmax over the inducing points (zero full cell buffer).
        sink (optional): receives the rows chunk by chunk, in order, instead of returning them (rows is then None)."""
        B, n, m_raw = X.shape
        m = -(-m_raw // stride)
        E = self.cfg.col_dim
        elem_bytes = 2 if (X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")) else 4
        buf_bytes = B * n * m * E * elem_bytes
        stream_work = min(chunk_cells, 524_288) if (X.is_cuda and B * n * m > 2_000_000) else chunk_cells
        if buf_bytes > self._stream_buf_limit(X.device):
            return self._train_rows_streaming(X, stats, y_slots, d, has_padding, stream_work, ci, labels, stride, sink)
        if not (X.is_cuda and fuse_enabled("stream") and fuse_enabled("bufretry")
                and os.environ.get("LIGHTPFN_STREAM_BUF_BYTES") is None and buf_bytes >= _BUF_MIN_RETRY_BYTES):
            return self._train_rows_buffered(X, stats, y_slots, d, has_padding, chunk_cells, ci, labels, stride, sink,
                                             buf_bytes)
        # One buffer first; after an out-of-memory, streaming (the same predictions up to rounding, less memory),
        # unless rows already went to the sink. ci is copied because the buffered path drops its features.
        emitted = [0]

        def counted(r):
            emitted[0] += 1
            sink(r)

        try:
            return self._train_rows_buffered(X, stats, y_slots, d, has_padding, chunk_cells,
                                             None if ci is None else dict(ci), labels, stride,
                                             None if sink is None else counted, buf_bytes)
        except RuntimeError as exc:
            if emitted[0] or not _is_cuda_oom(exc):
                raise
        # Outside the except block: the traceback no longer holds the tensors of the failed attempt.
        gc.collect()
        torch.cuda.empty_cache()
        self.stream_fallbacks = getattr(self, "stream_fallbacks", 0) + 1
        return self._train_rows_streaming(X, stats, y_slots, d, has_padding, stream_work, ci, labels, stride, sink)

    def _train_rows_buffered(self, X, stats, y_slots, d, has_padding, chunk_cells, ci, labels, stride, sink,
                             buf_bytes):
        """_train_rows_chunked with the whole (B, n, m, E) cell buffer in memory."""
        B, n, m_raw = X.shape
        m = -(-m_raw // stride)
        E = self.cfg.col_dim
        if X.is_cuda and B * n * m >= 1_000_000 and chunk_cells >= (1 << 20):
            # Scale chunk size with spare VRAM (respecting allocator reserve & process cap) for high GPU
            # occupancy on large tables without risking OOM; predictions are invariant to chunk size.
            avail = max(0, cuda_spare_bytes(X.device) - buf_bytes)
            work_cells = max(524_288, min(8 << 20, avail // max(1, 48 * E)))
            col_work_cells = max(work_cells, min(16 << 20, avail // max(1, 28 * E)))
        else:
            work_cells = min(chunk_cells, 524_288) if (X.is_cuda and B * n * m > 2_000_000) else chunk_cells
            col_work_cells = work_cells

        dt = token_count(d, stride)
        cols = max(1, col_work_cells // (B * n))
        if cols < m:
            n_col_chunks = (m + cols - 1) // cols
            cols = (m + n_col_chunks - 1) // n_col_chunks
        rows = min(max(1, work_cells // (B * m)), max(1, SDPA_MAX_BATCH // B))
        catg = None if ci is None else ci["catg"]

        # Zero-transpose (m, B, n, E) unified Triton pipeline for CUDA inference (any B >= 1, any cols <= m):
        # - Column stages see buf[j:j1].view(c_len * B, n, E) zero-copy contiguous.
        # - RowRefinement & RowStage see buf.view(m, B * n, E) zero-copy contiguous (zero per-B Python loops).
        amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
        dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
        probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp) if amp_cuda else None
        use_buf_mne = (
            amp_cuda and dt_amp in (torch.float16, torch.bfloat16)
            and d is None and stride == 1 and m >= 2 and B * n * m >= _triton.triton_min_cells()
            and self.col._can_triton_context_mne(probe)
            and (not self.cfg.row_refine or (self.refine._can_triton_mne(probe)
                                             and self.col_refine._can_triton_context_mne(probe)))
            and self.row.mode == "summary"
            and (ci is None or bool(ci.get("compact")))
        )
        if use_buf_mne:
            can_rtrain = ("r_train" in stats and ci is None
                          and (isinstance(X, PermutedTable) or (B == 1 and "perm" not in stats))
                          and _triton.can_fuse_cell_embed(self.cells, dt_amp, d, catg, stride))
            can_zrn = _triton.can_fuse_cell_embed(self.cells, dt_amp, d, catg, stride, allow_cat=True)
            buf = torch.empty((m, B, n, E), device=X.device, dtype=dt_amp)
            nx_col = torch.empty((min(m, cols) * B, n, E), device=X.device, dtype=dt_amp)
            lbl0 = (self.col.y_emb(y_slots) if labels[0] is None else labels[0]).to(dt_amp)
            eps_col0 = self.col.cell_blocks[0].norm_q.eps
            reuse_row_nx_col1 = (
                not self.cfg.row_refine and cols >= m
                and type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                and self.row.blocks[0].norm_kv.eps == eps_col0
            )
            # When chunking across columns with a shared PermutedTable and no r_train, normalize base once (V=1..2).
            pre_zrn = None
            if not can_rtrain and can_zrn and isinstance(X, PermutedTable) and cols < m:
                z1, r1, nan1 = self.cells._normalize_plain(X.rows_batch(slice(None)), stats)
                pre_zrn = (z1, r1, nan1, X.perm, X.view)
            col_parts = []
            for j in range(0, m, cols):
                j1 = min(m, j + cols)
                c_len = j1 - j
                out_sl = buf[j:j1].view(c_len * B, n, E)
                nx_c = nx_col[: c_len * B]
                active_cat = None
                in_slice = None
                if ci is not None:
                    in_slice = ci["valid_cpu"] & (ci["tok_cpu"] >= j) & (ci["tok_cpu"] < j1)
                    act = in_slice.any(0).nonzero(as_tuple=False).flatten()
                    if act.numel() > 0:
                        active_cat = act
                if can_rtrain:
                    self._embed_train_mne(X, stats, y_slots, labels[0], slice(None), j, j1, dt_amp,
                                          out_buf=out_sl, nx_buf=nx_c, do_rms=True, eps_rms=eps_col0, layout="mbne")
                    has_nx = True
                elif can_zrn:
                    do_rms = active_cat is None
                    self.cells.embed_slice_triton(
                        X, stats, slice(None), j, j1, catg, dt_amp,
                        layout="mbne", lbl=lbl0, out_buf=out_sl,
                        nx_buf=nx_c if do_rms else None, eps_rms=eps_col0, do_rms=do_rms,
                        pre_zrn=pre_zrn,
                    )
                    if active_cat is not None:
                        k_idx = active_cat.to(X.device)
                        emb = self.cat_stats(ci["feats"][:, :, k_idx], ci["labels"]).to(dt_amp)
                        if not bool(in_slice[:, active_cat].all()):
                            emb = emb * in_slice[:, active_cat].to(X.device)[:, None, :, None]
                        local_tok = (ci["tok"][:, k_idx] - j).clamp(0, c_len - 1)
                        for b in range(B):
                            buf[j:j1, b].index_add_(0, local_tok[b], emb[b].transpose(0, 1))
                    has_nx = do_rms
                else:
                    c = self.cells.embed_slice(X, stats, d, slice(None), j, j1, catg=catg, stride=stride)
                    c = self._add_cat_stats(c, ci, slice(None), j, j1)
                    out_sl.copy_((c + lbl0[:, :, None]).permute(2, 0, 1, 3).reshape(c_len * B, n, E))
                    has_nx = False
                _, kv, *_ = self.col.context_mne(out_sl, nx_mne=nx_c, has_nx=has_nx,
                                                 return_nx=reuse_row_nx_col1)
                col_parts.append(kv)
            pre_zrn = None
            if len(col_parts) == 1:
                col_kv_mb = col_parts[0]
            else:
                col_kv_mb = [tuple(torch.cat([p[i][t] for p in col_parts], 0) for t in (0, 1))
                             for i in range(len(col_parts[0]))]
            col_kv = _kv_mb_to_bm(col_kv_mb, m, B)
            del col_parts, col_kv_mb, lbl0
            if ci is not None:
                ci.pop("feats", None)
            col_refine_kv = None
            nx_for_row = nx_col.view(m, B, n, E) if reuse_row_nx_col1 else None
            if not reuse_row_nx_col1:
                del nx_col
            N_tot = B * n
            if self.cfg.row_refine:
                rows_ref = _refine_chunk_rows(N_tot, m, E, X.device)
                nx_ref = torch.empty((m, rows_ref, E), device=X.device, dtype=dt_amp)
                lbl1 = (self.col_refine.y_emb(y_slots) if labels[1] is None else labels[1]).to(dt_amp)
                lbl1_flat = lbl1.reshape(N_tot, E)
                buf_2d = buf.view(m, N_tot, E)
                for i in range(0, N_tot, rows_ref):
                    i1 = min(N_tot, i + rows_ref)
                    nr = i1 - i
                    xm = buf_2d[:, i:i1]
                    nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
                    self.refine.forward_mne(xm, None, nx_mne=nxm, has_nx=False)
                    _triton.add_rowvec_rmsnorm(xm, lbl1_flat[i:i1], None, do_rms=False, x_out=xm)
                del nx_ref, lbl1, lbl1_flat
                eps_cr0 = self.col_refine.cell_blocks[0].norm_q.eps
                reuse_row_nx = (
                    cols >= m and type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                    and self.row.blocks[0].norm_kv.eps == eps_cr0
                )
                nx_cr = torch.empty((min(m, cols) * B, n, E), device=X.device, dtype=dt_amp)
                cr_parts = []
                for j in range(0, m, cols):
                    j1 = min(m, j + cols)
                    c_len = j1 - j
                    out_sl = buf[j:j1].view(c_len * B, n, E)
                    _, kv, *_ = self.col_refine.context_mne(out_sl, nx_mne=nx_cr[: c_len * B],
                                                            has_nx=False, return_nx=reuse_row_nx)
                    cr_parts.append(kv)
                if len(cr_parts) == 1:
                    cr_kv_mb = cr_parts[0]
                else:
                    cr_kv_mb = [tuple(torch.cat([p[i][t] for p in cr_parts], 0) for t in (0, 1))
                                for i in range(len(cr_parts[0]))]
                col_refine_kv = _kv_mb_to_bm(cr_kv_mb, m, B)
                del cr_parts, cr_kv_mb
                if reuse_row_nx:
                    nx_for_row = nx_cr.view(m, B, n, E)
                else:
                    del nx_cr
            if sink is None:
                rows_r = min(N_tot, min(SDPA_MAX_BATCH, max(256, rows * B)))
                buf_2d = buf.view(m, N_tot, E)
                nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
                row_parts = []
                for i in range(0, N_tot, rows_r):
                    i1 = min(N_tot, i + rows_r)
                    cn_sl = None if nx_2d is None else nx_2d[:, i:i1]
                    row_parts.append(self.row.forward_mne(buf_2d[:, i:i1], None, cn=cn_sl))
                del buf, nx_for_row
                out_flat = row_parts[0] if len(row_parts) == 1 else torch.cat(row_parts, 1)
                return out_flat.view(B, n, -1), col_kv, col_refine_kv
            rows_r = min(n, max(256, rows))
            for i in range(0, n, rows_r):
                i1 = min(n, i + rows_r)
                nr = i1 - i
                if B == 1:
                    cn_sl = None if nx_for_row is None else nx_for_row[:, 0, i:i1]
                    r_part = self.row.forward_mne(buf[:, 0, i:i1], None, cn=cn_sl)
                else:
                    sub = buf[:, :, i:i1].reshape(m, B * nr, E)
                    cn_sl = None if nx_for_row is None else nx_for_row[:, :, i:i1].reshape(m, B * nr, E)
                    r_part = self.row.forward_mne(sub, None, cn=cn_sl).view(B, nr, -1)
                sink(r_part)
            del buf, nx_for_row
            return None, col_kv, col_refine_kv

        # For small tables without Triton embed fusion, pre-grouping once avoids repeated gather setup;
        # when Triton fused cell embed is active, slice on demand so fused_cell_embed_zrn runs directly.
        can_tri_emb = (amp_cuda and _triton.can_fuse_cell_embed(self.cells, dt_amp, d, catg, stride, allow_cat=True))
        grouped = (self.cells.grouped(X, stats, d, stride=stride)
                   if (not can_tri_emb and B * n * m <= 2_000_000 and not isinstance(X, PermutedTable)) else None)
        buf = None  # (B, n, m, E), allocated with the dtype of the first column-stage output

        def column_stage(stage, cells_of, label):
            nonlocal buf
            parts = []
            for j in range(0, m, cols):
                out, kv = stage.context(cells_of(j, min(m, j + cols)), y_slots, label)
                if buf is None:
                    buf = out.new_empty(B, n, m, out.shape[-1])
                buf[:, :, j : j + cols] = out
                parts.append(kv)
            return [tuple(torch.cat([p[i][t].unflatten(0, (B, -1)) for p in parts], 1).flatten(0, 1) for t in (0, 1))
                    for i in range(len(parts[0]))]

        def cells_of(a, b):
            if grouped is not None:
                c = self.cells.embed(*(t[:, :, a:b] for t in grouped), catg=None if catg is None else catg[:, :, a:b])
            else:
                c = self.cells.embed_slice(X, stats, d, slice(None), a, b, catg=catg, stride=stride)
            return self._add_cat_stats(c, ci, slice(None), a, b)

        col_kv = column_stage(self.col, cells_of, labels[0])
        grouped = None
        if ci is not None:
            ci.pop("feats", None)  # free compact category features before refine/col_refine
        col_refine_kv = None
        if self.cfg.row_refine:
            for i in range(0, n, rows):
                buf[:, i : i + rows] = self.refine(buf[:, i : i + rows], dt, has_padding)
            col_refine_kv = column_stage(self.col_refine, lambda a, b: buf[:, :, a:b], labels[1])
        if sink is not None:
            for i in range(0, n, rows):
                sink(self.row(buf[:, i : i + rows], dt, has_padding))
            return None, col_kv, col_refine_kv
        out = torch.cat([self.row(buf[:, i : i + rows], dt, has_padding) for i in range(0, n, rows)], 1)
        return out, col_kv, col_refine_kv

    def _embed_train_mne(self, X, stats, y_slots, label, sl, col_start, col_end, dt,
                         out_buf=None, nx_buf=None, do_rms=False, eps_rms=None, layout="bmne"):
        """Fused Triton CellEmbedder directly into (B*T_sub, nr, E) or (T_sub*B, nr, E) with uint16 r_train."""
        r_train = stats["r_train"]
        if isinstance(X, PermutedTable):
            x_sub = X.rows(sl)
            perm = X.perm
            view = X.view
            B = X.shape[0]
        else:
            x_sub = X[0, sl]
            perm = None
            view = None
            B = 1
        if x_sub.stride(-1) != 1:
            x_sub = x_sub.contiguous()
        if view is not None:
            if r_train.device == X.device:
                r_sub = r_train[:, sl]
            else:
                idx = sl.cpu() if isinstance(sl, torch.Tensor) else sl
                r_sub = r_train[:, idx].to(X.device, non_blocking=r_train.is_pinned())
            mean_t, std_t = stats["mean"], stats["std"]
        else:
            if r_train.device == X.device:
                r_sub = r_train[sl]
            else:
                idx = sl.cpu() if isinstance(sl, torch.Tensor) else sl
                r_sub = r_train[idx].to(X.device, non_blocking=r_train.is_pinned())
            mean_t, std_t = stats["mean"][0], stats["std"][0]
        if r_sub.stride(-1) != 1:
            r_sub = r_sub.contiguous()
        if B == 1:
            lbl = (self.col.y_emb(y_slots[0, sl]) if label is None else label[0, sl]).to(dt)
            p_arg = None if perm is None else perm[0]
        else:
            lbl = (self.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(dt)
            p_arg = perm
        return _triton.fused_cell_embed_mne(
            x_sub, r_sub, mean_t, std_t, p_arg, self.cells, dt,
            lbl=lbl, col_start=col_start, col_end=col_end,
            out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, layout=layout, view=view,
        )

    def _train_rows_streaming(self, X, stats, y_slots, d, has_padding, chunk_cells, ci=None, labels=(None, None),
                              stride=1, sink=None):
        """Exact memory-bounded encoder: never allocates the (B, n, m, E) cell buffer.
        Column stage 1 runs column-by-column (or small column batches with streaming FlashAttention-LSE) to produce
        col_kv; row refinement and column stage 2 stream in L2-friendly row chunks with exact FP32 online softmax."""
        B, n, m_raw = X.shape
        m = -(-m_raw // stride)
        E = self.cfg.col_dim
        dt = token_count(d, stride)
        cols = max(1, chunk_cells // (B * n))
        rows = min(max(1, chunk_cells // (B * m)), max(1, SDPA_MAX_BATCH // B))
        catg = None if ci is None else ci["catg"]
        # Optional (LIGHTPFN_INDUCING_ROWS=R, off by default, changes the predictions): the inducing points of both
        # column stages read R random context rows instead of all n; only pass 3 visits every row.
        sel = self._inducing_rows(n, X.device) if ci is None else None
        n_ind = n if sel is None else sel.shape[0]

        amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
        dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
        can_colchunk = fuse_enabled("colchunk") and not any(hasattr(ib.attn, "k_norm") for ib in self.col.ind_blocks)
        if (can_colchunk and amp_cuda and torch.version.hip is None
                and dt_amp in (torch.float16, torch.bfloat16) and fuse_enabled("streamattn")):
            # Streaming FlashAttention-LSE removes the O(n) kv buffer in Pass 1, so we can safely batch multiple
            # columns at once within ~35% of spare VRAM for higher GPU occupancy on wide tables.
            n_p1 = n if os.environ.get("LIGHTPFN_INDUCING_PASS1") == "exact" else n_ind
            col_bytes = max(1, B * n_p1 * E * 2)
            cols_p1 = min(m, max(cols, min(64, int(cuda_spare_bytes(X.device) * 0.35) // col_bytes)))
        else:
            cols_p1 = cols

        # Pass 1: column stage 1, retaining only the tiny col_kv (~1 MB at m=500).
        parts = []
        for j in range(0, m, cols_p1):
            j1 = min(m, j + cols_p1)
            if can_colchunk:
                kv = self._col_context_rowchunked(X, stats, y_slots, d, j, j1, chunk_cells, ci, catg, labels[0], stride,
                                                  None if os.environ.get("LIGHTPFN_INDUCING_PASS1") == "exact" else sel)
            else:
                c = self.cells.embed_slice(X, stats, d, slice(None), j, j1, catg=catg, stride=stride)
                c = self._add_cat_stats(c, ci, slice(None), j, j1)
                _, kv = self.col.context(c, y_slots, labels[0])
            parts.append(kv)
        col_kv = [tuple(torch.cat([p[i][t].unflatten(0, (B, -1)) for p in parts], 1).flatten(0, 1) for t in (0, 1))
                  for i in range(len(parts[0]))]
        del parts

        def row_cells_col1(r0, r1, subset=None):
            sl = slice(r0, r1) if subset is None else subset[r0:r1]
            c = self.cells.embed_slice(X, stats, d, sl, 0, m, catg=catg, stride=stride)
            c = self._add_cat_stats(c, ci, sl, 0, m)
            lbl0 = (self.col.y_emb(y_slots[:, sl]).to(c.dtype) if labels[0] is None
                    else labels[0][:, sl].to(c.dtype))
            return self.col.query(c + lbl0[:, :, None], col_kv)

        if not self.cfg.row_refine:
            row_parts = []
            for i in range(0, n, rows):
                (row_parts.append if sink is None else sink)(self.row(row_cells_col1(i, min(n, i + rows)), dt, has_padding))
            return (torch.cat(row_parts, 1) if sink is None else None), col_kv, None

        # Fast unified L2-resident (m, nr, E) Triton + FlashAttention-LSE pipeline for Pass 2 & Pass 3.
        probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp) if amp_cuda else None
        use_fast_mne = (
            B == 1 and amp_cuda and dt_amp in (torch.float16, torch.bfloat16)
            and ci is None and d is None and stride == 1 and m >= 2
            and self.col._can_triton_mne(probe) and self.refine._can_triton_mne(probe)
            and self.col_refine._can_triton_mne(probe)
            and self.row.mode == "summary" and not any(hasattr(ib.attn, "k_norm") for ib in self.col_refine.ind_blocks)
        )
        can_fused_embed = (
            use_fast_mne and "r_train" in stats and (isinstance(X, PermutedTable) or "perm" not in stats)
            and _triton.can_fuse_cell_embed(self.cells, dt_amp, d, catg, stride)
        )
        if use_fast_mne:
            rows_mne = min(n, max(64, min(256, (131072 // max(1, m)) // 32 * 32)))
            H_c = self.col.cell_blocks[0].attn.n_heads
            D_c = E // H_c
            need_o_full = self.refine.broadcast[0].attn.head_dim not in (16, 32)
            need_q_full = not (col_kv[0][0].shape[2] in (16, 32, 64) and D_c in (16, 32))
            x_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp)
            nx_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp)
            o_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp) if need_o_full else None
            q_full = torch.empty((m, H_c, rows_mne, D_c), device=X.device, dtype=dt_amp) if need_q_full else None
            eps_col0 = self.col.cell_blocks[0].norm_q.eps
            eps_cr0 = self.col_refine.cell_blocks[0].norm_q.eps
            eps_ref0 = self.refine.broadcast[0].norm_q.eps
            use_tri_lse = _triton.triton_enabled("triton_col")

            def fill_refined_mne(r0, r1, subset=None):
                sl = slice(r0, r1) if subset is None else subset[r0:r1]
                nr = r1 - r0
                xm = x_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
                nxm = nx_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
                ob = (o_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)) if need_o_full else None
                qb = (q_full if nr == rows_mne else torch.empty((m, H_c, nr, D_c), device=X.device, dtype=dt_amp)) if need_q_full else None
                if can_fused_embed:
                    self._embed_train_mne(X, stats, y_slots, labels[0], sl, 0, m, dt_amp,
                                          out_buf=xm, nx_buf=nxm, do_rms=True, eps_rms=eps_col0)
                    has_nx = True
                else:
                    c = self.cells.embed_slice(X, stats, d, sl, 0, m, catg=catg, stride=stride)
                    lbl0 = (self.col.y_emb(y_slots[:, sl]).to(c.dtype) if labels[0] is None
                            else labels[0][:, sl].to(c.dtype))
                    xm.copy_((c + lbl0[:, :, None])[0].transpose(0, 1))
                    has_nx = False
                self.col.query_mne(xm, col_kv, nx_mne=nxm, q_buf=qb, has_nx=has_nx, return_nx=True)
                self.refine.forward_mne(xm, None, nx_mne=nxm, o_buf=ob,
                                        has_nx=(eps_col0 == eps_ref0))
                lbl1 = (self.col_refine.y_emb(y_slots[0, sl]) if labels[1] is None else labels[1][0, sl]).to(dt_amp)
                _triton.add_rowvec_rmsnorm(xm, lbl1, eps_cr0, do_rms=True, x_out=xm, nx_out=nxm)
                return xm, nxm, qb

            # Pass 2: col_refine inducing blocks via unified (m, nr, E) + kvproj_split + FlashAttention-LSE.
            col_refine_kv = []
            for b_idx, (ind, ib, cb) in enumerate(
                    zip(self.col_refine.inducing, self.col_refine.ind_blocks, self.col_refine.cell_blocks)):
                q_one = ib.attn.split(ib.attn.q(ib.norm_q(ind[None])))
                H, Lq, D = q_one.shape[1:]
                q_exp = q_one.to(dt_amp).expand(m, -1, -1, -1).contiguous()
                o_acc = None
                lse_acc = None
                share_kv_norm = type(ib.norm_kv) is FoldedRMSNorm and ib.norm_kv.eps == eps_cr0
                use_kv_tri = share_kv_norm and ib.attn.kv.bias is None and D in (16, 32) and use_tri_lse
                k_p2 = torch.empty((m, H, rows_mne, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
                v_p2 = torch.empty((m, H, rows_mne, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
                for i in range(0, n_ind, rows_mne):
                    i1 = min(n_ind, i + rows_mne)
                    nr = i1 - i
                    xm, nxm, qb = fill_refined_mne(i, i1, sel)
                    if b_idx > 0:
                        self.col_refine.query_mne(
                            xm, col_refine_kv, blocks=self.col_refine.cell_blocks[:b_idx],
                            nx_mne=nxm, q_buf=qb, has_nx=True, return_nx=share_kv_norm,
                        )
                    if use_kv_tri:
                        kc_buf = k_p2 if nr == rows_mne else torch.empty((m, H, nr, D), device=X.device, dtype=dt_amp)
                        vc_buf = v_p2 if nr == rows_mne else torch.empty((m, H, nr, D), device=X.device, dtype=dt_amp)
                        k_c, v_c = _triton.kvproj_split(nxm, ib.attn.kv, kc_buf, vc_buf, H, D)
                        fl = flash_sdpa_lse(q_exp, k_c, v_c)
                    else:
                        k_c, v_c = ib.attn.keys_values(nxm) if share_kv_norm else ib.keys_values(xm)
                        fl = flash_sdpa_lse(q_exp, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                    if fl is not None:
                        out_c, lse_c = fl
                        if o_acc is None:
                            o_acc = out_c.float()
                            lse_acc = lse_c
                        elif use_tri_lse:
                            _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                        else:
                            alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                            o_acc.add_(alpha * (out_c.float() - o_acc))
                            lse_acc = torch.logaddexp(lse_acc, lse_c)
                    else:
                        # Fallback if streamattn disabled via LIGHTPFN_FUSE_DISABLE=streamattn
                        qf = q_one.float()
                        scores = torch.matmul(qf, k_c.float().transpose(-2, -1)) * (D ** -0.5)
                        bmax = scores.amax(dim=-1, keepdim=True)
                        w = torch.exp(scores - bmax)
                        ls_c = bmax.squeeze(-1) + torch.log(w.sum(dim=-1))
                        out_c = torch.matmul(w / w.sum(dim=-1, keepdim=True), v_c.float())
                        if o_acc is None:
                            o_acc, lse_acc = out_c, ls_c
                        else:
                            alpha = torch.sigmoid(ls_c - lse_acc)[..., None]
                            o_acc.add_(alpha * (out_c - o_acc))
                            lse_acc = torch.logaddexp(lse_acc, ls_c)
                attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(m, Lq, H * D)
                ind_b = ind.expand(m, -1, -1)
                h = ind_b + ib.attn.out(attn_out)
                h = h + ib.mlp(ib.norm_ff(h))
                col_refine_kv.append(cb.keys_values(h))
                del k_p2, v_p2
            del q_exp, o_acc, lse_acc

            # Pass 3: final unified (m, nr, E) pass -> col_refine.query_mne -> row.forward_mne -> sink.
            reuse_row_nx = (type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                            and self.row.blocks[0].norm_kv.eps == eps_cr0)
            row_parts = []
            for i in range(0, n, rows_mne):
                i1 = min(n, i + rows_mne)
                xm, nxm, qb = fill_refined_mne(i, i1)
                self.col_refine.query_mne(xm, col_refine_kv, nx_mne=nxm, q_buf=qb, has_nx=True,
                                          return_nx=reuse_row_nx)
                (row_parts.append if sink is None else sink)(
                    self.row.forward_mne(xm, None, cn=nxm if reuse_row_nx else None))
            del x_full, nx_full, o_full, q_full
            return (torch.cat(row_parts, 1) if sink is None else None), col_kv, col_refine_kv

        # Pass 2 (portable fallback): column stage 2 (col_refine) via row-chunked online softmax.
        col_refine_kv = []
        Bm = B * m
        for b_idx, (ind, ib, cb) in enumerate(
                zip(self.col_refine.inducing, self.col_refine.ind_blocks, self.col_refine.cell_blocks)):
            q_one = ib.attn.split(ib.attn.q(ib.norm_q(ind[None]))).float()  # (1, H, Lq, D)
            H, Lq, D = q_one.shape[1:]
            use_fl_p2 = (amp_cuda and torch.version.hip is None and dt_amp in (torch.float16, torch.bfloat16)
                         and 8 <= D <= 256 and D % 8 == 0 and fuse_enabled("streamattn")
                         and _layers._can_flash_lse(X.device)
                         and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"))
            if use_fl_p2:
                q_exp = q_one.to(dt_amp).expand(Bm, -1, -1, -1).contiguous()
                o_acc = None
                lse_acc = None
                for i in range(0, n_ind, rows):
                    i1 = min(n_ind, i + rows)
                    sl = slice(i, i1) if sel is None else sel[i:i1]
                    x_c = self.refine(row_cells_col1(i, i1, sel), dt, has_padding)
                    lbl1 = (self.col_refine.y_emb(y_slots[:, sl]).to(x_c.dtype) if labels[1] is None
                            else labels[1][:, sl].to(x_c.dtype))
                    x_c = (x_c + lbl1[:, :, None]).transpose(1, 2).reshape(Bm, i1 - i, E)
                    for prev_cb, (pkh, pvh) in zip(self.col_refine.cell_blocks[:b_idx], col_refine_kv):
                        x_c = prev_cb(x_c, pkh, pvh)
                    k_c, v_c = ib.keys_values(x_c)
                    out_c, lse_c = flash_sdpa_lse(q_exp, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                    if o_acc is None:
                        o_acc = out_c.float()
                        lse_acc = lse_c
                    else:
                        alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                        o_acc.add_(alpha * (out_c.float() - o_acc))
                        lse_acc = torch.logaddexp(lse_acc, lse_c)
                attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bm, Lq, H * D)
            else:
                scale = D ** -0.5
                m_max = torch.full((Bm, H, Lq, 1), -float("inf"), device=X.device, dtype=torch.float32)
                l_sum = torch.zeros((Bm, H, Lq, 1), device=X.device, dtype=torch.float32)
                o_acc = torch.zeros((Bm, H, Lq, D), device=X.device, dtype=torch.float32)
                first_chunk = True
                for i in range(0, n_ind, rows):
                    i1 = min(n_ind, i + rows)
                    sl = slice(i, i1) if sel is None else sel[i:i1]
                    x_c = self.refine(row_cells_col1(i, i1, sel), dt, has_padding)
                    lbl1 = (self.col_refine.y_emb(y_slots[:, sl]).to(x_c.dtype) if labels[1] is None
                            else labels[1][:, sl].to(x_c.dtype))
                    x_c = (x_c + lbl1[:, :, None]).transpose(1, 2).reshape(Bm, i1 - i, E)
                    for prev_cb, (pkh, pvh) in zip(self.col_refine.cell_blocks[:b_idx], col_refine_kv):
                        x_c = prev_cb(x_c, pkh, pvh)
                    k_c, v_c = ib.keys_values(x_c)
                    R = k_c.shape[2]
                    # Chunk across columns rather than short slices of R to avoid thousands of tiny launches.
                    c_step = max(1, 16_000_000 // max(1, R * H * Lq))
                    for c0 in range(0, Bm, c_step):
                        c1 = min(Bm, c0 + c_step)
                        scores = torch.matmul(q_one, k_c[c0:c1].float().transpose(-2, -1)) * scale
                        bmax = scores.amax(dim=-1, keepdim=True)
                        vs = v_c[c0:c1].float()
                        if first_chunk:
                            m_max[c0:c1] = bmax
                            w = torch.exp(scores - bmax)
                            l_sum[c0:c1] = w.sum(dim=-1, keepdim=True)
                            o_acc[c0:c1] = torch.matmul(w, vs)
                        else:
                            nmax = torch.maximum(m_max[c0:c1], bmax)
                            alpha = torch.exp(m_max[c0:c1] - nmax)
                            w = torch.exp(scores - nmax)
                            l_sum[c0:c1] = l_sum[c0:c1] * alpha + w.sum(dim=-1, keepdim=True)
                            o_acc[c0:c1] = o_acc[c0:c1] * alpha + torch.matmul(w, vs)
                            m_max[c0:c1] = nmax
                    first_chunk = False
                attn_out = (o_acc / l_sum).to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bm, Lq, H * D)
            ind_b = ind.expand(Bm, -1, -1)
            h = ind_b + ib.attn.out(attn_out)
            h = h + ib.mlp(ib.norm_ff(h))
            col_refine_kv.append(cb.keys_values(h))

        # Pass 3 (portable fallback): final row-chunked pass through col_refine.query and row compression.
        row_parts = []
        for i in range(0, n, rows):
            i1 = min(n, i + rows)
            x_c = self.refine(row_cells_col1(i, i1), dt, has_padding)
            lbl1 = (self.col_refine.y_emb(y_slots[:, i:i1]).to(x_c.dtype) if labels[1] is None
                    else labels[1][:, i:i1].to(x_c.dtype))
            x_c = self.col_refine.query(x_c + lbl1[:, :, None], col_refine_kv)
            (row_parts.append if sink is None else sink)(self.row(x_c, dt, has_padding))
        return (torch.cat(row_parts, 1) if sink is None else None), col_kv, col_refine_kv

    @staticmethod
    def _inducing_rows(n, device):
        """Row sample (sorted indices) of LIGHTPFN_INDUCING_ROWS, or None (all rows)."""
        r = int(os.environ.get("LIGHTPFN_INDUCING_ROWS", "0"))
        if r <= 0 or n <= r:
            return None
        gen = torch.Generator(device="cpu").manual_seed(0)
        return torch.randint(0, n, (r,), generator=gen).sort().values.to(device)

    def _col_context_rowchunked(self, X, stats, y_slots, d, j0, j1, chunk_cells, ci, catg, label, stride, sel=None):
        """col_kv of ColumnStage.context for tokens [j0, j1), with the cells of all rows (B, j1 - j0, n, E) as the
        only O(n) tensor when FlashAttention-LSE streams the inducing attention (else one O(n) kv buffer too).
        The cell update after the last inducing block is skipped (its output is not used here)."""
        B, n = X.shape[:2]
        n = n if sel is None else sel.shape[0]
        E = self.cfg.col_dim
        Bc = B * (j1 - j0)
        step = max(_layers.ICL_CHUNK_MIN_ROWS, chunk_cells // Bc)
        amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
        dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
        can_fused_embed = (
            B == 1 and amp_cuda and ci is None and "r_train" in stats
            and (isinstance(X, PermutedTable) or "perm" not in stats)
            and _triton.can_fuse_cell_embed(self.cells, dt_amp, d, catg, stride)
        )
        # Pass 1 fused streaming: when FlashAttention-LSE is active on CUDA, fuse embed+ib0 and cb[bi]+ib[bi+1]
        # in the same row-chunk loop (halving DRAM traffic over x and skipping the last write-back to x).
        can_fused_p1 = (
            amp_cuda and torch.version.hip is None and dt_amp in (torch.float16, torch.bfloat16)
            and fuse_enabled("streamattn") and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
            and all(8 <= ib.attn.head_dim <= 256 and ib.attn.head_dim % 8 == 0 for ib in self.col.ind_blocks)
        )
        if can_fused_p1:
            last = len(self.col.inducing) - 1
            step_p1 = max(_layers.ICL_CHUNK_MIN_ROWS, min(step, 131_072 // max(1, Bc)))
            col_kv = []
            x = None
            use_triton_cb = False
            # Block 0: fuse cell embedding + Block 0 inducing attention in one pass over rows.
            ind0, ib0, cb0 = self.col.inducing[0], self.col.ind_blocks[0], self.col.cell_blocks[0]
            q0 = ib0.attn.split(ib0.attn.q(ib0.norm_q(ind0[None]))).to(dt_amp).expand(Bc, -1, -1, -1).contiguous()
            H0, Lq0, D0 = q0.shape[1:]
            use_tri_p1 = _triton.triton_enabled("triton_col")
            use_kv0_tri = (can_fused_embed and type(ib0.norm_kv) is FoldedRMSNorm
                           and ib0.attn.kv.bias is None and D0 in (16, 32) and use_tri_p1)
            k0_buf = torch.empty((Bc, H0, step_p1, D0), device=X.device, dtype=dt_amp) if use_kv0_tri else None
            v0_buf = torch.empty((Bc, H0, step_p1, D0), device=X.device, dtype=dt_amp) if use_kv0_tri else None
            o_acc = None
            lse_acc = None
            for i in range(0, n, step_p1):
                i1 = min(n, i + step_p1)
                nr = i1 - i
                rng = slice(i, i1)
                sl = rng if sel is None else sel[rng]
                if use_kv0_tri:
                    c, nc = self._embed_train_mne(X, stats, y_slots, label, sl, j0, j1, dt_amp,
                                                  do_rms=True, eps_rms=ib0.norm_kv.eps)
                elif can_fused_embed:
                    c = self._embed_train_mne(X, stats, y_slots, label, sl, j0, j1, dt_amp)
                else:
                    c = self.cells.embed_slice(X, stats, d, sl, j0, j1, catg=catg, stride=stride)
                    c = self._add_cat_stats(c, ci, sl, j0, j1)
                    lbl = (self.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(c.dtype)
                    c = (c + lbl[:, :, None]).transpose(1, 2).reshape(Bc, -1, E).contiguous()
                    del lbl
                if last > 0:
                    if x is None:
                        x = c.new_empty(Bc, n, E)
                        use_triton_cb = self.col._can_triton_mne(x)
                    x[:, rng] = c
                if use_kv0_tri:
                    kb = k0_buf if nr == step_p1 else torch.empty((Bc, H0, nr, D0), device=X.device, dtype=dt_amp)
                    vb = v0_buf if nr == step_p1 else torch.empty((Bc, H0, nr, D0), device=X.device, dtype=dt_amp)
                    k_c, v_c = _triton.kvproj_split(nc, ib0.attn.kv, kb, vb, H0, D0)
                    del nc
                    out_c, lse_c = flash_sdpa_lse(q0, k_c, v_c)
                else:
                    k_c, v_c = ib0.attn.keys_values(ib0.norm_kv(c))
                    out_c, lse_c = flash_sdpa_lse(q0, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                if o_acc is None:
                    o_acc, lse_acc = out_c.float(), lse_c
                elif use_tri_p1:
                    _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                else:
                    alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                    o_acc.add_(alpha * (out_c.float() - o_acc))
                    lse_acc = torch.logaddexp(lse_acc, lse_c)
                del c, k_c, v_c, out_c, lse_c
            del k0_buf, v0_buf
            attn_out = o_acc.to(ib0.attn.out.weight.dtype).transpose(1, 2).reshape(Bc, Lq0, H0 * D0)
            h = ind0.expand(Bc, -1, -1) + ib0.attn.out(attn_out)
            h = h + ib0.mlp(ib0.norm_ff(h))
            kh, vh = cb0.keys_values(h)
            col_kv.append((kh, vh))
            del q0, o_acc, lse_acc, attn_out, h

            # Blocks 1..last: fuse prev cell_block update + next inducing attention in one pass;
            # on bi == last, do not even write the updated chunk back to x.
            for bi in range(1, last + 1):
                prev_cb = self.col.cell_blocks[bi - 1]
                prev_kv = col_kv[bi - 1]
                ind, ib, cb = self.col.inducing[bi], self.col.ind_blocks[bi], self.col.cell_blocks[bi]
                q_ind = ib.attn.split(ib.attn.q(ib.norm_q(ind[None]))).to(dt_amp).expand(Bc, -1, -1, -1).contiguous()
                H, Lq, D = q_ind.shape[1:]
                share_kv_norm = (use_triton_cb and type(ib.norm_kv) is FoldedRMSNorm
                                 and ib.norm_kv.eps == prev_cb.norm_q.eps)
                use_kv_tri = share_kv_norm and ib.attn.kv.bias is None and D in (16, 32) and use_tri_p1
                k_buf = torch.empty((Bc, H, step_p1, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
                v_buf = torch.empty((Bc, H, step_p1, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
                o_acc = None
                lse_acc = None
                for i in range(0, n, step_p1):
                    i1 = min(n, i + step_p1)
                    nr = i1 - i
                    rng = slice(i, i1)
                    if use_triton_cb:
                        chunk_x = x[:, rng].contiguous()
                        if share_kv_norm:
                            chunk_x, chunk_nx = self.col.query_mne(chunk_x, [prev_kv], blocks=[prev_cb], return_nx=True)
                            if use_kv_tri:
                                kb = k_buf if nr == step_p1 else torch.empty((Bc, H, nr, D), device=X.device, dtype=dt_amp)
                                vb = v_buf if nr == step_p1 else torch.empty((Bc, H, nr, D), device=X.device, dtype=dt_amp)
                                k_c, v_c = _triton.kvproj_split(chunk_nx, ib.attn.kv, kb, vb, H, D)
                            else:
                                k_c, v_c = ib.attn.keys_values(chunk_nx)
                            del chunk_nx
                        else:
                            self.col.query_mne(chunk_x, [prev_kv], blocks=[prev_cb])
                            k_c, v_c = ib.attn.keys_values(ib.norm_kv(chunk_x))
                    else:
                        chunk_x = prev_cb(x[:, rng], *prev_kv)
                        k_c, v_c = ib.attn.keys_values(ib.norm_kv(chunk_x))
                    if bi < last:
                        x[:, rng] = chunk_x
                    if use_kv_tri:
                        out_c, lse_c = flash_sdpa_lse(q_ind, k_c, v_c)
                    else:
                        out_c, lse_c = flash_sdpa_lse(q_ind, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                    if o_acc is None:
                        o_acc, lse_acc = out_c.float(), lse_c
                    elif use_tri_p1:
                        _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                    else:
                        alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                        o_acc.add_(alpha * (out_c.float() - o_acc))
                        lse_acc = torch.logaddexp(lse_acc, lse_c)
                    del chunk_x, k_c, v_c, out_c, lse_c
                del k_buf, v_buf
                attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bc, Lq, H * D)
                h = ind.expand(Bc, -1, -1) + ib.attn.out(attn_out)
                h = h + ib.mlp(ib.norm_ff(h))
                col_kv.append(cb.keys_values(h))
                del q_ind, o_acc, lse_acc, attn_out, h
            return col_kv

        x = None
        for i in range(0, n, step):
            rng = slice(i, min(n, i + step))
            sl = rng if sel is None else sel[rng]
            if can_fused_embed:
                c = self._embed_train_mne(X, stats, y_slots, label, sl, j0, j1, dt_amp)
            else:
                c = self.cells.embed_slice(X, stats, d, sl, j0, j1, catg=catg, stride=stride)
                c = self._add_cat_stats(c, ci, sl, j0, j1)
                lbl = (self.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(c.dtype)
                c = (c + lbl[:, :, None]).transpose(1, 2).reshape(Bc, -1, E)
                del lbl
            if x is None:
                x = c.new_empty(Bc, n, E)
            x[:, rng] = c
            del c
        col_kv = []
        last = len(self.col.inducing) - 1
        for bi, (ind, ib, cb) in enumerate(zip(self.col.inducing, self.col.ind_blocks, self.col.cell_blocks)):
            kv = None
            for i in range(0, n, step):
                part = ib.attn.kv(ib.norm_kv(x[:, i : i + step]))
                if kv is None:
                    kv = part.new_empty(Bc, n, part.shape[-1])
                kv[:, i : i + step] = part
                del part
            h = ib(ind.expand(Bc, -1, -1), *(ib.attn.split(t) for t in kv.chunk(2, dim=-1)))
            del kv
            kh, vh = cb.keys_values(h)
            if bi < last:
                for i in range(0, n, step):
                    x[:, i : i + step] = cb(x[:, i : i + step], kh, vh)
            col_kv.append((kh, vh))
        return col_kv

    def _test_rows_mne(self, ctx, X_test, catg, stride):
        """Zero-transpose (m, B, M, E) Triton query pipeline for CUDA fp16/bf16 inference, or None."""
        B, M, m = X_test.shape
        E = self.cfg.col_dim
        if not (not self.training and not torch.is_grad_enabled() and X_test.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
                and ctx.d is None and stride == 1 and m >= 2 and B * M * m >= _triton.triton_min_cells()):
            return None
        dt_amp = torch.get_autocast_dtype("cuda")
        if dt_amp not in (torch.float16, torch.bfloat16):
            return None
        probe = torch.empty(1, 1, E, device=X_test.device, dtype=dt_amp)
        if not (self.col._can_triton_mne(probe)
                and (not self.cfg.row_refine or (self.refine._can_triton_mne(probe)
                                                 and self.col_refine._can_triton_mne(probe)))
                and self.row.mode == "summary"
                and _triton.can_fuse_cell_embed(self.cells, dt_amp, None, catg, stride, allow_cat=True)):
            return None
        lazy = isinstance(X_test, PermutedTable)
        if lazy:
            z_u, r_u, nan_u = self.cells._normalize_plain(X_test.rows_batch(slice(None)), ctx.stats)
            perm, view = X_test.perm, X_test.view
        else:
            z_u, r_u, nan_u = self.cells.normalize(X_test, ctx.stats)
            perm, view = None, None
        buf = torch.empty((m, B, M, E), device=X_test.device, dtype=dt_amp)
        nx_buf = torch.empty((m * B, M, E), device=X_test.device, dtype=dt_amp)
        cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
        do_rms0 = catg is None
        eps_col0 = self.col.cell_blocks[0].norm_q.eps
        _triton.fused_cell_embed_zrn(
            z_u, r_u, nan_u, self.cells, dt_amp, cat_mask=cat_m, layout="mbne",
            out_buf=buf.view(m * B, M, E), nx_buf=nx_buf if do_rms0 else None,
            eps_rms=eps_col0, do_rms=do_rms0, perm=perm, view=view,
        )
        del z_u, r_u, nan_u
        if catg is not None:
            X_cat = X_test.materialize() if lazy else X_test
            feats = token_sum(query_stats(ctx.extra["cat_table"], X_cat), stride)
            emb = self.cat_stats(feats, ctx.extra["cat_labels"]).to(dt_amp)  # (B, M, m, E)
            buf.add_(emb.permute(2, 0, 1, 3))
        col_kv_mb = _kv_bm_to_mb(ctx.col_kv, B, m)
        reuse_nx_col1 = (not self.cfg.row_refine and type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                         and self.row.blocks[0].norm_kv.eps == eps_col0)
        self.col.query_mne(buf.view(m * B, M, E), col_kv_mb, nx_mne=nx_buf, has_nx=do_rms0,
                           return_nx=reuse_nx_col1)
        nx_for_row = nx_buf.view(m, B, M, E) if reuse_nx_col1 else None
        N_tot = B * M
        if self.cfg.row_refine:
            rows_ref = _refine_chunk_rows(N_tot, m, E, X_test.device)
            nx_ref = torch.empty((m, rows_ref, E), device=X_test.device, dtype=dt_amp)
            buf_2d = buf.view(m, N_tot, E)
            for i in range(0, N_tot, rows_ref):
                i1 = min(N_tot, i + rows_ref)
                nr = i1 - i
                nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X_test.device, dtype=dt_amp)
                self.refine.forward_mne(buf_2d[:, i:i1], None, nx_mne=nxm, has_nx=False)
            del nx_ref
            cr_kv_mb = _kv_bm_to_mb(ctx.col_refine_kv, B, m)
            reuse_nx = (type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                        and self.row.blocks[0].norm_kv.eps == self.col_refine.cell_blocks[0].norm_q.eps)
            self.col_refine.query_mne(buf.view(m * B, M, E), cr_kv_mb, nx_mne=nx_buf, has_nx=False,
                                      return_nx=reuse_nx)
            nx_for_row = nx_buf.view(m, B, M, E) if reuse_nx else None
        buf_2d = buf.view(m, N_tot, E)
        nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
        if N_tot <= SDPA_MAX_BATCH:
            out = self.row.forward_mne(buf_2d, None, cn=nx_2d)
        else:
            out = torch.cat([
                self.row.forward_mne(buf_2d[:, i : i + SDPA_MAX_BATCH], None,
                                     cn=None if nx_2d is None else nx_2d[:, i : i + SDPA_MAX_BATCH])
                for i in range(0, N_tot, SDPA_MAX_BATCH)
            ], 1)
        del buf, nx_buf, nx_for_row
        return out.view(B, M, -1)

    def _test_rows(self, ctx, X_test):
        catg, stride = ctx.extra.get("catg"), ctx.extra.get("stride", 1)
        rows = self._test_rows_mne(ctx, X_test, catg, stride)
        if rows is not None:
            return rows
        cells = self.cells(X_test, ctx.stats, ctx.d, catg=catg, stride=stride)
        if catg is not None:
            X_cat = X_test.materialize() if isinstance(X_test, PermutedTable) else X_test
            feats = token_sum(query_stats(ctx.extra["cat_table"], X_cat), stride)
            cells = cells + self.cat_stats(feats, ctx.extra["cat_labels"]).to(cells.dtype)
        col = self.col.query(cells, ctx.col_kv)
        dt = token_count(ctx.d, stride)
        if self.cfg.row_refine:
            col = self.refine(col, dt, ctx.extra.get("has_padding"))
            col = self.col_refine.query(col, ctx.col_refine_kv)
        return self.row(col, dt, ctx.extra.get("has_padding"))

    def _query_rows(self, ctx, X_test, chunk_cells=None):
        """Row representations (B, M, D) of query rows."""
        if chunk_cells is None:
            return self._test_rows(ctx, X_test)
        step = max(1, chunk_cells // (X_test.shape[0] * X_test.shape[2]))
        if step >= X_test.shape[1]:
            return self._test_rows(ctx, X_test)
        if isinstance(X_test, PermutedTable):
            return torch.cat([
                self._test_rows(ctx, X_test.slice_rows(slice(i, i + step)))
                for i in range(0, X_test.shape[1], step)
            ], 1)
        return torch.cat([self._test_rows(ctx, X_test[:, i : i + step])
                          for i in range(0, X_test.shape[1], step)], 1)

    def predict_logits(self, ctx, X_test, chunk_cells=None):
        """Logits (B, M, n_classes) for test rows; rows are independent, so X_test can be chunked.
        chunk_cells: run the cell stages on groups of about that many cells (same result)."""
        if ctx.extra.get("regression"):
            raise ValueError("a regression context: use predict_quantiles")
        h = self.icl.query(self._query_rows(ctx, X_test, chunk_cells), ctx.icl_kv)
        return self.decoder(ctx.dec_k, ctx.y, h, ctx.n_classes)

    def _one_pass_rows_mne(self, X, stats, n, y_slots, labels, cat_dev, cat_mc, catg,
                           slots, n_classes, y_train, z, cat_perm, stride, n_train_per_task=None):
        """Zero-transpose (m, B, N, E) one-pass cell->col->refine->col_refine->row pipeline for inference,
        or None when ineligible (small tables, CPU, non-Triton shapes)."""
        B, N, m = X.shape
        E = self.cfg.col_dim
        if not (X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
                and stride == 1 and m >= 2 and B * N * m >= _triton.triton_min_cells()):
            return None
        dt_amp = torch.get_autocast_dtype("cuda")
        if dt_amp not in (torch.float16, torch.bfloat16):
            return None
        probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp)
        if not (self.col._can_triton_context_mne(probe)
                and (not self.cfg.row_refine or (self.refine._can_triton_mne(probe)
                                                 and self.col_refine._can_triton_context_mne(probe)))
                and self.row.mode == "summary"
                and _triton.can_fuse_cell_embed(self.cells, dt_amp, None, catg, stride, allow_cat=True)):
            return None
        lazy = isinstance(X, PermutedTable)
        buf = torch.empty((m, B, N, E), device=X.device, dtype=dt_amp)
        nx_buf = torch.empty((m * B, N, E), device=X.device, dtype=dt_amp)
        if lazy:
            z_u, r_u, nan_u = self.cells._normalize_plain(X.rows_batch(slice(None)), stats)
            perm, view = X.perm, X.view
        else:
            z_u, r_u, nan_u = self.cells.normalize(X, stats)
            perm, view = None, None
        lbl0 = (self.col.y_emb(y_slots) if labels[0] is None else labels[0]).to(dt_amp)
        lbl0_pad = torch.zeros((B, N, E), device=X.device, dtype=dt_amp)
        lbl0_pad[:, :n] = lbl0
        del lbl0
        cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
        do_rms0 = catg is None
        eps_col0 = self.col.cell_blocks[0].norm_q.eps
        _triton.fused_cell_embed_zrn(
            z_u, r_u, nan_u, self.cells, dt_amp, cat_mask=cat_m, lbl=lbl0_pad,
            layout="mbne", out_buf=buf.view(m * B, N, E),
            nx_buf=nx_buf if do_rms0 else None, eps_rms=eps_col0, do_rms=do_rms0, perm=perm, view=view,
        )
        del z_u, r_u, nan_u, lbl0_pad
        if catg is not None:
            X_cat = X.materialize() if lazy else X
            gen = torch.Generator().manual_seed(0)
            if z is not None:
                feats, cols, valid = combined_stats(X_cat, z[..., None], cat_dev, 1, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
                c_labels = self.reg.col_label.weight.T[None].expand(B, -1, -1)
            else:
                feats, cols, valid = combined_stats(X_cat, y_train, cat_dev, n_classes, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
                c_labels = self.col.y_emb.weight[slots[:, :n_classes]]
            if feats is not None:
                emb = self.cat_stats(feats, c_labels).to(dt_amp) * valid[:, None, :, None]
                for b in range(B):
                    buf[:, b].index_add_(0, cols[b], emb[b].transpose(0, 1))
        col_mask = (None if n_train_per_task is None
                    else (torch.arange(n, device=X.device)[None] < n_train_per_task.to(X.device)[:, None])[
                        None, :, None, None, :].expand(m, B, 1, 1, n).reshape(m * B, 1, 1, n))
        reuse_nx_col1 = (not self.cfg.row_refine and type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                         and self.row.blocks[0].norm_kv.eps == eps_col0)
        self.col.context_query_mne(buf.view(m * B, N, E), n, nx_mne=nx_buf, has_nx=do_rms0,
                                   return_nx=reuse_nx_col1, col_mask=col_mask)
        nx_for_row = nx_buf.view(m, B, N, E) if reuse_nx_col1 else None
        N_tot = B * N
        if self.cfg.row_refine:
            rows_ref = _refine_chunk_rows(N_tot, m, E, X.device)
            nx_ref = torch.empty((m, rows_ref, E), device=X.device, dtype=dt_amp)
            lbl1 = (self.col_refine.y_emb(y_slots) if labels[1] is None else labels[1]).to(dt_amp)
            lbl1_pad = torch.zeros((B, N, E), device=X.device, dtype=dt_amp)
            lbl1_pad[:, :n] = lbl1
            lbl1_flat = lbl1_pad.view(N_tot, E)
            buf_2d = buf.view(m, N_tot, E)
            for i in range(0, N_tot, rows_ref):
                i1 = min(N_tot, i + rows_ref)
                nr = i1 - i
                xm = buf_2d[:, i:i1]
                nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
                self.refine.forward_mne(xm, None, nx_mne=nxm, has_nx=False)
                _triton.add_rowvec_rmsnorm(xm, lbl1_flat[i:i1], None, do_rms=False, x_out=xm)
            del nx_ref, lbl1, lbl1_pad, lbl1_flat
            reuse_nx = (type(self.row.blocks[0].norm_kv) is FoldedRMSNorm
                        and self.row.blocks[0].norm_kv.eps == self.col_refine.cell_blocks[0].norm_q.eps)
            self.col_refine.context_query_mne(buf.view(m * B, N, E), n, nx_mne=nx_buf, has_nx=False,
                                              return_nx=reuse_nx, col_mask=col_mask)
            nx_for_row = nx_buf.view(m, B, N, E) if reuse_nx else None
        buf_2d = buf.view(m, N_tot, E)
        nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
        if N_tot <= SDPA_MAX_BATCH:
            rows = self.row.forward_mne(buf_2d, None, cn=nx_2d)
        else:
            rows = torch.cat([
                self.row.forward_mne(buf_2d[:, i : i + SDPA_MAX_BATCH], None,
                                     cn=None if nx_2d is None else nx_2d[:, i : i + SDPA_MAX_BATCH])
                for i in range(0, N_tot, SDPA_MAX_BATCH)
            ], 1)
        del buf, nx_buf, nx_for_row
        return rows.view(B, N, -1)

    def encode_predict_logits(self, X_train, y_train, X_test, slots=None, n_classes=None, cat=None, cat_perm=None,
                              stride=None, stats=None, anchor_seed=None, anchor_k=None, return_dec_k=False,
                              n_train_per_task=None):
        """predict_logits(encode(X_train, y_train, ...), X_test) without chunking, in one pass for inference
        (classification, no feature padding): training and test rows share the row-wise operations (cell
        embeddings, cell blocks of the column stages, row stages, ICL projections and MLPs), only the
        attention calls are separate. The same function up to float rounding, with about half the GPU
        kernel launches when the encoded context is used once (small tables are launch-bound).
        n_train_per_task (optional, (B,) long): valid training rows per task <= n (rows >= n_b padded with NaN)."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("encode_predict_logits is for inference")
        if self.reg is not None:
            raise ValueError("a regression model: use encode(..., regression=True) and predict_quantiles")
        B, n = y_train.shape
        n_classes = int(y_train.max()) + 1 if n_classes is None else n_classes
        if n_classes > self.cfg.label_slots:
            raise ValueError(f"{n_classes} classes, the model supports {self.cfg.label_slots}")
        if slots is None:
            slots = torch.arange(self.cfg.label_slots, device=X_train.device).expand(B, -1)
        y_slots = torch.gather(slots, 1, y_train)
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        stride = self._stride(stride)
        catg = None
        cat_dev = None
        cat_mc = 0
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X_train.device).bool()
            cat_mc = int(cat_dev.sum(1).max()) if cat_dev.numel() else 0
            if cat_mc > 0:
                catg = self.cells.group_mask(cat_dev, None, stride)
        if isinstance(X_train, PermutedTable) and isinstance(X_test, PermutedTable):
            X = X_train.concat_rows(X_test)
        else:
            X = torch.cat([X_train, X_test.to(X_train.dtype)], 1)
        nt_dev = None if n_train_per_task is None else n_train_per_task.to(device=X.device, dtype=torch.long)
        ind_mask = None if nt_dev is None else (torch.arange(n, device=X.device)[None] < nt_dev[:, None])
        rows = self._one_pass_rows_mne(X, stats, n, y_slots, (None, None), cat_dev, cat_mc, catg,
                                       slots, n_classes, y_train, None, cat_perm, stride,
                                       n_train_per_task=nt_dev)
        if rows is None:
            cells = self.cells(X, stats, catg=catg, stride=stride)
            if catg is not None:
                X_cat = X.materialize() if isinstance(X, PermutedTable) else X
                cells = self._apply_combined_cat(cells, X_cat, y_train, None, slots, n_classes, n, cat_dev,
                                                 torch.Generator().manual_seed(0), cat_perm, stride, cat_mc=cat_mc,
                                                 n_train_per_task=nt_dev)
            col = self.col.context_query(cells, n, y_slots, ind_mask=ind_mask)
            if self.cfg.row_refine:
                col = self.col_refine.context_query(self.refine(col), n, y_slots, ind_mask=ind_mask)
            rows = self.row(col)
        h_train, h_test = self.icl.context_query(rows, n, y_slots, anchor_seed=anchor_seed, anchor_k=anchor_k,
                                                 n_train_per_task=nt_dev)
        dec_k = self.decoder.keys(h_train)
        logits = self.decoder(dec_k, y_train, h_test, n_classes, key_mask=ind_mask, n_keys=nt_dev)
        return (logits, dec_k) if return_dec_k else logits

    def encode_predict_quantiles(self, X_train, y_train, X_test, cat=None, cat_perm=None, stride=None, stats=None,
                                 normalized=False, sort=True, anchor_seed=None, anchor_k=None):
        """predict_quantiles(encode(X_train, y_train, regression=True, ...), X_test) without chunking, in one
        pass (inference, no feature padding), as encode_predict_logits: (B, M, 999) float64 quantiles in the
        units of y_train, the same function up to float rounding. With normalized=True returns (q_norm_fp32,
        mean_fp64, scale_fp64)."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("encode_predict_quantiles is for inference")
        if self.reg is None:
            raise ValueError("regression needs a model with Config head='quantiles'")
        n = y_train.shape[1]
        z, mean, scale = normalize_targets(y_train)
        zc = z[..., None]
        labels = (self.reg.col_label(zc), None if self.reg.refine_label is None else self.reg.refine_label(zc))
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        stride = self._stride(stride)
        catg = None
        cat_dev = None
        cat_mc = 0
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X_train.device).bool()
            cat_mc = int(cat_dev.sum(1).max()) if cat_dev.numel() else 0
            if cat_mc > 0:
                catg = self.cells.group_mask(cat_dev, None, stride)
        if isinstance(X_train, PermutedTable) and isinstance(X_test, PermutedTable):
            X = X_train.concat_rows(X_test)
        else:
            X = torch.cat([X_train, X_test.to(X_train.dtype)], 1)
        rows = self._one_pass_rows_mne(X, stats, n, None, labels, cat_dev, cat_mc, catg,
                                       None, 1, None, z, cat_perm, stride)
        if rows is None:
            cells = self.cells(X, stats, catg=catg, stride=stride)
            if catg is not None:
                X_cat = X.materialize() if isinstance(X, PermutedTable) else X
                cells = self._apply_combined_cat(cells, X_cat, None, None, None, 1, n, cat_dev,
                                                 torch.Generator().manual_seed(0), cat_perm, stride, z=z, cat_mc=cat_mc)
            col = self.col.context_query(cells, n, None, labels[0])
            if self.cfg.row_refine:
                col = self.col_refine.context_query(self.refine(col), n, None, labels[1])
            rows = self.row(col)
        h_train, h_test = self.icl.context_query(rows + self.reg.task.to(rows.dtype), n, None, self.reg.icl_label(zc),
                                                 y_order=z, anchor_seed=anchor_seed, anchor_k=anchor_k)
        dec_k = self.decoder.keys(h_train, keep_fp32=not fuse_enabled("halfdec"))
        mu_d, sd_d = self.decoder.moments(dec_k, z, h_test)
        # quantile head in float32 even under fp16 autocast, as predict_quantiles
        with torch.autocast(h_test.device.type, enabled=False):
            q = self.reg.head(h_test.float(), mu_d, sd_d, sort=sort)
        if normalized:
            return q, mean, scale
        return mean[:, None, None] + scale[:, None, None] * q.double()

    def predict_quantiles(self, ctx, X_test, chunk_cells=None, normalized=False, sort=True):
        """Quantiles (B, M, 999) at levels 0.001..0.999 for the test rows of a regression context: float32 in
        the units of the normalized targets with normalized=True, else float64 in the original units."""
        if not ctx.extra.get("regression"):
            raise ValueError("a classification context: use predict_logits")
        return self.quantiles_from_rows(ctx, self._query_rows(ctx, X_test, chunk_cells), normalized, sort)

    def quantiles_from_rows(self, ctx, rows, normalized=False, sort=True):
        """predict_quantiles from the row representations (B, M, D) of the query rows (the ICL and decoder only)."""
        h = self.icl.query(rows + self.reg.task.to(rows.dtype), ctx.icl_kv)
        mu_d, sd_d = self.decoder.moments(ctx.dec_k, ctx.y, h)
        # quantile head in float32 even under fp16 autocast (small, range-sensitive)
        with torch.autocast(h.device.type, enabled=False):
            q = self.reg.head(h.float(), mu_d, sd_d, sort=sort)
        if normalized:
            return q
        return ctx.extra["mean"][:, None, None] + ctx.extra["scale"][:, None, None] * q.double()

    def _apply_combined_cat(self, cells, X, y_train, d, slots, n_classes, n, cat, gen, cat_perm, stride,
                            *, z=None, cat_mc=None, n_train_per_task=None):
        """Sync-free compact categorical adapter path for one-pass training."""
        if cat is None or not self.cfg.cat_adapter:
            return cells
        cat_dev = cat.to(X.device).bool()
        if d is not None and cat_mc is None:
            cat_dev = cat_dev & (torch.arange(cat_dev.shape[1], device=cat_dev.device)[None] < d.to(cat_dev.device)[:, None])
        if cat_mc is None and not bool(cat_dev.any()):
            return cells
        if z is not None:
            with torch.no_grad():
                feats, cols, valid = combined_stats(X, z[..., None], cat_dev, 1, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            labels = self.reg.col_label.weight.T[None].expand(X.shape[0], -1, -1)
        else:
            with torch.no_grad():
                feats, cols, valid = combined_stats(X, y_train, cat_dev, n_classes, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            labels = self.col.y_emb.weight[slots[:, :n_classes]]
        if feats is None:
            return cells
        emb = self.cat_stats(feats, labels).to(cells.dtype) * valid[:, None, :, None]
        tok = cols if stride == 1 else cols // stride
        B, N, _, E = cells.shape
        return cells.scatter_add(2, tok[:, None, :, None].expand(B, N, cols.shape[1], E), emb)

    def _ckpt_thresholds(self):
        """(t_cell, t_refine, t_icl) thresholds for grad_checkpoint='auto' (calibrated for 32 GB GPUs)."""
        cfg = self.cfg
        t_cell = cfg.ckpt_cells_threshold if cfg.ckpt_cells_threshold > 0 else int(384_000 * 64 // cfg.col_dim)
        t_refine = cfg.ckpt_refine_threshold if cfg.ckpt_refine_threshold > 0 else 2 * t_cell
        if cfg.ckpt_icl_rows_threshold > 0:
            t_icl = cfg.ckpt_icl_rows_threshold
        else:
            t_icl = 16_384 if cfg.icl_mode == "dense" else 80_000
        return t_cell, t_refine, t_icl

    def _ckpt_plan(self, B, N, m_tok):
        """Return (ckpt_cell_stages, ckpt_refine, ckpt_icl) for a training microbatch (B, N, m_tok)."""
        if not (self.training and torch.is_grad_enabled()):
            return False, False, False
        mode = self.cfg.grad_checkpoint
        if mode == "stage":
            return True, True, True
        if mode == "stage_cell":
            return True, True, False
        if mode == "auto":
            t_cell, t_refine, t_icl = self._ckpt_thresholds()
            # Include a per-row activation surcharge (+16 effective cols) so tall narrow tables
            # (e.g. 60k x 3) never stack uncheckpointed cell stages on top of large uncheckpointed ICL.
            n_cells = B * N * (m_tok + 16)
            ckpt_cell = n_cells > t_cell
            ckpt_refine = n_cells > t_refine
            ckpt_icl = (B * N > t_icl) or (self.cfg.icl_mode == "dense" and N > t_icl)
            return ckpt_cell, ckpt_refine, ckpt_icl
        return False, False, False

    def _stage_row_chunks(self, fn, x, *args):
        """Stage-level checkpointing along the row axis (row-independent stages: cells, refine, row)."""
        from torch.utils.checkpoint import checkpoint
        B, N, M = x.shape[:3]
        step = min(max(1, self.cfg.train_chunk_cells // max(1, B * M)), max(1, SDPA_MAX_BATCH // max(1, B)))
        if N <= step:
            return checkpoint(fn, x, *args, use_reentrant=False, preserve_rng_state=False)
        return torch.cat([checkpoint(fn, x[:, i : i + step], *args, use_reentrant=False, preserve_rng_state=False)
                          for i in range(0, N, step)], dim=1)

    def _stage_col_chunks(self, stage, cells, n, y_slots, label=None):
        """Stage-level checkpointing along the column axis (column-independent ColumnStage)."""
        from torch.utils.checkpoint import checkpoint
        B, N, M = cells.shape[:3]
        step = max(1, self.cfg.train_chunk_cells // max(1, B * N))
        def _run(c, lbl):
            return stage.context_query(c, n, y_slots, lbl)
        if M <= step:
            return checkpoint(_run, cells, label, use_reentrant=False, preserve_rng_state=False)
        # Split evenly across n_chunks so we avoid tiny 1-column tail chunks (better occupancy & no Bm==1 guard).
        n_chunks = (M + step - 1) // step
        step = (M + n_chunks - 1) // n_chunks
        return torch.cat([checkpoint(_run, cells[:, :, j : j + step], label, use_reentrant=False,
                                     preserve_rng_state=False)
                          for j in range(0, M, step)], dim=2)

    def _train_embed_cells(self, X, stats, d, catg, stride, *, ckpt_cell=None):
        B, N, M = X.shape
        m_tok = -(-M // stride)
        if ckpt_cell is None:
            ckpt_cell = self._ckpt_plan(B, N, m_tok)[0]
        if ckpt_cell and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            step = max(1, self.cfg.train_chunk_cells // max(1, B * m_tok))
            def _embed_chunk(xi):
                return self.cells(xi, stats, d, catg=catg, stride=stride)
            if N <= step:
                return checkpoint(_embed_chunk, X, use_reentrant=False, preserve_rng_state=False)
            return torch.cat([checkpoint(_embed_chunk, X[:, i : i + step], use_reentrant=False,
                                         preserve_rng_state=False)
                              for i in range(0, N, step)], dim=1)
        return self.cells(X, stats, d, catg=catg, stride=stride)

    def _train_trunk_logits(self, cells, n, y_slots, y_train, dt, has_padding, n_classes, *, anchor_k=None):
        B, N, m_tok = cells.shape[:3]
        ckpt_cell, ckpt_refine, ckpt_icl = self._ckpt_plan(B, N, m_tok)
        if ckpt_cell:
            col = self._stage_col_chunks(self.col, cells, n, y_slots)
            if self.cfg.row_refine:
                if ckpt_refine:
                    col = self._stage_row_chunks(lambda c: self.refine(c, dt, has_padding), col)
                else:
                    col = self.refine(col, dt, has_padding)
                col = self._stage_col_chunks(self.col_refine, col, n, y_slots)
            rows = self._stage_row_chunks(lambda c: self.row(c, dt, has_padding), col)
        else:
            col = self.col.context_query(cells, n, y_slots)
            if self.cfg.row_refine:
                col = self.col_refine.context_query(self.refine(col, dt, has_padding), n, y_slots)
            rows = self.row(col, dt, has_padding)
        h_train, h_test = self.icl.context_query(rows, n, y_slots, ckpt_icl=ckpt_icl, anchor_k=anchor_k)
        # Keep decoder compile independent of n_classes (2..10) and input slice strides (B==1 y[:, :n]).
        y_dec = y_train.clone(memory_format=torch.contiguous_format) if self.training else y_train
        logits = self.decoder(self.decoder.keys(h_train.contiguous()), y_dec,
                              h_test.contiguous(), self.cfg.label_slots)
        return logits[..., :n_classes]

    def _train_trunk_quantiles(self, cells, n, z, zc, dt, has_padding, *, anchor_k=None):
        B, N, m_tok = cells.shape[:3]
        ckpt_cell, ckpt_refine, ckpt_icl = self._ckpt_plan(B, N, m_tok)
        lbl0 = self.reg.col_label(zc)
        if ckpt_cell:
            col = self._stage_col_chunks(self.col, cells, n, None, lbl0)
            if self.cfg.row_refine:
                lbl1 = self.reg.refine_label(zc)
                if ckpt_refine:
                    col = self._stage_row_chunks(lambda c: self.refine(c, dt, has_padding), col)
                else:
                    col = self.refine(col, dt, has_padding)
                col = self._stage_col_chunks(self.col_refine, col, n, None, lbl1)
            rows = self._stage_row_chunks(lambda c: self.row(c, dt, has_padding), col) + self.reg.task.to(col.dtype)
        else:
            col = self.col.context_query(cells, n, None, lbl0)
            if self.cfg.row_refine:
                lbl1 = self.reg.refine_label(zc)
                col = self.col_refine.context_query(self.refine(col, dt, has_padding), n, None, lbl1)
            rows = self.row(col, dt, has_padding) + self.reg.task.to(col.dtype)
        h_train, h_test = self.icl.context_query(rows, n, None, self.reg.icl_label(zc), y_order=z,
                                                 ckpt_icl=ckpt_icl, anchor_k=anchor_k)
        dec_k = self.decoder.keys(h_train.contiguous(), keep_fp32=not fuse_enabled("halfdec"))
        mu_d, sd_d = self.decoder.moments(dec_k, z.contiguous(), h_test.contiguous())
        with torch.autocast(h_test.device.type, enabled=False):
            return self.reg.head(h_test.float(), mu_d, sd_d, sort=True)

    def forward_train_logits(self, X, y_train, d=None, slots=None, n_classes=None, has_padding=None, cat=None,
                             cat_perm=None, stride=None, cat_mc=None, anchor_k=None):
        """Training one-pass forward for classification: shares cell/col/refine/row/ICL launches across train
        and test rows, uses sync-free compact categorical statistics, and is mathematically equivalent to
        predict_logits(encode(X[:, :n_train], ...), X[:, n_train:])."""
        B, n = y_train.shape
        stride = self._stride(stride)
        n_classes = int(y_train.max()) + 1 if n_classes is None else n_classes
        if n_classes > self.cfg.label_slots:
            raise ValueError(f"{n_classes} classes, the model supports {self.cfg.label_slots}")
        if slots is None:
            slots = torch.arange(self.cfg.label_slots, device=X.device).expand(B, -1)
        y_slots = torch.gather(slots, 1, y_train)
        stats = self.cells.stats(X[:, :n])
        gen = None if self.training else torch.Generator().manual_seed(0)
        catg = None
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X.device).bool()
            if d is not None and cat_mc is None:
                cat_dev = cat_dev & (torch.arange(cat_dev.shape[1], device=cat_dev.device)[None] < d.to(cat_dev.device)[:, None])
            if cat_mc is not None or bool(cat_dev.any()):
                catg = self.cells.group_mask(cat_dev, d, stride)
        dt = token_count(d, stride)
        cells = self._train_embed_cells(X, stats, d, catg, stride)
        if catg is not None:
            cells = self._apply_combined_cat(cells, X, y_train, d, slots, n_classes, n, cat_dev, gen, cat_perm,
                                             stride, cat_mc=cat_mc)
        return self._train_trunk_logits(cells, n, y_slots, y_train, dt, has_padding, n_classes, anchor_k=anchor_k)

    def forward_train_quantiles(self, X, y_train, d=None, has_padding=None, cat=None, cat_perm=None, stride=None,
                                cat_mc=None, validate_targets=True, anchor_k=None):
        """Training one-pass forward for regression: returns (q_norm_fp32, mean_fp64, scale_fp64)."""
        if self.reg is None:
            raise ValueError("regression needs a model with Config head='quantiles'")
        n = y_train.shape[1]
        stride = self._stride(stride)
        z, mean, scale = normalize_targets(y_train, validate=validate_targets)
        zc = z[..., None]
        stats = self.cells.stats(X[:, :n])
        gen = None if self.training else torch.Generator().manual_seed(0)
        catg = None
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X.device).bool()
            if d is not None and cat_mc is None:
                cat_dev = cat_dev & (torch.arange(cat_dev.shape[1], device=cat_dev.device)[None] < d.to(cat_dev.device)[:, None])
            if cat_mc is not None or bool(cat_dev.any()):
                catg = self.cells.group_mask(cat_dev, d, stride)
        dt = token_count(d, stride)
        cells = self._train_embed_cells(X, stats, d, catg, stride)
        if catg is not None:
            cells = self._apply_combined_cat(cells, X, None, d, None, 1, n, cat_dev, gen, cat_perm, stride,
                                             z=z, cat_mc=cat_mc)
        q = self._train_trunk_quantiles(cells, n, z, zc, dt, has_padding, anchor_k=anchor_k)
        return q, mean, scale

    def forward(self, X, y_train, d=None, slots=None, n_classes=None, has_padding=None, cat=None, stride=None):
        n_train = y_train.shape[1]
        ctx = self.encode(X[:, :n_train], y_train, d, slots, n_classes, has_padding, cat=cat, stride=stride)
        return self.predict_logits(ctx, X[:, n_train:])
