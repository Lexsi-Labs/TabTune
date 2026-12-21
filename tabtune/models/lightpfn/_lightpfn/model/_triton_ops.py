"""Optional CUDA Triton inference kernels for LightPFN (zero extra package dependencies).

Triton is bundled with PyTorch on Linux CUDA; on CPU, Windows, macOS, ROCm, or environments without
Triton, HAS_TRITON is False and every caller falls back transparently to identical PyTorch eager ops.
All kernels use static block configs per (E, H) so compilation happens once per process with zero
per-shape autotune overhead on small/medium tables.
"""

from __future__ import annotations

import math
import os
import warnings
import weakref

import torch
import torch.nn.functional as F

from .layers import fuse_enabled, sdpa

HAS_TRITON = False
triton = None
tl = None
_erf = None
_tanh = None
_BROKEN_KERNELS: set[str] = set()
_DEV_CAPS_CACHE: dict[int, tuple[tuple[int, int], int]] = {}
_OOM_TYPES = tuple(
    t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
    if t is not None
)

IS_HIP = torch.version.hip is not None


def _rocm_triton_allowed() -> bool:
    return os.environ.get("LIGHTPFN_TRITON_ROCM", "0") == "1"


# TabTune: Triton is imported on first use (triton_enabled()), not when this module is imported, so that
# importing TabTune never imports Triton or initialises CUDA kernels. The CPU path never loads it.
_TRITON_LOADED = False


def _load_triton() -> bool:
    """Import Triton and define the kernels once, on a CUDA/ROCm machine; returns HAS_TRITON."""
    global HAS_TRITON, triton, tl, _erf, _tanh, _TRITON_LOADED
    if _TRITON_LOADED:
        return HAS_TRITON
    _TRITON_LOADED = True
    if not (torch.cuda.is_available() and (not IS_HIP or _rocm_triton_allowed())):
        return HAS_TRITON
    try:
        import triton as _triton
        import triton.language as _tl

        if IS_HIP and hasattr(_tl, "extra") and hasattr(_tl.extra, "hip") and hasattr(_tl.extra.hip, "libdevice"):
            _erf = _tl.extra.hip.libdevice.erf
            _tanh = _tl.extra.hip.libdevice.tanh
        elif hasattr(_tl, "extra") and hasattr(_tl.extra, "cuda") and hasattr(_tl.extra.cuda, "libdevice"):
            _erf = _tl.extra.cuda.libdevice.erf
            _tanh = _tl.extra.cuda.libdevice.tanh
        elif hasattr(_tl, "math") and hasattr(_tl.math, "erf") and hasattr(_tl.math, "tanh"):
            _erf = _tl.math.erf
            _tanh = _tl.math.tanh
        if _erf is not None and _tanh is not None:
            triton = _triton
            tl = _tl
            HAS_TRITON = True
    except Exception:
        HAS_TRITON = False
    if HAS_TRITON:
        try:
            _define_kernels()
        except Exception:
            HAS_TRITON = False
    return HAS_TRITON


def triton_enabled(name: str | None = None) -> bool:
    """Runtime guard for optional Triton inference kernels."""
    if not fuse_enabled("triton") or not (HAS_TRITON or _load_triton()):
        return False
    return True if name is None else fuse_enabled(name)


def triton_min_cells() -> int:
    """Minimum B * N * m cells to dispatch cell/col/row Triton kernels (avoids cold JIT on tiny tables)."""
    env = os.environ.get("LIGHTPFN_TRITON_MIN_CELLS")
    return 131_072 if env is None else int(env)


def triton_min_icl_tokens() -> int:
    """Minimum B * L tokens to dispatch ICL Triton kernels (avoids cold JIT on tiny tables)."""
    env = os.environ.get("LIGHTPFN_TRITON_MIN_ICL_TOKENS")
    return 4096 if env is None else int(env)


def is_broken(name: str) -> bool:
    """True if Triton kernel `name` previously failed to compile/launch and fell back to PyTorch."""
    return name in _BROKEN_KERNELS


def any_broken(*names: str) -> bool:
    """True if any of the listed Triton kernels has fallen back to PyTorch."""
    return bool(_BROKEN_KERNELS) and any(n in _BROKEN_KERNELS for n in names)


def reset_broken() -> None:
    """Clear broken-kernel state (for tests)."""
    _BROKEN_KERNELS.clear()


def _is_oom(exc: BaseException) -> bool:
    if _OOM_TYPES and isinstance(exc, _OOM_TYPES):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _mark_broken(name: str, exc: BaseException) -> None:
    if name not in _BROKEN_KERNELS:
        _BROKEN_KERNELS.add(name)
        warnings.warn(
            f"LightPFN Triton kernel '{name}' failed ({type(exc).__name__}: {exc}); "
            "disabling it and falling back to PyTorch.",
            RuntimeWarning,
            stacklevel=3,
        )


def _device_caps(device: torch.device) -> tuple[tuple[int, int], int]:
    """Return cached ((major, minor), max_shared_mem_per_block_bytes) for a CUDA device."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hit = _DEV_CAPS_CACHE.get(idx)
    if hit is not None:
        return hit
    props = torch.cuda.get_device_properties(idx)
    cc = (int(props.major), int(props.minor))
    smem = int(getattr(props, "shared_memory_per_block_optin", 0)
               or getattr(props, "shared_memory_per_block", 49152))
    cap = (cc, smem)
    _DEV_CAPS_CACHE[idx] = cap
    return cap


def _cap_stages(device: torch.device, stages: int) -> int:
    """Clamp Triton num_stages on pre-Ampere or <96 KiB shared-memory GPUs (e.g. T4 = 64 KiB)."""
    if stages <= 1:
        return 1
    cc, smem = _device_caps(device)
    if cc < (8, 0) or smem < (96 << 10):
        return 1
    return stages


# Identity-keyed caches with weakref.finalize eviction: avoids Tensor.__eq__ in WeakKeyDictionary,
# automatically frees entries when parameters are GC'd, and stays invisible to deepcopy/pickle.
_WT_CACHE: dict[int, tuple] = {}
_EMBED_W_CACHE: dict[int, tuple] = {}
_KVQ_W_CACHE: dict[int, tuple] = {}
_QKV_W_CACHE: dict[int, tuple] = {}
_KV_SPLIT_W_CACHE: dict[int, tuple] = {}
_HH_W_CACHE: dict[int, tuple] = {}


def _ver(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else t._version


def _cache_put(cache: dict, anchor: torch.Tensor, key: tuple, value) -> None:
    wid = id(anchor)
    if wid not in cache:
        weakref.finalize(anchor, cache.pop, wid, None)
    cache[wid] = (key, value)


def cached_wt(weight: torch.Tensor) -> torch.Tensor:
    """Return weight.t().contiguous(), cached per parameter tensor and version."""
    key = (_ver(weight), weight.data_ptr(), weight.device, weight.dtype, weight.shape)
    hit = _WT_CACHE.get(id(weight))
    if hit is not None and hit[0] == key:
        return hit[1]
    with torch.inference_mode(False), torch.no_grad():
        wt = weight.detach().t().contiguous()
    _cache_put(_WT_CACHE, weight, key, wt)
    return wt


def cached_kv_split_wt(kv_weight: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (wk_t, wv_t) each (E, E) contiguous in dtype `dt`, cached per kv weight."""
    key = (_ver(kv_weight), kv_weight.data_ptr(), kv_weight.device, kv_weight.dtype, dt)
    hit = _KV_SPLIT_W_CACHE.get(id(kv_weight))
    if hit is not None and hit[0] == key:
        return hit[1]
    E = kv_weight.shape[1]
    with torch.inference_mode(False), torch.no_grad():
        w = kv_weight.detach()
        if w.dtype != dt:
            w = w.to(dt)
        pack = (w[:E].t().contiguous(), w[E:].t().contiguous())
    _cache_put(_KV_SPLIT_W_CACHE, kv_weight, key, pack)
    return pack


def cached_kvq_weight(ga_kv_weight: torch.Tensor, bc_q_weight: torch.Tensor) -> torch.Tensor:
    """Return torch.cat([ga.attn.kv.weight, bc.attn.q.weight], dim=0).contiguous(), cached."""
    key = (
        _ver(ga_kv_weight), ga_kv_weight.data_ptr(),
        _ver(bc_q_weight), bc_q_weight.data_ptr(),
        ga_kv_weight.device, ga_kv_weight.dtype,
    )
    hit = _KVQ_W_CACHE.get(id(ga_kv_weight))
    if hit is not None and hit[0] == key:
        return hit[1]
    with torch.inference_mode(False), torch.no_grad():
        w = torch.cat([ga_kv_weight.detach(), bc_q_weight.detach()], dim=0).contiguous()
    _cache_put(_KVQ_W_CACHE, ga_kv_weight, key, w)
    return w


def cached_qkv_weight(q_weight: torch.Tensor, kv_weight: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """Return torch.cat([q.weight, kv.weight], dim=0).to(dt).contiguous(), cached."""
    key = (
        _ver(q_weight), q_weight.data_ptr(),
        _ver(kv_weight), kv_weight.data_ptr(),
        q_weight.device, dt,
    )
    hit = _QKV_W_CACHE.get(id(q_weight))
    if hit is not None and hit[0] == key:
        return hit[1]
    with torch.inference_mode(False), torch.no_grad():
        w = torch.cat([q_weight.detach(), kv_weight.detach()], dim=0).to(dt).contiguous()
    _cache_put(_QKV_W_CACHE, q_weight, key, w)
    return w


def cached_hedgehog_weights(attn_mod) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pre-scaled (w_eff, feat_b) in fp32 contiguous for HedgehogAttention."""
    fw, fb, lt = attn_mod.feat_w, attn_mod.feat_b, attn_mod.log_temp
    key = (_ver(fw), fw.data_ptr(), _ver(fb), fb.data_ptr(), _ver(lt), lt.data_ptr(), fw.device)
    hit = _HH_W_CACHE.get(id(fw))
    if hit is not None and hit[0] == key:
        return hit[1]
    with torch.inference_mode(False), torch.no_grad():
        w_eff = (fw.detach().float() * F.softplus(lt.detach().float())).contiguous()
        b_f32 = fb.detach().float().contiguous()
    pack = (w_eff, b_f32)
    _cache_put(_HH_W_CACHE, fw, key, pack)
    return pack


def cached_embed_weights(cells_mod, dtype: torch.dtype):
    """Pre-packed (w_sin, w_cos, w_m0, w_m1, freq, cw_sin, cw_cos, cat_freq) for fused CellEmbedder."""
    fw = cells_mod.fourier.weight
    mw = cells_mod.meta.weight
    fq = cells_mod.freq
    has_cat = hasattr(cells_mod, "cat_fourier")
    cfw = cells_mod.cat_fourier.weight if has_cat else None
    cfq = cells_mod.cat_freq if has_cat else None
    key = (
        _ver(fw), fw.data_ptr(), _ver(mw), mw.data_ptr(), _ver(fq), fq.data_ptr(),
        (_ver(cfw), cfw.data_ptr(), _ver(cfq), cfq.data_ptr()) if has_cat else None,
        fw.device, dtype,
    )
    hit = _EMBED_W_CACHE.get(id(fw))
    if hit is not None and hit[0] == key:
        return hit[1]
    with torch.inference_mode(False), torch.no_grad():
        wf = fw.detach().to(dtype).t().contiguous()  # (32, E)
        wm = mw.detach().to(dtype).t().contiguous()  # (30, E)
        E = wf.shape[1]
        w_sin = wf[:16].contiguous()
        w_cos = wf[16:32].contiguous()
        # Original meta order: [z0,z1,z2 (0:3), nan0,nan1,nan2 (3:6), sin_r (6:18), cos_r (18:30)]
        w_m0 = torch.cat([wm[6:18], wm[0:4]], dim=0).contiguous()
        w_m1 = torch.cat([wm[18:30], wm[4:6], torch.zeros((2, E), device=wm.device, dtype=dtype)], dim=0).contiguous()
        freq = fq.detach().float().contiguous()
        if has_cat:
            cwf = cfw.detach().to(dtype).t().contiguous()
            cw_sin = cwf[:16].contiguous()
            cw_cos = cwf[16:32].contiguous()
            cat_freq = cfq.detach().float().contiguous()
        else:
            cw_sin = cw_cos = cat_freq = None
    pack = (w_sin, w_cos, w_m0, w_m1, freq, cw_sin, cw_cos, cat_freq)
    _cache_put(_EMBED_W_CACHE, fw, key, pack)
    return pack


def _define_kernels():  # TabTune: was `if HAS_TRITON:` at import time; called by _load_triton()
    # -----------------------------------------------------------------------
    # 1. Fused MLP (E -> H -> E) + residual add + optional FoldedRMSNorm
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("M",))
    def _mlp_res_rmsnorm_kernel(
        NX_ptr, X_ptr, W1_ptr, W2_ptr, XOUT_ptr, NXOUT_ptr,
        M, eps,
        E: tl.constexpr, H: tl.constexpr,
        DO_NORM: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_e = tl.arange(0, E)
        offs_h = tl.arange(0, H)

        nx = tl.load(NX_ptr + offs_m[:, None] * E + offs_e[None, :], mask=mask_m[:, None], other=0.0)
        dt = nx.dtype
        w1 = tl.load(W1_ptr + offs_e[:, None] * H + offs_h[None, :])
        h = tl.dot(nx, w1, out_dtype=tl.float32)
        h = 0.5 * h * (1.0 + _erf(h * 0.7071067811865475))
        w2 = tl.load(W2_ptr + offs_h[:, None] * E + offs_e[None, :])
        delta = tl.dot(h.to(dt), w2, out_dtype=tl.float32).to(dt)

        x = tl.load(X_ptr + offs_m[:, None] * E + offs_e[None, :], mask=mask_m[:, None], other=0.0)
        x_new = (x.to(tl.float32) + delta.to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + offs_m[:, None] * E + offs_e[None, :], x_new, mask=mask_m[:, None])

        if DO_NORM:
            xf = x_new.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
            tl.store(NXOUT_ptr + offs_m[:, None] * E + offs_e[None, :], (xf * rstd[:, None]).to(dt), mask=mask_m[:, None])

    @triton.jit(do_not_specialize=("N",))
    def _mlp_res_rmsnorm_3d_kernel(
        NX_ptr, X_ptr, W1_ptr, W2_ptr, XOUT_ptr, NXOUT_ptr,
        N, eps,
        nx_sb, nx_sn, x_sb, x_sn, xout_sb, xout_sn, nxout_sb, nxout_sn,
        E: tl.constexpr, H: tl.constexpr,
        DO_NORM: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Strided 3D (B, N, E) variant supporting non-contiguous row slices of (m, n_total, E) in place."""
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        offs_h = tl.arange(0, H)

        nx = tl.load(NX_ptr + b * nx_sb + offs_n[:, None] * nx_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        dt = nx.dtype
        w1 = tl.load(W1_ptr + offs_e[:, None] * H + offs_h[None, :])
        h = tl.dot(nx, w1, out_dtype=tl.float32)
        h = 0.5 * h * (1.0 + _erf(h * 0.7071067811865475))
        w2 = tl.load(W2_ptr + offs_h[:, None] * E + offs_e[None, :])
        delta = tl.dot(h.to(dt), w2, out_dtype=tl.float32).to(dt)

        x = tl.load(X_ptr + b * x_sb + offs_n[:, None] * x_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        x_new = (x.to(tl.float32) + delta.to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + b * xout_sb + offs_n[:, None] * xout_sn + offs_e[None, :], x_new, mask=mask_n[:, None])

        if DO_NORM:
            xf = x_new.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
            tl.store(NXOUT_ptr + b * nxout_sb + offs_n[:, None] * nxout_sn + offs_e[None, :],
                     (xf * rstd[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 2. Fused Linear (E -> E) + residual add + FoldedRMSNorm (attn.out)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("M",))
    def _out_res_rmsnorm_kernel(
        O_ptr, X_ptr, W_ptr, XOUT_ptr, NXOUT_ptr,
        M, eps,
        E: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_e = tl.arange(0, E)

        o = tl.load(O_ptr + offs_m[:, None] * E + offs_e[None, :], mask=mask_m[:, None], other=0.0)
        dt = o.dtype
        w = tl.load(W_ptr + offs_e[:, None] * E + offs_e[None, :])
        delta = tl.dot(o, w, out_dtype=tl.float32).to(dt)

        x = tl.load(X_ptr + offs_m[:, None] * E + offs_e[None, :], mask=mask_m[:, None], other=0.0)
        x_new = (x.to(tl.float32) + delta.to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + offs_m[:, None] * E + offs_e[None, :], x_new, mask=mask_m[:, None])

        xf = x_new.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
        tl.store(NXOUT_ptr + offs_m[:, None] * E + offs_e[None, :], (xf * rstd[:, None]).to(dt), mask=mask_m[:, None])

    # -----------------------------------------------------------------------
    # 3. Fused Q-proj + split & KV-proj + split: (Bm, N, E) -> (Bm, H, N, D)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N",))
    def _qproj_split_kernel(
        NX_ptr, W_ptr, Q_ptr,
        N, nx_sb, nx_sn,
        H: tl.constexpr, D: tl.constexpr, E: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)

        nx = tl.load(NX_ptr + b * nx_sb + offs_n[:, None] * nx_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        dt = nx.dtype
        w = tl.load(W_ptr + offs_e[:, None] * E + offs_e[None, :])
        q = tl.dot(nx, w, out_dtype=tl.float32).to(dt)
        offs_h = offs_e // D
        offs_d = offs_e % D
        q_ptrs = Q_ptr + b * H * N * D + offs_h[None, :].to(tl.int64) * N * D + offs_n[:, None] * D + offs_d[None, :]
        tl.store(q_ptrs, q, mask=mask_n[:, None])

    @triton.jit(do_not_specialize=("N",))
    def _kvproj_split_kernel(
        NX_ptr, WK_ptr, WV_ptr, K_ptr, V_ptr,
        N, nx_sb, nx_sn,
        H: tl.constexpr, D: tl.constexpr, E: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        offs_h = offs_e // D
        offs_d = offs_e % D

        nx = tl.load(NX_ptr + b * nx_sb + offs_n[:, None] * nx_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        dt = nx.dtype
        wk = tl.load(WK_ptr + offs_e[:, None] * E + offs_e[None, :])
        wv = tl.load(WV_ptr + offs_e[:, None] * E + offs_e[None, :])
        k = tl.dot(nx, wk, out_dtype=tl.float32).to(dt)
        v = tl.dot(nx, wv, out_dtype=tl.float32).to(dt)
        dst = b * H * N * D + offs_h[None, :].to(tl.int64) * N * D + offs_n[:, None] * D + offs_d[None, :]
        tl.store(K_ptr + dst, k, mask=mask_n[:, None])
        tl.store(V_ptr + dst, v, mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 4. Fused 4D SDPA out (Bm, H, N, D) -> out_proj + res add + RMSNorm -> (Bm, N, E)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N",))
    def _out4d_res_rmsnorm_kernel(
        O_ptr, X_ptr, W_ptr, XOUT_ptr, NXOUT_ptr,
        N, eps, x_sb, x_sn, xout_sb, xout_sn, nxout_sb, nxout_sn,
        H: tl.constexpr, D: tl.constexpr, E: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        offs_h = offs_e // D
        offs_d = offs_e % D

        o_ptrs = O_ptr + b * H * N * D + offs_h[None, :].to(tl.int64) * N * D + offs_n[:, None] * D + offs_d[None, :]
        o = tl.load(o_ptrs, mask=mask_n[:, None], other=0.0)
        dt = o.dtype
        w = tl.load(W_ptr + offs_e[:, None] * E + offs_e[None, :])
        delta = tl.dot(o, w, out_dtype=tl.float32).to(dt)

        x = tl.load(X_ptr + b * x_sb + offs_n[:, None] * x_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        x_new = (x.to(tl.float32) + delta.to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + b * xout_sb + offs_n[:, None] * xout_sn + offs_e[None, :], x_new, mask=mask_n[:, None])

        xf = x_new.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
        tl.store(NXOUT_ptr + b * nxout_sb + offs_n[:, None] * nxout_sn + offs_e[None, :],
                 (xf * rstd[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 4b. Fused ColumnStage Attention + Out + Res + RMSNorm (ZERO q_buf / o4!)
    #     Handles Lk in (16, 32, 64), H=4, D in (16, 32), E in (64, 128).
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N",))
    def _col_attn_out_res_rmsnorm_kernel(
        X_ptr, NX_ptr, KH_ptr, VH_ptr, WQ_ptr, WO_ptr, XOUT_ptr, NXOUT_ptr,
        N, eps1, scale,
        x_sb, x_sn, nx_sb, nx_sn, xout_sb, xout_sn, nxout_sb, nxout_sn,
        kh_sb, kh_sh, kh_sk, vh_sb, vh_sh, vh_sk,
        H: tl.constexpr, D: tl.constexpr, E: tl.constexpr, LK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        offs_d = tl.arange(0, D)
        offs_k = tl.arange(0, LK)

        nx = tl.load(NX_ptr + b * nx_sb + offs_n[:, None] * nx_sn + offs_e[None, :],
                     mask=mask_n[:, None], other=0.0)
        dt = nx.dtype
        acc_out = tl.zeros((BLOCK_N, E), dtype=tl.float32)
        for h in tl.static_range(H):
            h_off = h * D
            wq_h = tl.load(WQ_ptr + offs_e[:, None] * E + (h_off + offs_d)[None, :])
            q_h = tl.dot(nx, wq_h, out_dtype=tl.float32).to(dt)
            k_t = tl.load(KH_ptr + b * kh_sb + h * kh_sh + offs_k[None, :] * kh_sk + offs_d[:, None])
            s = tl.dot(q_h, k_t, out_dtype=tl.float32) * scale
            mx = tl.max(s, axis=1)
            p = tl.exp(s - mx[:, None])
            p = (p / tl.sum(p, axis=1)[:, None]).to(dt)
            v_h = tl.load(VH_ptr + b * vh_sb + h * vh_sh + offs_k[:, None] * vh_sk + offs_d[None, :])
            o_h = tl.dot(p, v_h, out_dtype=tl.float32).to(dt)
            wo_h = tl.load(WO_ptr + (h_off + offs_d)[:, None] * E + offs_e[None, :])
            acc_out = tl.dot(o_h, wo_h, acc=acc_out, out_dtype=tl.float32)

        x = tl.load(X_ptr + b * x_sb + offs_n[:, None] * x_sn + offs_e[None, :],
                    mask=mask_n[:, None], other=0.0)
        x1 = (x.to(tl.float32) + acc_out.to(dt).to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + b * xout_sb + offs_n[:, None] * xout_sn + offs_e[None, :], x1, mask=mask_n[:, None])
        x1f = x1.to(tl.float32)
        rstd1 = tl.rsqrt(tl.sum(x1f * x1f, axis=1) / E + eps1)
        tl.store(NXOUT_ptr + b * nxout_sb + offs_n[:, None] * nxout_sn + offs_e[None, :],
                 (x1f * rstd1[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 5. Fused Broadcast Attention (Lk = 4) directly on (m, N, stride_q) -> (m, N, E)
    #    Plus fused Bcast + Out + Res + RMSNorm (zero o_buf allocation!).
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("m", "N"))
    def _bcast_attn_k4_kernel(
        Q_ptr, KS_ptr, VS_ptr, COS_ptr, SIN_ptr, OUT_ptr,
        m, N,
        q_stride_m, q_stride_n, q_col_off,
        ks_stride_n, ks_stride_h, ks_stride_k,
        vs_stride_n, vs_stride_h, vs_stride_k,
        out_stride_m, out_stride_n,
        scale,
        D: tl.constexpr,
        APPLY_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        M_TILE: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        pid_m = pid // n_blocks
        pid_n = (pid % n_blocks).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_d = tl.arange(0, D)

        k_base = KS_ptr + offs_n[:, None] * ks_stride_n + h * ks_stride_h + offs_d[None, :]
        v_base = VS_ptr + offs_n[:, None] * vs_stride_n + h * vs_stride_h + offs_d[None, :]
        k0_raw = tl.load(k_base + 0 * ks_stride_k, mask=mask_n[:, None], other=0.0)
        dt = k0_raw.dtype
        k0 = k0_raw.to(tl.float32) * scale
        k1 = tl.load(k_base + 1 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
        k2 = tl.load(k_base + 2 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
        k3 = tl.load(k_base + 3 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale

        v0 = tl.load(v_base + 0 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(v_base + 1 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(v_base + 2 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v3 = tl.load(v_base + 3 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)

        m0 = pid_m * M_TILE
        m1 = tl.minimum(m0 + M_TILE, m)
        q_head_off = q_col_off + h * D
        o_head_off = h * D
        half_d: tl.constexpr = D // 2
        offs_pair = tl.arange(0, half_d)

        for mi in range(m0, m1):
            mi64 = tl.cast(mi, tl.int64)
            q = tl.load(Q_ptr + mi64 * q_stride_m + offs_n[:, None] * q_stride_n + q_head_off + offs_d[None, :],
                        mask=mask_n[:, None], other=0.0).to(tl.float32)
            if APPLY_ROPE:
                c = tl.load(COS_ptr + mi64 * half_d + offs_pair).to(tl.float32)[None, :]
                s = tl.load(SIN_ptr + mi64 * half_d + offs_pair).to(tl.float32)[None, :]
                qe, qo = tl.split(tl.reshape(q, (BLOCK_N, half_d, 2)))
                q = tl.reshape(tl.join(qe * c - qo * s, qe * s + qo * c), (BLOCK_N, D))
            s0 = tl.sum(q * k0, axis=1)
            s1 = tl.sum(q * k1, axis=1)
            s2 = tl.sum(q * k2, axis=1)
            s3 = tl.sum(q * k3, axis=1)
            mx = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
            p0 = tl.exp(s0 - mx)
            p1 = tl.exp(s1 - mx)
            p2 = tl.exp(s2 - mx)
            p3 = tl.exp(s3 - mx)
            inv = 1.0 / (p0 + p1 + p2 + p3)
            p0 *= inv
            p1 *= inv
            p2 *= inv
            p3 *= inv
            o = (p0[:, None] * v0 + p1[:, None] * v1 + p2[:, None] * v2 + p3[:, None] * v3).to(dt)
            tl.store(OUT_ptr + mi64 * out_stride_m + offs_n[:, None] * out_stride_n + o_head_off + offs_d[None, :],
                     o, mask=mask_n[:, None])

    @triton.jit(do_not_specialize=("m", "N"))
    def _bcast_out_res_rmsnorm_k4_kernel(
        Q_ptr, KS_ptr, VS_ptr, COS_ptr, SIN_ptr,
        X_ptr, WO_ptr, XOUT_ptr, NXOUT_ptr,
        m, N,
        q_stride_m, q_stride_n, q_col_off,
        ks_stride_n, ks_stride_h, ks_stride_k,
        vs_stride_n, vs_stride_h, vs_stride_k,
        x_stride_m, x_stride_n, xout_stride_m, xout_stride_n, nx_stride_m, nx_stride_n,
        scale, eps1,
        H: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
        APPLY_ROPE: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        mi = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        offs_d = tl.arange(0, D)
        half_d: tl.constexpr = D // 2
        offs_pair = tl.arange(0, half_d)

        if APPLY_ROPE:
            c_rope = tl.load(COS_ptr + mi * half_d + offs_pair).to(tl.float32)[None, :]
            s_rope = tl.load(SIN_ptr + mi * half_d + offs_pair).to(tl.float32)[None, :]

        acc_out = tl.zeros((BLOCK_N, E), dtype=tl.float32)
        q_row_base = Q_ptr + mi * q_stride_m + offs_n[:, None] * q_stride_n + q_col_off
        x = tl.load(X_ptr + mi * x_stride_m + offs_n[:, None] * x_stride_n + offs_e[None, :],
                    mask=mask_n[:, None], other=0.0)
        dt = x.dtype

        for h in tl.static_range(H):
            h_off = h * D
            k_base = KS_ptr + offs_n[:, None] * ks_stride_n + h * ks_stride_h + offs_d[None, :]
            v_base = VS_ptr + offs_n[:, None] * vs_stride_n + h * vs_stride_h + offs_d[None, :]
            k0 = tl.load(k_base + 0 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
            k1 = tl.load(k_base + 1 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
            k2 = tl.load(k_base + 2 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
            k3 = tl.load(k_base + 3 * ks_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
            q = tl.load(q_row_base + h_off + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            if APPLY_ROPE:
                qe, qo = tl.split(tl.reshape(q, (BLOCK_N, half_d, 2)))
                q = tl.reshape(tl.join(qe * c_rope - qo * s_rope, qe * s_rope + qo * c_rope), (BLOCK_N, D))
            s0 = tl.sum(q * k0, axis=1)
            s1 = tl.sum(q * k1, axis=1)
            s2 = tl.sum(q * k2, axis=1)
            s3 = tl.sum(q * k3, axis=1)
            mx = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
            p0 = tl.exp(s0 - mx)
            p1 = tl.exp(s1 - mx)
            p2 = tl.exp(s2 - mx)
            p3 = tl.exp(s3 - mx)
            inv = 1.0 / (p0 + p1 + p2 + p3)
            p0 *= inv
            p1 *= inv
            p2 *= inv
            p3 *= inv
            v0 = tl.load(v_base + 0 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v1 = tl.load(v_base + 1 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v2 = tl.load(v_base + 2 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v3 = tl.load(v_base + 3 * vs_stride_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
            o_h = (p0[:, None] * v0 + p1[:, None] * v1 + p2[:, None] * v2 + p3[:, None] * v3).to(dt)
            wo_h = tl.load(WO_ptr + (h_off + offs_d)[:, None] * E + offs_e[None, :])
            acc_out = tl.dot(o_h, wo_h, acc=acc_out, out_dtype=tl.float32)

        x1 = (x.to(tl.float32) + acc_out.to(dt).to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + mi * xout_stride_m + offs_n[:, None] * xout_stride_n + offs_e[None, :],
                 x1, mask=mask_n[:, None])
        x1f = x1.to(tl.float32)
        rstd1 = tl.rsqrt(tl.sum(x1f * x1f, axis=1) / E + eps1)
        tl.store(NXOUT_ptr + mi * nx_stride_m + offs_n[:, None] * nx_stride_n + offs_e[None, :],
                 (x1f * rstd1[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 5b. Fused Gather Attention (Lq = 4) directly on (m, N, stride) -> (N, 4, E)
    #     Optional HAS_SELF=True prepends 4 summary K/V tokens (RowStage).
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("m", "N"))
    def _gather_attn_q4_kernel(
        QS_ptr, KS_ptr, VS_ptr, KV_ptr, OUT_ptr,
        m, N,
        qs_sn, qs_sh, qs_sq,
        ks_sn, ks_sh, ks_sk,
        vs_sn, vs_sh, vs_sk,
        kv_sm, kv_sn, k_off, v_off,
        out_sn, out_sq, scale,
        HAS_SELF: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_d = tl.arange(0, D)

        qb = QS_ptr + offs_n[:, None] * qs_sn + h * qs_sh + offs_d[None, :]
        q0_raw = tl.load(qb + 0 * qs_sq, mask=mask_n[:, None], other=0.0)
        dt = q0_raw.dtype
        q0 = q0_raw.to(tl.float32) * scale
        q1 = tl.load(qb + 1 * qs_sq, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
        q2 = tl.load(qb + 2 * qs_sq, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale
        q3 = tl.load(qb + 3 * qs_sq, mask=mask_n[:, None], other=0.0).to(tl.float32) * scale

        m0 = tl.full((BLOCK_N,), -1e30, tl.float32)
        m1 = m0
        m2 = m0
        m3 = m0
        l0 = tl.zeros((BLOCK_N,), tl.float32)
        l1 = l0
        l2 = l0
        l3 = l0
        o0 = tl.zeros((BLOCK_N, D), tl.float32)
        o1 = o0
        o2 = o0
        o3 = o0

        if HAS_SELF:
            ksb = KS_ptr + offs_n[:, None] * ks_sn + h * ks_sh + offs_d[None, :]
            vsb = VS_ptr + offs_n[:, None] * vs_sn + h * vs_sh + offs_d[None, :]
            for ci in tl.static_range(4):
                k = tl.load(ksb + ci * ks_sk, mask=mask_n[:, None], other=0.0).to(tl.float32)
                v = tl.load(vsb + ci * vs_sk, mask=mask_n[:, None], other=0.0).to(tl.float32)
                s0 = tl.sum(q0 * k, axis=1)
                nm = tl.maximum(m0, s0); a = tl.exp(m0 - nm); p = tl.exp(s0 - nm); l0 = l0 * a + p; o0 = o0 * a[:, None] + p[:, None] * v; m0 = nm
                s1 = tl.sum(q1 * k, axis=1)
                nm = tl.maximum(m1, s1); a = tl.exp(m1 - nm); p = tl.exp(s1 - nm); l1 = l1 * a + p; o1 = o1 * a[:, None] + p[:, None] * v; m1 = nm
                s2 = tl.sum(q2 * k, axis=1)
                nm = tl.maximum(m2, s2); a = tl.exp(m2 - nm); p = tl.exp(s2 - nm); l2 = l2 * a + p; o2 = o2 * a[:, None] + p[:, None] * v; m2 = nm
                s3 = tl.sum(q3 * k, axis=1)
                nm = tl.maximum(m3, s3); a = tl.exp(m3 - nm); p = tl.exp(s3 - nm); l3 = l3 * a + p; o3 = o3 * a[:, None] + p[:, None] * v; m3 = nm

        kh_off = k_off + h * D
        vh_off = v_off + h * D
        n_off = offs_n[:, None] * kv_sn + offs_d[None, :]
        for mi in range(0, m):
            rp = KV_ptr + tl.cast(mi, tl.int64) * kv_sm + n_off
            k = tl.load(rp + kh_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(rp + vh_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            s0 = tl.sum(q0 * k, axis=1)
            nm = tl.maximum(m0, s0); a = tl.exp(m0 - nm); p = tl.exp(s0 - nm); l0 = l0 * a + p; o0 = o0 * a[:, None] + p[:, None] * v; m0 = nm
            s1 = tl.sum(q1 * k, axis=1)
            nm = tl.maximum(m1, s1); a = tl.exp(m1 - nm); p = tl.exp(s1 - nm); l1 = l1 * a + p; o1 = o1 * a[:, None] + p[:, None] * v; m1 = nm
            s2 = tl.sum(q2 * k, axis=1)
            nm = tl.maximum(m2, s2); a = tl.exp(m2 - nm); p = tl.exp(s2 - nm); l2 = l2 * a + p; o2 = o2 * a[:, None] + p[:, None] * v; m2 = nm
            s3 = tl.sum(q3 * k, axis=1)
            nm = tl.maximum(m3, s3); a = tl.exp(m3 - nm); p = tl.exp(s3 - nm); l3 = l3 * a + p; o3 = o3 * a[:, None] + p[:, None] * v; m3 = nm

        ob = OUT_ptr + offs_n[:, None] * out_sn + h * D + offs_d[None, :]
        tl.store(ob + 0 * out_sq, (o0 / l0[:, None]).to(dt), mask=mask_n[:, None])
        tl.store(ob + 1 * out_sq, (o1 / l1[:, None]).to(dt), mask=mask_n[:, None])
        tl.store(ob + 2 * out_sq, (o2 / l2[:, None]).to(dt), mask=mask_n[:, None])
        tl.store(ob + 3 * out_sq, (o3 / l3[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 6. Fused Interleaved RoPE(K) + transpose (m, N, stride) -> K, V (N, H, m, D)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("m", "N"))
    def _rope_perm_kv_kernel(
        KVQ_ptr, COS_ptr, SIN_ptr, K_ptr, V_ptr,
        m, N, kvq_stride_m, kvq_stride_n, k_col_off, v_col_off,
        out_stride_n, out_stride_h, out_stride_m,
        D: tl.constexpr, BLOCK_N: tl.constexpr, M_TILE: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        pid_m = pid // n_blocks
        pid_n = (pid % n_blocks).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_d = tl.arange(0, D)
        half_d: tl.constexpr = D // 2
        offs_pair = tl.arange(0, half_d)
        m0 = pid_m * M_TILE
        m1 = tl.minimum(m0 + M_TILE, m)
        for mi in range(m0, m1):
            mi64 = tl.cast(mi, tl.int64)
            c = tl.load(COS_ptr + mi64 * half_d + offs_pair).to(tl.float32)[None, :]
            s = tl.load(SIN_ptr + mi64 * half_d + offs_pair).to(tl.float32)[None, :]
            base = KVQ_ptr + mi64 * kvq_stride_m + offs_n[:, None] * kvq_stride_n
            k_raw_t = tl.load(base + k_col_off + h * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            dt = k_raw_t.dtype
            v_raw = tl.load(base + v_col_off + h * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            ke, ko = tl.split(tl.reshape(k_raw_t.to(tl.float32), (BLOCK_N, half_d, 2)))
            k_rot = tl.reshape(tl.join(ke * c - ko * s, ke * s + ko * c), (BLOCK_N, D)).to(dt)
            dst = offs_n[:, None] * out_stride_n + h * out_stride_h + mi64 * out_stride_m + offs_d[None, :]
            tl.store(K_ptr + dst, k_rot, mask=mask_n[:, None])
            tl.store(V_ptr + dst, v_raw, mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 7. Fused CellEmbedder -> (T_sub, nr, E) from X + uint16 r_train
    #    Sequential g=0,1,2 Fourier accumulation keeps register spills near zero.
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("B", "nr", "m", "col_start", "T_sub", "x_sb", "x_stride_n", "r_sb", "r_stride_n", "m_sb", "out_sb", "out_sm"))
    def _fused_cell_embed_kernel(
        X_ptr, R_ptr, MEAN_ptr, STD_ptr, PERM_ptr, VIEW_ptr,
        FREQ_ptr,
        W_SIN_ptr, W_COS_ptr, W_M0_ptr, W_M1_ptr,
        LNW_ptr, LNB_ptr, LBL_ptr,
        OUT_ptr, NX_ptr,
        B, nr, m, col_start, T_sub,
        x_sb, x_stride_n, r_sb, r_stride_n, m_sb,
        out_sb, out_sm,
        eps_ln, eps_rms,
        HAS_PERM: tl.constexpr,
        HAS_VIEW: tl.constexpr,
        HAS_LBL: tl.constexpr,
        DO_RMS: tl.constexpr,
        E: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(nr, BLOCK_N)
        pid = tl.program_id(0)
        bm = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        b = bm // T_sub
        j_local = bm % T_sub
        j = col_start + j_local
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < nr
        offs_f = tl.arange(0, 16)
        offs_e = tl.arange(0, E)

        j0 = j
        j1 = (j + 1) % m
        j2 = (j + 3) % m
        if HAS_PERM:
            c0 = tl.load(PERM_ptr + b * m + j0).to(tl.int64)
            c1 = tl.load(PERM_ptr + b * m + j1).to(tl.int64)
            c2 = tl.load(PERM_ptr + b * m + j2).to(tl.int64)
        else:
            c0 = j0
            c1 = j1
            c2 = j2

        vb = tl.load(VIEW_ptr + b).to(tl.int64) if HAS_VIEW else tl.cast(0, tl.int64)
        mu_base = MEAN_ptr + vb * m_sb
        sd_base = STD_ptr + vb * m_sb
        x_base = X_ptr + vb * x_sb + offs_n * x_stride_n
        r_base = R_ptr + vb * r_sb + offs_n * r_stride_n

        mu0 = tl.load(mu_base + c0); sd0 = tl.load(sd_base + c0)
        mu1 = tl.load(mu_base + c1); sd1 = tl.load(sd_base + c1)
        mu2 = tl.load(mu_base + c2); sd2 = tl.load(sd_base + c2)

        x0 = tl.load(x_base + c0, mask=mask_n, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + c1, mask=mask_n, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + c2, mask=mask_n, other=0.0).to(tl.float32)

        r0 = tl.load(r_base + c0, mask=mask_n, other=32768).to(tl.float32) * (1.0 / 65535.0)
        r1 = tl.load(r_base + c1, mask=mask_n, other=32768).to(tl.float32) * (1.0 / 65535.0)
        r2 = tl.load(r_base + c2, mask=mask_n, other=32768).to(tl.float32) * (1.0 / 65535.0)

        nan0 = x0 != x0
        nan1 = x1 != x1
        nan2 = x2 != x2

        z0 = tl.where(nan0 | (sd0 == 0.0), 0.0, 5.0 * _tanh((x0 - mu0) / (sd0 + 1e-6) * 0.2))
        z1 = tl.where(nan1 | (sd1 == 0.0), 0.0, 5.0 * _tanh((x1 - mu1) / (sd1 + 1e-6) * 0.2))
        z2 = tl.where(nan2 | (sd2 == 0.0), 0.0, 5.0 * _tanh((x2 - mu2) / (sd2 + 1e-6) * 0.2))

        w_sin = tl.load(W_SIN_ptr + offs_f[:, None] * E + offs_e[None, :])
        dt = w_sin.dtype

        a = z0[:, None] * tl.load(FREQ_ptr + 0 * 16 + offs_f).to(tl.float32)[None, :]
        sin_sum = tl.sin(a)
        cos_sum = tl.cos(a)
        a = z1[:, None] * tl.load(FREQ_ptr + 1 * 16 + offs_f).to(tl.float32)[None, :]
        sin_sum += tl.sin(a)
        cos_sum += tl.cos(a)
        a = z2[:, None] * tl.load(FREQ_ptr + 2 * 16 + offs_f).to(tl.float32)[None, :]
        sin_sum += tl.sin(a)
        cos_sum += tl.cos(a)

        w_cos = tl.load(W_COS_ptr + offs_f[:, None] * E + offs_e[None, :])
        acc = tl.dot(sin_sum.to(dt), w_sin, out_dtype=tl.float32)
        acc = tl.dot(cos_sum.to(dt), w_cos, acc=acc, out_dtype=tl.float32)

        k_val = tl.where((offs_f & 3) == 0, 3.141592653589793,
                tl.where((offs_f & 3) == 1, 6.283185307179586,
                tl.where((offs_f & 3) == 2, 12.566370614359172, 25.132741228718345)))
        r_sel = tl.where(offs_f[None, :] < 4, r0[:, None],
                tl.where(offs_f[None, :] < 8, r1[:, None], r2[:, None]))
        rang = r_sel * k_val[None, :]
        m0 = tl.where(offs_f[None, :] < 12, tl.sin(rang),
             tl.where(offs_f[None, :] == 12, z0[:, None],
             tl.where(offs_f[None, :] == 13, z1[:, None],
             tl.where(offs_f[None, :] == 14, z2[:, None], nan0.to(tl.float32)[:, None])))).to(dt)
        m1 = tl.where(offs_f[None, :] < 12, tl.cos(rang),
             tl.where(offs_f[None, :] == 12, nan1.to(tl.float32)[:, None],
             tl.where(offs_f[None, :] == 13, nan2.to(tl.float32)[:, None], 0.0))).to(dt)

        w_m0 = tl.load(W_M0_ptr + offs_f[:, None] * E + offs_e[None, :])
        w_m1 = tl.load(W_M1_ptr + offs_f[:, None] * E + offs_e[None, :])
        acc = tl.dot(m0, w_m0, acc=acc, out_dtype=tl.float32)
        acc = tl.dot(m1, w_m1, acc=acc, out_dtype=tl.float32)

        mean_v = tl.sum(acc, axis=1) / E
        diff = acc - mean_v[:, None]
        rstd_ln = tl.rsqrt(tl.sum(diff * diff, axis=1) / E + eps_ln)
        ln_w = tl.load(LNW_ptr + offs_e).to(tl.float32)
        ln_b = tl.load(LNB_ptr + offs_e).to(tl.float32)
        out = (diff * rstd_ln[:, None] * ln_w[None, :] + ln_b[None, :]).to(dt)

        if HAS_LBL:
            lbl = tl.load(LBL_ptr + (b * nr + offs_n[:, None]) * E + offs_e[None, :], mask=mask_n[:, None], other=0.0)
            out = (out.to(tl.float32) + lbl.to(tl.float32)).to(dt)

        dst = b * out_sb + j_local * out_sm + offs_n[:, None] * E + offs_e[None, :]
        tl.store(OUT_ptr + dst, out, mask=mask_n[:, None])

        if DO_RMS:
            of = out.to(tl.float32)
            rstd_rms = tl.rsqrt(tl.sum(of * of, axis=1) / E + eps_rms)
            tl.store(NX_ptr + dst, (of * rstd_rms[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 7b. General Fused CellEmbedder from normalized (Z, R, NAN) (B, N, M) fp32
    #     Supports B >= 1, optional shared-(1,N,M) column perm (B, M), optional cat_adapter,
    #     optional label add + RMSNorm, and bnme / bmne / mbne output layouts.
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=(
        "B", "N", "M", "col_start", "T_sub",
        "z_sb", "z_sn", "z_sm", "r_sb", "r_sn", "r_sm", "n_sb", "n_sn", "n_sm",
        "out_sb", "out_sm", "out_sn",
    ))
    def _fused_cell_embed_zrn_kernel(
        Z_ptr, R_ptr, NAN_ptr, CAT_ptr, PERM_ptr, VIEW_ptr,
        FREQ_ptr, CAT_FREQ_ptr,
        W_SIN_ptr, W_COS_ptr, CW_SIN_ptr, CW_COS_ptr, W_M0_ptr, W_M1_ptr,
        LNW_ptr, LNB_ptr, LBL_ptr,
        OUT_ptr, NX_ptr,
        B, N, M, col_start, T_sub,
        z_sb, z_sn, z_sm,
        r_sb, r_sn, r_sm,
        n_sb, n_sn, n_sm,
        out_sb, out_sm, out_sn,
        eps_ln, eps_rms,
        HAS_CAT: tl.constexpr, HAS_LBL: tl.constexpr, DO_RMS: tl.constexpr,
        HAS_PERM: tl.constexpr, HAS_VIEW: tl.constexpr,
        E: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        bm = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        b = bm // T_sub
        j_local = bm % T_sub
        j = col_start + j_local
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_f = tl.arange(0, 16)
        offs_e = tl.arange(0, E)

        j0 = j
        j1 = (j + 1) % M
        j2 = (j + 3) % M
        if HAS_PERM:
            c0 = tl.load(PERM_ptr + b * M + j0).to(tl.int64)
            c1 = tl.load(PERM_ptr + b * M + j1).to(tl.int64)
            c2 = tl.load(PERM_ptr + b * M + j2).to(tl.int64)
        else:
            c0 = j0
            c1 = j1
            c2 = j2
        vb = tl.load(VIEW_ptr + b).to(tl.int64) if HAS_VIEW else b
        zb = Z_ptr + vb * z_sb + offs_n * z_sn
        rb = R_ptr + vb * r_sb + offs_n * r_sn
        nb = NAN_ptr + vb * n_sb + offs_n * n_sn

        z0 = tl.load(zb + c0 * z_sm, mask=mask_n, other=0.0).to(tl.float32)
        z1 = tl.load(zb + c1 * z_sm, mask=mask_n, other=0.0).to(tl.float32)
        z2 = tl.load(zb + c2 * z_sm, mask=mask_n, other=0.0).to(tl.float32)
        r0 = tl.load(rb + c0 * r_sm, mask=mask_n, other=0.5).to(tl.float32)
        r1 = tl.load(rb + c1 * r_sm, mask=mask_n, other=0.5).to(tl.float32)
        r2 = tl.load(rb + c2 * r_sm, mask=mask_n, other=0.5).to(tl.float32)
        n0 = tl.load(nb + c0 * n_sm, mask=mask_n, other=0.0).to(tl.float32)
        n1 = tl.load(nb + c1 * n_sm, mask=mask_n, other=0.0).to(tl.float32)
        n2 = tl.load(nb + c2 * n_sm, mask=mask_n, other=0.0).to(tl.float32)

        w_sin = tl.load(W_SIN_ptr + offs_f[:, None] * E + offs_e[None, :])
        w_cos = tl.load(W_COS_ptr + offs_f[:, None] * E + offs_e[None, :])
        dt = w_sin.dtype

        if HAS_CAT:
            c0 = tl.load(CAT_ptr + b * M + j0) != 0
            c1 = tl.load(CAT_ptr + b * M + j1) != 0
            c2 = tl.load(CAT_ptr + b * M + j2) != 0
            zero = tl.zeros((BLOCK_N, 16), dtype=tl.float32)
            a = z0[:, None] * tl.load((CAT_FREQ_ptr if c0 else FREQ_ptr) + 0 * 16 + offs_f).to(tl.float32)[None, :]
            s = tl.sin(a); k = tl.cos(a)
            num_s = tl.where(c0, zero, s); num_c = tl.where(c0, zero, k)
            cat_s = tl.where(c0, s, zero); cat_c = tl.where(c0, k, zero)
            a = z1[:, None] * tl.load((CAT_FREQ_ptr if c1 else FREQ_ptr) + 1 * 16 + offs_f).to(tl.float32)[None, :]
            s = tl.sin(a); k = tl.cos(a)
            num_s += tl.where(c1, zero, s); num_c += tl.where(c1, zero, k)
            cat_s += tl.where(c1, s, zero); cat_c += tl.where(c1, k, zero)
            a = z2[:, None] * tl.load((CAT_FREQ_ptr if c2 else FREQ_ptr) + 2 * 16 + offs_f).to(tl.float32)[None, :]
            s = tl.sin(a); k = tl.cos(a)
            num_s += tl.where(c2, zero, s); num_c += tl.where(c2, zero, k)
            cat_s += tl.where(c2, s, zero); cat_c += tl.where(c2, k, zero)
            acc = tl.dot(num_s.to(dt), w_sin, out_dtype=tl.float32)
            acc = tl.dot(num_c.to(dt), w_cos, acc=acc, out_dtype=tl.float32)
            if c0 | c1 | c2:
                cw_sin = tl.load(CW_SIN_ptr + offs_f[:, None] * E + offs_e[None, :])
                cw_cos = tl.load(CW_COS_ptr + offs_f[:, None] * E + offs_e[None, :])
                acc = tl.dot(cat_s.to(dt), cw_sin, acc=acc, out_dtype=tl.float32)
                acc = tl.dot(cat_c.to(dt), cw_cos, acc=acc, out_dtype=tl.float32)
        else:
            a = z0[:, None] * tl.load(FREQ_ptr + 0 * 16 + offs_f).to(tl.float32)[None, :]
            num_s = tl.sin(a); num_c = tl.cos(a)
            a = z1[:, None] * tl.load(FREQ_ptr + 1 * 16 + offs_f).to(tl.float32)[None, :]
            num_s += tl.sin(a); num_c += tl.cos(a)
            a = z2[:, None] * tl.load(FREQ_ptr + 2 * 16 + offs_f).to(tl.float32)[None, :]
            num_s += tl.sin(a); num_c += tl.cos(a)
            acc = tl.dot(num_s.to(dt), w_sin, out_dtype=tl.float32)
            acc = tl.dot(num_c.to(dt), w_cos, acc=acc, out_dtype=tl.float32)

        k_val = tl.where((offs_f & 3) == 0, 3.141592653589793,
                tl.where((offs_f & 3) == 1, 6.283185307179586,
                tl.where((offs_f & 3) == 2, 12.566370614359172, 25.132741228718345)))
        r_sel = tl.where(offs_f[None, :] < 4, r0[:, None],
                tl.where(offs_f[None, :] < 8, r1[:, None], r2[:, None]))
        rang = r_sel * k_val[None, :]
        m0 = tl.where(offs_f[None, :] < 12, tl.sin(rang),
             tl.where(offs_f[None, :] == 12, z0[:, None],
             tl.where(offs_f[None, :] == 13, z1[:, None],
             tl.where(offs_f[None, :] == 14, z2[:, None], n0[:, None])))).to(dt)
        m1 = tl.where(offs_f[None, :] < 12, tl.cos(rang),
             tl.where(offs_f[None, :] == 12, n1[:, None],
             tl.where(offs_f[None, :] == 13, n2[:, None], 0.0))).to(dt)
        w_m0 = tl.load(W_M0_ptr + offs_f[:, None] * E + offs_e[None, :])
        w_m1 = tl.load(W_M1_ptr + offs_f[:, None] * E + offs_e[None, :])
        acc = tl.dot(m0, w_m0, acc=acc, out_dtype=tl.float32)
        acc = tl.dot(m1, w_m1, acc=acc, out_dtype=tl.float32)

        mean_v = tl.sum(acc, axis=1) / E
        diff = acc - mean_v[:, None]
        rstd_ln = tl.rsqrt(tl.sum(diff * diff, axis=1) / E + eps_ln)
        ln_w = tl.load(LNW_ptr + offs_e).to(tl.float32)
        ln_b = tl.load(LNB_ptr + offs_e).to(tl.float32)
        out = (diff * rstd_ln[:, None] * ln_w[None, :] + ln_b[None, :]).to(dt)

        if HAS_LBL:
            lbl = tl.load(LBL_ptr + (b * N + offs_n[:, None]) * E + offs_e[None, :], mask=mask_n[:, None], other=0.0)
            out = (out.to(tl.float32) + lbl.to(tl.float32)).to(dt)

        dst = b * out_sb + j_local * out_sm + offs_n[:, None] * out_sn + offs_e[None, :]
        tl.store(OUT_ptr + dst, out, mask=mask_n[:, None])
        if DO_RMS:
            of = out.to(tl.float32)
            rstd_rms = tl.rsqrt(tl.sum(of * of, axis=1) / E + eps_rms)
            tl.store(NX_ptr + dst, (of * rstd_rms[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 8. Standalone FoldedRMSNorm + add_label (m, nr, E) helper for Pass 2/3 lbl1
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("nr",))
    def _add_rowvec_rmsnorm_kernel(
        X_ptr, V_ptr, XOUT_ptr, NXOUT_ptr,
        nr, eps, x_sm, x_sn, xout_sm, xout_sn, nx_sm, nx_sn,
        E: tl.constexpr, DO_RMS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """x_out[j, n, :] = x[j, n, :] + v[n, :] and optional RMSNorm -> nx_out."""
        n_blocks = tl.cdiv(nr, BLOCK_N)
        pid = tl.program_id(0)
        j = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < nr
        offs_e = tl.arange(0, E)

        x = tl.load(X_ptr + j * x_sm + offs_n[:, None] * x_sn + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        dt = x.dtype
        v = tl.load(V_ptr + offs_n[:, None] * E + offs_e[None, :], mask=mask_n[:, None], other=0.0)
        x_new = (x.to(tl.float32) + v.to(tl.float32)).to(dt)
        tl.store(XOUT_ptr + j * xout_sm + offs_n[:, None] * xout_sn + offs_e[None, :], x_new, mask=mask_n[:, None])
        if DO_RMS:
            xf = x_new.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
            tl.store(NXOUT_ptr + j * nx_sm + offs_n[:, None] * nx_sn + offs_e[None, :],
                     (xf * rstd[:, None]).to(dt), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 9. Fused Split + SoftmaxScaling: Q (B, L, stride_l) -> Q_out (B, H, L, D)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("L",))
    def _split_softmax_scaling_kernel(
        Q_ptr, BASE_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, OUT_ptr,
        L, q_sb, q_sl, q_col_off,
        H: tl.constexpr, D: tl.constexpr, HID: tl.constexpr, BLOCK_L: tl.constexpr,
    ):
        l_blocks = tl.cdiv(L, BLOCK_L)
        pid = tl.program_id(0)
        bh = (pid // l_blocks).to(tl.int64)
        pid_l = (pid % l_blocks).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = tl.arange(0, D)
        offs_h = tl.arange(0, HID)

        q = tl.load(Q_ptr + b * q_sb + offs_l[:, None] * q_sl + q_col_off + h * D + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        dt = q.dtype
        w1 = tl.load(W1_ptr + offs_d[:, None] * HID + offs_h[None, :])
        b1 = tl.load(B1_ptr + offs_h).to(tl.float32)
        m = tl.dot(q, w1, out_dtype=tl.float32) + b1[None, :]
        m = (0.5 * m * (1.0 + _erf(m * 0.7071067811865475))).to(dt)
        w2 = tl.load(W2_ptr + offs_h[:, None] * D + offs_d[None, :])
        b2 = tl.load(B2_ptr + offs_d).to(tl.float32)
        mod = tl.dot(m, w2, out_dtype=tl.float32) + b2[None, :]
        base = tl.load(BASE_ptr + h * D + offs_d).to(tl.float32)
        out = (q.to(tl.float32) * base[None, :] * (1.0 + _tanh(mod))).to(dt)
        tl.store(OUT_ptr + bh * L * D + offs_l[:, None] * D + offs_d[None, :], out, mask=mask_l[:, None])

    # -----------------------------------------------------------------------
    # 10. Fused KV split from (B, L, stride_l) -> contiguous K, V (B, H, L, D)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("L",))
    def _kv_split_2d_kernel(
        SRC_ptr, K_ptr, V_ptr,
        L, src_sb, src_sl, k_off, v_off,
        H: tl.constexpr, D: tl.constexpr, BLOCK_L: tl.constexpr,
    ):
        l_blocks = tl.cdiv(L, BLOCK_L)
        pid = tl.program_id(0)
        bh = (pid // l_blocks).to(tl.int64)
        pid_l = (pid % l_blocks).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = tl.arange(0, D)
        base = SRC_ptr + b * src_sb + offs_l[:, None] * src_sl + h * D + offs_d[None, :]
        k = tl.load(base + k_off, mask=mask_l[:, None], other=0.0)
        v = tl.load(base + v_off, mask=mask_l[:, None], other=0.0)
        dst = bh * L * D + offs_l[:, None] * D + offs_d[None, :]
        tl.store(K_ptr + dst, k, mask=mask_l[:, None])
        tl.store(V_ptr + dst, v, mask=mask_l[:, None])

    # -----------------------------------------------------------------------
    # 11. Fused FP32-Residual + FP16-RMSNorm & Standalone FP32->FP16 RMSNorm (ICL E=256/512)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("M",))
    def _res_add_rmsnorm_f32_f16_kernel(
        X_ptr, DELTA_ptr, NX_ptr,
        M, eps,
        E: tl.constexpr, DO_NORM: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_e = tl.arange(0, E)
        ptrs = offs_m[:, None] * E + offs_e[None, :]
        x = tl.load(X_ptr + ptrs, mask=mask_m[:, None], other=0.0)
        d = tl.load(DELTA_ptr + ptrs, mask=mask_m[:, None], other=0.0)
        x_new = x + d.to(tl.float32)
        tl.store(X_ptr + ptrs, x_new, mask=mask_m[:, None])
        if DO_NORM:
            rstd = tl.rsqrt(tl.sum(x_new * x_new, axis=1) / E + eps)
            tl.store(NX_ptr + ptrs, (x_new * rstd[:, None]).to(d.dtype), mask=mask_m[:, None])

    @triton.jit(do_not_specialize=("M",))
    def _rmsnorm_f32_to_f16_kernel(
        X_ptr, NX_ptr,
        M, eps,
        E: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_e = tl.arange(0, E)
        ptrs = offs_m[:, None] * E + offs_e[None, :]
        x = tl.load(X_ptr + ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / E + eps)
        tl.store(NX_ptr + ptrs, (x * rstd[:, None]).to(NX_ptr.dtype.element_ty), mask=mask_m[:, None])

    # -----------------------------------------------------------------------
    # 12. Fused Online FlashAttention-LSE merge in place
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N_rows",))
    def _lse_merge_inplace_kernel(
        OACC_ptr, LACC_ptr, OC_ptr, LC_ptr,
        N_rows,
        D: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = offs_r < N_rows
        offs_d = tl.arange(0, D)

        la = tl.load(LACC_ptr + offs_r, mask=mask_r, other=0.0)
        lc = tl.load(LC_ptr + offs_r, mask=mask_r, other=0.0)
        diff = lc - la
        alpha = tl.sigmoid(diff)
        # Stable logaddexp(la, lc) = max + log1p(exp(-|diff|))
        mx = tl.maximum(la, lc)
        l_new = mx + tl.log(1.0 + tl.exp(-tl.abs(diff)))
        tl.store(LACC_ptr + offs_r, l_new, mask=mask_r)

        ptrs = offs_r[:, None] * D + offs_d[None, :]
        oa = tl.load(OACC_ptr + ptrs, mask=mask_r[:, None], other=0.0)
        oc = tl.load(OC_ptr + ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
        o_new = oa + alpha[:, None] * (oc - oa)
        tl.store(OACC_ptr + ptrs, o_new, mask=mask_r[:, None])

    # -----------------------------------------------------------------------
    # 13. Fused HedgehogAttention (exact IEEE fp32, ZERO (B, H, L, F) VRAM!)
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("L",))
    def _hedgehog_attend_kernel(
        Q_ptr, WEFF_ptr, FB_ptr, KVS_ptr, KM_ptr, OUT_ptr,
        L, q_sb, q_sl,
        H: tl.constexpr, D: tl.constexpr, HALF_F: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        l_blocks = tl.cdiv(L, BLOCK_L)
        pid = tl.program_id(0)
        bh = (pid // l_blocks).to(tl.int64)
        pid_l = (pid % l_blocks).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = tl.arange(0, D)
        offs_hf = tl.arange(0, HALF_F)

        q_raw = tl.load(Q_ptr + b * q_sb + offs_l[:, None] * q_sl + h * D + offs_d[None, :],
                        mask=mask_l[:, None], other=0.0)
        dt = q_raw.dtype
        qf = q_raw.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(qf * qf, axis=1) / D + 1e-6)
        qn = qf * rstd[:, None]

        w_eff = tl.load(WEFF_ptr + h * (D * HALF_F) + offs_d[:, None] * HALF_F + offs_hf[None, :])
        fb = tl.load(FB_ptr + h * HALF_F + offs_hf)
        u = tl.dot(qn, w_eff, out_dtype=tl.float32, input_precision="ieee") + fb[None, :]
        mx = tl.max(tl.abs(u), axis=1)
        ep = tl.exp(u - mx[:, None])
        em = tl.exp(-u - mx[:, None])
        inv_s = 1.0 / (tl.sum(ep, axis=1) + tl.sum(em, axis=1))
        phi_p = ep * inv_s[:, None]
        phi_m = em * inv_s[:, None]

        kvs_base = KVS_ptr + bh * (2 * HALF_F * D)
        kvs_p = tl.load(kvs_base + offs_hf[:, None] * D + offs_d[None, :])
        kvs_m = tl.load(kvs_base + (HALF_F + offs_hf)[:, None] * D + offs_d[None, :])
        num = tl.dot(phi_p, kvs_p, out_dtype=tl.float32, input_precision="ieee")
        num = tl.dot(phi_m, kvs_m, acc=num, out_dtype=tl.float32, input_precision="ieee")

        km_base = KM_ptr + bh * (2 * HALF_F)
        km_p = tl.load(km_base + offs_hf)
        km_m = tl.load(km_base + HALF_F + offs_hf)
        den = tl.sum(phi_p * km_p[None, :], axis=1) + tl.sum(phi_m * km_m[None, :], axis=1)
        den = tl.maximum(den, 1e-6)
        o = (num / den[:, None]).to(dt)
        tl.store(OUT_ptr + b * q_sb + offs_l[:, None] * q_sl + h * D + offs_d[None, :],
                 o, mask=mask_l[:, None])

    @triton.jit(do_not_specialize=("L", "n_chunks"))
    def _hedgehog_build_state_partial_kernel(
        KV_ptr, WEFF_ptr, FB_ptr, PKVS_ptr, PKM_ptr,
        L, kv_sb, kv_sl, k_off, v_off, n_chunks,
        H: tl.constexpr, D: tl.constexpr, HALF_F: tl.constexpr,
        CHUNK_L: tl.constexpr, BLOCK_L: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bh = (pid // n_chunks).to(tl.int64)
        pid_c_i32 = pid % n_chunks
        pid_c = pid_c_i32.to(tl.int64)
        b = bh // H
        h = bh % H
        offs_d = tl.arange(0, D)
        offs_hf = tl.arange(0, HALF_F)

        w_eff = tl.load(WEFF_ptr + h * (D * HALF_F) + offs_d[:, None] * HALF_F + offs_hf[None, :])
        fb = tl.load(FB_ptr + h * HALF_F + offs_hf)

        acc_p = tl.zeros((HALF_F, D), dtype=tl.float32)
        acc_m = tl.zeros((HALF_F, D), dtype=tl.float32)
        sum_p = tl.zeros((HALF_F,), dtype=tl.float32)
        sum_m = tl.zeros((HALF_F,), dtype=tl.float32)

        l_start = pid_c_i32 * CHUNK_L
        l_end = tl.minimum(l_start + CHUNK_L, L)
        base_ptr = KV_ptr + b * kv_sb
        for l0 in range(l_start, l_end, BLOCK_L):
            offs_l = tl.cast(l0, tl.int64) + tl.arange(0, BLOCK_L)
            mask_l = offs_l < l_end
            k_raw = tl.load(base_ptr + offs_l[:, None] * kv_sl + k_off + h * D + offs_d[None, :],
                            mask=mask_l[:, None], other=0.0).to(tl.float32)
            v_raw = tl.load(base_ptr + offs_l[:, None] * kv_sl + v_off + h * D + offs_d[None, :],
                            mask=mask_l[:, None], other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / D + 1e-6)
            kn = k_raw * rstd[:, None]
            u = tl.dot(kn, w_eff, out_dtype=tl.float32, input_precision="ieee") + fb[None, :]
            mx = tl.max(tl.abs(u), axis=1)
            ep = tl.exp(u - mx[:, None])
            em = tl.exp(-u - mx[:, None])
            inv_s = tl.where(mask_l, 1.0 / (tl.sum(ep, axis=1) + tl.sum(em, axis=1)), 0.0)
            phi_p = ep * inv_s[:, None]
            phi_m = em * inv_s[:, None]
            sum_p += tl.sum(phi_p, axis=0)
            sum_m += tl.sum(phi_m, axis=0)
            acc_p = tl.dot(tl.trans(phi_p), v_raw, acc=acc_p, out_dtype=tl.float32, input_precision="ieee")
            acc_m = tl.dot(tl.trans(phi_m), v_raw, acc=acc_m, out_dtype=tl.float32, input_precision="ieee")

        c_idx = bh * n_chunks + pid_c
        p_base = PKVS_ptr + c_idx * (2 * HALF_F * D)
        tl.store(p_base + offs_hf[:, None] * D + offs_d[None, :], acc_p)
        tl.store(p_base + (HALF_F + offs_hf)[:, None] * D + offs_d[None, :], acc_m)
        m_base = PKM_ptr + c_idx * (2 * HALF_F)
        tl.store(m_base + offs_hf, sum_p)
        tl.store(m_base + HALF_F + offs_hf, sum_m)

    # -----------------------------------------------------------------------
    # 14. Fused Regression Multi-Center Moments Value Packing: z (B, N) -> V (B, N, DH) fp16
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N",))
    def _pack_reg_moments_v_kernel(
        Z_ptr, C_ptr, S1_ptr, S2_ptr, SC_ptr, SC2_ptr, V_ptr,
        N, KC: tl.constexpr, DH: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_d = tl.arange(0, DH)

        z = tl.load(Z_ptr + b * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s1 = tl.load(S1_ptr + b)
        s2 = tl.load(S2_ptr + b)

        # Map each channel d in [0..DH-1]:
        # d==0: z/s1, d==1: z^2/s2, 2<=d<2+KC: (z-c[j])/sc[b,j], 2+KC<=d<2+2*KC: (z-c[j])^2/sc2[b,j], else 0
        is_c1 = (offs_d >= 2) & (offs_d < 2 + KC)
        is_c2 = (offs_d >= 2 + KC) & (offs_d < 2 + 2 * KC)
        j_idx = tl.where(is_c1, offs_d - 2, tl.where(is_c2, offs_d - (2 + KC), 0))
        c_val = tl.load(C_ptr + j_idx)
        sc_val = tl.load(SC_ptr + b * KC + j_idx)
        sc2_val = tl.load(SC2_ptr + b * KC + j_idx)

        dz = z[:, None] - c_val[None, :]
        val = tl.where(
            offs_d[None, :] == 0, z[:, None] / s1,
            tl.where(
                offs_d[None, :] == 1, (z * z)[:, None] / s2,
                tl.where(
                    is_c1[None, :], dz / sc_val[None, :],
                    tl.where(is_c2[None, :], (dz * dz) / sc2_val[None, :], 0.0),
                ),
            ),
        )
        tl.store(V_ptr + (b * N + offs_n[:, None]) * DH + offs_d[None, :],
                 val.to(V_ptr.dtype.element_ty), mask=mask_n[:, None])

    # -----------------------------------------------------------------------
    # 15. Fused 3D FoldedRMSNorm (contiguous or strided input -> contiguous output)
    #     and in-place exact GELU (for ICL fp16/bf16 MLP, zero temp allocation).
    # -----------------------------------------------------------------------
    @triton.jit(do_not_specialize=("N",))
    def _rmsnorm_3d_kernel(
        X_ptr, NX_ptr,
        N, eps,
        x_sb, x_sn, nx_sb, nx_sn,
        E: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        n_blocks = tl.cdiv(N, BLOCK_N)
        pid = tl.program_id(0)
        b = (pid // n_blocks).to(tl.int64)
        pid_n = (pid % n_blocks).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, E)
        x = tl.load(X_ptr + b * x_sb + offs_n[:, None] * x_sn + offs_e[None, :],
                    mask=mask_n[:, None], other=0.0)
        dt = x.dtype
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / E + eps)
        tl.store(NX_ptr + b * nx_sb + offs_n[:, None] * nx_sn + offs_e[None, :],
                 (xf * rstd[:, None]).to(dt), mask=mask_n[:, None])

    @triton.jit(do_not_specialize=("N_elems",))
    def _gelu_inplace_kernel(
        X_ptr, N_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_elems
        x = tl.load(X_ptr + offs, mask=mask, other=0.0)
        dt = x.dtype
        xf = x.to(tl.float32)
        y = 0.5 * xf * (1.0 + _erf(xf * 0.7071067811865475))
        tl.store(X_ptr + offs, y.to(dt), mask=mask)


    # TabTune: publish the kernels as module globals, where the wrappers below look them up.
    globals().update({k: v for k, v in locals().items() if k.endswith("_kernel")})

def _is_pow2_supported(E: int, H: int | None = None) -> bool:
    if E not in (64, 128):
        return False
    if H is not None and (H not in (64, 128, 256) or H < E):
        return False
    return True


def _match_w(w: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return cached_wt(w) if w.dtype == dt else w.to(dt).t().contiguous()


def _eager_mlp_res_rmsnorm(nx: torch.Tensor, x: torch.Tensor, fc1, fc2, eps: float | None,
                           do_norm: bool, x_out: torch.Tensor | None, nx_out: torch.Tensor | None):
    dt = x.dtype
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    w1 = fc1.weight if fc1.weight.dtype == dt else fc1.weight.to(dt)
    w2 = fc2.weight if fc2.weight.dtype == dt else fc2.weight.to(dt)
    h = F.gelu(F.linear(nx, w1).float()).to(dt)
    delta = F.linear(h, w2)
    x_new = (x.float() + delta.float()).to(dt)
    if x_out is None:
        x_out = x_new
    else:
        x_out.copy_(x_new)
    if do_norm:
        nx_new = F.rms_norm(x_new.float(), (x.shape[-1],), None, eps_val).to(dt)
        if nx_out is None:
            nx_out = nx_new
        else:
            nx_out.copy_(nx_new)
        return x_out, nx_out
    return x_out


def mlp_res_rmsnorm(nx: torch.Tensor, x: torch.Tensor, fc1, fc2, eps: float | None,
                    do_norm: bool = True, x_out: torch.Tensor | None = None,
                    nx_out: torch.Tensor | None = None):
    """Fused MLP + residual add + optional FoldedRMSNorm on fp16/bf16 CUDA tensor (contiguous or strided 3D)."""
    if not HAS_TRITON or "mlp_res_rmsnorm" in _BROKEN_KERNELS:
        return _eager_mlp_res_rmsnorm(nx, x, fc1, fc2, eps, do_norm, x_out, nx_out)
    try:
        E = x.shape[-1]
        H = fc1.weight.shape[0]
        dt = x.dtype
        w1_t = _match_w(fc1.weight, dt)
        w2_t = _match_w(fc2.weight, dt)
        if x_out is None:
            x_out = torch.empty_like(x)
        if do_norm and nx_out is None:
            nx_out = torch.empty_like(x)
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        cc, smem = _device_caps(x.device)
        if IS_HIP:
            block_m, num_warps, num_stages = 64, 4, 1  # RDNA3 sweep (runs/infer_levers_20261205): parity with eager
        elif E >= 128 and (cc < (8, 0) or smem < (80 << 10)):
            block_m, num_warps, num_stages = 32, 4, 1
        else:
            block_m = 64
            num_warps = 8 if E >= 128 else 4
            num_stages = _cap_stages(x.device, 3 if E >= 128 else 2)
        if x.is_contiguous() and nx.is_contiguous() and x_out.is_contiguous() and (not do_norm or nx_out.is_contiguous()):
            M = x.numel() // E
            grid = (triton.cdiv(M, block_m),)
            _mlp_res_rmsnorm_kernel[grid](
                nx.reshape(M, E), x.reshape(M, E), w1_t, w2_t,
                x_out.reshape(M, E), (nx_out if do_norm else x_out).reshape(M, E),
                M, eps_val, E=E, H=H, DO_NORM=do_norm, BLOCK_M=block_m,
                num_warps=num_warps, num_stages=num_stages,
            )
        else:
            assert x.ndim == 3 and x.stride(2) == 1 and nx.stride(2) == 1
            Bm, N, _ = x.shape
            nxo = nx_out if do_norm else x_out
            if Bm > 0 and N > 0:
                grid = (triton.cdiv(N, block_m) * Bm,)
                _mlp_res_rmsnorm_3d_kernel[grid](
                    nx, x, w1_t, w2_t, x_out, nxo, N, eps_val,
                    nx.stride(0), nx.stride(1), x.stride(0), x.stride(1),
                    x_out.stride(0), x_out.stride(1), nxo.stride(0), nxo.stride(1),
                    E=E, H=H, DO_NORM=do_norm, BLOCK_N=block_m,
                    num_warps=num_warps, num_stages=num_stages,
                )
        return (x_out, nx_out) if do_norm else x_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("mlp_res_rmsnorm", exc)
        return _eager_mlp_res_rmsnorm(nx, x, fc1, fc2, eps, do_norm, x_out, nx_out)


def _eager_out_res_rmsnorm(o: torch.Tensor, x: torch.Tensor, out_lin, eps: float | None,
                           x_out: torch.Tensor | None, nx_out: torch.Tensor | None):
    dt = x.dtype
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    wo = out_lin.weight if out_lin.weight.dtype == dt else out_lin.weight.to(dt)
    delta = F.linear(o, wo)
    x_new = (x.float() + delta.float()).to(dt)
    if x_out is None:
        x_out = x_new
    else:
        x_out.copy_(x_new)
    nx_new = F.rms_norm(x_new.float(), (x.shape[-1],), None, eps_val).to(dt)
    if nx_out is None:
        nx_out = nx_new
    else:
        nx_out.copy_(nx_new)
    return x_out, nx_out


def out_res_rmsnorm(o: torch.Tensor, x: torch.Tensor, out_lin, eps: float | None,
                    x_out: torch.Tensor | None = None, nx_out: torch.Tensor | None = None):
    """Fused attn.out + residual add + FoldedRMSNorm on contiguous (..., E) fp16/bf16 CUDA tensor."""
    if not HAS_TRITON or "out_res_rmsnorm" in _BROKEN_KERNELS:
        return _eager_out_res_rmsnorm(o, x, out_lin, eps, x_out, nx_out)
    try:
        E = x.shape[-1]
        M = x.numel() // E
        dt = x.dtype
        wo_t = _match_w(out_lin.weight, dt)
        if x_out is None:
            x_out = torch.empty_like(x)
        if nx_out is None:
            nx_out = torch.empty_like(x)
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_m = 64
        grid = (triton.cdiv(M, block_m),)
        _out_res_rmsnorm_kernel[grid](
            o.reshape(M, E), x.reshape(M, E), wo_t, x_out.reshape(M, E), nx_out.reshape(M, E),
            M, eps_val, E=E, BLOCK_M=block_m, num_warps=4, num_stages=_cap_stages(x.device, 2),
        )
        return x_out, nx_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("out_res_rmsnorm", exc)
        return _eager_out_res_rmsnorm(o, x, out_lin, eps, x_out, nx_out)


def _eager_qproj_split(nx: torch.Tensor, q_lin, q_buf: torch.Tensor, H: int, D: int) -> torch.Tensor:
    Bm, N, _ = nx.shape
    w = q_lin.weight if q_lin.weight.dtype == nx.dtype else q_lin.weight.to(nx.dtype)
    q = F.linear(nx, w).view(Bm, N, H, D).transpose(1, 2)
    q_buf.copy_(q)
    return q_buf


def qproj_split(nx: torch.Tensor, q_lin, q_buf: torch.Tensor, H: int, D: int) -> torch.Tensor:
    """Fused nx (Bm, N, E) @ W_q^T -> q_buf (Bm, H, N, D) without transpose copy."""
    if not HAS_TRITON or "qproj_split" in _BROKEN_KERNELS:
        return _eager_qproj_split(nx, q_lin, q_buf, H, D)
    try:
        Bm, N, E = nx.shape
        if Bm == 0 or N == 0:
            return q_buf
        wq_t = _match_w(q_lin.weight, nx.dtype)
        block_n = 64
        grid = (triton.cdiv(N, block_n) * Bm,)
        _qproj_split_kernel[grid](
            nx, wq_t, q_buf, N, nx.stride(0), nx.stride(1),
            H=H, D=D, E=E, BLOCK_N=block_n, num_warps=4, num_stages=_cap_stages(nx.device, 2),
        )
        return q_buf
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("qproj_split", exc)
        return _eager_qproj_split(nx, q_lin, q_buf, H, D)


def _eager_kvproj_split(nx: torch.Tensor, kv_lin, k_buf: torch.Tensor, v_buf: torch.Tensor, H: int, D: int):
    Bm, N, E = nx.shape
    w = kv_lin.weight if kv_lin.weight.dtype == nx.dtype else kv_lin.weight.to(nx.dtype)
    kv = F.linear(nx, w)
    k_buf.copy_(kv[..., :E].view(Bm, N, H, D).transpose(1, 2))
    v_buf.copy_(kv[..., E:].view(Bm, N, H, D).transpose(1, 2))
    return k_buf, v_buf


def kvproj_split(nx: torch.Tensor, kv_lin, k_buf: torch.Tensor, v_buf: torch.Tensor, H: int, D: int):
    """Fused nx (Bm, N, E) @ W_kv^T -> K, V (Bm, H, N, D) contiguous without transpose copies."""
    if not HAS_TRITON or "kvproj_split" in _BROKEN_KERNELS:
        return _eager_kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)
    try:
        Bm, N, E = nx.shape
        if Bm == 0 or N == 0:
            return k_buf, v_buf
        wk_t, wv_t = cached_kv_split_wt(kv_lin.weight, nx.dtype)
        block_n = 64
        grid = (triton.cdiv(N, block_n) * Bm,)
        _kvproj_split_kernel[grid](
            nx, wk_t, wv_t, k_buf, v_buf, N, nx.stride(0), nx.stride(1),
            H=H, D=D, E=E, BLOCK_N=block_n, num_warps=4, num_stages=_cap_stages(nx.device, 2),
        )
        return k_buf, v_buf
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("kvproj_split", exc)
        return _eager_kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)


def _eager_out4d_res_rmsnorm(o4: torch.Tensor, x: torch.Tensor, out_lin, eps: float | None, H: int, D: int,
                             x_out: torch.Tensor | None, nx_out: torch.Tensor | None):
    Bm, N, E = x.shape
    dt = x.dtype
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    o = o4.transpose(1, 2).reshape(Bm, N, E)
    wo = out_lin.weight if out_lin.weight.dtype == dt else out_lin.weight.to(dt)
    delta = F.linear(o, wo)
    x_new = (x.float() + delta.float()).to(dt)
    if x_out is None:
        x_out = x
    x_out.copy_(x_new)
    nx_new = F.rms_norm(x_new.float(), (E,), None, eps_val).to(dt)
    if nx_out is None:
        nx_out = nx_new
    else:
        nx_out.copy_(nx_new)
    return x_out, nx_out


def out4d_res_rmsnorm(o4: torch.Tensor, x: torch.Tensor, out_lin, eps: float | None, H: int, D: int,
                      x_out: torch.Tensor | None = None, nx_out: torch.Tensor | None = None):
    """Fused 4D SDPA out (Bm, H, N, D) -> out_proj + res add + RMSNorm -> (Bm, N, E)."""
    if not HAS_TRITON or "out4d_res_rmsnorm" in _BROKEN_KERNELS:
        return _eager_out4d_res_rmsnorm(o4, x, out_lin, eps, H, D, x_out, nx_out)
    try:
        Bm, N, E = x.shape
        wo_t = _match_w(out_lin.weight, x.dtype)
        if x_out is None:
            x_out = x
        if nx_out is None:
            nx_out = torch.empty_like(x)
        if Bm == 0 or N == 0:
            return x_out, nx_out
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_n = 64
        grid = (triton.cdiv(N, block_n) * Bm,)
        _out4d_res_rmsnorm_kernel[grid](
            o4, x, wo_t, x_out, nx_out, N, eps_val,
            x.stride(0), x.stride(1), x_out.stride(0), x_out.stride(1), nx_out.stride(0), nx_out.stride(1),
            H=H, D=D, E=E, BLOCK_N=block_n, num_warps=4, num_stages=_cap_stages(x.device, 2),
        )
        return x_out, nx_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("out4d_res_rmsnorm", exc)
        return _eager_out4d_res_rmsnorm(o4, x, out_lin, eps, H, D, x_out, nx_out)


def _eager_col_attn_out_res_rmsnorm(
    x: torch.Tensor, nx: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor,
    q_lin, out_lin, eps1: float | None, H: int, D: int,
    x_out: torch.Tensor | None, nx_out: torch.Tensor | None,
):
    Bm, N, E = x.shape
    dt = x.dtype
    eps_val = torch.finfo(torch.float32).eps if eps1 is None else float(eps1)
    wq = q_lin.weight if q_lin.weight.dtype == dt else q_lin.weight.to(dt)
    wo = out_lin.weight if out_lin.weight.dtype == dt else out_lin.weight.to(dt)
    q = F.linear(nx, wq).view(Bm, N, H, D).transpose(1, 2)
    k_ = kh if kh.dtype == dt else kh.to(dt)
    v_ = vh if vh.dtype == dt else vh.to(dt)
    o4 = sdpa(q, k_, v_)
    delta = F.linear(o4.transpose(1, 2).reshape(Bm, N, E), wo)
    x_new = (x.float() + delta.float()).to(dt)
    if x_out is None:
        x_out = x
    x_out.copy_(x_new)
    nx_new = F.rms_norm(x_new.float(), (E,), None, eps_val).to(dt)
    if nx_out is None:
        nx_out = nx
    nx_out.copy_(nx_new)
    return x_out, nx_out


def col_attn_out_res_rmsnorm(
    x: torch.Tensor, nx: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor,
    q_lin, out_lin, eps1: float | None, H: int, D: int,
    x_out: torch.Tensor | None = None, nx_out: torch.Tensor | None = None,
):
    """Fused ColumnStage Q-proj + exact attention (Lk in 16/32/64) + Out-proj + Res-add + RMSNorm (zero q/o buf)."""
    if not HAS_TRITON or "col_attn_out_res_rmsnorm" in _BROKEN_KERNELS:
        return _eager_col_attn_out_res_rmsnorm(x, nx, kh, vh, q_lin, out_lin, eps1, H, D, x_out, nx_out)
    try:
        Bm, N, E = x.shape
        LK = kh.shape[2]
        dt = x.dtype
        wq_t = _match_w(q_lin.weight, dt)
        wo_t = _match_w(out_lin.weight, dt)
        kh_t = kh if kh.dtype == dt else kh.to(dt)
        vh_t = vh if vh.dtype == dt else vh.to(dt)
        if x_out is None:
            x_out = x
        if nx_out is None:
            nx_out = nx
        if Bm == 0 or N == 0:
            return x_out, nx_out
        eps_val = torch.finfo(torch.float32).eps if eps1 is None else float(eps1)
        cc, smem = _device_caps(x.device)
        if N >= 256 and E == 128 and cc >= (8, 0) and smem >= (96 << 10):
            block_n, num_warps, num_stages = 128, 8, 1
        else:
            block_n, num_warps, num_stages = 64, 4, _cap_stages(x.device, 2)
        grid = (triton.cdiv(N, block_n) * Bm,)
        _col_attn_out_res_rmsnorm_kernel[grid](
            x, nx, kh_t, vh_t, wq_t, wo_t, x_out, nx_out,
            N, eps_val, 1.0 / math.sqrt(D),
            x.stride(0), x.stride(1), nx.stride(0), nx.stride(1),
            x_out.stride(0), x_out.stride(1), nx_out.stride(0), nx_out.stride(1),
            kh_t.stride(0), kh_t.stride(1), kh_t.stride(2),
            vh_t.stride(0), vh_t.stride(1), vh_t.stride(2),
            H=H, D=D, E=E, LK=LK, BLOCK_N=block_n, num_warps=num_warps, num_stages=num_stages,
        )
        return x_out, nx_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("col_attn_out_res_rmsnorm", exc)
        return _eager_col_attn_out_res_rmsnorm(x, nx, kh, vh, q_lin, out_lin, eps1, H, D, x_out, nx_out)


def _eager_bcast_attn_k4(q_buf: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
                         q_col_off: int, out: torch.Tensor | None,
                         cos: torch.Tensor | None, sin: torch.Tensor | None) -> torch.Tensor:
    m, N = q_buf.shape[0], q_buf.shape[1]
    H, _, D = ks.shape[1], ks.shape[2], ks.shape[3]
    E = H * D
    dt = q_buf.dtype
    q = q_buf[:, :, q_col_off : q_col_off + E].float().view(m, N, H, D)
    if cos is not None and sin is not None:
        qe, qo = q[..., 0::2], q[..., 1::2]
        c = cos.float()[:, None, None, :]
        s = sin.float()[:, None, None, :]
        q = torch.stack([qe * c - qo * s, qe * s + qo * c], dim=-1).flatten(-2)
    q4 = q.permute(1, 2, 0, 3)  # (N, H, m, D)
    k4 = ks.float().expand(N, -1, -1, -1)
    v4 = vs.float().expand(N, -1, -1, -1)
    o = sdpa(q4, k4, v4).to(dt).permute(2, 0, 1, 3).reshape(m, N, E)
    if out is None:
        return o
    out.copy_(o)
    return out


def bcast_attn_k4(q_buf: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
                  q_col_off: int = 0, out: torch.Tensor | None = None,
                  cos: torch.Tensor | None = None, sin: torch.Tensor | None = None) -> torch.Tensor:
    """Broadcast attention (Lk = 4) directly on q_buf (m, N, stride_n) -> out (m, N, E)."""
    if not HAS_TRITON or "bcast_attn_k4" in _BROKEN_KERNELS:
        return _eager_bcast_attn_k4(q_buf, ks, vs, q_col_off, out, cos, sin)
    try:
        m, N = q_buf.shape[0], q_buf.shape[1]
        H, _, D = ks.shape[1], ks.shape[2], ks.shape[3]
        E = H * D
        if out is None:
            out = torch.empty((m, N, E), device=q_buf.device, dtype=q_buf.dtype)
        if m == 0 or N == 0:
            return out
        ks_sn = 0 if ks.shape[0] == 1 else ks.stride(0)
        vs_sn = 0 if vs.shape[0] == 1 else vs.stride(0)
        apply_rope = cos is not None and sin is not None
        block_n = 32 if N <= 256 else 64
        m_tile = 32
        grid = (triton.cdiv(N, block_n) * triton.cdiv(m, m_tile), H)
        _bcast_attn_k4_kernel[grid](
            q_buf, ks, vs, cos if apply_rope else q_buf, sin if apply_rope else q_buf, out,
            m, N,
            q_buf.stride(0), q_buf.stride(1), q_col_off,
            ks_sn, ks.stride(1), ks.stride(2),
            vs_sn, vs.stride(1), vs.stride(2),
            out.stride(0), out.stride(1),
            1.0 / math.sqrt(D),
            D=D, APPLY_ROPE=apply_rope, BLOCK_N=block_n, M_TILE=m_tile, num_warps=4,
        )
        return out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("bcast_attn_k4", exc)
        return _eager_bcast_attn_k4(q_buf, ks, vs, q_col_off, out, cos, sin)


def _eager_bcast_out_res_rmsnorm_k4(
    q_buf: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    x: torch.Tensor, out_lin, eps1: float | None,
    q_col_off: int, x_out: torch.Tensor | None, nx_out: torch.Tensor | None,
    cos: torch.Tensor | None, sin: torch.Tensor | None,
):
    dt = x.dtype
    eps_val = torch.finfo(torch.float32).eps if eps1 is None else float(eps1)
    o = _eager_bcast_attn_k4(q_buf, ks, vs, q_col_off, None, cos, sin)
    wo = out_lin.weight if out_lin.weight.dtype == dt else out_lin.weight.to(dt)
    delta = F.linear(o, wo)
    x_new = (x.float() + delta.float()).to(dt)
    if x_out is None:
        x_out = x
    x_out.copy_(x_new)
    nx_new = F.rms_norm(x_new.float(), (x.shape[-1],), None, eps_val).to(dt)
    if nx_out is None:
        nx_out = nx_new
    else:
        nx_out.copy_(nx_new)
    return x_out, nx_out


def bcast_out_res_rmsnorm_k4(
    q_buf: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
    x: torch.Tensor, out_lin, eps1: float | None,
    q_col_off: int = 0, x_out: torch.Tensor | None = None, nx_out: torch.Tensor | None = None,
    cos: torch.Tensor | None = None, sin: torch.Tensor | None = None,
):
    """Fused broadcast attention (Lk = 4) + out_proj + res add + RMSNorm (zero o_buf)."""
    if not HAS_TRITON or "bcast_out_res_rmsnorm_k4" in _BROKEN_KERNELS:
        return _eager_bcast_out_res_rmsnorm_k4(q_buf, ks, vs, x, out_lin, eps1, q_col_off, x_out, nx_out, cos, sin)
    try:
        m, N, E = x.shape
        H, _, D = ks.shape[1], ks.shape[2], ks.shape[3]
        wo_t = _match_w(out_lin.weight, x.dtype)
        if x_out is None:
            x_out = x
        if nx_out is None:
            nx_out = torch.empty_like(x)
        if m == 0 or N == 0:
            return x_out, nx_out
        ks_sn = 0 if ks.shape[0] == 1 else ks.stride(0)
        vs_sn = 0 if vs.shape[0] == 1 else vs.stride(0)
        apply_rope = cos is not None and sin is not None
        eps_val = torch.finfo(torch.float32).eps if eps1 is None else float(eps1)
        block_n = 64
        grid = (triton.cdiv(N, block_n) * m,)
        _bcast_out_res_rmsnorm_k4_kernel[grid](
            q_buf, ks, vs, cos if apply_rope else q_buf, sin if apply_rope else q_buf,
            x, wo_t, x_out, nx_out,
            m, N,
            q_buf.stride(0), q_buf.stride(1), q_col_off,
            ks_sn, ks.stride(1), ks.stride(2),
            vs_sn, vs.stride(1), vs.stride(2),
            x.stride(0), x.stride(1), x_out.stride(0), x_out.stride(1), nx_out.stride(0), nx_out.stride(1),
            1.0 / math.sqrt(D), eps_val,
            H=H, D=D, E=E, APPLY_ROPE=apply_rope, BLOCK_N=block_n,
            num_warps=4, num_stages=_cap_stages(x.device, 2),
        )
        return x_out, nx_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("bcast_out_res_rmsnorm_k4", exc)
        return _eager_bcast_out_res_rmsnorm_k4(q_buf, ks, vs, x, out_lin, eps1, q_col_off, x_out, nx_out, cos, sin)


def _eager_gather_attn_q4(
    qs: torch.Tensor, kv_buf: torch.Tensor,
    k_col_off: int, v_col_off: int | None,
    ks: torch.Tensor | None, vs: torch.Tensor | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    m, N = kv_buf.shape[0], kv_buf.shape[1]
    H, _, D = qs.shape[1], qs.shape[2], qs.shape[3]
    E = H * D
    if v_col_off is None:
        v_col_off = E
    k = kv_buf[:, :, k_col_off : k_col_off + E].view(m, N, H, D).permute(1, 2, 0, 3).float()
    v = kv_buf[:, :, v_col_off : v_col_off + E].view(m, N, H, D).permute(1, 2, 0, 3).float()
    if ks is not None and vs is not None:
        k = torch.cat([ks.float(), k], dim=2)
        v = torch.cat([vs.float(), v], dim=2)
    o = sdpa(qs.float(), k, v).to(qs.dtype).transpose(1, 2).reshape(N, 4, E)
    if out is None:
        return o
    out.copy_(o)
    return out


def gather_attn_q4(
    qs: torch.Tensor, kv_buf: torch.Tensor,
    k_col_off: int = 0, v_col_off: int | None = None,
    ks: torch.Tensor | None = None, vs: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather attention (Lq = 4) directly on kv_buf (m, N, stride_n) -> (N, 4, E), optional 4 self K/V tokens."""
    if not HAS_TRITON or "gather_attn_q4" in _BROKEN_KERNELS:
        return _eager_gather_attn_q4(qs, kv_buf, k_col_off, v_col_off, ks, vs, out)
    try:
        m, N = kv_buf.shape[0], kv_buf.shape[1]
        H, _, D = qs.shape[1], qs.shape[2], qs.shape[3]
        E = H * D
        if v_col_off is None:
            v_col_off = E
        has_self = ks is not None and vs is not None
        if out is None:
            out = torch.empty((N, 4, E), device=qs.device, dtype=qs.dtype)
        if N == 0:
            return out
        block_n = 32 if N <= 4096 else 64
        num_warps = 4 if block_n == 32 else 8
        grid = (triton.cdiv(N, block_n), H)
        ks_t = ks if has_self else qs
        vs_t = vs if has_self else qs
        _gather_attn_q4_kernel[grid](
            qs, ks_t, vs_t, kv_buf, out,
            m, N,
            qs.stride(0), qs.stride(1), qs.stride(2),
            ks_t.stride(0), ks_t.stride(1), ks_t.stride(2),
            vs_t.stride(0), vs_t.stride(1), vs_t.stride(2),
            kv_buf.stride(0), kv_buf.stride(1), k_col_off, v_col_off,
            out.stride(0), out.stride(1),
            1.0 / math.sqrt(D),
            HAS_SELF=has_self, D=D, BLOCK_N=block_n, num_warps=num_warps,
        )
        return out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("gather_attn_q4", exc)
        return _eager_gather_attn_q4(qs, kv_buf, k_col_off, v_col_off, ks, vs, out)


def _eager_rope_perm_kv(kvq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                        k_out: torch.Tensor, v_out: torch.Tensor,
                        k_col_off: int, v_col_off: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    m, N = kvq.shape[0], kvq.shape[1]
    H, D = k_out.shape[1], k_out.shape[3]
    E = H * D
    if v_col_off is None:
        v_col_off = E
    k = kvq[:, :, k_col_off : k_col_off + E].float().view(m, N, H, D)
    ke, ko = k[..., 0::2], k[..., 1::2]
    c = cos.float()[:, None, None, :]
    s = sin.float()[:, None, None, :]
    k_rot = torch.stack([ke * c - ko * s, ke * s + ko * c], dim=-1).flatten(-2).to(kvq.dtype).permute(1, 2, 0, 3)
    v_raw = kvq[:, :, v_col_off : v_col_off + E].view(m, N, H, D).permute(1, 2, 0, 3)
    k_out.copy_(k_rot)
    v_out.copy_(v_raw)
    return k_out, v_out


def rope_perm_kv(kvq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 k_out: torch.Tensor, v_out: torch.Tensor,
                 k_col_off: int = 0, v_col_off: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused interleaved RoPE(K) + permute from (m, N, stride) to K, V (N, H, m, D) (may be a slice)."""
    if not HAS_TRITON or "rope_perm_kv" in _BROKEN_KERNELS:
        return _eager_rope_perm_kv(kvq, cos, sin, k_out, v_out, k_col_off, v_col_off)
    try:
        m, N = kvq.shape[0], kvq.shape[1]
        H, D = k_out.shape[1], k_out.shape[3]
        if v_col_off is None:
            v_col_off = H * D
        assert k_out.stride() == v_out.stride() and k_out.stride(3) == 1
        if m == 0 or N == 0:
            return k_out, v_out
        block_n = 32 if N <= 256 else 64
        m_tile = 32
        grid = (triton.cdiv(N, block_n) * triton.cdiv(m, m_tile), H)
        _rope_perm_kv_kernel[grid](
            kvq, cos, sin, k_out, v_out,
            m, N, kvq.stride(0), kvq.stride(1), k_col_off, v_col_off,
            k_out.stride(0), k_out.stride(1), k_out.stride(2),
            D=D, BLOCK_N=block_n, M_TILE=m_tile, num_warps=4,
        )
        return k_out, v_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("rope_perm_kv", exc)
        return _eager_rope_perm_kv(kvq, cos, sin, k_out, v_out, k_col_off, v_col_off)


def _eager_add_rowvec_rmsnorm(x_mne: torch.Tensor, v_ne: torch.Tensor, eps: float | None,
                              do_rms: bool, x_out: torch.Tensor | None, nx_out: torch.Tensor | None):
    dt = x_mne.dtype
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    x_new = (x_mne.float() + v_ne[None].float()).to(dt)
    if x_out is None:
        x_out = x_mne
    x_out.copy_(x_new)
    if do_rms:
        nx_new = F.rms_norm(x_new.float(), (x_mne.shape[-1],), None, eps_val).to(dt)
        if nx_out is None:
            nx_out = nx_new
        else:
            nx_out.copy_(nx_new)
        return x_out, nx_out
    return x_out


def add_rowvec_rmsnorm(x_mne: torch.Tensor, v_ne: torch.Tensor, eps: float | None,
                       do_rms: bool = True, x_out: torch.Tensor | None = None,
                       nx_out: torch.Tensor | None = None):
    """x_out[j, n, :] = x_mne[j, n, :] + v_ne[n, :] and optional RMSNorm -> nx_out."""
    if not HAS_TRITON or "add_rowvec_rmsnorm" in _BROKEN_KERNELS:
        return _eager_add_rowvec_rmsnorm(x_mne, v_ne, eps, do_rms, x_out, nx_out)
    try:
        m, nr, E = x_mne.shape
        if x_out is None:
            x_out = x_mne
        if do_rms and nx_out is None:
            nx_out = torch.empty_like(x_mne)
        if m == 0 or nr == 0:
            return (x_out, nx_out) if do_rms else x_out
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_n = 64
        nxo = nx_out if do_rms else x_out
        grid = (triton.cdiv(nr, block_n) * m,)
        _add_rowvec_rmsnorm_kernel[grid](
            x_mne, v_ne, x_out, nxo,
            nr, eps_val,
            x_mne.stride(0), x_mne.stride(1),
            x_out.stride(0), x_out.stride(1),
            nxo.stride(0), nxo.stride(1),
            E=E, DO_RMS=do_rms, BLOCK_N=block_n, num_warps=4,
        )
        return (x_out, nx_out) if do_rms else x_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("add_rowvec_rmsnorm", exc)
        return _eager_add_rowvec_rmsnorm(x_mne, v_ne, eps, do_rms, x_out, nx_out)


def can_fuse_cell_embed(cells_mod, dtype: torch.dtype, d, catg, stride: int, allow_cat: bool = False) -> bool:
    return (triton_enabled("triton_embed")
            and not any_broken("fused_cell_embed_zrn", "fused_cell_embed_mne")
            and dtype in (torch.float16, torch.bfloat16)
            and d is None and (allow_cat or catg is None) and stride == 1
            and cells_mod.cell_embed == "fourier"
            and tuple(cells_mod.offsets) == (0, 1, 3)
            and cells_mod.freq.shape == (3, 16)
            and cells_mod.n_ecdf_freq == 4
            and cells_mod.fourier.weight.shape[0] in (64, 128))


def _index_u16_as_unit_float(t: torch.Tensor, flat: torch.Tensor, vb: int | None = None) -> torch.Tensor:
    """Index a uint16 (or numeric) rank tensor along the last dim safely on CUDA (no index_cuda for UInt16)."""
    src = t.view(torch.int16) if t.dtype == torch.uint16 else t
    sel = src[vb, :, flat] if vb is not None else src[:, flat]
    if t.dtype == torch.uint16:
        return (sel.to(torch.int32) & 0xFFFF).float() * (1.0 / 65535.0)
    return sel.float() * (1.0 / 65535.0)


def _eager_embed_cells(cells_mod, zg: torch.Tensor, rg: torch.Tensor, ng: torch.Tensor,
                       cg: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    """Dtype-safe eager CellEmbedder matching the fused Triton kernel regardless of autocast or fp16 weights."""
    E = cells_mod.fourier.weight.shape[0]
    wf = cells_mod.fourier.weight
    wf = wf if wf.dtype == dtype else wf.to(dtype)
    bf = cells_mod.fourier.bias
    if bf is not None and bf.dtype != dtype:
        bf = bf.to(dtype)
    wm = cells_mod.meta.weight
    wm = wm if wm.dtype == dtype else wm.to(dtype)
    bm = cells_mod.meta.bias
    if bm is not None and bm.dtype != dtype:
        bm = bm.to(dtype)
    with torch.autocast(zg.device.type, enabled=False):
        if cg is not None and hasattr(cells_mod, "cat_fourier"):
            freq = torch.where(cg[..., None], cells_mod.cat_freq.float(), cells_mod.freq.float())
            ang = zg[..., None] * freq
            s, c = ang.sin(), ang.cos()
            cm = cg[..., None]
            num = torch.cat([s.masked_fill(cm, 0.0).sum(-2), c.masked_fill(cm, 0.0).sum(-2)], -1).to(dtype)
            cat = torch.cat([s.masked_fill(~cm, 0.0).sum(-2), c.masked_fill(~cm, 0.0).sum(-2)], -1).to(dtype)
            wcf = cells_mod.cat_fourier.weight
            wcf = wcf if wcf.dtype == dtype else wcf.to(dtype)
            bcf = cells_mod.cat_fourier.bias
            if bcf is not None and bcf.dtype != dtype:
                bcf = bcf.to(dtype)
            value = F.linear(num, wf, bf).float() + F.linear(cat, wcf, bcf).float()
        else:
            ang = zg[..., None] * cells_mod.freq.float()
            feat = torch.cat([ang.sin().sum(-2), ang.cos().sum(-2)], -1).to(dtype)
            value = F.linear(feat, wf, bf).float()
        k = torch.pi * 2.0 ** torch.arange(cells_mod.n_ecdf_freq, device=zg.device, dtype=torch.float32)
        rang = rg[..., None] * k
        meta = torch.cat([zg, ng, rang.sin().flatten(-2), rang.cos().flatten(-2)], -1).to(dtype)
        acc = value + F.linear(meta, wm, bm).float()
        ln_w = cells_mod.norm.weight.float() if cells_mod.norm.weight is not None else None
        ln_b = cells_mod.norm.bias.float() if cells_mod.norm.bias is not None else None
        return F.layer_norm(acc, (E,), ln_w, ln_b, float(cells_mod.norm.eps)).to(dtype)


def _eager_fused_cell_embed_mne(
    X_slice: torch.Tensor, r_slice: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
    perm: torch.Tensor | None, cells_mod, dtype: torch.dtype, lbl: torch.Tensor | None,
    col_start: int, col_end: int | None, out_buf: torch.Tensor | None, nx_buf: torch.Tensor | None,
    eps_rms: float | None, do_rms: bool, layout: str = "bmne", view: torch.Tensor | None = None,
):
    has_view = view is not None
    nr, m_base = X_slice.shape[-2], X_slice.shape[-1]
    m = perm.shape[1] if (perm is not None and perm.ndim == 2) else (perm.shape[0] if perm is not None else m_base)
    if col_end is None:
        col_end = m
    T_sub = col_end - col_start
    E = cells_mod.fourier.weight.shape[0]
    B = perm.shape[0] if (perm is not None and perm.ndim == 2) else (lbl.shape[0] if (lbl is not None and lbl.ndim == 3) else 1)
    j = torch.arange(col_start, col_end, device=X_slice.device)
    gidx = torch.stack([(j + o) % m for o in cells_mod.offsets], dim=-1)  # (T_sub, 3)
    if perm is not None:
        p2 = perm[None] if perm.ndim == 1 else perm
        gidx = p2[:, gidx]  # (B, T_sub, 3)
    else:
        gidx = gidx[None].expand(B, T_sub, 3)
    view_list = view.tolist() if has_view else None
    t_chunk = max(1, 262_144 // max(1, nr))
    if B == 0 or nr == 0 or T_sub == 0:
        out = torch.empty((B, nr, T_sub, E), device=X_slice.device, dtype=dtype)
    else:
        parts = []
        for b in range(B):
            vb = int(view_list[b]) if has_view else None
            sub_parts = []
            for c0 in range(0, T_sub, t_chunk):
                c1 = min(T_sub, c0 + t_chunk)
                tc = c1 - c0
                flat = gidx[b, c0:c1].reshape(-1)
                if has_view:
                    xf = X_slice[vb, :, flat].float()
                    mu = mean[vb, flat].float()[None]
                    sd = std[vb, flat].float()[None]
                    r = _index_u16_as_unit_float(r_slice, flat, vb=vb)
                else:
                    xf = X_slice[:, flat].float()
                    mu = mean[flat].float()[None]
                    sd = std[flat].float()[None]
                    r = _index_u16_as_unit_float(r_slice, flat, vb=None)
                nan = torch.isnan(xf)
                z = torch.where(nan | (sd == 0.0), 0.0, 5.0 * torch.tanh((xf - mu) / (sd + 1e-6) * 0.2))
                z = z.view(1, nr, tc, 3)
                r = r.view(1, nr, tc, 3)
                nan_f = nan.float().view(1, nr, tc, 3)
                sub_parts.append(_eager_embed_cells(cells_mod, z, r, nan_f, None, dtype)[0])  # (nr, tc, E)
            parts.append(sub_parts[0] if len(sub_parts) == 1 else torch.cat(sub_parts, dim=1))
        out = torch.stack(parts, 0)  # (B, nr, T_sub, E)
    if lbl is not None:
        lbl3 = lbl[None] if lbl.ndim == 2 else lbl
        out = (out.float() + lbl3[:, :, None, :].float()).to(dtype)
    if layout == "mbne":
        out = out.permute(2, 0, 1, 3).reshape(T_sub * B, nr, E).contiguous()
    else:
        out = out.transpose(1, 2).reshape(B * T_sub, nr, E).contiguous()
    want_shape = (T_sub * B, nr, E)
    if out_buf is None or out_buf.shape != want_shape or out_buf.dtype != dtype:
        out_buf = out
    else:
        out_buf.copy_(out)
    if do_rms:
        eps_r = torch.finfo(torch.float32).eps if eps_rms is None else float(eps_rms)
        nx = F.rms_norm(out.float(), (E,), None, eps_r).to(dtype)
        if nx_buf is None or nx_buf.shape != want_shape or nx_buf.dtype != dtype:
            nx_buf = nx
        else:
            nx_buf.copy_(nx)
        return out_buf, nx_buf
    return out_buf


def fused_cell_embed_mne(
    X_slice: torch.Tensor,
    r_slice: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    perm: torch.Tensor | None,
    cells_mod,
    dtype: torch.dtype,
    lbl: torch.Tensor | None = None,
    col_start: int = 0,
    col_end: int | None = None,
    out_buf: torch.Tensor | None = None,
    nx_buf: torch.Tensor | None = None,
    eps_rms: float | None = None,
    do_rms: bool = False,
    layout: str = "bmne",
    view: torch.Tensor | None = None,
):
    """Fused CellEmbedder -> (B*T_sub, nr, E) or (T_sub*B, nr, E) directly from (nr, m) or (V, nr, m) X_slice & uint16 r_slice."""
    if not HAS_TRITON or "fused_cell_embed_mne" in _BROKEN_KERNELS:
        return _eager_fused_cell_embed_mne(
            X_slice, r_slice, mean, std, perm, cells_mod, dtype, lbl, col_start, col_end,
            out_buf, nx_buf, eps_rms, do_rms, layout, view=view,
        )
    try:
        has_view = view is not None
        nr, m_base = X_slice.shape[-2], X_slice.shape[-1]
        m = perm.shape[1] if (perm is not None and perm.ndim == 2) else (perm.shape[0] if perm is not None else m_base)
        if col_end is None:
            col_end = m
        T_sub = col_end - col_start
        E = cells_mod.fourier.weight.shape[0]
        B = perm.shape[0] if (perm is not None and perm.ndim == 2) else (lbl.shape[0] if (lbl is not None and lbl.ndim == 3) else 1)
        w_sin, w_cos, w_m0, w_m1, freq, _, _, _ = cached_embed_weights(cells_mod, dtype)
        want_shape = (B * T_sub, nr, E)
        if layout == "mbne":
            out_sb, out_sm = nr * E, B * nr * E
        else:
            out_sb, out_sm = T_sub * nr * E, nr * E
        if out_buf is None or out_buf.shape != want_shape or out_buf.dtype != dtype:
            out_buf = torch.empty(want_shape, device=X_slice.device, dtype=dtype)
        if do_rms and (nx_buf is None or nx_buf.shape != want_shape or nx_buf.dtype != dtype):
            nx_buf = torch.empty(want_shape, device=X_slice.device, dtype=dtype)
        eps_r = torch.finfo(torch.float32).eps if eps_rms is None else float(eps_rms)
        has_perm = perm is not None
        perm_t = (perm.contiguous() if perm.ndim == 2 else perm[None].expand(B, m).contiguous()) if has_perm else X_slice
        view_t = view.contiguous() if has_view else perm_t
        x_sb = X_slice.stride(0) if has_view else 0
        x_sn = X_slice.stride(1) if has_view else X_slice.stride(0)
        r_sb = r_slice.stride(0) if has_view else 0
        r_sn = r_slice.stride(1) if has_view else r_slice.stride(0)
        m_sb = mean.stride(0) if has_view else 0
        has_lbl = lbl is not None
        if has_lbl:
            lbl_t = (lbl if lbl.ndim == 3 else lbl[None].expand(B, nr, E)).to(dtype).contiguous()
        else:
            lbl_t = out_buf
        block_n = 64
        if nr > 0 and B * T_sub > 0:
            grid = (triton.cdiv(nr, block_n) * (B * T_sub),)
            _fused_cell_embed_kernel[grid](
                X_slice, r_slice, mean, std, perm_t, view_t,
                freq, w_sin, w_cos, w_m0, w_m1,
                cells_mod.norm.weight, cells_mod.norm.bias, lbl_t,
                out_buf, nx_buf if do_rms else out_buf,
                B, nr, m, col_start, T_sub,
                x_sb, x_sn, r_sb, r_sn, m_sb,
                out_sb, out_sm,
                float(cells_mod.norm.eps), eps_r,
                HAS_PERM=has_perm, HAS_VIEW=has_view, HAS_LBL=has_lbl, DO_RMS=do_rms,
                E=E, BLOCK_N=block_n, num_warps=4, num_stages=_cap_stages(X_slice.device, 2),
            )
        return (out_buf, nx_buf) if do_rms else out_buf
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("fused_cell_embed_mne", exc)
        return _eager_fused_cell_embed_mne(
            X_slice, r_slice, mean, std, perm, cells_mod, dtype, lbl, col_start, col_end,
            out_buf, nx_buf, eps_rms, do_rms, layout, view=view,
        )


def _eager_fused_cell_embed_zrn(
    z: torch.Tensor, r: torch.Tensor, nan: torch.Tensor, cells_mod, dtype: torch.dtype,
    cat_mask: torch.Tensor | None, lbl: torch.Tensor | None, col_start: int, col_end: int | None,
    layout: str, out_buf: torch.Tensor | None, nx_buf: torch.Tensor | None,
    eps_rms: float | None, do_rms: bool, perm: torch.Tensor | None = None,
    view: torch.Tensor | None = None,
):
    B_in, N, M_base = z.shape
    B = perm.shape[0] if perm is not None else (view.shape[0] if view is not None else B_in)
    M = perm.shape[1] if perm is not None else M_base
    if col_end is None:
        col_end = M
    T_sub = col_end - col_start
    E = cells_mod.fourier.weight.shape[0]
    j = torch.arange(col_start, col_end, device=z.device)
    gidx = torch.stack([(j + o) % M for o in cells_mod.offsets], dim=-1)  # (T_sub, 3)
    view_list = view.tolist() if view is not None else None
    has_cat = cat_mask is not None and hasattr(cells_mod, "cat_fourier")
    t_chunk = max(1, 262_144 // max(1, N))
    if B == 0 or N == 0 or T_sub == 0:
        out = torch.empty((B, N, T_sub, E), device=z.device, dtype=dtype)
    else:
        parts = []
        for b in range(B):
            vb = int(view_list[b]) if view_list is not None else (0 if B_in == 1 else b)
            zb = z[vb]
            rb = r[vb]
            nb = nan[vb]
            cat_b = (cat_mask[b] if cat_mask.shape[0] > 1 else cat_mask[0]) if has_cat else None
            sub_parts = []
            for c0 in range(0, T_sub, t_chunk):
                c1 = min(T_sub, c0 + t_chunk)
                tc = c1 - c0
                g_c = gidx[c0:c1]  # (tc, 3)
                flat = (perm[b, g_c] if perm is not None else g_c).reshape(-1)
                zg = zb[:, flat].float().view(1, N, tc, 3)
                rg = rb[:, flat].float().view(1, N, tc, 3)
                ng = nb[:, flat].float().view(1, N, tc, 3)
                cg = cat_b[g_c.reshape(-1)].bool().view(1, 1, tc, 3) if has_cat else None
                sub_parts.append(_eager_embed_cells(cells_mod, zg, rg, ng, cg, dtype)[0])  # (N, tc, E)
            parts.append(sub_parts[0] if len(sub_parts) == 1 else torch.cat(sub_parts, dim=1))
        out = torch.stack(parts, 0)  # (B, N, T_sub, E)
    if lbl is not None:
        out = (out.float() + lbl[:, :, None, :].float()).to(dtype)
    if layout == "mbne":
        out = out.permute(2, 0, 1, 3).reshape(T_sub * B, N, E).contiguous()
        want_shape = (T_sub * B, N, E)
    elif layout == "bmne":
        out = out.transpose(1, 2).reshape(B * T_sub, N, E).contiguous()
        want_shape = (B * T_sub, N, E)
    else:
        want_shape = (B, N, T_sub, E)
    if out_buf is None or out_buf.shape != want_shape or out_buf.dtype != dtype:
        out_buf = out
    else:
        out_buf.copy_(out)
    if do_rms:
        eps_r = torch.finfo(torch.float32).eps if eps_rms is None else float(eps_rms)
        nx = F.rms_norm(out.float(), (E,), None, eps_r).to(dtype)
        if nx_buf is None or nx_buf.shape != want_shape or nx_buf.dtype != dtype:
            nx_buf = nx
        else:
            nx_buf.copy_(nx)
        return out_buf, nx_buf
    return out_buf


def fused_cell_embed_zrn(
    z: torch.Tensor,
    r: torch.Tensor,
    nan: torch.Tensor,
    cells_mod,
    dtype: torch.dtype,
    cat_mask: torch.Tensor | None = None,
    lbl: torch.Tensor | None = None,
    col_start: int = 0,
    col_end: int | None = None,
    layout: str = "bnme",
    out_buf: torch.Tensor | None = None,
    nx_buf: torch.Tensor | None = None,
    eps_rms: float | None = None,
    do_rms: bool = False,
    perm: torch.Tensor | None = None,
    view: torch.Tensor | None = None,
):
    """Fused CellEmbedder from normalized (z, r, nan) (B or V, N, M) fp32 -> bnme / bmne / mbne."""
    if not HAS_TRITON or "fused_cell_embed_zrn" in _BROKEN_KERNELS:
        return _eager_fused_cell_embed_zrn(
            z, r, nan, cells_mod, dtype, cat_mask, lbl, col_start, col_end,
            layout, out_buf, nx_buf, eps_rms, do_rms, perm, view=view,
        )
    try:
        B_in, N, M_base = z.shape
        B = perm.shape[0] if perm is not None else (view.shape[0] if view is not None else B_in)
        M = perm.shape[1] if perm is not None else M_base
        if col_end is None:
            col_end = M
        T_sub = col_end - col_start
        E = cells_mod.fourier.weight.shape[0]
        w_sin, w_cos, w_m0, w_m1, freq, cw_sin, cw_cos, cat_freq = cached_embed_weights(cells_mod, dtype)
        has_cat = cat_mask is not None and cw_sin is not None
        has_perm = perm is not None
        has_view = view is not None
        if layout == "mbne":
            want_shape = (T_sub * B, N, E)
            out_sb, out_sm, out_sn = N * E, B * N * E, E
        elif layout == "bmne":
            want_shape = (B * T_sub, N, E)
            out_sb, out_sm, out_sn = T_sub * N * E, N * E, E
        else:
            want_shape = (B, N, T_sub, E)
            out_sb, out_sm, out_sn = N * T_sub * E, E, T_sub * E
        if out_buf is None or out_buf.shape != want_shape or out_buf.dtype != dtype:
            out_buf = torch.empty(want_shape, device=z.device, dtype=dtype)
        if do_rms and (nx_buf is None or nx_buf.shape != want_shape or nx_buf.dtype != dtype):
            nx_buf = torch.empty(want_shape, device=z.device, dtype=dtype)
        eps_r = torch.finfo(torch.float32).eps if eps_rms is None else float(eps_rms)
        has_lbl = lbl is not None
        lbl_t = lbl.to(dtype).contiguous() if has_lbl else out_buf
        cat_i8 = cat_mask.to(torch.int8).contiguous() if has_cat else out_buf
        perm_t = perm.contiguous() if has_perm else out_buf
        view_t = view.contiguous() if has_view else perm_t
        z_sb = z.stride(0) if has_view else (0 if (B_in == 1 and B > 1) else z.stride(0))
        r_sb = r.stride(0) if has_view else (0 if (B_in == 1 and B > 1) else r.stride(0))
        n_sb = nan.stride(0) if has_view else (0 if (B_in == 1 and B > 1) else nan.stride(0))
        block_n = 64
        if N > 0 and B * T_sub > 0:
            grid = (triton.cdiv(N, block_n) * (B * T_sub),)
            _fused_cell_embed_zrn_kernel[grid](
                z, r, nan, cat_i8, perm_t, view_t,
                freq, cat_freq if has_cat else freq,
                w_sin, w_cos, cw_sin if has_cat else w_sin, cw_cos if has_cat else w_cos, w_m0, w_m1,
                cells_mod.norm.weight, cells_mod.norm.bias, lbl_t,
                out_buf, nx_buf if do_rms else out_buf,
                B, N, M, col_start, T_sub,
                z_sb, z.stride(1), z.stride(2),
                r_sb, r.stride(1), r.stride(2),
                n_sb, nan.stride(1), nan.stride(2),
                out_sb, out_sm, out_sn,
                float(cells_mod.norm.eps), eps_r,
                HAS_CAT=has_cat, HAS_LBL=has_lbl, DO_RMS=do_rms, HAS_PERM=has_perm, HAS_VIEW=has_view,
                E=E, BLOCK_N=block_n, num_warps=4, num_stages=_cap_stages(z.device, 2),
            )
        return (out_buf, nx_buf) if do_rms else out_buf
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("fused_cell_embed_zrn", exc)
        return _eager_fused_cell_embed_zrn(
            z, r, nan, cells_mod, dtype, cat_mask, lbl, col_start, col_end,
            layout, out_buf, nx_buf, eps_rms, do_rms, perm, view=view,
        )


def can_fuse_softmax_scaling(scaling_mod, dtype: torch.dtype) -> bool:
    return (scaling_mod is not None
            and triton_enabled("triton_scale")
            and not is_broken("split_softmax_scaling")
            and dtype in (torch.float16, torch.bfloat16)
            and scaling_mod.head_dim in (32, 64, 128)
            and scaling_mod.mod[0].weight.shape[0] in (32, 64, 128))


def _eager_split_softmax_scaling(
    q_src: torch.Tensor, scaling_mod, n_keys: int, q_col_off: int, out: torch.Tensor | None,
) -> torch.Tensor:
    B, L = q_src.shape[0], q_src.shape[1]
    H, D = scaling_mod.n_heads, scaling_mod.head_dim
    q = q_src[:, :, q_col_off : q_col_off + H * D].contiguous().view(B, L, H, D).transpose(1, 2)
    res = scaling_mod(q, n_keys).to(q_src.dtype)
    if out is None:
        return res
    out.copy_(res)
    return out


def split_softmax_scaling(
    q_src: torch.Tensor, scaling_mod, n_keys: int, q_col_off: int = 0, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused split + SoftmaxScaling: q_src (B, L, stride) -> out (B, H, L, D) contiguous."""
    if not HAS_TRITON or "split_softmax_scaling" in _BROKEN_KERNELS:
        return _eager_split_softmax_scaling(q_src, scaling_mod, n_keys, q_col_off, out)
    try:
        B, L = q_src.shape[0], q_src.shape[1]
        H, D = scaling_mod.n_heads, scaling_mod.head_dim
        HID = scaling_mod.mod[0].weight.shape[0]
        dt = q_src.dtype
        base = scaling_mod.cached_base(n_keys, dt, q_src.device).to(dt).view(H, D).contiguous()
        w1_t = _match_w(scaling_mod.mod[0].weight, dt)
        b1 = scaling_mod.mod[0].bias.contiguous()
        w2_t = _match_w(scaling_mod.mod[2].weight, dt)
        b2 = scaling_mod.mod[2].bias.contiguous()
        if out is None:
            out = torch.empty((B, H, L, D), device=q_src.device, dtype=dt)
        if L == 0 or B * H == 0:
            return out
        block_l = 64
        grid = (triton.cdiv(L, block_l) * (B * H),)
        _split_softmax_scaling_kernel[grid](
            q_src, base, w1_t, b1, w2_t, b2, out,
            L, q_src.stride(0), q_src.stride(1), q_col_off,
            H=H, D=D, HID=HID, BLOCK_L=block_l, num_warps=4, num_stages=_cap_stages(q_src.device, 2),
        )
        return out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("split_softmax_scaling", exc)
        return _eager_split_softmax_scaling(q_src, scaling_mod, n_keys, q_col_off, out)


def _eager_kv_split_2d(
    src: torch.Tensor, H: int, D: int, k_col_off: int, v_col_off: int | None,
    k_out: torch.Tensor | None, v_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L = src.shape[0], src.shape[1]
    E = H * D
    if v_col_off is None:
        v_col_off = k_col_off + E
    k = src[:, :, k_col_off : k_col_off + E].contiguous().view(B, L, H, D).transpose(1, 2)
    v = src[:, :, v_col_off : v_col_off + E].contiguous().view(B, L, H, D).transpose(1, 2)
    if k_out is None:
        k_out = k.contiguous()
    else:
        k_out.copy_(k)
    if v_out is None:
        v_out = v.contiguous()
    else:
        v_out.copy_(v)
    return k_out, v_out


def kv_split_2d(
    src: torch.Tensor, H: int, D: int, k_col_off: int = 0, v_col_off: int | None = None,
    k_out: torch.Tensor | None = None, v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused (B, L, stride) -> contiguous K, V (B, H, L, D)."""
    if not HAS_TRITON or "kv_split_2d" in _BROKEN_KERNELS:
        return _eager_kv_split_2d(src, H, D, k_col_off, v_col_off, k_out, v_out)
    try:
        B, L = src.shape[0], src.shape[1]
        if v_col_off is None:
            v_col_off = k_col_off + H * D
        if k_out is None:
            k_out = torch.empty((B, H, L, D), device=src.device, dtype=src.dtype)
        if v_out is None:
            v_out = torch.empty((B, H, L, D), device=src.device, dtype=src.dtype)
        if L == 0 or B * H == 0:
            return k_out, v_out
        block_l = 64
        grid = (triton.cdiv(L, block_l) * (B * H),)
        _kv_split_2d_kernel[grid](
            src, k_out, v_out, L, src.stride(0), src.stride(1), k_col_off, v_col_off,
            H=H, D=D, BLOCK_L=block_l, num_warps=4, num_stages=_cap_stages(src.device, 2),
        )
        return k_out, v_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("kv_split_2d", exc)
        return _eager_kv_split_2d(src, H, D, k_col_off, v_col_off, k_out, v_out)


def _eager_res_add_rmsnorm_f32_f16(
    x_f32: torch.Tensor, delta_f16: torch.Tensor, eps: float | None,
    do_norm: bool, nx_out: torch.Tensor | None,
):
    x_f32.add_(delta_f16.float())
    if do_norm:
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        nx = F.rms_norm(x_f32, (x_f32.shape[-1],), None, eps_val).to(delta_f16.dtype)
        if nx_out is None:
            nx_out = nx
        else:
            nx_out.copy_(nx)
        return x_f32, nx_out
    return x_f32


def res_add_rmsnorm_f32_f16(
    x_f32: torch.Tensor, delta_f16: torch.Tensor, eps: float | None,
    do_norm: bool = True, nx_out: torch.Tensor | None = None,
):
    """Exact fp32 in-place residual add x_f32 += delta_f16 and optional fp16 FoldedRMSNorm -> nx_out."""
    if not HAS_TRITON or "res_add_rmsnorm_f32_f16" in _BROKEN_KERNELS:
        return _eager_res_add_rmsnorm_f32_f16(x_f32, delta_f16, eps, do_norm, nx_out)
    try:
        E = x_f32.shape[-1]
        M = x_f32.numel() // E
        if do_norm and nx_out is None:
            nx_out = torch.empty_like(delta_f16)
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_m = 32 if E >= 512 else 64
        grid = (triton.cdiv(M, block_m),)
        _res_add_rmsnorm_f32_f16_kernel[grid](
            x_f32.reshape(M, E), delta_f16.reshape(M, E), (nx_out if do_norm else delta_f16).reshape(M, E),
            M, eps_val, E=E, DO_NORM=do_norm, BLOCK_M=block_m, num_warps=4,
        )
        return (x_f32, nx_out) if do_norm else x_f32
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("res_add_rmsnorm_f32_f16", exc)
        return _eager_res_add_rmsnorm_f32_f16(x_f32, delta_f16, eps, do_norm, nx_out)


def _eager_rmsnorm_f32_to_f16(x_f32: torch.Tensor, eps: float | None, dtype: torch.dtype,
                              nx_out: torch.Tensor | None) -> torch.Tensor:
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    nx = F.rms_norm(x_f32.float(), (x_f32.shape[-1],), None, eps_val).to(dtype)
    if nx_out is None:
        return nx
    nx_out.copy_(nx)
    return nx_out


def rmsnorm_f32_to_f16(x_f32: torch.Tensor, eps: float | None, dtype: torch.dtype,
                       nx_out: torch.Tensor | None = None) -> torch.Tensor:
    """FoldedRMSNorm(x_f32) -> fp16/bf16 directly without fp32 intermediate."""
    if not HAS_TRITON or "rmsnorm_f32_to_f16" in _BROKEN_KERNELS:
        return _eager_rmsnorm_f32_to_f16(x_f32, eps, dtype, nx_out)
    try:
        E = x_f32.shape[-1]
        M = x_f32.numel() // E
        if nx_out is None:
            nx_out = torch.empty(x_f32.shape, device=x_f32.device, dtype=dtype)
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_m = 32 if E >= 512 else 64
        grid = (triton.cdiv(M, block_m),)
        _rmsnorm_f32_to_f16_kernel[grid](
            x_f32.reshape(M, E), nx_out.reshape(M, E), M, eps_val, E=E, BLOCK_M=block_m, num_warps=4,
        )
        return nx_out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("rmsnorm_f32_to_f16", exc)
        return _eager_rmsnorm_f32_to_f16(x_f32, eps, dtype, nx_out)


def _eager_lse_merge_inplace(o_acc: torch.Tensor, lse_acc: torch.Tensor, out_c: torch.Tensor, lse_c: torch.Tensor):
    alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
    o_acc.add_(alpha * (out_c.float() - o_acc))
    lse_acc.copy_(torch.logaddexp(lse_acc, lse_c))


def lse_merge_inplace(o_acc: torch.Tensor, lse_acc: torch.Tensor, out_c: torch.Tensor, lse_c: torch.Tensor):
    """Fused exact online FlashAttention-LSE merge in place on (B, H, Lq, D) fp32 and (B, H, Lq) fp32."""
    if not HAS_TRITON or "lse_merge_inplace" in _BROKEN_KERNELS:
        _eager_lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
        return
    try:
        D = o_acc.shape[-1]
        N_rows = lse_acc.numel()
        block_r = 64
        grid = (triton.cdiv(N_rows, block_r),)
        _lse_merge_inplace_kernel[grid](
            o_acc.reshape(N_rows, D), lse_acc.reshape(N_rows),
            out_c.reshape(N_rows, D), lse_c.reshape(N_rows),
            N_rows, D=D, BLOCK_R=block_r, num_warps=4,
        )
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("lse_merge_inplace", exc)
        _eager_lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)


def can_fuse_hedgehog(attn_mod, dtype: torch.dtype) -> bool:
    return (triton_enabled("triton_hedgehog")
            and not any_broken("hedgehog_attend", "hedgehog_build_state_kv")
            and dtype in (torch.float16, torch.bfloat16)
            and attn_mod.head_dim in (16, 32, 64)
            and (attn_mod.feat_dim // 2) in (16, 32, 64))


def _eager_hedgehog_attend(q_raw: torch.Tensor, attn_mod, kv_state: torch.Tensor, k_mean: torch.Tensor,
                           out: torch.Tensor | None) -> torch.Tensor:
    B, L, E = q_raw.shape
    with torch.autocast(q_raw.device.type, enabled=False):
        phi_q = attn_mod._phi(attn_mod.split(q_raw))
        num = torch.matmul(phi_q, kv_state.float())
        den = torch.matmul(phi_q, k_mean.float().unsqueeze(-1)).clamp_min(1e-6)
        o = (num / den).to(q_raw.dtype).transpose(1, 2).reshape(B, L, E)
    if out is None:
        return o
    out.copy_(o)
    return out


def hedgehog_attend(q_raw: torch.Tensor, attn_mod, kv_state: torch.Tensor, k_mean: torch.Tensor,
                    out: torch.Tensor | None = None) -> torch.Tensor:
    """Fused Hedgehog attend: q_raw (B, L, E) -> o (B, L, E) in exact IEEE fp32 (zero (B,H,L,F) VRAM)."""
    if not HAS_TRITON or "hedgehog_attend" in _BROKEN_KERNELS:
        return _eager_hedgehog_attend(q_raw, attn_mod, kv_state, k_mean, out)
    try:
        B, L, _ = q_raw.shape
        H, D, half_f = attn_mod.n_heads, attn_mod.head_dim, attn_mod.feat_dim // 2
        w_eff, fb = cached_hedgehog_weights(attn_mod)
        kvs = kv_state.float().contiguous()
        km = k_mean.float().contiguous()
        if out is None:
            out = torch.empty_like(q_raw)
        if L == 0 or B * H == 0:
            return out
        block_l = 64
        grid = (triton.cdiv(L, block_l) * (B * H),)
        _hedgehog_attend_kernel[grid](
            q_raw, w_eff, fb, kvs, km, out,
            L, q_raw.stride(0), q_raw.stride(1),
            H=H, D=D, HALF_F=half_f, BLOCK_L=block_l,
            num_warps=4, num_stages=_cap_stages(q_raw.device, 2),
        )
        return out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("hedgehog_attend", exc)
        return _eager_hedgehog_attend(q_raw, attn_mod, kv_state, k_mean, out)


def _eager_hedgehog_build_state_kv(kv_raw: torch.Tensor, attn_mod, k_col_off: int, v_col_off: int | None):
    B, L, _ = kv_raw.shape
    H, D, F_dim = attn_mod.n_heads, attn_mod.head_dim, attn_mod.feat_dim
    E = H * D
    if v_col_off is None:
        v_col_off = k_col_off + E
    chunk = getattr(attn_mod, "INFER_CHUNK", 16_384)
    kv_state = torch.zeros(B, H, F_dim, D, device=kv_raw.device, dtype=torch.float32)
    k_sum = torch.zeros(B, H, F_dim, device=kv_raw.device, dtype=torch.float32)
    with torch.autocast(kv_raw.device.type, enabled=False):
        for i in range(0, L, chunk):
            sl = kv_raw[:, i : i + chunk]
            k_h = attn_mod.split(sl[:, :, k_col_off : k_col_off + E])
            v_h = attn_mod.split(sl[:, :, v_col_off : v_col_off + E])
            phi_k = attn_mod._phi(k_h)
            kv_state.add_(torch.matmul(phi_k.transpose(-2, -1), v_h.float()))
            k_sum.add_(phi_k.sum(dim=2))
    inv_n = 1.0 / L
    return kv_state.mul_(inv_n), k_sum.mul_(inv_n)


def hedgehog_build_state_kv(kv_raw: torch.Tensor, attn_mod, k_col_off: int = 0, v_col_off: int | None = None):
    """Fused Hedgehog state build from kv_raw (B, L, 2*E) -> (kv_state, k_mean) in exact IEEE fp32."""
    if not HAS_TRITON or "hedgehog_build_state_kv" in _BROKEN_KERNELS:
        return _eager_hedgehog_build_state_kv(kv_raw, attn_mod, k_col_off, v_col_off)
    try:
        B, L, _ = kv_raw.shape
        H, D, F_dim = attn_mod.n_heads, attn_mod.head_dim, attn_mod.feat_dim
        half_f = F_dim // 2
        if v_col_off is None:
            v_col_off = k_col_off + H * D
        w_eff, fb = cached_hedgehog_weights(attn_mod)
        chunk_l = 256 if L <= 4096 else 1024
        n_chunks = triton.cdiv(L, chunk_l)
        pkvs = torch.empty((B, H, n_chunks, F_dim, D), device=kv_raw.device, dtype=torch.float32)
        pkm = torch.empty((B, H, n_chunks, F_dim), device=kv_raw.device, dtype=torch.float32)
        grid = (n_chunks * (B * H),)
        _hedgehog_build_state_partial_kernel[grid](
            kv_raw, w_eff, fb, pkvs, pkm,
            L, kv_raw.stride(0), kv_raw.stride(1), k_col_off, v_col_off, n_chunks,
            H=H, D=D, HALF_F=half_f, CHUNK_L=chunk_l, BLOCK_L=64,
            num_warps=4, num_stages=_cap_stages(kv_raw.device, 2),
        )
        inv_n = 1.0 / L
        if n_chunks == 1:
            return pkvs[:, :, 0].mul_(inv_n), pkm[:, :, 0].mul_(inv_n)
        return pkvs.sum(dim=2).mul_(inv_n), pkm.sum(dim=2).mul_(inv_n)
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("hedgehog_build_state_kv", exc)
        return _eager_hedgehog_build_state_kv(kv_raw, attn_mod, k_col_off, v_col_off)


def _eager_pack_reg_moments_v(
    zf: torch.Tensor, c: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
    sc: torch.Tensor, sc2: torch.Tensor, head_dim: int, dtype: torch.dtype,
) -> torch.Tensor:
    B, N = zf.shape
    kc = c.shape[0]
    s1_ = s1.reshape(B, 1, 1)
    s2_ = s2.reshape(B, 1, 1)
    sc_ = sc.reshape(B, 1, kc)
    sc2_ = sc2.reshape(B, 1, kc)
    dz = zf[..., None] - c
    v = torch.cat([zf[..., None] / s1_, (zf * zf)[..., None] / s2_, dz / sc_, (dz * dz) / sc2_], dim=-1)
    if v.shape[-1] < head_dim:
        v = F.pad(v, (0, head_dim - v.shape[-1]))
    return v.to(dtype)


def pack_reg_moments_v(
    zf: torch.Tensor, c: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
    sc: torch.Tensor, sc2: torch.Tensor, head_dim: int, dtype: torch.dtype,
) -> torch.Tensor:
    """Pack shifted regression moment basis into (B, N, head_dim) fp16/bf16 in one Triton kernel."""
    if not HAS_TRITON or "pack_reg_moments_v" in _BROKEN_KERNELS:
        return _eager_pack_reg_moments_v(zf, c, s1, s2, sc, sc2, head_dim, dtype)
    try:
        B, N = zf.shape
        kc = c.shape[0]
        v = torch.empty((B, N, head_dim), device=zf.device, dtype=dtype)
        if N == 0 or B == 0:
            return v
        block_n = 256
        grid = (triton.cdiv(N, block_n) * B,)
        _pack_reg_moments_v_kernel[grid](
            zf.contiguous(), c.contiguous(), s1.reshape(B).contiguous(), s2.reshape(B).contiguous(),
            sc.reshape(B, kc).contiguous(), sc2.reshape(B, kc).contiguous(), v,
            N, KC=kc, DH=head_dim, BLOCK_N=block_n, num_warps=4,
        )
        return v
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("pack_reg_moments_v", exc)
        return _eager_pack_reg_moments_v(zf, c, s1, s2, sc, sc2, head_dim, dtype)


def _eager_rmsnorm_3d(x: torch.Tensor, eps: float | None, out: torch.Tensor | None) -> torch.Tensor:
    eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
    nx = F.rms_norm(x.float(), (x.shape[-1],), None, eps_val).to(x.dtype)
    if out is None:
        return nx
    out.copy_(nx)
    return out


def rmsnorm_3d(x: torch.Tensor, eps: float | None, out: torch.Tensor | None = None) -> torch.Tensor:
    """FoldedRMSNorm directly on contiguous or strided 3D (Bm, N, E) -> contiguous out (zero copy)."""
    if not HAS_TRITON or "rmsnorm_3d" in _BROKEN_KERNELS:
        return _eager_rmsnorm_3d(x, eps, out)
    try:
        Bm, N, E = x.shape
        if out is None:
            out = torch.empty((Bm, N, E), device=x.device, dtype=x.dtype)
        if Bm == 0 or N == 0:
            return out
        eps_val = torch.finfo(torch.float32).eps if eps is None else float(eps)
        block_n = 64
        grid = (triton.cdiv(N, block_n) * Bm,)
        _rmsnorm_3d_kernel[grid](
            x, out, N, eps_val,
            x.stride(0), x.stride(1), out.stride(0), out.stride(1),
            E=E, BLOCK_N=block_n, num_warps=4,
        )
        return out
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("rmsnorm_3d", exc)
        return _eager_rmsnorm_3d(x, eps, out)


def _eager_gelu_inplace(x: torch.Tensor) -> torch.Tensor:
    x.copy_(F.gelu(x.float()).to(x.dtype))
    return x


def gelu_inplace(x: torch.Tensor) -> torch.Tensor:
    """Exact in-place GELU on contiguous CUDA fp16/bf16 tensor (avoids temp allocation in ICL MLP)."""
    if not HAS_TRITON or "gelu_inplace" in _BROKEN_KERNELS:
        return _eager_gelu_inplace(x)
    try:
        N_elems = x.numel()
        block = 1024
        grid = (triton.cdiv(N_elems, block),)
        _gelu_inplace_kernel[grid](x.reshape(N_elems), N_elems, BLOCK=block, num_warps=4)
        return x
    except Exception as exc:
        if _is_oom(exc):
            raise
        _mark_broken("gelu_inplace", exc)
        return _eager_gelu_inplace(x)
