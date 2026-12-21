"""Building blocks shared by the three stages of the model.

Tensors are (batch, sequence, dim) unless a name says otherwise. Attention runs through
F.scaled_dot_product_attention, so the same code uses flash kernels on GPU and fused CPU kernels.
"""

import math
import os
from collections import OrderedDict
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


_FUSE_DISABLED = ["", frozenset([""])]


def fuse_enabled(name):
    """Private A/B switch, read at runtime; comma-separated lever names (the parsed set is cached per value)."""
    env = os.environ.get("LIGHTPFN_FUSE_DISABLE", "")
    if env != _FUSE_DISABLED[0]:
        _FUSE_DISABLED[1] = frozenset(env.split(","))
        _FUSE_DISABLED[0] = env
    return name not in _FUSE_DISABLED[1]


def _stream_key(device):
    # Tables created on one stream must not be read before completion on another.
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None


def checkpoint_training(module, function, *args, **kwargs):
    """Recompute activations only for opted-in training modules with autograd enabled.

    Non-reentrant checkpointing supports parameter gradients even when inputs do not require
    them, and preserves the forward autocast context and RNG state during recomputation.
    The flag is a plain attribute, never a parameter or buffer.
    """
    if getattr(module, "grad_checkpoint", False) and module.training and torch.is_grad_enabled():
        return checkpoint(function, *args, use_reentrant=False, **kwargs)
    return function(*args, **kwargs)


class MLP(nn.Module):
    """Two-layer GELU feed-forward block; the output projection starts at zero so every residual
    block starts as the identity (as in TabPFN-3)."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class SoftmaxScaling(nn.Module):
    """Scales attention queries as a function of the number of keys n (TabPFN-3 SoftmaxScalingMLP):
    q * base(log n) * (1 + tanh(mod(q))). Keeps attention sharp when the context grows far beyond
    the lengths seen in training. base starts at 1 so the layer starts as a no-op."""

    def __init__(self, n_heads, head_dim, hidden=64, base_cap=0.0, base_mode="legacy"):
        super().__init__()
        if not math.isfinite(base_cap) or base_cap < 0:
            raise ValueError("base_cap must be finite and nonnegative")
        self.base_cap = base_cap
        if base_mode not in ("legacy", "atan") or (base_mode != "legacy" and base_cap):
            raise ValueError("base_mode must be legacy or atan; smooth mode excludes a hard cap")
        self.base_mode = base_mode
        self.n_heads, self.head_dim = n_heads, head_dim
        self.base = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, n_heads * head_dim))
        self.mod = nn.Sequential(nn.Linear(head_dim, hidden), nn.GELU(), nn.Linear(hidden, head_dim))
        nn.init.zeros_(self.base[2].weight)
        nn.init.ones_(self.base[2].bias)
        nn.init.zeros_(self.mod[2].weight)
        nn.init.zeros_(self.mod[2].bias)

    def effective_base(self, raw):
        """atan: (-4, 4), f(1)=f'(1)=1, no trainable/buffer state.

        With b=tan(pi/8), a=(pi/8)*(1+b*b), f(x)=8/pi*atan(a*(x-1)+b).
        f'(x)=8*a/pi/(1+(a*(x-1)+b)**2)>0 for every finite real x.
        Evaluate reduced-precision inputs in fp32; finite arithmetic still rounds
        extreme outputs to the endpoints and can underflow extreme gradients.
        """
        if self.base_mode == "atan":
            x = raw.float() if raw.dtype in (torch.bfloat16, torch.float16) else raw
            b = math.tan(math.pi / 8)
            a = math.pi / 8 * (1 + b * b)
            return ((8 / math.pi) * torch.atan(a * (x - 1) + b)).to(raw.dtype)
        return raw.clamp(-self.base_cap, self.base_cap) if self.base_cap else raw

    def _clear_base_cache(self):
        self.__dict__.pop("_base_cache", None)

    def _apply(self, fn, recurse=True):
        self._clear_base_cache()
        return super()._apply(fn, recurse)

    def train(self, mode=True):
        self._clear_base_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_base_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_base_cache", None)
        return state

    def cached_base(self, n, dtype, device):
        """Return (1, H, 1, D) effective base tensor for context length n, cached at inference."""
        ac = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        key = (max(n, 2), dtype, device, ac, self.base_mode, self.base_cap, _stream_key(device))
        cache = self.__dict__.setdefault("_base_cache", OrderedDict())
        base = cache.get(key)
        if base is not None:
            cache.move_to_end(key)
            return base
        in_dt = dtype if ac is not None else self.base[0].weight.dtype
        logn = torch.full((1, 1), math.log(max(n, 2)), device=device, dtype=in_dt)
        base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim)).detach()
        cache[key] = base
        if len(cache) > 32:
            cache.popitem(last=False)
        return base

    def forward(self, q, n):
        """q: (B, H, L, D) queries, n: number of keys (int or (B,) tensor of per-task counts)."""
        if isinstance(n, torch.Tensor):
            logn = n.to(device=q.device, dtype=torch.float32).clamp_min(2).log().to(q.dtype)[:, None]
            base = self.effective_base(self.base(logn).view(q.shape[0], self.n_heads, 1, self.head_dim))
        else:
            cached = not self.training and not torch.is_grad_enabled() and fuse_enabled("scale")
            base = None
            if cached:
                base = self.cached_base(n, q.dtype, q.device)
            elif torch.compiler.is_compiling():
                # Under torch.compile (training, --compile all/block) math.log on the symbolic n would specialize the
                # graph on every context length (a recompile per n, then eager after the cache limit). Tensor log in
                # fp32 instead; eager and inference keep the exact legacy value below.
                logn = (torch.ones((1, 1), device=q.device, dtype=torch.float32) * n).clamp_min(2).log().to(q.dtype)
                base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim))
            if base is None:
                logn = torch.full((1, 1), math.log(max(n, 2)), device=q.device, dtype=q.dtype)
                base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim))
        if (not self.training and not torch.is_grad_enabled() and q.device.type == "cuda"
                and q.dtype in (torch.float16, torch.bfloat16)):
            # Attention splits a contiguous (B, L, H*D) projection into (B, H, L, D).
            # Restore its physical row order for two ordinary 2D GEMMs. This avoids
            # the fp16 strided-batched cuBLAS path that failed on torch 2.15/cu132,
            # without copying the usual interleaved-head input or changing weights.
            b, h, length, d = q.shape
            modulation = self.mod(q.transpose(1, 2).reshape(-1, d)).view(b, length, h, d).transpose(1, 2)
        else:
            modulation = self.mod(q)
        return q * base * (1 + torch.tanh(modulation))


# CUDA attention kernels put the batch on a grid dimension of at most 65535 blocks: a larger batch fails
# with "invalid argument" (the row stages of a 2-task group of 50k-row tables have 100k rows in the batch).
SDPA_MAX_BATCH = 32768
# Inference ICL context blocks on long contexts work on row chunks of about this many tokens (all tasks of a batch
# together): their activations then stay O(chunk) instead of O(context) (Block.anchor_ctx_inplace,
# HedgehogBlock.forward_inplace).
ICL_CHUNK_TOKENS = 1 << 17
ICL_CHUNK_MIN_ROWS = 2048  # ROCm picks the RMSNorm kernel by tensor size: chunks stay on the same side of it


def cuda_spare_bytes(device):
    """Bytes a new tensor can use on a CUDA/ROCm device: free memory plus the allocator's unused reserve, within
    the process cap of torch.cuda.set_per_process_memory_fraction when one is set."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    spare = free + torch.cuda.memory_reserved(device) - allocated
    get_frac = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get_frac is not None:
        dev = torch.device(device) if not isinstance(device, int) else torch.device("cuda", device)
        frac = get_frac(dev.index if dev.index is not None else torch.cuda.current_device())
        if frac < 1.0:
            spare = min(spare, int(frac * total) - allocated)
    return max(0, spare)


def _kv_head_groups(nbytes, heads, device):
    """Groups of heads whose keys/values over the whole context exist at the same time (Block.anchor_ctx_inplace):
    1 when nbytes (all heads) fit in 40% of the spare VRAM, else the smallest divisor of heads that does.
    LIGHTPFN_ICL_KV_GROUPS sets it."""
    env = os.environ.get("LIGHTPFN_ICL_KV_GROUPS")
    if env is not None:
        return max(g for g in range(1, heads + 1) if heads % g == 0 and g <= max(1, int(env)))
    if device.type != "cuda" or nbytes < (1 << 28) or not fuse_enabled("kvgroups"):
        return 1
    budget = 0.4 * cuda_spare_bytes(device)  # the attention kernel may copy its keys/values once
    return next((g for g in range(1, heads + 1) if heads % g == 0 and nbytes / g <= budget), heads)


def rotate_rows_left_(x, start, k):
    """x[:, start:] = torch.roll(x[:, start:], -k, dims=1) in place, with chunk-sized scratch."""
    n = x.shape[1] - start
    if k == 0 or n == 0:
        return x
    head = x[:, start : start + k].clone()
    step = max(ICL_CHUNK_MIN_ROWS, ICL_CHUNK_TOKENS // max(1, x.shape[0]))
    for i in range(0, n - k, step):
        c = min(step, n - k - i)
        src = x[:, start + i + k : start + i + k + c]
        x[:, start + i : start + i + c] = src.clone() if c > k else src  # forward order: sources are still unread
    x[:, start + n - k :] = head
    return x


def sdpa(q, k, v, mask=None):
    """F.scaled_dot_product_attention in chunks of at most SDPA_MAX_BATCH along the batch dim (a size-1
    batch dim of k, v or mask broadcasts)."""
    B = q.shape[0]
    if B <= SDPA_MAX_BATCH:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out = []
    for i in range(0, B, SDPA_MAX_BATCH):
        part = [t if t is None or t.shape[0] == 1 else t[i:i + SDPA_MAX_BATCH] for t in (k, v, mask)]
        out.append(F.scaled_dot_product_attention(q[i:i + SDPA_MAX_BATCH], *part[:2], attn_mask=part[2]))
    return torch.cat(out)


_FLASH_LSE_OK: dict[int, bool] = {}


def _can_flash_lse(device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _FLASH_LSE_OK.get(idx)
    if ok is None:
        ok = torch.cuda.get_device_capability(idx)[0] >= 8
        _FLASH_LSE_OK[idx] = ok
    return ok


def flash_sdpa_lse(q, k, v):
    """CUDA FlashAttention returning (out, logsumexp_fp32) for exact online-softmax chunk merging, or None if
    unsupported on this device/dtype/shape (e.g. Turing/T4 SM<8.0). q, k, v: (B, H, L, D) contiguous fp16/bf16."""
    if (not q.is_cuda or torch.version.hip is not None or q.dtype not in (torch.float16, torch.bfloat16)
            or q.shape[-1] < 8 or q.shape[-1] > 256 or q.shape[-1] % 8 != 0
            or not fuse_enabled("streamattn") or not _can_flash_lse(q.device)):
        return None
    op = getattr(torch.ops.aten, "_scaled_dot_product_flash_attention", None)
    if op is None:
        return None
    B = q.shape[0]
    try:
        if B <= SDPA_MAX_BATCH:
            out, lse = op(q, k, v, 0.0, False)[:2]
            return out, lse
        outs, lses = [], []
        for i in range(0, B, SDPA_MAX_BATCH):
            o_i, l_i = op(q[i:i + SDPA_MAX_BATCH], k[i:i + SDPA_MAX_BATCH], v[i:i + SDPA_MAX_BATCH], 0.0, False)[:2]
            outs.append(o_i)
            lses.append(l_i)
        return torch.cat(outs, 0), torch.cat(lses, 0)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise
        idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
        _FLASH_LSE_OK[idx] = False
        return None


@lru_cache(maxsize=32)
def _rope_tables(length, d, base, dtype, device, interleaved, stream):
    # Do not retain graphs or inference tensors: an inference call must not poison autograd.
    with torch.inference_mode(False), torch.no_grad():
        pos = torch.arange(length, device=device)
        return _make_rope_tables(pos, d, base, dtype, device, interleaved)


def _make_rope_tables(pos, d, base, dtype, device, interleaved):
    inv_freq = base ** (-torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
    ang = pos.to(torch.float32)[:, None] * inv_freq[None]
    if interleaved and dtype in (torch.float32, torch.float64):
        return torch.complex(ang.cos(), ang.sin()).to(
            torch.complex64 if dtype == torch.float32 else torch.complex128)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def rope_tables(length, d, base, dtype, device, interleaved=False):
    """Precompute RoPE tables for positions 0..length-1 (detached constants, reusable across blocks)."""
    if not torch.is_grad_enabled() and fuse_enabled("rope"):
        return _rope_tables(length, d, base, dtype, device, interleaved, _stream_key(device))
    with torch.no_grad():
        return _make_rope_tables(torch.arange(length, device=device), d, base, dtype, device, interleaved)


def apply_rope_tables(x, tables, interleaved=False, skip=0):
    """Apply precomputed RoPE tables to x: (..., L, D), optionally leaving the first `skip` tokens unrotated."""
    if skip:
        return torch.cat([x[..., :skip, :], apply_rope_tables(x[..., skip:, :], tables, interleaved)], dim=-2)
    d = x.shape[-1]
    if interleaved and x.dtype in (torch.float32, torch.float64) and not isinstance(tables, tuple):
        return torch.view_as_real(torch.view_as_complex(x.unflatten(-1, (d // 2, 2))) * tables).flatten(-2)
    cos, sin = tables
    if cos.dtype != x.dtype:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    if interleaved:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def rope(x, pos=None, base=10000.0, interleaved=False):
    """Rotary position embedding (rotate-half form) on the last dim of x: (..., L, D) with
    positions pos: (L,). interleaved=True rotates the pairs (2i, 2i + 1) instead of (i, i + D/2),
    with one complex multiply: the same function for weights passed through interleave_rotary().
    pos=None explicitly means arange(L), the only cached case. Arbitrary positions and autograd
    keep the original calculation, including gradients through caller-supplied positions."""
    d = x.shape[-1]
    if pos is None and not torch.is_grad_enabled() and fuse_enabled("rope"):
        tables = _rope_tables(x.shape[-2], d, base, x.dtype, x.device, interleaved, _stream_key(x.device))
    else:
        if pos is None:
            pos = torch.arange(x.shape[-2], device=x.device)
        tables = _make_rope_tables(pos, d, base, x.dtype, x.device, interleaved)
    return apply_rope_tables(x, tables, interleaved)


class Attention(nn.Module):
    """Multi-head attention with separate query and key/value inputs.

    kv_heads_query < n_heads lets a set of queries use only the first key/value heads (multi-query
    attention for test rows, as in TabPFN-3.5): keys/values of the other heads never need to be
    cached for prediction."""

    def __init__(self, dim, n_heads, scaling=False, *, qk_norm=False):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.scaling = SoftmaxScaling(n_heads, self.head_dim) if scaling else None
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)

    def keys_values(self, x):
        k, v = self.kv(x).chunk(2, dim=-1)
        k = self.split(k)
        if hasattr(self, "k_norm"):
            k = self.k_norm(k)
        return k, self.split(v)

    def _attend_o(self, x, k, v, mask=None, q_rope=None, kv_heads=None, q_rope_tables=None, n_keys=None):
        """Attention output before self.out: (B, Lq, dim)."""
        q = self.split(self.q(x))
        if hasattr(self, "q_norm"):
            q = self.q_norm(q)
        if q_rope_tables is not None:
            tables, interleaved, skip = q_rope_tables
            q = apply_rope_tables(q, tables, interleaved, skip)
        elif q_rope is not None:
            q = q_rope(q)
        if self.scaling is not None:
            q = self.scaling(q, k.shape[2] if n_keys is None else n_keys)
        if kv_heads is not None:
            k, v = k[:, :kv_heads], v[:, :kv_heads]
            if (kv_heads == 1 and not self.training and not torch.is_grad_enabled()
                    and fuse_enabled("mqa") and (q.is_cuda or k.shape[2] >= 1024)):
                k = k.expand(-1, self.n_heads, -1, -1)
                v = v.expand(-1, self.n_heads, -1, -1)
            else:
                r = self.n_heads // kv_heads
                k = k.repeat_interleave(r, dim=1)
                v = v.repeat_interleave(r, dim=1)
        if k.dtype != q.dtype:
            k = k.to(q.dtype)
        if v.dtype != q.dtype:
            v = v.to(q.dtype)
        o = sdpa(q, k, v, mask)
        B, H, L, D = o.shape
        return o.transpose(1, 2).reshape(B, L, H * D)

    def attend(self, x, k, v, mask=None, q_rope=None, kv_heads=None, q_rope_tables=None, n_keys=None):
        """x: (B, Lq, dim) queries; k, v: (B, Hkv, Lk, D). kv_heads=h: all query heads use the
        first h key/value heads."""
        return self.out(self._attend_o(x, k, v, mask, q_rope, kv_heads, q_rope_tables, n_keys=n_keys))


class Block(nn.Module):
    """Pre-norm residual block: attention of x on a key/value sequence, then an MLP."""

    def __init__(self, dim, n_heads, ff_factor=2, scaling=False, ff_hidden=None):
        super().__init__()
        self.norm_q = nn.RMSNorm(dim)
        self.norm_kv = nn.RMSNorm(dim)
        self.norm_ff = nn.RMSNorm(dim)
        self.attn = Attention(dim, n_heads, scaling)
        self.mlp = MLP(dim, dim * ff_factor if ff_hidden is None else ff_hidden)

    def keys_values(self, kv_input):
        return checkpoint_training(self, self._keys_values, kv_input)

    def _keys_values(self, kv_input):
        if (self._can_triton_icl(kv_input) and kv_input.is_contiguous()
                and type(self.norm_kv) is FoldedRMSNorm):
            a = self.attn
            dt = torch.get_autocast_dtype("cuda")
            nx = _triton.rmsnorm_f32_to_f16(kv_input, self.norm_kv.eps, dt)
            kv = a.kv(nx)
            return _triton.kv_split_2d(kv, a.n_heads, a.head_dim, k_col_off=0, v_col_off=kv_input.shape[-1])
        return self.attn.keys_values(self.norm_kv(kv_input))

    def forward(self, x, k, v, mask=None, q_rope=None, kv_heads=None, q_rope_tables=None, n_keys=None):
        return checkpoint_training(self, self._forward, x, k, v, mask, q_rope, kv_heads, q_rope_tables, n_keys)

    def _can_triton_fuse(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16)
                and x.is_contiguous() and type(self.norm_ff) is FoldedRMSNorm
                and x.shape[-1] in (64, 128) and self.mlp.fc1.weight.shape[0] in (64, 128, 256)
                and self.attn.out.bias is None and self.mlp.fc1.bias is None and self.mlp.fc2.bias is None
                and (x.numel() // x.shape[-1]) >= _triton.triton_min_cells()
                and _triton.triton_enabled("triton_block")
                and not _triton.any_broken("out_res_rmsnorm", "mlp_res_rmsnorm"))

    def _can_triton_icl(self, x):
        """FP32 residual + FP16 compute Triton path for ICL-width blocks (E in 256/512)."""
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.float16, torch.bfloat16)
                and x.dtype == torch.float32 and x.shape[-1] in (256, 512)
                and x.shape[0] * x.shape[1] >= _triton.triton_min_icl_tokens()
                and type(self.norm_q) is FoldedRMSNorm and type(self.norm_ff) is FoldedRMSNorm
                and not hasattr(self.attn, "q_norm") and not hasattr(self.attn, "k_norm")
                and _triton.triton_enabled("triton_icl")
                and not _triton.any_broken("rmsnorm_f32_to_f16", "res_add_rmsnorm_f32_f16",
                                           "gelu_inplace", "kv_split_2d"))

    def _icl_q_proj(self, nx_f16, n_keys):
        """Project nx_f16 (B, L, E) -> contiguous scaled Q (B, H, L, D) via fused split_softmax_scaling."""
        a = self.attn
        q_raw = a.q(nx_f16)
        if not isinstance(n_keys, torch.Tensor) and a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, q_raw.dtype):
            return _triton.split_softmax_scaling(q_raw, a.scaling, n_keys)
        q = a.split(q_raw).contiguous()
        return a.scaling(q, n_keys) if a.scaling is not None else q

    def _icl_finish_f32(self, x_f32, o4, inplace=False):
        """Out-proj + exact fp32 residual + fp16 RMSNorm + MLP + exact fp32 residual."""
        B, H, L, D = o4.shape
        o2 = o4.transpose(1, 2).reshape(B, L, H * D)
        x_buf = x_f32 if inplace else x_f32.clone()
        delta1 = self.attn.out(o2)
        x_buf, nx_ff = _triton.res_add_rmsnorm_f32_f16(x_buf, delta1, self.norm_ff.eps, do_norm=True)
        delta2 = self.mlp.fc2(_triton.gelu_inplace(self.mlp.fc1(nx_ff)))
        return _triton.res_add_rmsnorm_f32_f16(x_buf, delta2, None, do_norm=False)

    def _forward(self, x, k, v, mask=None, q_rope=None, kv_heads=None, q_rope_tables=None, n_keys=None):
        if self._can_triton_fuse(x):
            o = self.attn._attend_o(self.norm_q(x), k, v, mask, q_rope, kv_heads, q_rope_tables, n_keys=n_keys)
            if o.dtype == x.dtype and o.is_contiguous():
                x, nx_ff = _triton.out_res_rmsnorm(o, x, self.attn.out, self.norm_ff.eps)
                return _triton.mlp_res_rmsnorm(nx_ff, x, self.mlp.fc1, self.mlp.fc2, None, do_norm=False, x_out=x)
            x = x + self.attn.out(o)
            return x + self.mlp(self.norm_ff(x))
        if (q_rope is None and q_rope_tables is None and self._can_triton_icl(x)
                and x.is_contiguous()):
            a = self.attn
            dt = torch.get_autocast_dtype("cuda")
            nx = _triton.rmsnorm_f32_to_f16(x, self.norm_q.eps, dt)
            q = self._icl_q_proj(nx, k.shape[2] if n_keys is None else n_keys)
            if kv_heads is not None:
                k, v = k[:, :kv_heads], v[:, :kv_heads]
                if k.dtype != q.dtype:
                    k = k.to(q.dtype)
                if v.dtype != q.dtype:
                    v = v.to(q.dtype)
                if kv_heads == 1 and fuse_enabled("mqa"):
                    o4 = sdpa(q, k.expand(-1, a.n_heads, -1, -1), v.expand(-1, a.n_heads, -1, -1), mask)
                elif a.n_heads % kv_heads == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                    o4 = F.scaled_dot_product_attention(q, k.contiguous(), v.contiguous(), attn_mask=mask, enable_gqa=True)
                else:
                    r = a.n_heads // kv_heads
                    o4 = sdpa(q, k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1), mask)
            else:
                if k.dtype != q.dtype:
                    k = k.to(q.dtype)
                if v.dtype != q.dtype:
                    v = v.to(q.dtype)
                o4 = sdpa(q, k, v, mask)
            return self._icl_finish_f32(x, o4, inplace=False)
        x = x + self.attn.attend(self.norm_q(x), k, v, mask, q_rope, kv_heads, q_rope_tables, n_keys=n_keys)
        return x + self.mlp(self.norm_ff(x))

    def forward_self(self, x, mask=None, n_keys=None):
        """Inference self-attention: when norm_q and norm_kv are identical weightless FoldedRMSNorms,
        normalize x once and reuse it for both Q and KV projections (bit-identical)."""
        if (not self.training and not torch.is_grad_enabled()
                and type(self.norm_q) is FoldedRMSNorm and type(self.norm_kv) is FoldedRMSNorm
                and self.norm_q.eps == self.norm_kv.eps):
            if self._can_triton_icl(x) and x.is_contiguous():
                a = self.attn
                dt = torch.get_autocast_dtype("cuda")
                nx = _triton.rmsnorm_f32_to_f16(x, self.norm_q.eps, dt)
                w_qkv = _triton.cached_qkv_weight(a.q.weight, a.kv.weight, dt)
                qkv = F.linear(nx, w_qkv)
                E = x.shape[-1]
                k, v = _triton.kv_split_2d(qkv, a.n_heads, a.head_dim, k_col_off=E, v_col_off=2 * E)
                nk = k.shape[2] if n_keys is None else n_keys
                if not isinstance(nk, torch.Tensor) and a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                    q = _triton.split_softmax_scaling(qkv, a.scaling, nk, q_col_off=0)
                else:
                    q = a.split(qkv[..., :E].contiguous()).contiguous()
                    if a.scaling is not None:
                        q = a.scaling(q, nk)
                o4 = sdpa(q, k, v, mask)
                return self._icl_finish_f32(x, o4, inplace=False), k, v
            nx = self.norm_q(x)
            k, v = self.attn.keys_values(nx)
            if self._can_triton_fuse(x):
                o = self.attn._attend_o(nx, k, v, mask=mask, n_keys=n_keys)
                if o.dtype == x.dtype and o.is_contiguous():
                    x, nx_ff = _triton.out_res_rmsnorm(o, x, self.attn.out, self.norm_ff.eps)
                    return _triton.mlp_res_rmsnorm(nx_ff, x, self.mlp.fc1, self.mlp.fc2, None, do_norm=False, x_out=x), k, v
                x = x + self.attn.out(o)
                return x + self.mlp(self.norm_ff(x)), k, v
            x = x + self.attn.attend(nx, k, v, mask=mask, n_keys=n_keys)
            return x + self.mlp(self.norm_ff(x)), k, v
        k, v = self.keys_values(x)
        return self(x, k, v, mask=mask, n_keys=n_keys), k, v

    def forward_split(self, x, split, k, v, kv_heads, mask=None, n_keys=None):
        return checkpoint_training(self, self._forward_split, x, split, k, v, kv_heads, mask, n_keys)

    def _forward_split(self, x, split, k, v, kv_heads, mask=None, n_keys=None):
        """forward(x[:, :split], k, v, mask) and forward(x[:, split:], k, v, mask, kv_heads=kv_heads) in one
        call. Both parts share the norms, projections and MLP; only the two attention calls differ."""
        a = self.attn
        s = k.shape[2] if split is None else split
        nk = k.shape[2] if n_keys is None else n_keys
        if self._can_triton_icl(x) and x.is_contiguous():
            dt = torch.get_autocast_dtype("cuda")
            nx = _triton.rmsnorm_f32_to_f16(x, self.norm_q.eps, dt)
            q = self._icl_q_proj(nx, nk)
            if k.dtype != q.dtype:
                k = k.to(q.dtype)
            if v.dtype != q.dtype:
                v = v.to(q.dtype)
            q_ctx = q[:, :, :s].contiguous()
            q_qry = q[:, :, s:].contiguous()
            if kv_heads == 1 and fuse_enabled("mqa"):
                o_q = sdpa(q_qry, k[:, :1].expand(-1, a.n_heads, -1, -1), v[:, :1].expand(-1, a.n_heads, -1, -1), mask)
            elif a.n_heads % kv_heads == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                o_q = F.scaled_dot_product_attention(q_qry, k[:, :kv_heads].contiguous(), v[:, :kv_heads].contiguous(),
                                                     attn_mask=mask, enable_gqa=True)
            else:
                r = a.n_heads // kv_heads
                o_q = sdpa(q_qry, k[:, :kv_heads].repeat_interleave(r, dim=1), v[:, :kv_heads].repeat_interleave(r, dim=1), mask)
            o4 = torch.cat([sdpa(q_ctx, k, v, mask), o_q], 2)
            return self._icl_finish_f32(x, o4, inplace=False)
        q = a.split(a.q(self.norm_q(x)))
        if hasattr(a, "q_norm"):
            q = a.q_norm(q)
        if a.scaling is not None:
            q = a.scaling(q, nk)
        if k.dtype != q.dtype:
            k = k.to(q.dtype)
        if v.dtype != q.dtype:
            v = v.to(q.dtype)
        q_ctx = q[:, :, :s].contiguous()
        q_qry = q[:, :, s:].contiguous()
        if (kv_heads == 1 and not self.training and not torch.is_grad_enabled()
                and fuse_enabled("mqa") and (q.is_cuda or k.shape[2] >= 1024)):
            kq = k[:, :1].expand(-1, a.n_heads, -1, -1)
            vq = v[:, :1].expand(-1, a.n_heads, -1, -1)
            o_q = sdpa(q_qry, kq, vq, mask)
        elif q.is_cuda and a.n_heads % kv_heads == 0 and q.shape[0] <= SDPA_MAX_BATCH:
            o_q = F.scaled_dot_product_attention(q_qry, k[:, :kv_heads].contiguous(), v[:, :kv_heads].contiguous(),
                                                 attn_mask=mask, enable_gqa=True)
        else:
            r = a.n_heads // kv_heads
            kq = k[:, :kv_heads].repeat_interleave(r, dim=1)
            vq = v[:, :kv_heads].repeat_interleave(r, dim=1)
            o_q = sdpa(q_qry, kq, vq, mask)
        o = torch.cat([sdpa(q_ctx, k, v, mask), o_q], 2)
        B, H, L, D = o.shape
        x = x + a.out(o.transpose(1, 2).reshape(B, L, H * D))
        return x + self.mlp(self.norm_ff(x))

    def forward_anchor_ctx(self, x, hub_len):
        """Anchor-hub self-attention for context-only (encode): first hub_len tokens attend to all L tokens,
        remaining L - hub_len tokens attend only to the hub_len hub tokens. Returns (x_out, k_hub, v_hub)."""
        return checkpoint_training(self, self._forward_anchor_ctx, x, hub_len)

    def _forward_anchor_ctx(self, x, hub_len):
        a = self.attn
        if (self._can_triton_icl(x) and x.is_contiguous()
                and type(self.norm_kv) is FoldedRMSNorm and self.norm_q.eps == self.norm_kv.eps):
            dt = torch.get_autocast_dtype("cuda")
            nx = _triton.rmsnorm_f32_to_f16(x, self.norm_q.eps, dt)
            w_qkv = _triton.cached_qkv_weight(a.q.weight, a.kv.weight, dt)
            qkv = F.linear(nx, w_qkv)
            E = x.shape[-1]
            k_all, v_all = _triton.kv_split_2d(qkv, a.n_heads, a.head_dim, k_col_off=E, v_col_off=2 * E)
            k_hub = k_all[:, :, :hub_len].contiguous()
            v_hub = v_all[:, :, :hub_len].contiguous()
            if a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                q_hub = _triton.split_softmax_scaling(qkv[:, :hub_len], a.scaling, k_all.shape[2], q_col_off=0)
                q_spk = _triton.split_softmax_scaling(qkv[:, hub_len:], a.scaling, hub_len, q_col_off=0)
            else:
                q = a.split(qkv[..., :E].contiguous())
                q_hub = q[:, :, :hub_len].contiguous()
                q_spk = q[:, :, hub_len:].contiguous()
                if a.scaling is not None:
                    q_hub = a.scaling(q_hub, k_all.shape[2])
                    q_spk = a.scaling(q_spk, hub_len)
            o4 = torch.cat([sdpa(q_hub, k_all, v_all), sdpa(q_spk, k_hub, v_hub)], dim=2)
            return self._icl_finish_f32(x, o4, inplace=False), k_hub, v_hub
        if (not self.training and not torch.is_grad_enabled()
                and type(self.norm_q) is FoldedRMSNorm and type(self.norm_kv) is FoldedRMSNorm
                and self.norm_q.eps == self.norm_kv.eps):
            nx = self.norm_q(x)
            k_all, v_all = a.keys_values(nx)
            q_in = nx
        else:
            k_all, v_all = a.keys_values(self.norm_kv(x))
            q_in = self.norm_q(x)
        q = a.split(a.q(q_in))
        if hasattr(a, "q_norm"):
            q = a.q_norm(q)
        if k_all.dtype != q.dtype:
            k_all = k_all.to(q.dtype)
        if v_all.dtype != q.dtype:
            v_all = v_all.to(q.dtype)
        k_hub = k_all[:, :, :hub_len].contiguous()
        v_hub = v_all[:, :, :hub_len].contiguous()
        q_hub = q[:, :, :hub_len].contiguous()
        q_spk = q[:, :, hub_len:].contiguous()
        if a.scaling is not None:
            q_hub = a.scaling(q_hub, k_all.shape[2])
            q_spk = a.scaling(q_spk, hub_len)
        o = torch.cat([sdpa(q_hub, k_all, v_all), sdpa(q_spk, k_hub, v_hub)], dim=2)
        B, H, L, D = o.shape
        x = x + a.out(o.transpose(1, 2).reshape(B, L, H * D))
        return x + self.mlp(self.norm_ff(x)), k_hub, v_hub

    def anchor_ctx_inplace(self, x, hub_len, chunk_tokens=None, *, hub_start=0, n_thinking=0):
        """Inference _forward_anchor_ctx that overwrites x (B, L, dim) with its output, chunk by chunk of rows:
        only the keys/values of all L tokens (read by the hub queries) exist whole (or stream via 1-pass
        FlashAttention-LSE), instead of every activation of the block over L.
        When hub_start > 0, selects logical anchor window [n_thinking + hub_start .. + K) (wrapping mod n_data)
        without physically copying or rotating x. Returns (x, k_hub, v_hub)."""
        a = self.attn
        B, L, E = x.shape
        step = max(ICL_CHUNK_MIN_ROWS, (ICL_CHUNK_TOKENS if chunk_tokens is None else chunk_tokens) // max(1, B))
        shared = (type(self.norm_q) is FoldedRMSNorm and type(self.norm_kv) is FoldedRMSNorm
                  and self.norm_q.eps == self.norm_kv.eps)
        norm_kv = self.norm_q if shared else self.norm_kv
        H_all = a.n_heads
        elem = 2 if x.is_cuda and torch.is_autocast_enabled("cuda") else x.element_size()
        groups = _kv_head_groups(2 * B * L * E * elem, H_all, x.device)
        use_tri = self._can_triton_icl(x) and shared
        dt = torch.get_autocast_dtype("cuda") if use_tri else x.dtype

        # Logical hub / spoke slices (zero-copy rotation when hub_start > 0)
        K_data = hub_len - n_thinking
        n_data = L - n_thinking
        if hub_start == 0:
            hub_slices = (slice(0, hub_len),)
            spoke_slices = (slice(hub_len, L),)
        else:
            a0 = n_thinking + hub_start
            if hub_start + K_data <= n_data:
                a1 = a0 + K_data
                hub_slices = ((slice(0, n_thinking), slice(a0, a1)) if n_thinking > 0 else (slice(a0, a1),))
                spoke_slices = tuple(s for s in (slice(n_thinking, a0), slice(a1, L)) if s.stop > s.start)
            else:
                wrap = hub_start + K_data - n_data
                hub_slices = ((slice(0, n_thinking), slice(a0, L), slice(n_thinking, n_thinking + wrap))
                              if n_thinking > 0 else (slice(a0, L), slice(n_thinking, n_thinking + wrap)))
                spoke_slices = (slice(n_thinking + wrap, a0),) if a0 > n_thinking + wrap else ()

        x_hub = x[:, hub_slices[0]] if len(hub_slices) == 1 else torch.cat([x[:, s] for s in hub_slices], dim=1)
        if not x_hub.is_contiguous():
            x_hub = x_hub.contiguous()

        def keys_values_of(h0, h1):
            """keys, values (B, h1 - h0, L, D) of a range of heads, from the same per-row projections."""
            kv = None
            for i in range(0, L, step):
                part = a.kv(norm_kv(x[:, i : i + step]))
                if h1 - h0 < H_all:
                    D = part.shape[-1] // (2 * H_all)
                    part = part.view(B, part.shape[1], 2, H_all, D)[:, :, :, h0:h1].flatten(2)
                if kv is None:
                    kv = part.new_empty(B, L, part.shape[-1])
                kv[:, i : i + step] = part
                del part
            return (t.view(B, L, h1 - h0, -1).transpose(1, 2) for t in kv.chunk(2, dim=-1))

        def queries(rows, n_keys):
            if use_tri:
                nx_r = _triton.rmsnorm_f32_to_f16(rows.contiguous(), self.norm_q.eps, dt)
                return self._icl_q_proj(nx_r, n_keys)
            q = a.split(a.q(self.norm_q(rows)))
            if hasattr(a, "q_norm"):
                q = a.q_norm(q)
            q = q.contiguous()
            return a.scaling(q, n_keys) if a.scaling is not None else q

        def finish(rows, o, inplace=False):
            if use_tri and rows.is_contiguous():
                return self._icl_finish_f32(rows, o, inplace=inplace)
            Bo, H, c, D = o.shape
            y = rows + a.out(o.transpose(1, 2).reshape(Bo, c, H * D))
            return y + self.mlp(self.norm_ff(y))

        if use_tri and L <= step and groups == 1 and os.environ.get("LIGHTPFN_ICL_KV_GROUPS") is None:
            nx_all = _triton.rmsnorm_f32_to_f16(x.contiguous(), self.norm_q.eps, dt)
            w_qkv = _triton.cached_qkv_weight(a.q.weight, a.kv.weight, dt)
            qkv_all = F.linear(nx_all, w_qkv)
            del nx_all
            k_all, v_all = _triton.kv_split_2d(qkv_all, H_all, a.head_dim, k_col_off=E, v_col_off=2 * E)
            if len(hub_slices) == 1:
                sl0 = hub_slices[0]
                k_hub = k_all[:, :, sl0].contiguous()
                v_hub = v_all[:, :, sl0].contiguous()
                qkv_hub = qkv_all[:, sl0]
            else:
                k_hub = torch.cat([k_all[:, :, s] for s in hub_slices], dim=2).contiguous()
                v_hub = torch.cat([v_all[:, :, s] for s in hub_slices], dim=2).contiguous()
                qkv_hub = torch.cat([qkv_all[:, s] for s in hub_slices], dim=1)
            if a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                q_hub = _triton.split_softmax_scaling(qkv_hub, a.scaling, L, q_col_off=0)
            else:
                q_hub = a.split(qkv_hub[..., :E].contiguous()).contiguous()
                if a.scaling is not None:
                    q_hub = a.scaling(q_hub, L)
            del qkv_hub
            o_hub = sdpa(q_hub, k_all, v_all)
            del k_all, v_all, q_hub
            if len(hub_slices) == 1 and B == 1 and x_hub.is_contiguous():
                finish(x_hub, o_hub, inplace=True)
            else:
                hub_out = finish(x_hub, o_hub, inplace=True)
                pos = 0
                for sl in hub_slices:
                    c = sl.stop - sl.start
                    x[:, sl] = hub_out[:, pos : pos + c]
                    pos += c
                del hub_out
            del o_hub, x_hub
            for sl in spoke_slices:
                q_src = qkv_all[:, sl]
                if a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                    q_s = _triton.split_softmax_scaling(q_src, a.scaling, hub_len, q_col_off=0)
                else:
                    q_s = a.split(q_src[..., :E].contiguous()).contiguous()
                    if a.scaling is not None:
                        q_s = a.scaling(q_s, hub_len)
                o_s = sdpa(q_s, k_hub, v_hub)
                del q_s
                rows = x[:, sl]
                if B == 1 and rows.is_contiguous():
                    finish(rows, o_s, inplace=True)
                else:
                    x[:, sl] = finish(rows.contiguous(), o_s, inplace=True)
                del o_s
            del qkv_all
            return x, k_hub, v_hub

        if use_tri:
            nx_hub = _triton.rmsnorm_f32_to_f16(x_hub, self.norm_q.eps, dt)
            w_qkv = _triton.cached_qkv_weight(a.q.weight, a.kv.weight, dt)
            qkv_hub = F.linear(nx_hub, w_qkv)
            k_hub, v_hub = _triton.kv_split_2d(qkv_hub, H_all, a.head_dim, k_col_off=E, v_col_off=2 * E)
            if a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                q_hub = _triton.split_softmax_scaling(qkv_hub, a.scaling, L, q_col_off=0)
            else:
                q_hub = a.split(qkv_hub[..., :E].contiguous()).contiguous()
                if a.scaling is not None:
                    q_hub = a.scaling(q_hub, L)
            del nx_hub, qkv_hub
        else:
            q_hub = queries(x_hub, L)
            k_hub, v_hub = a.keys_values(norm_kv(x_hub))
            if k_hub.dtype != q_hub.dtype:
                k_hub, v_hub = k_hub.to(q_hub.dtype), v_hub.to(q_hub.dtype)
            k_hub, v_hub = k_hub.contiguous(), v_hub.contiguous()

        use_stream_lse = (os.environ.get("LIGHTPFN_ICL_KV_GROUPS") is None and x.is_cuda
                          and torch.version.hip is None and q_hub.dtype in (torch.float16, torch.bfloat16)
                          and not hasattr(a, "k_norm") and 8 <= a.head_dim <= 256 and a.head_dim % 8 == 0
                          and fuse_enabled("streamattn")
                          and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"))
        if use_stream_lse:
            if L <= step:
                if use_tri:
                    nx_c = _triton.rmsnorm_f32_to_f16(x.contiguous(), self.norm_q.eps, dt)
                    kv_c = a.kv(nx_c)
                    k_c, v_c = _triton.kv_split_2d(kv_c, H_all, a.head_dim, k_col_off=0, v_col_off=E)
                    del nx_c, kv_c
                else:
                    k_c, v_c = a.keys_values(norm_kv(x))
                    if k_c.dtype != q_hub.dtype:
                        k_c, v_c = k_c.to(q_hub.dtype), v_c.to(q_hub.dtype)
                    k_c, v_c = k_c.contiguous(), v_c.contiguous()
                o_hub = sdpa(q_hub, k_c, v_c)
                del k_c, v_c, q_hub
            else:
                o_acc = None
                lse_acc = None
                use_tri_lse = _triton.triton_enabled("triton_icl")
                for i in range(0, L, step):
                    i1 = min(L, i + step)
                    if use_tri:
                        nx_c = _triton.rmsnorm_f32_to_f16(x[:, i:i1].contiguous(), self.norm_q.eps, dt)
                        kv_c = a.kv(nx_c)
                        k_c, v_c = _triton.kv_split_2d(kv_c, H_all, a.head_dim, k_col_off=0, v_col_off=E)
                        del nx_c, kv_c
                    else:
                        k_c, v_c = a.keys_values(norm_kv(x[:, i:i1]))
                        if k_c.dtype != q_hub.dtype:
                            k_c, v_c = k_c.to(q_hub.dtype), v_c.to(q_hub.dtype)
                        k_c, v_c = k_c.contiguous(), v_c.contiguous()
                    out_c, lse_c = flash_sdpa_lse(q_hub, k_c, v_c)
                    if o_acc is None:
                        o_acc = out_c.float()
                        lse_acc = lse_c
                    elif use_tri_lse:
                        _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                    else:
                        alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                        o_acc.add_(alpha * (out_c.float() - o_acc))
                        lse_acc = torch.logaddexp(lse_acc, lse_c)
                    del k_c, v_c, out_c, lse_c
                o_hub = o_acc.to(q_hub.dtype)
                del o_acc, lse_acc, q_hub
        else:
            parts = []
            for g in range(groups):
                h0, h1 = g * H_all // groups, (g + 1) * H_all // groups
                k_all, v_all = keys_values_of(h0, h1)
                if k_all.dtype != q_hub.dtype:
                    k_all, v_all = k_all.to(q_hub.dtype), v_all.to(q_hub.dtype)
                parts.append(sdpa(q_hub[:, h0:h1], k_all, v_all))
                del k_all, v_all
            o_hub = torch.cat(parts, 1) if groups > 1 else parts[0]
            del parts, q_hub

        # Every key/value is computed: hub and spoke rows can now be overwritten in any order.
        hub_out = finish(x_hub, o_hub, inplace=len(hub_slices) > 1)
        del o_hub, x_hub
        if len(hub_slices) == 1:
            x[:, hub_slices[0]] = hub_out
        else:
            pos = 0
            for sl in hub_slices:
                c = sl.stop - sl.start
                x[:, sl] = hub_out[:, pos : pos + c]
                pos += c
        del hub_out

        for sl in spoke_slices:
            for i in range(sl.start, sl.stop, step):
                i1 = min(sl.stop, i + step)
                rows = x[:, i:i1]
                if use_tri and B == 1 and rows.is_contiguous():
                    # B==1 slice of contiguous (1, L, E) is contiguous -> true in-place update!
                    finish(rows, sdpa(queries(rows, hub_len), k_hub, v_hub), inplace=True)
                else:
                    x[:, i:i1] = finish(rows.contiguous(), sdpa(queries(rows, hub_len), k_hub, v_hub), inplace=True)
        return x, k_hub, v_hub

    def forward_anchor_split(self, x_ctx, x_qry, hub_len, k_all, v_all, kv_heads):
        """Anchor-hub one-pass context+query with separate (x_ctx, x_qry) tensors (avoids symbolic
        s_tot - L subtraction in Inductor): [0:hub_len] attends to all ctx, [hub_len:] attends to
        [0:hub_len] (all heads), and x_qry attends to [0:hub_len] (kv_heads)."""
        return checkpoint_training(self, self._forward_anchor_split, x_ctx, x_qry, hub_len, k_all, v_all, kv_heads)

    def _forward_anchor_split(self, x_ctx, x_qry, hub_len, k_all, v_all, kv_heads):
        a = self.attn
        s = k_all.shape[2]
        if self._can_triton_icl(x_ctx) and x_ctx.is_contiguous() and x_qry.is_contiguous():
            dt = torch.get_autocast_dtype("cuda")
            nx_ctx = _triton.rmsnorm_f32_to_f16(x_ctx, self.norm_q.eps, dt)
            nx_qry = _triton.rmsnorm_f32_to_f16(x_qry, self.norm_q.eps, dt)
            q_ctx_raw = a.q(nx_ctx)
            q_qry = self._icl_q_proj(nx_qry, hub_len)
            if k_all.dtype != dt:
                k_all = k_all.to(dt)
            if v_all.dtype != dt:
                v_all = v_all.to(dt)
            k_hub = k_all[:, :, :hub_len].contiguous()
            v_hub = v_all[:, :, :hub_len].contiguous()
            if a.scaling is not None and _triton.can_fuse_softmax_scaling(a.scaling, dt):
                q_hub = _triton.split_softmax_scaling(q_ctx_raw[:, :hub_len], a.scaling, s)
                q_spk = _triton.split_softmax_scaling(q_ctx_raw[:, hub_len:], a.scaling, hub_len)
            else:
                q_ctx = a.split(q_ctx_raw)
                q_hub = q_ctx[:, :, :hub_len].contiguous()
                q_spk = q_ctx[:, :, hub_len:].contiguous()
                if a.scaling is not None:
                    q_hub = a.scaling(q_hub, s)
                    q_spk = a.scaling(q_spk, hub_len)
            o_hub = sdpa(q_hub, k_all, v_all)
            o_spk = sdpa(q_spk, k_hub, v_hub)
            if kv_heads == a.n_heads:
                o_qry = sdpa(q_qry, k_hub, v_hub)
            elif kv_heads == 1 and fuse_enabled("mqa"):
                o_qry = sdpa(q_qry, k_hub[:, :1].expand(-1, a.n_heads, -1, -1), v_hub[:, :1].expand(-1, a.n_heads, -1, -1))
            elif a.n_heads % kv_heads == 0 and q_qry.shape[0] <= SDPA_MAX_BATCH:
                o_qry = F.scaled_dot_product_attention(
                    q_qry, k_hub[:, :kv_heads].contiguous(), v_hub[:, :kv_heads].contiguous(), enable_gqa=True)
            else:
                r = a.n_heads // kv_heads
                o_qry = sdpa(q_qry, k_hub[:, :kv_heads].repeat_interleave(r, dim=1),
                             v_hub[:, :kv_heads].repeat_interleave(r, dim=1))
            o_ctx = torch.cat([o_hub, o_spk], dim=2)
            return self._icl_finish_f32(x_ctx, o_ctx, inplace=False), self._icl_finish_f32(x_qry, o_qry, inplace=False)
        q_ctx = a.split(a.q(self.norm_q(x_ctx)))
        q_qry = a.split(a.q(self.norm_q(x_qry)))
        if hasattr(a, "q_norm"):
            q_ctx = a.q_norm(q_ctx)
            q_qry = a.q_norm(q_qry)
        if k_all.dtype != q_ctx.dtype:
            k_all = k_all.to(q_ctx.dtype)
        if v_all.dtype != q_ctx.dtype:
            v_all = v_all.to(q_ctx.dtype)
        k_hub = k_all[:, :, :hub_len].contiguous()
        v_hub = v_all[:, :, :hub_len].contiguous()
        q_hub = q_ctx[:, :, :hub_len].contiguous()
        q_spk = q_ctx[:, :, hub_len:].contiguous()
        if a.scaling is not None:
            q_hub = a.scaling(q_hub, s)
            q_spk = a.scaling(q_spk, hub_len)
            q_qry = a.scaling(q_qry, hub_len)
        o_hub = sdpa(q_hub, k_all, v_all)
        o_spk = sdpa(q_spk, k_hub, v_hub)
        if kv_heads == a.n_heads:
            o_qry = sdpa(q_qry, k_hub, v_hub)
        elif (kv_heads == 1 and not self.training and not torch.is_grad_enabled()
                and fuse_enabled("mqa") and (q_qry.is_cuda or hub_len >= 1024)):
            kq = k_hub[:, :1].expand(-1, a.n_heads, -1, -1)
            vq = v_hub[:, :1].expand(-1, a.n_heads, -1, -1)
            o_qry = sdpa(q_qry, kq, vq)
        elif q_qry.is_cuda and a.n_heads % kv_heads == 0 and q_qry.shape[0] <= SDPA_MAX_BATCH:
            o_qry = F.scaled_dot_product_attention(
                q_qry, k_hub[:, :kv_heads].contiguous(), v_hub[:, :kv_heads].contiguous(), enable_gqa=True)
        else:
            r = a.n_heads // kv_heads
            kq = k_hub[:, :kv_heads].repeat_interleave(r, dim=1)
            vq = v_hub[:, :kv_heads].repeat_interleave(r, dim=1)
            o_qry = sdpa(q_qry, kq, vq)
        o_ctx = torch.cat([o_hub, o_spk], dim=2)
        B, H, Lc, D = o_ctx.shape
        x_ctx = x_ctx + a.out(o_ctx.transpose(1, 2).reshape(B, Lc, H * D))
        x_ctx = x_ctx + self.mlp(self.norm_ff(x_ctx))
        Lq = o_qry.shape[2]
        x_qry = x_qry + a.out(o_qry.transpose(1, 2).reshape(B, Lq, H * D))
        x_qry = x_qry + self.mlp(self.norm_ff(x_qry))
        return x_ctx, x_qry

    def icl_step_dense(self, x, ctx_marker):
        """One dense context+query ICL block step (outer-checkpoint & torch.compile friendly)."""
        L = ctx_marker.shape[0]
        k, v = self.keys_values(x[:, :L].contiguous())
        return self.forward_split(x, None, k, v, self._icl_kv_heads)

    def icl_step_anchor(self, x_ctx, x_qry, hub_marker=None):
        """One anchor context+query ICL block step (outer-checkpoint & torch.compile friendly)."""
        hub_len = self._icl_hub_len if hub_marker is None else hub_marker.shape[0]
        k_all, v_all = self.keys_values(x_ctx)
        return self.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self._icl_kv_heads)

    def icl_step_latent(self, z, x, ctx_marker):
        """One persistent-latent context+query ICL block step."""
        n = ctx_marker.shape[0]
        kv_all = self.keys_values(torch.cat([z, x[:, :n].contiguous()], dim=1))
        z = self(z, *kv_all)
        kz, vz = self.keys_values(z)
        return z, self(x, kz, vz)


class ISABBlock(nn.Module):
    """Decoupled Gather + Broadcast ISAB block for O(n * K) permutation-equivariant ICL.

    Gather updates K latents z from [z, x_ctx] (with SoftmaxScaling over K + n keys);
    Broadcast updates all rows x (context and query) from the refreshed latents z.
    Shares the post-attention MLP between latents and rows so 5-6 layers stay within 4.8M params.
    """

    def __init__(self, dim, n_heads, ff_factor=2, scaling=True, ff_hidden=None):
        super().__init__()
        self.gather_norm_q = nn.RMSNorm(dim)
        self.gather_norm_kv = nn.RMSNorm(dim)
        self.gather_attn = Attention(dim, n_heads, scaling=scaling)
        self.bcast_norm_q = nn.RMSNorm(dim)
        self.bcast_norm_kv = nn.RMSNorm(dim)
        self.bcast_attn = Attention(dim, n_heads, scaling=False)
        self.norm_ff = nn.RMSNorm(dim)
        self.mlp = MLP(dim, dim * ff_factor if ff_hidden is None else ff_hidden)

    def gather(self, z, x_ctx):
        return checkpoint_training(self, self._gather, z, x_ctx)

    def _gather(self, z, x_ctx):
        kv_in = torch.cat([z, x_ctx], dim=1)
        k, v = self.gather_attn.keys_values(self.gather_norm_kv(kv_in))
        z = z + self.gather_attn.attend(self.gather_norm_q(z), k, v)
        return z + self.mlp(self.norm_ff(z))

    def bcast_kv(self, z):
        return checkpoint_training(self, self._bcast_kv, z)

    def _bcast_kv(self, z):
        return self.bcast_attn.keys_values(self.bcast_norm_kv(z))

    def broadcast(self, x, kz, vz):
        return checkpoint_training(self, self._broadcast, x, kz, vz)

    def _broadcast(self, x, kz, vz):
        x = x + self.bcast_attn.attend(self.bcast_norm_q(x), kz, vz)
        return x + self.mlp(self.norm_ff(x))

    def icl_step_latent(self, z, x, ctx_marker):
        """One ISAB context+query ICL block step (outer-checkpoint & torch.compile friendly)."""
        n = ctx_marker.shape[0]
        z = self.gather(z, x[:, :n].contiguous())
        kz, vz = self.bcast_kv(z)
        return z, self.broadcast(x, kz, vz)


class HedgehogAttention(nn.Module):
    """Bidirectional O(n) positive-exponential kernel linear attention (Hedgehog, Zhang et al. ICLR 2024).

    Feature map phi(x) = softmax([u, -u], dim=-1) where u = x_norm @ W * temp + b maps each head to F = 2*M
    strictly positive coordinates summing to 1 (zero overflow in bf16/fp16, spiky, monotonic).
    State (S = mean_i phi(k_i) v_i^T, z = mean_i phi(k_i)) is O(1) w.r.t. context length n and scale-invariant.
    """

    INFER_CHUNK = 16_384

    def __init__(self, dim, n_heads, feat_dim=128):
        super().__init__()
        assert dim % n_heads == 0 and feat_dim % 2 == 0 and feat_dim >= 2
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.feat_dim = feat_dim
        half = feat_dim // 2
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.qk_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        # Per-head feature projection initialized with orthonormal-like rows so phi starts well-conditioned.
        w = torch.empty(n_heads, self.head_dim, half)
        for h in range(n_heads):
            nn.init.orthogonal_(w[h])
        self.feat_w = nn.Parameter(w)
        self.feat_b = nn.Parameter(torch.zeros(n_heads, half))
        # Learnable per-head temperature (softplus -> positive, starts near 1.5 for moderate sharpness).
        self.log_temp = nn.Parameter(torch.full((n_heads, 1, 1), 1.25))

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def _phi(self, x):
        # Always compute feature map in fp32 (with autocast disabled so matmul stays fp32 under bf16/fp16 AMP).
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xn = self.qk_norm(x.float())
            temp = F.softplus(self.log_temp.float())
            u = torch.matmul(xn, self.feat_w.float()) * temp + self.feat_b.float()[None, :, None, :]
            return F.softmax(torch.cat([u, -u], dim=-1), dim=-1)  # (B, H, L, F), fp32

    def build_state(self, kv_input, norm=None, valid_mask=None):
        """norm (inference): a row-wise module applied to kv_input first, chunk by chunk on long inputs (same
        result as build_state(norm(kv_input)) without the normalized copy of kv_input).
        valid_mask (optional, (B, L) bool): ignores padded context rows and normalizes by each task's true count."""
        B, L, _ = kv_input.shape
        chunk = self.INFER_CHUNK
        dev_type = kv_input.device.type
        if valid_mask is not None:
            if norm is not None:
                kv_input = norm(kv_input)
            k, v = self.kv(kv_input).chunk(2, dim=-1)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                phi_k = self._phi(self.split(k))  # (B, H, L, F) fp32
                vm = valid_mask[:, None, :, None].to(phi_k.dtype)
                phi_k = phi_k * vm
                vf = self.split(v).float()
                inv_n = 1.0 / valid_mask.sum(dim=1).clamp_min(1).float()[:, None, None, None]
                kv_state = torch.matmul(phi_k.transpose(-2, -1), vf) * inv_n
                k_mean = phi_k.sum(dim=2) * inv_n.squeeze(-1)
            return kv_state, k_mean
        if (not self.training and not torch.is_grad_enabled() and kv_input.is_cuda
                and torch.is_autocast_enabled("cuda") and B * L >= _triton.triton_min_icl_tokens()):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_hedgehog(self, dt):
                use_tri_norm = (norm is not None and type(norm) is FoldedRMSNorm
                                and kv_input.dtype == torch.float32 and kv_input.shape[-1] in (256, 512))
                step = max(chunk, 131_072 // max(1, B))
                if L <= step:
                    inp = (_triton.rmsnorm_f32_to_f16(kv_input.contiguous(), norm.eps, dt)
                           if use_tri_norm else (kv_input if norm is None else norm(kv_input)))
                    kv_raw = self.kv(inp)
                    return _triton.hedgehog_build_state_kv(kv_raw, self)
                H, D = self.n_heads, self.head_dim
                kv_state = torch.zeros(B, H, self.feat_dim, D, device=kv_input.device, dtype=torch.float32)
                k_sum = torch.zeros(B, H, self.feat_dim, device=kv_input.device, dtype=torch.float32)
                for i in range(0, L, step):
                    rows = kv_input[:, i : i + step]
                    inp = (_triton.rmsnorm_f32_to_f16(rows.contiguous(), norm.eps, dt)
                           if use_tri_norm else (rows if norm is None else norm(rows)))
                    kv_raw = self.kv(inp)
                    c_len = rows.shape[1]
                    st_c, km_c = _triton.hedgehog_build_state_kv(kv_raw, self)
                    kv_state.add_(st_c, alpha=c_len)
                    k_sum.add_(km_c, alpha=c_len)
                    del inp, kv_raw, st_c, km_c
                inv_n = 1.0 / L
                return kv_state.mul_(inv_n), k_sum.mul_(inv_n)
        if not self.training and not torch.is_grad_enabled() and L > chunk:
            H, D = self.n_heads, self.head_dim
            kv_state = torch.zeros(B, H, self.feat_dim, D, device=kv_input.device, dtype=torch.float32)
            k_sum = torch.zeros(B, H, self.feat_dim, device=kv_input.device, dtype=torch.float32)
            for i in range(0, L, chunk):
                rows = kv_input[:, i : i + chunk]
                k, v = self.kv(rows if norm is None else norm(rows)).chunk(2, dim=-1)
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    phi_k = self._phi(self.split(k))
                    kv_state.add_(torch.matmul(phi_k.transpose(-2, -1), self.split(v).float()))
                    k_sum.add_(phi_k.sum(dim=2))
            inv_n = 1.0 / L
            return kv_state.mul_(inv_n), k_sum.mul_(inv_n)
        if norm is not None:
            kv_input = norm(kv_input)
        k, v = self.kv(kv_input).chunk(2, dim=-1)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            phi_k = self._phi(self.split(k))  # (B, H, L, F) fp32
            vf = self.split(v).float()        # (B, H, L, D) fp32
            # Scale by 1/L so state magnitude is O(1) independent of context length n (safe even at n=1M in fp16).
            inv_n = 1.0 / phi_k.shape[2]
            kv_state = torch.matmul(phi_k.transpose(-2, -1), vf) * inv_n  # (B, H, F, D) fp32
            k_mean = phi_k.mean(dim=2)                                    # (B, H, F) fp32
        return kv_state, k_mean

    def attend_state(self, q_input, kv_state, k_mean):
        B, L, D_tot = q_input.shape
        chunk = self.INFER_CHUNK
        dev_type = q_input.device.type
        if (not self.training and not torch.is_grad_enabled() and q_input.is_cuda
                and torch.is_autocast_enabled("cuda") and B * L >= _triton.triton_min_icl_tokens()):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_hedgehog(self, dt):
                q_raw = self.q(q_input)
                o = _triton.hedgehog_attend(q_raw, self, kv_state, k_mean)
                return self.out(o)
        if not self.training and not torch.is_grad_enabled() and L > chunk:
            kvs = kv_state.float()
            km = k_mean.float().unsqueeze(-1)
            out = None
            for i in range(0, L, chunk):
                q = self.split(self.q(q_input[:, i : i + chunk]))
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    phi_q = self._phi(q)
                    num = torch.matmul(phi_q, kvs)
                    den = torch.matmul(phi_q, km).clamp_min(1e-6)
                    o = (num / den).to(q.dtype).transpose(1, 2).reshape(B, q.shape[2], D_tot)
                y = self.out(o)
                if out is None:
                    out = y.new_empty(B, L, y.shape[-1])
                out[:, i : i + chunk] = y
            return out
        q = self.split(self.q(q_input))
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            phi_q = self._phi(q)                                          # (B, H, Lq, F) fp32
            num = torch.matmul(phi_q, kv_state.float())                   # (B, H, Lq, D) fp32
            den = torch.matmul(phi_q, k_mean.float().unsqueeze(-1)).clamp_min(1e-6)
            o = (num / den).to(q.dtype)
        B, H, L, D = o.shape
        return self.out(o.transpose(1, 2).reshape(B, L, H * D))


class HedgehogBlock(nn.Module):
    """Pre-norm residual block with bidirectional O(n) Hedgehog linear attention."""

    def __init__(self, dim, n_heads, ff_factor=2, feat_dim=128, ff_hidden=None):
        super().__init__()
        self.norm_q = nn.RMSNorm(dim)
        self.norm_kv = nn.RMSNorm(dim)
        self.norm_ff = nn.RMSNorm(dim)
        self.attn = HedgehogAttention(dim, n_heads, feat_dim=feat_dim)
        self.mlp = MLP(dim, dim * ff_factor if ff_hidden is None else ff_hidden)

    def _can_triton_icl(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.float16, torch.bfloat16)
                and x.dtype == torch.float32 and x.shape[-1] in (256, 512)
                and x.shape[0] * x.shape[1] >= _triton.triton_min_icl_tokens()
                and type(self.norm_q) is FoldedRMSNorm and type(self.norm_ff) is FoldedRMSNorm
                and _triton.triton_enabled("triton_icl")
                and not _triton.any_broken("rmsnorm_f32_to_f16", "res_add_rmsnorm_f32_f16", "gelu_inplace")
                and _triton.can_fuse_hedgehog(self.attn, torch.get_autocast_dtype("cuda")))

    def build_state(self, kv_input, valid_mask=None):
        if valid_mask is not None:
            return self._build_state(kv_input, valid_mask=valid_mask)
        return checkpoint_training(self, self._build_state, kv_input)

    def _build_state(self, kv_input, valid_mask=None):
        if (not self.training and not torch.is_grad_enabled() and kv_input.is_cuda
                and torch.is_autocast_enabled("cuda") and type(self.norm_kv) is FoldedRMSNorm):
            return self.attn.build_state(kv_input, norm=self.norm_kv, valid_mask=valid_mask)
        return self.attn.build_state(self.norm_kv(kv_input), valid_mask=valid_mask)

    def forward(self, x, kv_state, k_mean):
        return checkpoint_training(self, self._forward, x, kv_state, k_mean)

    def _forward(self, x, kv_state, k_mean):
        if self._can_triton_icl(x) and x.is_contiguous():
            dt = torch.get_autocast_dtype("cuda")
            nx = _triton.rmsnorm_f32_to_f16(x, self.norm_q.eps, dt)
            delta1 = self.attn.attend_state(nx, kv_state, k_mean)
            x_buf, nx_ff = _triton.res_add_rmsnorm_f32_f16(x.clone(), delta1, self.norm_ff.eps, do_norm=True)
            delta2 = self.mlp.fc2(_triton.gelu_inplace(self.mlp.fc1(nx_ff)))
            return _triton.res_add_rmsnorm_f32_f16(x_buf, delta2, None, do_norm=False)
        x = x + self.attn.attend_state(self.norm_q(x), kv_state, k_mean)
        return x + self.mlp(self.norm_ff(x))

    def build_state_rows(self, x):
        """Inference build_state(x) without the normalized copy of x: HedgehogAttention.build_state normalizes
        and projects INFER_CHUNK rows at a time in the same order, with the same result."""
        return self.attn.build_state(x, norm=self.norm_kv)

    def forward_inplace(self, x, kv_state, k_mean, chunk_tokens=None):
        """Inference forward() that overwrites x (B, L, dim) chunk by chunk of rows (Hedgehog attention and the
        MLP are row-wise given the state). The caller must not need the input x."""
        B, L, _ = x.shape
        step = max(ICL_CHUNK_MIN_ROWS, (ICL_CHUNK_TOKENS if chunk_tokens is None else chunk_tokens) // max(1, B))
        use_tri = self._can_triton_icl(x)
        dt = torch.get_autocast_dtype("cuda") if use_tri else x.dtype
        for i in range(0, L, step):
            rows = x[:, i : i + step]
            if use_tri:
                r_c = rows if (B == 1 and rows.is_contiguous()) else rows.contiguous()
                nx = _triton.rmsnorm_f32_to_f16(r_c, self.norm_q.eps, dt)
                delta1 = self.attn.attend_state(nx, kv_state, k_mean)
                r_c, nx_ff = _triton.res_add_rmsnorm_f32_f16(r_c, delta1, self.norm_ff.eps, do_norm=True)
                delta2 = self.mlp.fc2(_triton.gelu_inplace(self.mlp.fc1(nx_ff)))
                _triton.res_add_rmsnorm_f32_f16(r_c, delta2, None, do_norm=False)
                if r_c is not rows:
                    x[:, i : i + step] = r_c
            else:
                y = rows + self.attn.attend_state(self.norm_q(rows), kv_state, k_mean)
                x[:, i : i + step] = y + self.mlp(self.norm_ff(y))
        return x

    def icl_step_cat(self, x, ctx_marker):
        """One Hedgehog context+query block step on concatenated [T, ctx, qry]."""
        L = ctx_marker.shape[0]
        st = self.build_state(x[:, :L].contiguous())
        return self(x, *st)

    def icl_step_pair(self, x_ctx, x_qry):
        """One Hedgehog context+query block step on separate (x_ctx, x_qry) tensors."""
        st = self.build_state(x_ctx)
        return self(x_ctx, *st), self(x_qry, *st)


class HybridHeadAttention(nn.Module):
    """Mixed-head O(n) ICL attention: (n_heads - n_hh) sharp Softmax heads (exact dense when n <= K,
    rotating anchor-hub when n > K) + n_hh global 100%-coverage Hedgehog linear-attention heads.

    Shares single Q/KV/Out projections with standard Block while preserving full softmax depth on every
    layer and adding O(1)-state length-invariant global context across all N rows.
    """

    INFER_CHUNK = 16_384

    def __init__(self, dim, n_heads, n_hedgehog_heads=2, feat_dim=128):
        super().__init__()
        assert dim % n_heads == 0 and 1 <= n_hedgehog_heads < n_heads
        assert feat_dim % 2 == 0 and feat_dim >= 2
        self.n_heads = n_heads
        self.n_hh = n_hedgehog_heads
        self.n_sm = n_heads - n_hedgehog_heads
        self.head_dim = dim // n_heads
        self.feat_dim = feat_dim
        half = feat_dim // 2
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.scaling = SoftmaxScaling(self.n_sm, self.head_dim)
        self.qk_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        w = torch.empty(self.n_hh, self.head_dim, half)
        for h in range(self.n_hh):
            nn.init.orthogonal_(w[h])
        self.feat_w = nn.Parameter(w)
        self.feat_b = nn.Parameter(torch.zeros(self.n_hh, half))
        self.log_temp = nn.Parameter(torch.full((self.n_hh, 1, 1), 1.25))

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def _phi(self, x_h):
        xn = self.qk_norm(x_h.float())
        temp = F.softplus(self.log_temp.float())
        u = torch.matmul(xn, self.feat_w.float()) * temp + self.feat_b.float()[None, :, None, :]
        return F.softmax(torch.cat([u, -u], dim=-1), dim=-1)

    def hh_build_state(self, k_h, v_h):
        B, H, L, D = k_h.shape
        chunk = self.INFER_CHUNK
        if not self.training and not torch.is_grad_enabled() and L > chunk:
            kv_state = torch.zeros(B, H, self.feat_dim, D, device=k_h.device, dtype=torch.float32)
            k_sum = torch.zeros(B, H, self.feat_dim, device=k_h.device, dtype=torch.float32)
            for i in range(0, L, chunk):
                phi_k = self._phi(k_h[:, :, i : i + chunk])
                kv_state.add_(torch.matmul(phi_k.transpose(-2, -1), v_h[:, :, i : i + chunk].float()))
                k_sum.add_(phi_k.sum(dim=2))
            inv_n = 1.0 / L
            return kv_state.mul_(inv_n), k_sum.mul_(inv_n)
        phi_k = self._phi(k_h)
        inv_n = 1.0 / phi_k.shape[2]
        kv_state = torch.matmul(phi_k.transpose(-2, -1), v_h.float()) * inv_n
        k_mean = phi_k.mean(dim=2)
        return kv_state, k_mean

    def hh_attend(self, q_h, kv_state, k_mean):
        B, H, L, D = q_h.shape
        chunk = self.INFER_CHUNK
        if not self.training and not torch.is_grad_enabled() and L > chunk:
            kvs = kv_state.float()
            km = k_mean.float().unsqueeze(-1)
            out = q_h.new_empty(B, H, L, D)
            for i in range(0, L, chunk):
                phi_q = self._phi(q_h[:, :, i : i + chunk])
                num = torch.matmul(phi_q, kvs)
                den = torch.matmul(phi_q, km).clamp_min(1e-6)
                out[:, :, i : i + chunk] = (num / den).to(q_h.dtype)
            return out
        phi_q = self._phi(q_h)
        num = torch.matmul(phi_q, kv_state.float())
        den = torch.matmul(phi_q, k_mean.float().unsqueeze(-1)).clamp_min(1e-6)
        return (num / den).to(q_h.dtype)

    def sm_query_attn(self, q_s, k_s, v_s, kv_heads):
        q_s = self.scaling(q_s, k_s.shape[2])
        if k_s.dtype != q_s.dtype:
            k_s = k_s.to(q_s.dtype)
        if v_s.dtype != q_s.dtype:
            v_s = v_s.to(q_s.dtype)
        if kv_heads is None or kv_heads >= self.n_sm:
            return sdpa(q_s, k_s, v_s)
        if (kv_heads == 1 and not self.training and not torch.is_grad_enabled()
                and fuse_enabled("mqa") and (q_s.is_cuda or k_s.shape[2] >= 1024)):
            return sdpa(q_s, k_s[:, :1].expand(-1, self.n_sm, -1, -1), v_s[:, :1].expand(-1, self.n_sm, -1, -1))
        if q_s.is_cuda and self.n_sm % kv_heads == 0 and q_s.shape[0] <= SDPA_MAX_BATCH:
            return F.scaled_dot_product_attention(
                q_s, k_s[:, :kv_heads].contiguous(), v_s[:, :kv_heads].contiguous(), enable_gqa=True)
        r = self.n_sm // kv_heads
        return sdpa(q_s, k_s[:, :kv_heads].repeat_interleave(r, dim=1), v_s[:, :kv_heads].repeat_interleave(r, dim=1))


class HybridHeadBlock(nn.Module):
    """Pre-norm residual ICL block with mixed Softmax (anchor/dense) + Hedgehog global heads."""

    def __init__(self, dim, n_heads, ff_factor=2, n_hedgehog_heads=2, feat_dim=128, ff_hidden=None):
        super().__init__()
        self.norm_q = nn.RMSNorm(dim)
        self.norm_kv = nn.RMSNorm(dim)
        self.norm_ff = nn.RMSNorm(dim)
        self.attn = HybridHeadAttention(dim, n_heads, n_hedgehog_heads=n_hedgehog_heads, feat_dim=feat_dim)
        self.mlp = MLP(dim, dim * ff_factor if ff_hidden is None else ff_hidden)

    def forward_ctx(self, x, hub_len=None):
        """Encode-only pass: hub_len=None runs exact dense on Softmax heads, else anchor-hub."""
        return checkpoint_training(self, self._forward_ctx, x, hub_len)

    def _forward_ctx(self, x, hub_len=None):
        a = self.attn
        Hs = a.n_sm
        if (not self.training and not torch.is_grad_enabled()
                and type(self.norm_q) is FoldedRMSNorm and type(self.norm_kv) is FoldedRMSNorm
                and self.norm_q.eps == self.norm_kv.eps):
            nx = self.norm_q(x)
            k_raw, v_raw = a.kv(nx).chunk(2, dim=-1)
            q_in = nx
        else:
            k_raw, v_raw = a.kv(self.norm_kv(x)).chunk(2, dim=-1)
            q_in = self.norm_q(x)
        k_all, v_all = a.split(k_raw), a.split(v_raw)
        q_all = a.split(a.q(q_in))
        k_s, v_s, q_s = k_all[:, :Hs], v_all[:, :Hs], q_all[:, :Hs]
        k_h, v_h, q_h = k_all[:, Hs:], v_all[:, Hs:], q_all[:, Hs:]
        if k_s.dtype != q_s.dtype:
            k_s = k_s.to(q_s.dtype)
        if v_s.dtype != q_s.dtype:
            v_s = v_s.to(q_s.dtype)
        if hub_len is None:
            o_s = sdpa(a.scaling(q_s, k_s.shape[2]), k_s, v_s)
            k_cache, v_cache = k_s, v_s
        else:
            k_hub = k_s[:, :, :hub_len].contiguous()
            v_hub = v_s[:, :, :hub_len].contiguous()
            q_hub = a.scaling(q_s[:, :, :hub_len].contiguous(), k_s.shape[2])
            q_spk = a.scaling(q_s[:, :, hub_len:].contiguous(), hub_len)
            o_s = torch.cat([sdpa(q_hub, k_s, v_s), sdpa(q_spk, k_hub, v_hub)], dim=2)
            k_cache, v_cache = k_hub, v_hub
        kv_st, k_mean = a.hh_build_state(k_h, v_h)
        o_h = a.hh_attend(q_h, kv_st, k_mean).to(o_s.dtype)
        o = torch.cat([o_s, o_h], dim=1)
        B, H, L, D = o.shape
        x = x + a.out(o.transpose(1, 2).reshape(B, L, H * D))
        return x + self.mlp(self.norm_ff(x)), (k_cache, v_cache, kv_st, k_mean)

    def forward_qry(self, x, k_cache, v_cache, kv_st, k_mean, kv_heads=None):
        return checkpoint_training(self, self._forward_qry, x, k_cache, v_cache, kv_st, k_mean, kv_heads)

    def _forward_qry(self, x, k_cache, v_cache, kv_st, k_mean, kv_heads=None):
        a = self.attn
        Hs = a.n_sm
        q_all = a.split(a.q(self.norm_q(x)))
        o_s = a.sm_query_attn(q_all[:, :Hs], k_cache, v_cache, kv_heads)
        o_h = a.hh_attend(q_all[:, Hs:], kv_st, k_mean).to(o_s.dtype)
        o = torch.cat([o_s, o_h], dim=1)
        B, H, L, D = o.shape
        x = x + a.out(o.transpose(1, 2).reshape(B, L, H * D))
        return x + self.mlp(self.norm_ff(x))

    def forward_pair_anchor(self, x_ctx, x_qry, hub_len, kv_heads):
        return checkpoint_training(self, self._forward_pair_anchor, x_ctx, x_qry, hub_len, kv_heads)

    def _forward_pair_anchor(self, x_ctx, x_qry, hub_len, kv_heads):
        a = self.attn
        Hs = a.n_sm
        k_raw, v_raw = a.kv(self.norm_kv(x_ctx)).chunk(2, dim=-1)
        k_all, v_all = a.split(k_raw), a.split(v_raw)
        q_ctx = a.split(a.q(self.norm_q(x_ctx)))
        q_qry = a.split(a.q(self.norm_q(x_qry)))
        k_s, v_s = k_all[:, :Hs], v_all[:, :Hs]
        if k_s.dtype != q_ctx.dtype:
            k_s = k_s.to(q_ctx.dtype)
        if v_s.dtype != q_ctx.dtype:
            v_s = v_s.to(q_ctx.dtype)
        s = k_s.shape[2]
        k_hub = k_s[:, :, :hub_len].contiguous()
        v_hub = v_s[:, :, :hub_len].contiguous()
        q_hub = a.scaling(q_ctx[:, :Hs, :hub_len].contiguous(), s)
        q_spk = a.scaling(q_ctx[:, :Hs, hub_len:].contiguous(), hub_len)
        o_ctx_s = torch.cat([sdpa(q_hub, k_s, v_s), sdpa(q_spk, k_hub, v_hub)], dim=2)
        o_qry_s = a.sm_query_attn(q_qry[:, :Hs].contiguous(), k_hub, v_hub, kv_heads)
        kv_st, k_mean = a.hh_build_state(k_all[:, Hs:], v_all[:, Hs:])
        o_ctx_h = a.hh_attend(q_ctx[:, Hs:], kv_st, k_mean).to(o_ctx_s.dtype)
        o_qry_h = a.hh_attend(q_qry[:, Hs:], kv_st, k_mean).to(o_qry_s.dtype)
        o_ctx = torch.cat([o_ctx_s, o_ctx_h], dim=1)
        o_qry = torch.cat([o_qry_s, o_qry_h], dim=1)
        B, H, Lc, D = o_ctx.shape
        x_ctx = x_ctx + a.out(o_ctx.transpose(1, 2).reshape(B, Lc, H * D))
        x_ctx = x_ctx + self.mlp(self.norm_ff(x_ctx))
        Lq = o_qry.shape[2]
        x_qry = x_qry + a.out(o_qry.transpose(1, 2).reshape(B, Lq, H * D))
        x_qry = x_qry + self.mlp(self.norm_ff(x_qry))
        return x_ctx, x_qry

    def forward_pair_dense(self, x_ctx, x_qry, kv_heads):
        return checkpoint_training(self, self._forward_pair_dense, x_ctx, x_qry, kv_heads)

    def _forward_pair_dense(self, x_ctx, x_qry, kv_heads):
        a = self.attn
        Hs = a.n_sm
        k_raw, v_raw = a.kv(self.norm_kv(x_ctx)).chunk(2, dim=-1)
        k_all, v_all = a.split(k_raw), a.split(v_raw)
        q_ctx = a.split(a.q(self.norm_q(x_ctx)))
        q_qry = a.split(a.q(self.norm_q(x_qry)))
        k_s, v_s = k_all[:, :Hs], v_all[:, :Hs]
        if k_s.dtype != q_ctx.dtype:
            k_s = k_s.to(q_ctx.dtype)
        if v_s.dtype != q_ctx.dtype:
            v_s = v_s.to(q_ctx.dtype)
        o_ctx_s = sdpa(a.scaling(q_ctx[:, :Hs].contiguous(), k_s.shape[2]), k_s, v_s)
        o_qry_s = a.sm_query_attn(q_qry[:, :Hs].contiguous(), k_s, v_s, kv_heads)
        kv_st, k_mean = a.hh_build_state(k_all[:, Hs:], v_all[:, Hs:])
        o_ctx_h = a.hh_attend(q_ctx[:, Hs:], kv_st, k_mean).to(o_ctx_s.dtype)
        o_qry_h = a.hh_attend(q_qry[:, Hs:], kv_st, k_mean).to(o_qry_s.dtype)
        o_ctx = torch.cat([o_ctx_s, o_ctx_h], dim=1)
        o_qry = torch.cat([o_qry_s, o_qry_h], dim=1)
        B, H, Lc, D = o_ctx.shape
        x_ctx = x_ctx + a.out(o_ctx.transpose(1, 2).reshape(B, Lc, H * D))
        x_ctx = x_ctx + self.mlp(self.norm_ff(x_ctx))
        Lq = o_qry.shape[2]
        x_qry = x_qry + a.out(o_qry.transpose(1, 2).reshape(B, Lq, H * D))
        x_qry = x_qry + self.mlp(self.norm_ff(x_qry))
        return x_ctx, x_qry

    def icl_step_anchor(self, x_ctx, x_qry, hub_marker=None):
        hub_len = self._icl_hub_len if hub_marker is None else hub_marker.shape[0]
        return self.forward_pair_anchor(x_ctx, x_qry, hub_len, self._icl_kv_heads)

    def icl_step_dense(self, x_ctx, x_qry):
        return self.forward_pair_dense(x_ctx, x_qry, self._icl_kv_heads)


# Native CUDA F.rms_norm is a single fused pass for any tensor size; HIP regresses above ~1M elements on 7900 XT.
RMS_FUSED_MAX_ELEMS = 1 << 30
RMS_FUSED_MAX_ELEMS_HIP = 1_000_000  # RX 7900 XT probe already regresses at 700x20.


def _fused_rms_norm(x, dim, eps):
    # Native RMSNorm accumulates reduced precision in FP32. Autocast registers this op as
    # FP32 on CUDA; disable that promotion to preserve the old path's output dtype.
    with torch.autocast(x.device.type, enabled=False):
        return F.rms_norm(x, (dim,), None, eps)


class FoldedRMSNorm(nn.Module):
    """RMSNorm whose weight was folded into the linear layer that reads it (inference only): one
    reduction and one multiply instead of the unfused CPU kernels. Same eps as nn.RMSNorm (eps=None:
    that of the accumulation dtype, float32 for reduced precision), reduction in at least float32."""

    def __init__(self, dim, eps=None):
        super().__init__()
        self.dim, self.eps = dim, eps

    def forward(self, x):
        acc = torch.promote_types(x.dtype, torch.float32)
        eps = torch.finfo(acc).eps if self.eps is None else self.eps
        limit = RMS_FUSED_MAX_ELEMS_HIP if torch.version.hip else RMS_FUSED_MAX_ELEMS
        # HIP fp32 differs by a few ulps. Preserve the explicit FP32 contract; use the fused
        # reduction only under inference autocast (residual tensors can still be FP32).
        if (x.is_cuda and not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda") and fuse_enabled("rms")
                and x.numel() <= limit):
            return _fused_rms_norm(x, self.dim, eps)
        ms = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=acc).square_().div_(self.dim)
        return x * ms.add_(eps).rsqrt_().to(x.dtype)


@torch.no_grad()
def fold_norm(norm, *linears):
    """Moves the weight of an RMSNorm into the linear layers fed by it; returns the weightless norm."""
    for lin in linears:
        lin.weight.mul_(norm.weight)
    return FoldedRMSNorm(norm.weight.numel(), norm.eps)


@torch.no_grad()
def interleave_rotary(block):
    """Reorders the query and key dims of each head of a block from (i, i + D/2) pairs to adjacent
    (2i, 2i + 1) pairs: q.k is unchanged (same permutation on both), and rope(..., interleaved=True)
    rotates the same pairs."""
    a = block.attn
    H, D = a.n_heads, a.head_dim
    pairs = torch.stack([torch.arange(D // 2), torch.arange(D // 2) + D // 2], -1).flatten()
    rows = (torch.arange(H)[:, None] * D + pairs).flatten().to(a.q.weight.device)
    a.q.weight.copy_(a.q.weight[rows])
    a.kv.weight[: H * D].copy_(a.kv.weight[rows])


class OrthogonalEmbedding(nn.Embedding):
    """Label embedding with orthonormal initial rows (TabPFN-3 TrainableOrthogonalEmbedding)."""

    def __init__(self, n, dim):
        super().__init__(n, dim)
        with torch.no_grad():
            q, _ = torch.linalg.qr(torch.randn(dim, min(n, dim)))
            self.weight[: q.shape[1]] = q.T


from . import _triton_ops as _triton  # noqa: E402
