# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""In-place, memory-bounded context encoding for very long contexts (no-grad inference only).

The backbone (pre-norm residual blocks, one mixer each, no MLP) computes

    r_0 = x,   r_k = r_{k-1} + mixer_k(LN_k(r_{k-1})),   out = LN_f(r_K)

(the block's `residual = hidden + residual` is exactly this). `backbone_inplace` runs it on ONE
(B, L, D) buffer that holds r and is updated in place, segment by segment: every mixer reads
LN_k(r_{k-1}) one segment at a time (the norm is row-local) and adds its output straight into the
buffer. The only full-length tensor is the buffer itself; everything else is per segment.

The mixers' existing segmented paths (hydra2._forward_segmented etc.) already bound the per-segment
temporaries but still materialize full-length inputs/outputs; the versions here differ in that:
  - inputs come from `src(s, e)` (LN of the buffer rows) instead of a full-length tensor,
  - outputs are added into the buffer as soon as no later read needs the old rows,
  - the bidirectional scans (Hydra2, GatedDeltaNet) no longer keep a full-length forward-output
    buffer for the backward pass: pass 1 stores only the forward state at each segment start
    (plus the segment's last forward output row); pass 2, going backwards, recomputes the
    segment's forward scan from that state. ~1 extra forward scan per segment.
Arithmetic per position follows the original paths (same dtypes, same order of the fw+bw add), so
results match them up to kernel nondeterminism.
"""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn.functional as F
from einops import repeat


def infer_segment_rows() -> int:
    """Sequence-segment length for memory-bounded inference over very long contexts.

    Without gradients, the backbone mixers (Hydra2, GatedDeltaNetBranch, RowLinearAttentionBranch)
    process sequences longer than this in segments, carrying the recurrent state (scans) or the
    global sums (linear attention) across segments; a mixer's transient memory is then bounded by
    one segment instead of growing with the context. Override with FIREPFN_INFER_SEG_ROWS; 0
    disables.
    """
    return int(os.environ.get("FIREPFN_INFER_SEG_ROWS", 262144))


def use_segmented_inference(seqlen: int) -> bool:
    seg = infer_segment_rows()
    return seg > 0 and seqlen > seg and not torch.is_grad_enabled()


def stream_ctx_rows() -> int:
    """Contexts longer than this are encoded by the streaming path; 0 disables it."""
    return int(os.environ.get("FIREPFN_STREAM_CTX_ROWS", 262144))


def stream_chunk_elems() -> int:
    """Element budget of one encoder row chunk's (B, n, K + C, D) token tensor."""
    return int(os.environ.get("FIREPFN_STREAM_CHUNK_ELEMS", 2**30))


def stream_summary_rows():
    """If set, the encoder's column summaries use this many random context rows (approximation)."""
    v = os.environ.get("FIREPFN_STREAM_SUMMARY_ROWS")
    return int(v) if v else None


class phase:
    """`with phase("name"):` prints synchronized wall time and peak memory of the block when
    FIREPFN_STREAM_PROFILE=1 (no-op otherwise)."""

    def __init__(self, name):
        self.name = name
        self.on = os.environ.get("FIREPFN_STREAM_PROFILE") == "1"

    def __enter__(self):
        if self.on:
            import time
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.on:
            import time
            torch.cuda.synchronize()
            print(f"[stream] {self.name:28s} {time.perf_counter() - self.t0:8.2f} s   "
                  f"alloc {torch.cuda.memory_allocated() / 2**30:6.1f} GB  peak {torch.cuda.max_memory_allocated() / 2**30:6.1f} GB",
                  flush=True)
        return False


# Which streaming paths the context-cache builds since the last reset_path_stats() took (read by
# the runtime benchmark, firepfn.eval.runtime): any_stream = the streaming path ran at all,
# token_recompute = the encoder could not keep its full token buffer and recomputed per summary
# pass (KumoTableEncoder.encode_context_stream), host_offload = the context buffer was kept in
# host memory (host_buffer_gib: its size).
_PATH_STATS = {}


def reset_path_stats():
    _PATH_STATS.clear()
    _PATH_STATS.update(any_stream=False, token_recompute=False, host_offload=False,
                       host_buffer_gib=float("nan"))


def path_stats() -> dict:
    return dict(_PATH_STATS)


def _note_path(**flags):
    if not _PATH_STATS:
        reset_path_stats()
    _PATH_STATS["any_stream"] = True
    for k, v in flags.items():
        _PATH_STATS[k] = (_PATH_STATS[k] or v) if isinstance(v, bool) else v


def token_buffer_fits(nbytes: int) -> bool:
    """Whether the streaming context path can afford the encoder's full token buffer (nbytes)
    instead of recomputing it per summary pass. FIREPFN_STREAM_TOKEN_BUDGET_GB sets the budget
    explicitly (0 = always recompute); otherwise it is the memory still free for this process --
    device free memory, or FIREPFN_GPU_CAP_GB (an emulated smaller card) minus what is allocated
    -- less a margin for the encoder/backbone working sets."""
    v = os.environ.get("FIREPFN_STREAM_TOKEN_BUDGET_GB")
    if v is not None and v != "":
        return nbytes <= float(v) * 2**30
    allocated = torch.cuda.memory_allocated()
    free_dev, _ = torch.cuda.mem_get_info()
    free = free_dev + torch.cuda.memory_reserved() - allocated
    cap = os.environ.get("FIREPFN_GPU_CAP_GB")
    if cap:
        free = min(free, float(cap) * 2**30 - allocated)
    return nbytes * 1.1 + 12 * 2**30 <= free


def offload_mode() -> str:
    """FIREPFN_STREAM_OFFLOAD: where the streaming path keeps its (B, N, D) fp32 context buffer.
    "auto" (default): host memory when the buffer plus a working-set margin does not fit in the
    free GPU memory; "1": always host; "0": always GPU."""
    return os.environ.get("FIREPFN_STREAM_OFFLOAD", "auto").strip().lower()


def offload_margin_bytes() -> int:
    """GPU memory kept free for the encoder / backbone / cross-attention working sets when "auto"
    decides whether the context buffer stays on the GPU (FIREPFN_STREAM_OFFLOAD_MARGIN_GB, 40)."""
    return int(float(os.environ.get("FIREPFN_STREAM_OFFLOAD_MARGIN_GB", 40)) * 2**30)


def _free_gpu_bytes() -> int:
    allocated = torch.cuda.memory_allocated()
    free_dev, _ = torch.cuda.mem_get_info()
    free = free_dev + torch.cuda.memory_reserved() - allocated
    cap = os.environ.get("FIREPFN_GPU_CAP_GB")
    if cap:
        free = min(free, int(float(cap) * 2**30) - allocated)
    return free


class HostBuffer:
    """A (B, L, D) buffer in (page-locked) host memory that the streaming code indexes like a
    device tensor: `buf[:, s:e]` returns a device copy of those rows, `buf[:, s:e] = t` writes
    them back, and `buf[:, s:e] += t` (Python: get, add on the device, set) updates them. Every
    access in stream_infer / FirePFN streaming goes through one row range at a time, so the
    device only ever holds one segment / key chunk of the buffer. Copies are synchronous, so
    the read-before-write order of the streamed mixers is kept as is; values are bit-identical
    to the device buffer (fp32 in, fp32 out, same arithmetic on the device).

    The memory is pinned with cudaHostRegister instead of torch's pinned allocator, which rounds
    a block up to the next power of two (a 366 GiB buffer would take 512 GiB). The driver
    rejects a single registration above 512 GiB, and a copy may not span two registrations, so
    the rows are kept in separate pieces of at most FIREPFN_STREAM_OFFLOAD_PIN_CHUNK_GB (default
    256) GiB, each registered on its own, and an access that crosses a piece boundary is split
    there. If any registration fails, the buffer stays pageable. Set FIREPFN_STREAM_OFFLOAD_PIN=0
    to keep it pageable (slower copies)."""

    def __init__(self, shape, device, dtype=torch.float32):
        B, L, D = shape
        self.device = torch.device(device)
        self.dtype = dtype
        self.shape = torch.Size(shape)
        chunk_gb = float(os.environ.get("FIREPFN_STREAM_OFFLOAD_PIN_CHUNK_GB", "256"))
        row_bytes = max(1, B * D * torch.tensor([], dtype=dtype).element_size())
        rows = max(1, int(chunk_gb * 2**30) // row_bytes)
        self.starts = list(range(0, L, rows)) or [0]
        self.pieces = [torch.empty(B, min(rows, L - s), D, dtype=dtype) for s in self.starts]
        self._registered = []  # pieces registered with cudaHostRegister
        if os.environ.get("FIREPFN_STREAM_OFFLOAD_PIN", "1") != "0" and L > 0:
            self._register()

    def _register(self):
        cudart = torch.cuda.cudart()
        for t in self.pieces:
            err = cudart.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
            if int(err) != 0:  # not cudaSuccess: undo, clear the error, stay pageable
                _clear_cuda_error()
                self._unregister()
                nbytes = sum(p.numel() * p.element_size() for p in self.pieces)
                warnings.warn(f"FirePFN: could not pin the {nbytes / 2**30:.1f} GiB host context "
                              f"buffer ({err}); using pageable memory (slower copies)")
                return
            self._registered.append(t)

    def _unregister(self):
        cudart = torch.cuda.cudart()
        for t in self._registered:
            cudart.cudaHostUnregister(t.data_ptr())
        self._registered = []

    @property
    def pinned(self) -> bool:
        return bool(self._registered)

    def _parts(self, key):
        """(piece, start, end, offset in the requested range) for `buf[:, s:e]`."""
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], slice) and key[1].step in (None, 1)):
            raise TypeError(f"HostBuffer supports buf[:, s:e] only, got {key!r}")
        s, e, _ = key[1].indices(self.shape[1])
        out = []
        for p0, t in zip(self.starts, self.pieces):
            a, b = max(s, p0), min(e, p0 + t.shape[1])
            if a < b:
                out.append((t, a - p0, b - p0, a - s))
        return out, max(0, e - s)

    def __getitem__(self, key):
        parts, n = self._parts(key)
        if len(parts) == 1:
            t, a, b, _ = parts[0]
            return t[:, a:b].to(self.device)
        if not parts:
            return torch.empty(self.shape[0], n, self.shape[2], dtype=self.dtype, device=self.device)
        return torch.cat([t[:, a:b].to(self.device) for t, a, b, _ in parts], dim=1)

    def __setitem__(self, key, value):
        parts, _ = self._parts(key)
        for t, a, b, o in parts:
            t[:, a:b].copy_(value[:, o:o + (b - a)])

    def __del__(self):
        if getattr(self, "_registered", None):
            try:
                self._unregister()
            except Exception:
                pass


def _clear_cuda_error():
    """Reset the runtime's last-error state after a failed cudaHostRegister, which would
    otherwise be reported by the next, unrelated CUDA call."""
    fn = getattr(torch.cuda.cudart(), "cudaGetLastError", None)
    if fn is not None:
        fn()
        return
    import ctypes
    try:
        ctypes.CDLL("libcudart.so.12").cudaGetLastError()
    except OSError:
        pass


def context_buffer(shape, device):
    """The streaming path's (B, N, D) fp32 context buffer: on the device, or a HostBuffer
    (offload_mode())."""
    mode = offload_mode()
    nbytes = 4
    for n in shape:
        nbytes *= int(n)
    host = mode in ("1", "true", "host") or (
        mode == "auto" and torch.device(device).type == "cuda"
        and nbytes + offload_margin_bytes() > _free_gpu_bytes())
    if host:
        _note_path(host_offload=True, host_buffer_gib=round(nbytes / 2**30, 1))
        with phase(f"host context buffer ({nbytes / 2**30:.1f} GiB)"):
            return HostBuffer(shape, device)
    _note_path()
    return torch.empty(shape, device=device, dtype=torch.float32)


def query_chunk_rows() -> int:
    """predict_from_cache processes query rows in chunks of this size; 0 disables chunking."""
    return int(os.environ.get("FIREPFN_QUERY_CHUNK_ROWS", 16384))


def _clone_state(st):
    if st is None:
        return None
    if isinstance(st, torch.Tensor):
        return st.clone()
    if isinstance(st, dict):
        return {k: _clone_state(v) for k, v in st.items()}
    if isinstance(st, (tuple, list)):
        return type(st)(_clone_state(v) for v in st)
    return st


# ---------------------------------------------------------------------- #
#  Hydra2 (bidirectional Mamba-3 SISO scan)
# ---------------------------------------------------------------------- #

def _hydra2_inputs(m, src, L, s, e):
    """hydra2._segment_inputs with the input rows taken from src (halo for the symmetric conv)."""
    p = m.d_conv // 2
    hs, he = max(0, s - p), min(L, e + p)
    uh = src(hs, he)
    z_xBC_angles = m.in_proj(uh)
    z, xBC, angles = torch.split(
        z_xBC_angles,
        [m.d_inner, m.d_inner + 2 * (2 * m.ngroups * m.d_state), m.num_rope_angles],
        dim=-1,
    )
    xBC = m.act(m.conv1d(xBC.transpose(1, 2)).transpose(1, 2))
    a, b = s - hs, s - hs + (e - s)
    z, xBC, angles = z[:, a:b], xBC[:, a:b], angles[:, a:b]
    x, BC = torch.split(xBC, [m.d_inner, 2 * (2 * m.ngroups * m.d_state)], dim=-1)
    us = uh[:, a:b]
    return dict(z=z, x=x, BC=BC, angles=angles,
                dd_dt=m.dt_proj(us), dd_A=m.A_proj(us), trap=m.trap_proj(us))


@torch.no_grad()
def hydra2_stream(m, src, buf, seg):
    from .hydra2 import _gated_norm_int32_safe
    L = buf.shape[1]
    starts = list(range(0, L, seg))
    fw_state_at, fw_last = {}, {}
    state = None
    for s in starts:                                   # pass 1: forward states only
        e = min(L, s + seg)
        inp = _hydra2_inputs(m, src, L, s, e)
        fw_state_at[s] = _clone_state(state)
        yf, state = m._scan_direction(inp, "fw", state)
        fw_last[s] = yf[:, -1:].clone()
        del inp, yf
    del state
    pending = None
    bw_state, bw_next = None, None                     # bw_next: bw output at position e
    for s in reversed(starts):                         # pass 2: recompute fw, run bw, emit
        e = min(L, s + seg)
        inp = _hydra2_inputs(m, src, L, s, e)          # reads rows [s-p, e+p): before writing e..
        if pending is not None:
            ps, pe, po = pending
            buf[:, ps:pe] += po
            pending = None
        yf, _ = m._scan_direction(inp, "fw", fw_state_at.pop(s))
        prev = fw_last[s - seg] if s > 0 else torch.zeros_like(yf[:, :1])
        ysum = torch.cat([prev, yf[:, :-1]], dim=1)    # position i <- fw[i-1]
        del yf
        yb, bw_state = m._scan_direction(inp, "bw", bw_state)
        yb = torch.flip(yb, dims=(1,))                 # bw[s:e] in original order
        nxt = bw_next if bw_next is not None else torch.zeros_like(yb[:, :1])
        ysum += torch.cat([yb[:, 1:], nxt], dim=1)     # position i <- bw[i+1]
        bw_next = yb[:, :1].clone()
        del yb
        x_og = inp["x"]
        D_scale = F.linear(x_og, m.fc_D.weight, bias=m.D)
        skip = x_og * repeat(D_scale, "b l h -> b l (h p)", p=m.headdim)
        y = _gated_norm_int32_safe(m.norm, ysum + skip, inp["z"])
        pending = (s, e, m.out_proj(y))
        del inp, ysum, skip, y
    ps, pe, po = pending
    buf[:, ps:pe] += po


# ---------------------------------------------------------------------- #
#  Row linear attention (global sums only)
# ---------------------------------------------------------------------- #

_INT_MAX = 2**31 - 1


@torch.no_grad()
def median_all(x, chunk=2**28):
    """x.median() (the lower median of all elements, NaN if any is NaN) for any size. torch's median
    sorts, which refuses more than INT_MAX elements (row linear attention: B * H * L values, i.e.
    above ~268M context rows with 8 heads); larger inputs use an exact radix select over the float32
    bit patterns, in chunks of `chunk` elements: 4 passes of 8-bit histograms find the k-th smallest
    key. Same value as torch's median (up to the sign of a zero median)."""
    if x.numel() <= _INT_MAX:
        return x.median()
    flat = x.reshape(-1)
    if bool(torch.isnan(flat).any()):
        return flat.new_tensor(float("nan"))
    n = flat.numel()
    k = (n - 1) // 2                          # 0-based rank of the lower median

    def keys(t):                              # float32 -> int64 in [0, 2^32), same order
        i = t.float().view(torch.int32)
        i = torch.where(i < 0, i ^ 0x7FFFFFFF, i)
        return i.to(torch.int64) + 2**31

    prefix = 0
    for p in range(4):
        shift = 24 - 8 * p
        hist = torch.zeros(256, dtype=torch.int64, device=flat.device)
        for s in range(0, n, chunk):
            key = keys(flat[s:s + chunk])
            if p:
                key = key[(key >> (shift + 8)) == prefix]
            hist += torch.bincount((key >> shift) & 255, minlength=256)
        cum = hist.cumsum(0)
        b = int(torch.searchsorted(cum, torch.tensor([k + 1], device=cum.device))[0])
        k -= int(cum[b - 1]) if b else 0
        prefix = prefix * 256 + b
    i = torch.tensor([prefix - 2**31], dtype=torch.int64).to(torch.int32)
    i = torch.where(i < 0, i ^ 0x7FFFFFFF, i)
    return i.view(torch.float32)[0].to(flat.device).to(x.dtype)


@torch.no_grad()
def linattn_stream(m, src, buf, seg):
    """RowLinearAttentionBranch._forward_segmented with src input and in-place accumulation."""
    B, L, D = buf.shape
    S = K_sum = None
    for s in range(0, L, seg):
        _, K, V = m._qkvg(src(s, min(L, s + seg)), need_q=False)
        dS = torch.matmul(K.float().transpose(-2, -1), V.float())
        dK = K.float().sum(dim=2, keepdim=True)
        S = dS if S is None else S + dS
        K_sum = dK if K_sum is None else K_sum + dK
        dt = torch.matmul(K[..., :1, :].transpose(-2, -1), V[..., :1, :]).dtype
        kdt = K.dtype
        del K, V, dS, dK
    S, K_sum = S.to(dt), K_sum.to(kdt)
    if m.eps_z_rel is not None:
        z_all = torch.cat([(m._qkvg(src(s, min(L, s + seg)), need_kv=False)[0] * K_sum).sum(-1, keepdim=True)
                           for s in range(0, L, seg)], dim=2)
        z_floor = m.eps_z_rel * median_all(z_all.float())
        del z_all
    else:
        z_floor = m.eps_z
    for s in range(0, L, seg):
        Q = m._qkvg(src(s, min(L, s + seg)), need_kv=False)[0]
        Z = (Q * K_sum).sum(dim=-1, keepdim=True).clamp(min=z_floor)
        O = m.out_norm(torch.matmul(Q, S) / Z)
        n = O.shape[2]
        buf[:, s:s + n] += m.o_proj(O.transpose(1, 2).contiguous().view(B, n, D))
        del Q, Z, O


# ---------------------------------------------------------------------- #
#  Gated DeltaNet (bidirectional via batch doubling in the original)
# ---------------------------------------------------------------------- #

@torch.no_grad()
def gdn_stream(m, src, buf, seg):
    from .deltanet import _SegmentState
    B, L, _ = buf.shape
    seg = min(seg, m._gdn_rows_per_segment(B))
    starts = list(range(0, L, seg))
    layer_idx = m.gdn.layer_idx
    if layer_idx is None:
        m.gdn.layer_idx = 0
    try:
        fw_state_at, fw_last = {}, {}
        st = _SegmentState()
        for s in starts:
            e = min(L, s + seg)
            fw_state_at[s] = _clone_state(st.state)
            o = m.gdn(src(s, e), past_key_values=st, use_cache=True)[0]
            fw_last[s] = o[:, -1:].clone()
            del o
        del st
        bw = _SegmentState()
        bw_next = None
        for s in reversed(starts):
            e = min(L, s + seg)
            u = src(s, e)                              # GDN reads only rows [s, e)
            fst = _SegmentState()
            fst.state = fw_state_at.pop(s)
            of = m.gdn(u, past_key_values=fst, use_cache=True)[0]
            prev = fw_last[s - seg] if s > 0 else torch.zeros_like(of[:, :1])
            out = torch.cat([prev, of[:, :-1]], dim=1)
            del of, fst
            ob = torch.flip(m.gdn(torch.flip(u, dims=(1,)), past_key_values=bw, use_cache=True)[0], dims=(1,))
            nxt = bw_next if bw_next is not None else torch.zeros_like(ob[:, :1])
            out += torch.cat([ob[:, 1:], nxt], dim=1)
            bw_next = ob[:, :1].clone()
            del ob, u
            buf[:, s:e] += out
            del out
    finally:
        m.gdn.layer_idx = layer_idx


# ---------------------------------------------------------------------- #
#  Cross-attention over a long context (predict)
# ---------------------------------------------------------------------- #

def use_streamed_cross_attn(n_ctx: int) -> bool:
    thr = stream_ctx_rows()
    return thr > 0 and n_ctx > thr and not torch.is_grad_enabled()


@torch.no_grad()
def cross_attn_streamed(q, context, norm_kv, k_proj, v_proj, key_rows=65536, max_score_elems=2**28,
                        values=None):
    """softmax(q K^T / sqrt(d)) V with K, V = k_proj/v_proj(norm_kv(context)) built one key chunk
    at a time (exact; online softmax in fp32). The unchunked path materializes norm_kv(context)
    (fp32) plus full K and V -- ~8 KB per context row at width 1024 -- on every cross-attention
    call. q: (B, H, Nq, d) already scaled (length temperature); context: (B, Nc, D).
    values: optional callable (start, end) -> (B, H, end - start, dv) giving the values of those
    context rows instead of v_proj (the regression head's moment retrieval).
    Returns (B, H, Nq, dv) in q's dtype (dv = d with v_proj)."""
    B, H, Nq, d = q.shape
    Nc = context.shape[1]
    qf = q.float() * (d ** -0.5)
    m = torch.full((B, H, Nq), float("-inf"), device=q.device)
    l = torch.zeros((B, H, Nq), device=q.device)
    acc = None
    cq = max(1, max_score_elems // max(B * H * key_rows, 1))
    for ks in range(0, Nc, key_rows):
        kv = norm_kv(context[:, ks:ks + key_rows])
        n = kv.shape[1]
        k = k_proj(kv).view(B, n, H, d).transpose(1, 2).float()
        if values is None:
            v = v_proj(kv).view(B, n, H, d).transpose(1, 2).float()
        else:
            v = values(ks, ks + n).float()
        del kv
        if acc is None:
            acc = torch.zeros((B, H, Nq, v.shape[-1]), device=q.device)
        for qs in range(0, Nq, cq):
            qe = min(Nq, qs + cq)
            s = torch.matmul(qf[:, :, qs:qe], k.transpose(-2, -1))                 # (B, H, cq, n)
            m_old = m[:, :, qs:qe]
            m_new = torch.maximum(m_old, s.amax(dim=-1))
            p = torch.exp(s - m_new.unsqueeze(-1))
            del s
            corr = torch.exp(m_old - m_new)
            l[:, :, qs:qe] = l[:, :, qs:qe] * corr + p.sum(dim=-1)
            acc[:, :, qs:qe] = acc[:, :, qs:qe] * corr.unsqueeze(-1) + torch.matmul(p, v)
            m[:, :, qs:qe] = m_new
            del p
        del k, v
    return (acc / l.unsqueeze(-1)).to(q.dtype)


def xattn_kv_cache_enabled() -> bool:
    """FIREPFN_XATTN_KV_CACHE (default 1): after a streamed context build (classification), turn
    the context buffer into the cross-attention keys/values in place (build_kv_inplace), so
    predict projects them once instead of once per query chunk. 0 = old per-chunk path."""
    return os.environ.get("FIREPFN_XATTN_KV_CACHE", "1").strip().lower() not in ("0", "false", "no")


# Keys per fused-attention call on the cached K/V: the interleaved layout strides 2 * D elements
# per key row, so a chunk spans keys x 2D elements; 2**19 keys x 2048 = 2**30 stays inside int32.
_KV_KEY_CHUNK = 2**19


def kv_cache_fits(nbytes: int) -> bool:
    """Whether nbytes of extra GPU memory for cached keys/values leave a working-set margin
    (FIREPFN_XATTN_KV_MARGIN_GB, default 4) free."""
    if nbytes <= 0:
        return True
    margin = float(os.environ.get("FIREPFN_XATTN_KV_MARGIN_GB", 4)) * 2**30
    return nbytes * 1.05 + margin <= _free_gpu_bytes()


@torch.no_grad()
def build_kv_cache(ctx, norm_kv, k_proj, v_proj, n_heads, ret_norm=None, ret_k_proj=None, rows=65536):
    """Project the processed context (B, N, D) once into the cross-attention keys/values (and the
    regression retrieval keys when ret_k_proj is given).

    K/V are stored interleaved, row r = [k_r (D bf16), v_r (D bf16)]: for an fp32 contiguous
    context this is written IN PLACE into the context's own storage (4 * D bytes per row; each row
    only into its own slot, after it has been read), otherwise into a new buffer. Retrieval keys
    (bf16, the same precision the autocast k_proj produced before) always need a new buffer.
    Returns ((K, V), Kr or None) as (B, H, N, d) bf16 views; an in-place build consumes ctx."""
    B, N, D = ctx.shape
    d = D // n_heads
    inplace = ctx.dtype == torch.float32 and ctx.is_contiguous()
    kv = (ctx.view(torch.bfloat16).view(B, N, 2, D) if inplace
          else torch.empty(B, N, 2, D, dtype=torch.bfloat16, device=ctx.device))
    kr = None if ret_k_proj is None else torch.empty(B, N, D, dtype=torch.bfloat16, device=ctx.device)
    for s in range(0, N, rows):
        x = ctx[:, s:s + rows]
        if kr is not None:
            kr[:, s:s + rows] = ret_k_proj(ret_norm(x)).to(torch.bfloat16)
        xn = norm_kv(x)
        k = k_proj(xn).to(torch.bfloat16)
        v = v_proj(xn).to(torch.bfloat16)
        del xn, x
        kv[:, s:s + rows, 0] = k
        kv[:, s:s + rows, 1] = v
        del k, v
    kv = kv.view(B, N, 2, n_heads, d)
    K, V = kv[:, :, 0].permute(0, 2, 1, 3), kv[:, :, 1].permute(0, 2, 1, 3)
    Kr = None if kr is None else kr.view(B, N, n_heads, d).permute(0, 2, 1, 3)
    return (K, V), Kr


def build_kv_inplace(buf, norm_kv, k_proj, v_proj, n_heads, rows=65536):
    """build_kv_cache for an fp32 context buffer (in place): returns K, V."""
    return build_kv_cache(buf, norm_kv, k_proj, v_proj, n_heads, rows=rows)[0]


def _attend_chunk_manual(q, k, v, scale, max_score_elems=2**28):
    """Exact (out fp32, lse fp32) of softmax(q k^T * scale) v in fp32 (autocast off), query-chunked."""
    with torch.autocast(q.device.type, enabled=False):
        return _attend_chunk_manual_fp32(q, k, v, scale, max_score_elems)


def _attend_chunk_manual_fp32(q, k, v, scale, max_score_elems):
    B, H, Nq, d = q.shape
    n = k.shape[2]
    kf, vf = k.float(), v.float()
    out = torch.empty(B, H, Nq, v.shape[-1], device=q.device)
    lse = torch.empty(B, H, Nq, device=q.device)
    cq = max(1, max_score_elems // max(B * H * n, 1))
    for a in range(0, Nq, cq):
        s = torch.matmul(q[:, :, a:a + cq].float() * scale, kf.transpose(-2, -1))
        m = s.amax(-1, keepdim=True)
        p = torch.exp(s - m)
        del s
        l = p.sum(-1, keepdim=True)
        out[:, :, a:a + cq] = torch.matmul(p, vf) / l
        lse[:, :, a:a + cq] = (m + torch.log(l)).squeeze(-1)
        del p
    return out, lse


_FLASH_LSE_OK = {"ok": True}


def _attend_chunk(q, k, v, scale):
    """(out fp32, lse fp32) over one key chunk: fused flash kernel (returns the log-sum-exp) when
    available, else the fp32 manual path."""
    if _FLASH_LSE_OK["ok"] and q.is_cuda:
        try:
            res = torch.ops.aten._scaled_dot_product_flash_attention(
                q.to(k.dtype), k, v, 0.0, False, False, scale=scale)
            return res[0].float(), res[1].float()
        except (RuntimeError, NotImplementedError, AttributeError):
            _FLASH_LSE_OK["ok"] = False
    return _attend_chunk_manual(q, k, v, scale)


@torch.no_grad()
def attend_cached_kv(q, K, V):
    """softmax(q K^T / sqrt(d)) V over cached K/V (B, H, N, d) (build_kv_inplace), exact: fused
    attention per key chunk, chunks merged by their log-sum-exp. q (B, H, Nq, d) already carries
    the length temperature. Returns (B, H, Nq, d) in q's dtype."""
    d = q.shape[-1]
    scale = d ** -0.5
    N = K.shape[2]
    out = lse = None
    for s in range(0, N, _KV_KEY_CHUNK):
        o, l = _attend_chunk(q, K[:, :, s:s + _KV_KEY_CHUNK], V[:, :, s:s + _KV_KEY_CHUNK], scale)
        if out is None:
            out, lse = o, l
            continue
        m = torch.maximum(lse, l)
        a, b = torch.exp(lse - m), torch.exp(l - m)
        out = (out * a.unsqueeze(-1) + o * b.unsqueeze(-1)) / (a + b).unsqueeze(-1)
        lse = m + torch.log(a + b)
        del o, l, a, b, m
    return out.to(q.dtype)


_MOMENT_KEY_CHUNK = 2**17       # fp32 key copies per chunk: 2**17 x D x 4 bytes = 512 MiB at D = 1024
_EFF_LSE_OK = {"ok": True}


def _attend_chunk_fp32(q, k, v, scale):
    """(out, lse) fp32 of softmax(q k^T * scale) v, autocast off: fused memory-efficient kernel
    (returns the log-sum-exp), else the manual fp32 path."""
    with torch.autocast(q.device.type, enabled=False):
        if _EFF_LSE_OK["ok"] and q.is_cuda:
            try:
                res = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, k, v, None, True, 0.0, False, scale=scale)
                return res[0].float(), res[1][..., :q.shape[2]].float()
            except (RuntimeError, NotImplementedError, AttributeError):
                _EFF_LSE_OK["ok"] = False
        return _attend_chunk_manual(q, k, v, scale)


@torch.no_grad()
def attend_cached_moments(q, Kr, z):
    """Regression retrieval over cached bf16 keys Kr (B, H, N, d): attention-weighted [z, z^2]
    per query row and head, in fp32 (autocast off; m2 - m1^2 needs it), key-chunked with an exact
    log-sum-exp merge. q (B, H, Nq, d) carries the length temperature. Returns (B, H, Nq, 2) fp32."""
    B, H, Nq, d = q.shape
    N = Kr.shape[2]
    scale = d ** -0.5
    q = q.float()
    z = z.float()
    out = lse = None
    with torch.autocast(q.device.type, enabled=False):
        for s in range(0, N, _MOMENT_KEY_CHUNK):
            e = min(N, s + _MOMENT_KEY_CHUNK)
            k = Kr[:, :, s:e].float()
            zc = z[:, s:e]
            # values padded to 8 (kernel alignment), not to the head dim
            v = F.pad(torch.stack([zc, zc * zc], -1), (0, 6))[:, None].expand(B, H, e - s, 8).contiguous()
            o, l = _attend_chunk_fp32(q, k, v, scale)
            del k, v
            if out is None:
                out, lse = o, l
                continue
            m = torch.maximum(lse, l)
            a, b = torch.exp(lse - m), torch.exp(l - m)
            out = (out * a.unsqueeze(-1) + o * b.unsqueeze(-1)) / (a + b).unsqueeze(-1)
            lse = m + torch.log(a + b)
    return out[..., :2]


# ---------------------------------------------------------------------- #
#  Backbone
# ---------------------------------------------------------------------- #

def supports_inplace(backbone) -> bool:
    from .backbone import Backbone
    return isinstance(backbone, Backbone)


@torch.no_grad()
def backbone_inplace(backbone, buf, seg, out_fn=None):
    """buf (B, L, D) fp32 = backbone input; on return buf holds out_fn(LN_f(r_K)) (or LN_f(r_K)).
    out_fn maps a segment of the final-norm output to the cached representation (context_proj);
    it must keep the width D."""
    assert supports_inplace(backbone)
    L = buf.shape[1]
    for bi, block in enumerate(backbone.blocks):
        norm = block.norm

        def src(s, e, norm=norm):
            return norm(buf[:, s:e].to(dtype=norm.weight.dtype))

        kind = block.mixer.kind
        mixer = getattr(block.mixer, kind)
        with phase(f"backbone block{bi}[{kind}]"):
            if kind == "ssm":
                hydra2_stream(mixer, src, buf, seg)
            elif kind == "attn":
                linattn_stream(mixer, src, buf, seg)
            else:
                gdn_stream(mixer, src, buf, seg)
    nf = backbone.norm_f
    with phase("norm_f + context_proj"):
        for s in range(0, L, seg):
            h = nf(buf[:, s:s + seg].to(dtype=nf.weight.dtype))
            buf[:, s:s + seg] = out_fn(h) if out_fn is not None else h
    return buf
