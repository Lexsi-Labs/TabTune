# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""FirePFN: frozen Kumo-Tabular row encoder + bidirectional SSM / linear-attention backbone over
the context rows + query -> context cross-attention + MLP decoder.

    x (T, B, H), y (N, B)        T = N context rows followed by the query rows
      |  Kumo input norm (per table and column, statistics of the context rows)
      |  KumoTableEncoder (frozen, pretrained): per-row embedding (B, T, D), labels of the context
      |  rows enter the encoder's column attention
    context rows: + label embedding  -> Backbone (layer_pattern)  -> context_proj
    query rows:                         query_proj
      -> CrossAttention(query, context) -> decoder -> logits (Q, B, n_out)

Regression (``regression_head="quantiles"``, FirePFN regressor): the labels are the context-
standardized targets z (firepfn.model.regression.normalize_targets). The encoder uses Kumo's
regressor label path (Linear on z), the context rows get a linear label embedding of z plus a task
vector, the query rows the task vector; instead of the decoder, the regression head
(firepfn.model.regression) predicts 999 quantiles of z per query row (Q, B, 999) from the
cross-attention output and [z, z^2] moments retrieved from the context.

Features are zero-padded on the right everywhere (prior batches, inference inputs), and real
columns are never all-zero after constant-feature removal, so a table's column count is the index
of its last column with a non-zero (or non-finite) cell + 1 (``_num_columns``). The batch is
trimmed to the widest table; narrower tables get their feature groups wrapped around their own
columns and their padded columns masked out of the encoder's row attention.

Inference is split (``build_context_cache`` / ``predict_from_cache``): the labelled rows are
encoded once, queries only run the encoder (with the cached column summaries), the cross-attention
and the decoder. Contexts longer than ``stream_infer.stream_ctx_rows()`` take a memory-bounded,
in-place streaming path.
"""
import contextlib

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from . import stream_infer
from .backbone import Backbone
from .cross_attention import CrossAttention
from .kumo import KumoTableEncoder, from_sdm_state_dict
from .regression import RegressionModules


def kumo_norm_stats(x: Tensor, train_size: int, threshold: float = 4.0):
    """Kumo's Standardize + ClipSigma statistics from the context rows. x (B, R, C) fp32, may hold
    NaN/inf (ignored). Returns (mean, scale, lower, upper), each (B, 1, C); lower/upper in
    standardized units."""
    ctx = x[:, :train_size]
    fin = torch.isfinite(ctx)
    cnt = fin.sum(1, keepdim=True).clamp(min=1)
    mean = torch.where(fin, ctx, 0.0).sum(1, keepdim=True) / cnt
    var = torch.where(fin, ctx - mean, 0.0).square().sum(1, keepdim=True) / cnt
    scale = var.sqrt() + 1e-6
    z = ((ctx - mean) / scale).clamp(-100.0, 100.0)
    # ClipSigma: first pass on all finite values (sample std), second pass on those within bounds
    m1 = torch.where(fin, z, 0.0).sum(1, keepdim=True) / cnt
    s1 = (torch.where(fin, z - m1, 0.0).square().sum(1, keepdim=True) / (cnt - 1).clamp(min=1)).sqrt().clamp(min=1e-6)
    keep = fin & (z >= m1 - threshold * s1) & (z <= m1 + threshold * s1)
    k = keep.sum(1, keepdim=True)
    m2 = torch.where(keep, z, 0.0).sum(1, keepdim=True) / k.clamp(min=1)
    s2 = (torch.where(keep, z - m2, 0.0).square().sum(1, keepdim=True) / (k - 1).clamp(min=1)).sqrt().clamp(min=1e-6)
    m, s_ = torch.where(k > 0, m2, m1), torch.where(k > 0, s2, s1)
    return mean, scale, m - threshold * s_, m + threshold * s_


def kumo_norm_apply(x: Tensor, stats) -> Tensor:
    """Standardize, clip to +-100 and log-soft-clip to the ClipSigma bounds; NaN stays NaN."""
    mean, scale, lower, upper = stats
    z = (x.float() - mean) / scale
    z = torch.where(torch.isfinite(z), z.clamp(-100.0, 100.0), z)
    la = z.abs().log1p()
    return torch.minimum(la + upper, torch.maximum(lower - la, z))


class LabelEmbedding(nn.Linear):
    """Class index -> embedding, as a Linear on the one-hot vector (weight (dim, num_classes))."""

    def __init__(self, num_classes: int, dim: int):
        super().__init__(num_classes, dim)
        self.num_classes = num_classes

    def forward(self, y: Tensor) -> Tensor:
        return F.linear(F.one_hot(y.long(), self.num_classes).float(), self.weight, self.bias)


class FirePFN(nn.Module):
    def __init__(
        self,
        n_out: int = 10,
        ninp: int = 1024,
        nhid: int = 2048,
        num_heads: int = 4,
        # backbone
        layer_pattern=("ssm", "ssm", "attn", "ssm", "deltanet", "attn"),
        ssm_config=None,
        initializer_cfg=None,
        attn_n_heads: int = 8,
        attn_eps_z: float = 1e-4,
        attn_eps_z_rel: float = 0.05,
        deltanet_head_dim: int = 64,
        deltanet_num_heads: int = 8,
        deltanet_expand_v: float = 2.0,
        # encoder
        max_classes: int = 10,
        num_readout: int = 4,
        kumo_num_blocks: int = 6,
        kumo_num_heads: int = 4,
        kumo_num_inds: int = 256,
        kumo_group_size: int = 3,
        kumo_num_frequencies: int = 32,
        kumo_categorical: bool = True,
        kumo_row_gate_hidden: int = 64,
        kumo_checkpoint_cells: bool = True,
        kumo_recompute: bool = False,
        kumo_recompute_min_elems: int = 0,
        kumo_frozen: bool = True,
        kumo_input_norm: bool = True,
        kumo_clip_sigma: float = 4.0,
        # head
        cross_attn_len_temp: bool = True,
        center_logits: bool = True,
        regression: bool = False,
        reg_head_hidden: int = 256,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.regression = regression
        self.max_classes = max_classes
        self.num_readout = num_readout
        self.center_logits = center_logits
        self.kumo_frozen = kumo_frozen
        self.kumo_input_norm = kumo_input_norm
        self.kumo_clip_sigma = kumo_clip_sigma

        self.table_encoder = KumoTableEncoder(
            dim=ninp // num_readout,
            num_blocks=kumo_num_blocks,
            num_heads=kumo_num_heads,
            num_inds=kumo_num_inds,
            num_readout=num_readout,
            group_size=kumo_group_size,
            num_frequencies=kumo_num_frequencies,
            max_classes=max_classes,
            categorical=kumo_categorical,
            row_gate_hidden=kumo_row_gate_hidden,
            checkpoint_cells=kumo_checkpoint_cells,
            recompute=kumo_recompute,
            recompute_min_elems=kumo_recompute_min_elems,
            regression=regression,
        )
        if kumo_frozen:
            self.table_encoder.requires_grad_(False)
            self.table_encoder.eval()
        # Label embedding added to the context rows on top of the encoder's own (target-aware) one
        # (regression: RegressionModules.col_label).
        self.col_y_encoder = None if regression else LabelEmbedding(max_classes, ninp)

        self.backbone = Backbone(
            d_model=ninp, layer_pattern=layer_pattern, ssm_config=ssm_config or {},
            initializer_cfg=initializer_cfg or {}, attn_n_heads=attn_n_heads, attn_eps_z=attn_eps_z,
            attn_eps_z_rel=attn_eps_z_rel, deltanet_head_dim=deltanet_head_dim,
            deltanet_num_heads=deltanet_num_heads, deltanet_expand_v=deltanet_expand_v,
            device=device, dtype=dtype,
        )
        self.query_proj = nn.Linear(ninp, ninp)
        self.context_proj = nn.Linear(ninp, ninp)
        self.cross_attn = CrossAttention(ninp, num_heads, len_temp=cross_attn_len_temp)
        if regression:
            self.decoder = None
            self.reg = RegressionModules(ninp, num_heads, len_temp=cross_attn_len_temp, hidden=reg_head_hidden)
        else:
            self.decoder = nn.Sequential(nn.Linear(ninp, nhid), nn.GELU(), nn.Linear(nhid, n_out))
            self.reg = None

    # ------------------------------------------------------------------ #
    #  Construction / weights
    # ------------------------------------------------------------------ #

    # Model hyperparameters with the defaults the checkpoints were trained with. Release
    # checkpoints store all of them explicitly (see `resolve_config`).
    CONFIG_DEFAULTS = {
        "nhid_factor": 4, "num_heads": 4, "ssm_config": {}, "initializer_cfg": {},
        "hybrid_attn_n_heads": 8, "attn_eps_z": 1e-4, "attn_eps_z_rel": 0.05,
        "deltanet_head_dim": 64, "deltanet_num_heads": 8, "deltanet_expand_v": 2.0,
        "col_max_classes": 10, "col_num_cls": 4,
        "kumo_num_blocks": 4, "kumo_num_heads": 4, "kumo_num_inds": 128, "kumo_group_size": 3,
        "kumo_num_frequencies": 32, "kumo_categorical": False, "kumo_row_gate_hidden": 64,
        "kumo_checkpoint_cells": True, "kumo_recompute": False, "kumo_recompute_min_elems": 0,
        "kumo_frozen": False, "kumo_input_norm": False, "kumo_clip_sigma": 4.0,
        "cross_attn_len_temp": False, "center_logits": False,
        "regression_head": None, "reg_head_hidden": 256,
    }
    # Classification-only modules: training checkpoints of regression runs still hold them (built,
    # frozen and unused there); the regression model does not have them.
    CLASSIFICATION_ONLY_PREFIXES = ("decoder.", "col_y_encoder.", "table_encoder.y_emb.")

    @classmethod
    def resolve_config(cls, config: dict) -> dict:
        """(Training) config -> complete model config: every hyperparameter `from_config` reads,
        with defaults filled in, as plain Python values."""
        n_out = config["max_num_classes"]
        out = {"max_num_classes": int(n_out.shape[0]) if hasattr(n_out, "shape") else int(n_out),
               "emsize": int(config["emsize"]), "layer_pattern": list(config["layer_pattern"])}
        for k, default in cls.CONFIG_DEFAULTS.items():
            v = config.get(k, default)
            out[k] = dict(v) if isinstance(v, dict) else v
        return out

    @classmethod
    def from_config(cls, config: dict, device=None) -> "FirePFN":
        """Build from a training config or a release model config (see `resolve_config`)."""
        c = cls.resolve_config(config)
        if c["regression_head"] not in (None, "quantiles"):
            raise ValueError(f"regression_head must be None or 'quantiles', got {c['regression_head']!r}")
        return cls(
            n_out=c["max_num_classes"],
            ninp=c["emsize"],
            nhid=c["emsize"] * c["nhid_factor"],
            num_heads=c["num_heads"],
            layer_pattern=c["layer_pattern"],
            ssm_config=c["ssm_config"],
            initializer_cfg=c["initializer_cfg"],
            attn_n_heads=c["hybrid_attn_n_heads"],
            attn_eps_z=c["attn_eps_z"],
            attn_eps_z_rel=c["attn_eps_z_rel"],
            deltanet_head_dim=c["deltanet_head_dim"],
            deltanet_num_heads=c["deltanet_num_heads"],
            deltanet_expand_v=c["deltanet_expand_v"],
            max_classes=c["col_max_classes"],
            num_readout=c["col_num_cls"],
            kumo_num_blocks=c["kumo_num_blocks"],
            kumo_num_heads=c["kumo_num_heads"],
            kumo_num_inds=c["kumo_num_inds"],
            kumo_group_size=c["kumo_group_size"],
            kumo_num_frequencies=c["kumo_num_frequencies"],
            kumo_categorical=c["kumo_categorical"],
            kumo_row_gate_hidden=c["kumo_row_gate_hidden"],
            kumo_checkpoint_cells=c["kumo_checkpoint_cells"],
            kumo_recompute=c["kumo_recompute"],
            kumo_recompute_min_elems=c["kumo_recompute_min_elems"],
            kumo_frozen=c["kumo_frozen"],
            kumo_input_norm=c["kumo_input_norm"],
            kumo_clip_sigma=c["kumo_clip_sigma"],
            cross_attn_len_temp=c["cross_attn_len_temp"],
            center_logits=c["center_logits"],
            regression=c["regression_head"] == "quantiles",
            reg_head_hidden=c["reg_head_hidden"],
            device=device,
            dtype=config.get("dtype", None),
        )

    def load_kumo_pretrained(self, path: str) -> None:
        """Row embedding of a released nvidia/Kumo-Tabular checkpoint (full ``classifier.pt`` with
        ``row_embedding.``/``icl_block.`` keys, or the row embedding alone) -> table_encoder."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if any(k.startswith("row_embedding.") for k in sd):
            sd = {k[len("row_embedding."):]: v for k, v in sd.items() if k.startswith("row_embedding.")}
        self.table_encoder.load_state_dict(from_sdm_state_dict(sd), strict=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.kumo_frozen:
            self.table_encoder.eval()
        return self

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _encoder_ctx(self):
        return torch.no_grad() if self.kumo_frozen else contextlib.nullcontext()

    def _encoder_input(self, x_bf: Tensor, train_size: int, stats=None):
        if not self.kumo_input_norm:
            return x_bf, None
        if stats is None:
            stats = kumo_norm_stats(x_bf.float(), train_size, self.kumo_clip_sigma)
        return kumo_norm_apply(x_bf, stats), stats

    @staticmethod
    def _num_columns(x_bf: Tensor):
        """x_bf: (B, T, H) -> (per-table column counts (B,) or None if all equal, widest count)."""
        used = (x_bf != 0).any(dim=1)                                      # NaN != 0: NaN columns count
        pos = torch.arange(1, x_bf.shape[-1] + 1, device=x_bf.device)
        num_columns = (used * pos).amax(dim=-1).clamp(min=1)               # (B,)
        widest, narrowest = torch.stack([num_columns.max(), num_columns.min()]).tolist()
        return (None if widest == narrowest else num_columns), widest

    def _prepare(self, x: Tensor):
        """(T, B, H) -> trimmed (B, T, C), num_columns."""
        x_bf = x.permute(1, 0, 2)
        num_columns, C = self._num_columns(x_bf)
        return x_bf[..., :C], num_columns

    def _labels(self, y: Tensor) -> Tensor:
        # Regression: y is the float target z. Classification: tables a prior masked to y=-100
        # (loss ignore_index) are embedded as class 0.
        y = torch.nan_to_num(y, nan=0.0)
        return y if self.regression else y.clamp(min=0)

    def _decode(self, x: Tensor) -> Tensor:
        """(B, Q, ninp) -> logits (Q, B, n_out). Centering (softmax-invariant) removes the one
        direction of the logits that gets no loss gradient."""
        out = self.decoder(x)
        if self.center_logits:
            out = out - out.mean(dim=-1, keepdim=True)
        return out.permute(1, 0, 2)

    # ------------------------------------------------------------------ #
    #  Joint forward (training)
    # ------------------------------------------------------------------ #

    def forward(self, x: Tensor, y: Tensor, single_eval_pos: int) -> Tensor:
        """x (T, B, H) features, y (T, B) or (N, B) labels, rows [0, single_eval_pos) are the
        context. Returns logits (T - single_eval_pos, B, n_out) for the remaining rows
        (regression: y = z, returns (T - single_eval_pos, B, 999) quantiles of z)."""
        n = single_eval_pos
        x_bf, num_columns = self._prepare(x)
        y = self._labels(y)
        with self._encoder_ctx():
            x_bf, _ = self._encoder_input(x_bf, n)
            encoded = self.table_encoder(x_bf, y.permute(1, 0)[:, :n], num_columns=num_columns)
        encoded = encoded.float()                                          # (B, T, ninp)
        if self.regression:
            task = self.reg.task.to(encoded.dtype)
            context = encoded[:, :n] + self.reg.label(y[:n]).permute(1, 0, 2) + task
            query = encoded[:, n:] + task
            context_hidden = self.context_proj(self.backbone(context))
            query_aligned = self.query_proj(query)
            conditioned = self.cross_attn(query_aligned, context_hidden)
            return self.reg.decode(query_aligned, context_hidden, conditioned, y[:n].permute(1, 0).float())
        context = encoded[:, :n] + self.col_y_encoder(y[:n].long()).permute(1, 0, 2)
        query = encoded[:, n:]
        context_hidden = self.context_proj(self.backbone(context))
        return self._decode(self.cross_attn(self.query_proj(query), context_hidden))

    # ------------------------------------------------------------------ #
    #  Split inference
    # ------------------------------------------------------------------ #

    def _use_stream(self, n_ctx: int) -> bool:
        thr = stream_infer.stream_ctx_rows()
        return thr > 0 and n_ctx > thr and not torch.is_grad_enabled()

    @torch.no_grad()
    def build_context_cache(self, x_ctx: Tensor, y_ctx: Tensor) -> dict:
        """Everything the forward pass computes from the labelled rows alone.
        x_ctx (N, B, H) preprocessed features, y_ctx (N, B) labels."""
        if self._use_stream(x_ctx.shape[0]):
            return self._build_context_cache_stream(x_ctx, y_ctx)
        x_bf, num_columns = self._prepare(x_ctx)
        y = self._labels(y_ctx)
        x_bf, norm_stats = self._encoder_input(x_bf, x_bf.shape[1])
        rows, enc_cache = self.table_encoder.encode_context(x_bf, y.permute(1, 0), num_columns=num_columns)
        context = rows.float()
        del rows   # don't hold the encoder output next to `context` through the backbone
        if self.regression:
            context += self.reg.label(y).permute(1, 0, 2) + self.reg.task.to(context.dtype)
        else:
            context += self.col_y_encoder(y.long()).permute(1, 0, 2)
        cache = {"width": x_bf.shape[-1], "num_columns": num_columns, "encoder": enc_cache,
                 "norm": norm_stats, "context_hidden": self.context_proj(self.backbone(context))}
        if self.regression:
            cache["z_ctx"] = y.permute(1, 0).float()                       # (B, N)
        del context
        self._attach_kv_cache(cache)
        return cache

    @torch.no_grad()
    def _build_context_cache_stream(self, x_ctx: Tensor, y_ctx: Tensor) -> dict:
        """build_context_cache with O(row chunk) working memory beyond one (B, N, ninp) fp32
        buffer: the Kumo input-norm statistics are computed column-chunked, the encoder streams
        over row chunks (KumoTableEncoder.encode_context_stream) and writes its output plus the
        label embedding straight into the buffer, and the backbone + context_proj then run in
        place on it (stream_infer.backbone_inplace). Same computation as the default path up to
        float summation order (or, with FIREPFN_STREAM_SUMMARY_ROWS, with the encoder's column
        summaries estimated from a random subset of the context rows)."""
        x_bf, num_columns = self._prepare(x_ctx)                           # (B, N, C) view
        y = self._labels(y_ctx).permute(1, 0)                              # (B, N)
        B, N, C = x_bf.shape
        norm_stats, pre = None, None
        if self.kumo_input_norm:
            with stream_infer.phase("kumo input-norm stats"):
                cc = max(1, 2**27 // max(B * N, 1))
                parts = [kumo_norm_stats(x_bf[..., c:c + cc].float(), N, self.kumo_clip_sigma)
                         for c in range(0, C, cc)]
                norm_stats = tuple(torch.cat(t, dim=-1) for t in zip(*parts))
                del parts
            pre = lambda t: kumo_norm_apply(t, norm_stats)                 # noqa: E731
        # The one full-length tensor of this path, 4 bytes x ninp per context row; kept in host
        # memory (stream_infer.HostBuffer) when it does not fit on the GPU next to the working sets.
        buf = stream_infer.context_buffer((B, N, self.context_proj.in_features), x_bf.device)

        def write(s, e, rows, buf=buf):                                    # bound here: `del buf` below
            r = rows.float()
            if self.regression:
                r += self.reg.label(y[:, s:e]) + self.reg.task.to(r.dtype)
            else:
                r += self.col_y_encoder(y[:, s:e].long())
            buf[:, s:e] = r

        enc = self.table_encoder
        tok_bytes = B * N * (enc.num_readout + C) * enc.dim * 2          # bf16 (B, N, K + C, D) tokens
        if stream_infer.token_buffer_fits(tok_bytes + B * N * C * 4 * 3):
            # The whole encoder token state fits: run the encoder once (no recompute passes); the
            # backbone / cross-attention still take the in-place, streamed paths.
            with stream_infer.phase("encoder (full token buffer)"):
                xin = pre(x_bf) if pre is not None else x_bf
                rows, enc_cache = enc.encode_context(xin, y, num_columns=num_columns)
                del xin
                step = max(1, 2**26 // max(B * rows.shape[-1], 1))
                for s in range(0, N, step):
                    write(s, min(N, s + step), rows[:, s:s + step])
                del rows
        else:
            stream_infer._note_path(token_recompute=True)
            enc_cache = enc.encode_context_stream(
                x_bf, y, write, num_columns=num_columns, pre=pre,
                chunk_elems=stream_infer.stream_chunk_elems(), summary_rows=stream_infer.stream_summary_rows())
        stream_infer.backbone_inplace(self.backbone, buf, stream_infer.infer_segment_rows(), out_fn=self.context_proj)
        cache = {"width": C, "num_columns": num_columns, "encoder": enc_cache, "norm": norm_stats,
                 "context_hidden": buf}
        if self.regression:
            cache["z_ctx"] = y.float()                                     # (B, N)
        del write, buf                  # the cache dict holds the only reference to the buffer now
        self._attach_kv_cache(cache)
        return cache

    @torch.no_grad()
    def _attach_kv_cache(self, cache: dict) -> None:
        """Replace cache["context_hidden"] by its cross-attention keys/values (and, for
        regression, the retrieval keys), projected once here instead of for every query chunk in
        predict. Prediction reads the context only through these projections. An fp32 streamed
        context buffer is converted in place (no extra memory for K/V). The classifier caches only
        then; the regressor (two attentions per query chunk, fp32 retrieval) also on short contexts
        and needs 2 KB / row more for its retrieval keys, built only if that fits next to a
        working-set margin (stream_infer.kv_cache_fits). Off with FIREPFN_XATTN_KV_CACHE=0; a
        host-offloaded context keeps the per-chunk path."""
        ctx = cache.get("context_hidden")
        if not stream_infer.xattn_kv_cache_enabled() or not isinstance(ctx, torch.Tensor) or not ctx.is_cuda:
            return
        B, N, D = ctx.shape
        inplace = ctx.dtype == torch.float32 and ctx.is_contiguous()
        if not inplace and not self.regression:
            # Classifier on a short (non-streamed, bf16) context: re-projecting K/V per query chunk
            # is cheap there (<= ~7% of predict time measured), not worth +2 KB / row.
            return
        extra = (0 if inplace else B * N * D * 4) + (B * N * D * 2 if self.regression else 0)
        if not stream_infer.kv_cache_fits(extra):
            return
        ca = self.cross_attn
        ret = self.reg.retrieval if self.regression else None
        with stream_infer.phase("cross-attn K/V cache" + (" (in place)" if inplace else "")):
            kv, kr = stream_infer.build_kv_cache(ctx, ca.norm_kv, ca.k_proj, ca.v_proj, ca.n_heads,
                                                 ret_norm=None if ret is None else ret.norm_kv,
                                                 ret_k_proj=None if ret is None else ret.k_proj)
        del cache["context_hidden"], ctx
        cache["xattn_kv"] = kv
        if kr is not None:
            cache["ret_k"] = kr

    @torch.no_grad()
    def predict_from_cache(self, cache: dict, x_q: Tensor) -> Tensor:
        """Logits (M, B, n_out) (regression: quantiles of z, (M, B, 999)) for query rows x_q
        (M, B, H) against a build_context_cache() result. Query rows are independent, so they run
        in chunks (bounded encoder tokens)."""
        qc = stream_infer.query_chunk_rows()
        if qc > 0:
            qc = max(1, qc // max(x_q.shape[1], 1))       # budget is query rows x tables
        if qc > 0 and x_q.shape[0] > qc:
            return torch.cat([self._predict_from_cache(cache, x_q[s:s + qc]) for s in range(0, x_q.shape[0], qc)])
        return self._predict_from_cache(cache, x_q)

    def _predict_from_cache(self, cache: dict, x_q: Tensor) -> Tensor:
        # Queries use the context's column layout (a query batch may be all-zero in a column).
        x_bf = x_q.permute(1, 0, 2)[..., :cache["width"]]
        if self.kumo_input_norm:
            x_bf, _ = self._encoder_input(x_bf, 0, cache["norm"])
        rows = self.table_encoder.encode_queries(x_bf, cache["encoder"], num_columns=cache["num_columns"]).float()
        if self.regression:
            rows = rows + self.reg.task.to(rows.dtype)
            query_aligned = self.query_proj(rows)
            if "xattn_kv" in cache:
                conditioned = self.cross_attn.forward_cached(query_aligned, *cache["xattn_kv"])
                mean, std = self.reg.retrieval.forward_cached(query_aligned, cache["ret_k"], cache["z_ctx"])
                return self.reg.head(conditioned, mean, std).permute(1, 0, 2)
            conditioned = self.cross_attn(query_aligned, cache["context_hidden"])
            return self.reg.decode(query_aligned, cache["context_hidden"], conditioned, cache["z_ctx"])
        if "xattn_kv" in cache:
            return self._decode(self.cross_attn.forward_cached(self.query_proj(rows), *cache["xattn_kv"]))
        return self._decode(self.cross_attn(self.query_proj(rows), cache["context_hidden"]))
