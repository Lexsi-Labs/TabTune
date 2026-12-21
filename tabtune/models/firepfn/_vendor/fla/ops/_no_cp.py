# TabTune: stand-in for the dropped ``fla.ops.cp`` (context-parallel) package.
# FirePFN never passes ``cp_context``; these names only keep the vendored signatures
# importable. Calling any of them means context parallelism was requested, which the
# TabTune vendoring does not ship.
from __future__ import annotations


class FLACPContext:  # pragma: no cover - type placeholder only
    """Placeholder for ``fla.ops.cp.context.FLACPContext`` (not vendored)."""

    cu_seqlens = None
    cu_seqlens_cpu = None


def _unsupported(*_args, **_kwargs):
    raise NotImplementedError(
        "Context-parallel (cp_context) kernels are not vendored in tabtune.models.firepfn."
    )


chunk_gated_delta_rule_fwd_h_pre_process = _unsupported
chunk_gated_delta_rule_bwd_dhu_pre_process = _unsupported
compress_h0 = _unsupported
expand_h0 = _unsupported
causal_conv1d_cp = _unsupported
