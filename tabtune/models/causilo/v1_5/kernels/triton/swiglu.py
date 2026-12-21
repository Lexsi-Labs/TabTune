"""Compute the SwiGLU activation in FP32 and store it for a BF16 projection."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gated_product(value, gate, output, elements, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    active = index < elements
    v = tl.load(value + index, active, other=0).to(tl.float32)
    g = tl.load(gate + index, active, other=0).to(tl.float32)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    tl.store(output + index, (v * silu).to(tl.bfloat16), active)


def gated_product(value: torch.Tensor, gate: torch.Tensor, *, reuse_value: bool = False) -> torch.Tensor:
    """Compute a BF16 product from contiguous FP16 projections.

    With reuse_value=True, the result overwrites value. The caller must own
    its storage and have no further need for its FP16 contents.
    """
    output = value.view(torch.bfloat16) if reuse_value else torch.empty_like(value, dtype=torch.bfloat16)
    with torch.cuda.device(value.device):
        _gated_product[(triton.cdiv(value.numel(), 256),)](value, gate, output, value.numel(), 256)
    return output
