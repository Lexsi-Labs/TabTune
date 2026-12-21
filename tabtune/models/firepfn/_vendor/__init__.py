"""Vendored Triton kernels from mamba-ssm and flash-linear-attention; see tools/vendor_kernels.py and VENDORED.md."""
import sys

import torch


def compiler_disable(fn):
    """``torch.compiler.disable`` for the vendored code, without importing ``torch._dynamo`` up
    front (upstream decorates at import time; importing dynamo costs ~0.7-1 s per process).

    The choice is made at the first call: if ``torch._dynamo`` is loaded by then (torch.compile
    in use), the function is wrapped with ``torch.compiler.disable`` as upstream; otherwise it
    runs as is. Compiling a model only after it already ran eagerly keeps the plain function.
    """
    impl = None

    def wrapper(*args, **kwargs):
        nonlocal impl
        if impl is None:
            impl = torch.compiler.disable(fn) if "torch._dynamo" in sys.modules else fn
        return impl(*args, **kwargs)

    wrapper.__wrapped__ = fn
    for attr in ("__module__", "__name__", "__qualname__", "__doc__"):
        try:
            setattr(wrapper, attr, getattr(fn, attr))
        except AttributeError:
            pass
    return wrapper
