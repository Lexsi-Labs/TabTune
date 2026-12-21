# SPDX-License-Identifier: Apache-2.0

"""The ``transformers.initialization`` functions Chronos-3 uses, for transformers<5.

Not part of upstream. ``Chronos3Model._init_weights`` calls ``init.normal_``,
``init.zeros_``, ``init.ones_`` and ``init.copy_``; transformers 5 provides them in
``transformers.initialization``, which older releases lack. ``torch.nn.init`` has
the first three; ``copy_`` is added here. Under transformers<5 a model's
non-persistent buffers are materialised in ``__init__``, so the copy only
re-applies the values they already hold.
"""

import torch
from torch.nn.init import normal_, ones_, zeros_

__all__ = ["copy_", "normal_", "ones_", "zeros_"]


def copy_(tensor: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Copy ``value`` into ``tensor`` in place, outside autograd."""
    with torch.no_grad():
        return tensor.copy_(value)
