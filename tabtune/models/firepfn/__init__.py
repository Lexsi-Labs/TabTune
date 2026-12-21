"""FirePFN (LUH-AI), vendored for TabTune.

The upstream ``firepfn`` 0.0.4 package (GitHub ``LUH-AI/FirePFN`` main @ 98ea518), with its
absolute ``firepfn.`` imports rewritten package-relative and the TabTune changes listed in
``PROVENANCE.md`` (lazy Triton, pure-torch kernel fallbacks, scoped LayerNorm fix,
``weights_only=True`` loading). Code: BSD-3-Clause (plus Apache-2.0 / MIT vendored parts, see
``NOTICE``, ``THIRD_PARTY_LICENSES.md`` and ``LICENSES/``). Weights (``LUHAI/FirePFN``): BSD-3-Clause
for the FirePFN-trained part and OpenMDW-1.1 for the frozen Kumo-Tabular encoder. TabTune's
additions live in ``tabtune_support``.
"""

from .__about__ import __version__
from .classifier import FirePFNClassifier
from .tabtune_support import (
    FIREPFN_LORA_EXCLUDE,
    FIREPFN_LORA_TARGETS,
    FirePFNTabTuneClassifier,
    finetune,
)

#: Upstream release this tree was copied from.
VENDORED_FROM = __version__

__all__ = [
    "FIREPFN_LORA_EXCLUDE",
    "FIREPFN_LORA_TARGETS",
    "VENDORED_FROM",
    "FirePFNClassifier",
    "FirePFNTabTuneClassifier",
    "__version__",
    "finetune",
]
