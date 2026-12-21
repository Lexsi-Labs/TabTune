"""LightPFN 2, vendored for TabTune.

The inference part of the upstream ``lightpfn`` 2.0.2 package (GitHub
``GioOtto/LightPFN``), unchanged except for the edits listed in
``PROVENANCE.md``: absolute ``lightpfn.`` imports rewritten to this package,
Triton imported on first use instead of at import time, the optional Vulkan
backend and the Triton warm-up helper left out, and the Hugging Face revision
pinned to the current commit of ``ueuegio/LightPFN``. Code and weights are
Apache-2.0 (``LICENSE``, ``NOTICE``). TabTune's additions live in
``tabtune_support``.
"""

from ._lightpfn import __version__
from ._lightpfn.regressor import LightPFNRegressor
from ._lightpfn.sklearn import LightPFNClassifier
from .tabtune_support import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES,
    LIGHTPFN_LORA_EXCLUDE,
    LIGHTPFN_LORA_TARGETS,
    LightPFNTabTuneClassifier,
    LightPFNTabTuneRegressor,
    finetune,
)

#: Upstream release this tree was copied from.
VENDORED_FROM = __version__

__all__ = [
    "DEFAULT_REPO_ID",
    "DEFAULT_REVISION",
    "LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES",
    "LIGHTPFN_LORA_EXCLUDE",
    "LIGHTPFN_LORA_TARGETS",
    "LightPFNClassifier",
    "LightPFNRegressor",
    "LightPFNTabTuneClassifier",
    "LightPFNTabTuneRegressor",
    "VENDORED_FROM",
    "finetune",
]
