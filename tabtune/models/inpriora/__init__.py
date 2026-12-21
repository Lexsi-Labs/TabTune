"""Ant Group Inpriora, vendored for TabTune.

The upstream ``inpriora`` 0.1.0 source tree (``src/inpriora`` at commit
``4b0d403c22100751e38765388273d3f32858d61c`` of
https://github.com/ai-for-data/inpriora). Its imports were already
package-relative; the few modified files are listed in ``PROVENANCE.md``.
Code and weights (``ai-for-data/inpriora``) are Apache-2.0; TabICL-derived
portions keep their BSD-3-Clause notice and the bucket distribution its
TabPFN Apache-2.0 notice (see ``LICENSE``, ``NOTICE`` and
``THIRD_PARTY_NOTICES.md``). TabTune's additions live in ``tabtune_support``.
"""

from ._version import __version__
from .core.model import InprioraModel
from .estimators.classifier import InprioraClassifier
from .estimators.loading import clear_model_cache
from .estimators.regressor import InprioraRegressor
from .tabtune_support import (
    INPRIORA_LORA_EXCLUDE,
    INPRIORA_LORA_TARGETS,
    INPRIORA_REVISION,
    InprioraTabTuneClassifier,
    InprioraTabTuneRegressor,
    finetune,
)

#: Upstream release this tree was copied from.
VENDORED_FROM = __version__

__all__ = [
    "INPRIORA_LORA_EXCLUDE",
    "INPRIORA_LORA_TARGETS",
    "INPRIORA_REVISION",
    "InprioraClassifier",
    "InprioraModel",
    "InprioraRegressor",
    "InprioraTabTuneClassifier",
    "InprioraTabTuneRegressor",
    "VENDORED_FROM",
    "clear_model_cache",
    "finetune",
    "__version__",
]
