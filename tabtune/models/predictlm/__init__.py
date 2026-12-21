"""ZeroOne Research PredictLM v11, vendored for TabTune.

``predictlm_v11`` is the model code shipped in the Hugging Face repos
``zerooneresearch/predictlm-base-26m`` and ``zerooneresearch/predictlm-mini-13m``
(identical to the ``predictlm`` 11.1.0 wheel), Apache-2.0. ``model.py``,
``heads.py`` and ``__init__.py`` are verbatim; ``inference.py`` is modified (safe
and strict checkpoint loading, pinned downloads, Auto-Duo opt-in); see
``PROVENANCE.md``. The weights are Apache-2.0 as well. TabTune's additions live in
``tabtune_support``.
"""

from .tabtune_support import (
    DEFAULT_SIZE,
    PREDICTLM_LORA_EXCLUDE,
    PREDICTLM_LORA_TARGETS,
    SIZES,
    PredictLMTabTuneClassifier,
    PredictLMTabTuneRegressor,
    finetune,
)

#: Upstream release this tree was copied from.
VENDORED_FROM = "predictlm 11.1.0"

__all__ = [
    "DEFAULT_SIZE",
    "PREDICTLM_LORA_EXCLUDE",
    "PREDICTLM_LORA_TARGETS",
    "SIZES",
    "PredictLMTabTuneClassifier",
    "PredictLMTabTuneRegressor",
    "VENDORED_FROM",
    "finetune",
]
