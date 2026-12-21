"""Causilo 1.0 and Causilo 1.5 (Nums AI) for TabTune.

Vendored copy of the upstream ``causilo`` package 1.5.1
(https://github.com/nums-ai/causilo), which carries both model generations:
``v1_0`` and ``v1_5``. Upstream selects the runtime from the checkpoint, so the
same estimator classes serve TabTune's ``Causilo`` (``model_version="1.0"``)
and ``Causilo15`` (``model_version="1.5"``). See ``PROVENANCE.md`` for the
files changed from upstream and ``NOTICE`` for the weight licences
(non-commercial). TabTune's estimators, fine-tuning and LoRA live in
``tabtune_support``.

This file replaces upstream's ``causilo/__init__.py`` (same ``__version__``
and exports, plus TabTune's).
"""

__version__ = "1.5.1"
#: Upstream release this tree was vendored from.
VENDORED_FROM = __version__

from .checkpoints import load_pretrained_model  # noqa: E402
from .estimators import CausiloClassifier, CausiloRegressor  # noqa: E402
from .tabtune_support import (  # noqa: E402
    CAUSILO15_LORA_EXCLUDE,
    CAUSILO15_LORA_TARGETS,
    CAUSILO_LORA_EXCLUDE,
    CAUSILO_LORA_TARGETS,
    Causilo15TabTuneClassifier,
    Causilo15TabTuneRegressor,
    CausiloTabTuneClassifier,
    CausiloTabTuneRegressor,
    finetune,
    torch_module,
)

__all__ = [
    "CAUSILO15_LORA_EXCLUDE",
    "CAUSILO15_LORA_TARGETS",
    "CAUSILO_LORA_EXCLUDE",
    "CAUSILO_LORA_TARGETS",
    "Causilo15TabTuneClassifier",
    "Causilo15TabTuneRegressor",
    "CausiloClassifier",
    "CausiloRegressor",
    "CausiloTabTuneClassifier",
    "CausiloTabTuneRegressor",
    "VENDORED_FROM",
    "__version__",
    "finetune",
    "load_pretrained_model",
    "torch_module",
]
