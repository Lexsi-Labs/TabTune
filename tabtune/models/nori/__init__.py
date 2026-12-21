"""Synthefy Nori, vendored for TabTune (tabular regression only).

The regression inference closure of synthefy-nori 0.25.0 (``src/synthefy_nori``) plus
the tabular featurization it needs from synthefy 10.0.0 (``featurize``,
``text_features``), with absolute imports rewritten to this package. Code and
weights are Apache-2.0; see ``LICENSE``, ``NOTICE`` and ``PROVENANCE.md``.
TabTune's additions (estimator, pinned downloads, local fine-tuning, LoRA)
live in ``tabtune_support``.
"""

from .api import NoriRegressor
from .tabtune_support import (
    CHECKPOINTS,
    DEFAULT_CHECKPOINT,
    NORI_ATTENTION_LORA_WEIGHTS,
    NORI_LORA_EXCLUDE,
    NORI_LORA_TARGETS,
    NoriTabTuneRegressor,
    finetune,
)

#: Upstream release this tree was copied from.
VENDORED_FROM = "synthefy-nori 0.25.0"

__all__ = [
    "CHECKPOINTS",
    "DEFAULT_CHECKPOINT",
    "NORI_ATTENTION_LORA_WEIGHTS",
    "NORI_LORA_EXCLUDE",
    "NORI_LORA_TARGETS",
    "NoriRegressor",
    "NoriTabTuneRegressor",
    "VENDORED_FROM",
    "finetune",
]
