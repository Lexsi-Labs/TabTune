"""Layer 6 TabDPT v1.3 (``tabdpt==1.3.2``), vendored; see ``PROVENANCE.md``.

``TabDPTClassifier`` / ``TabDPTRegressor`` are upstream's estimators.
``TabDPTTabTuneClassifier`` / ``TabDPTTabTuneRegressor`` add TabTune's
conventions (lazy pinned checkpoint, construction-time inference settings)
and are what ``TabularPipeline(model_name="TabDPT")`` builds.
"""

from .bar_distribution import (
    FullPrediction,
    distribution_mean,
    distribution_median,
    distribution_mode,
    distribution_quantiles,
    distribution_sample,
)
from .classifier import TabDPTClassifier
from .regressor import OutputType, TabDPTRegressor
from .tabtune_support import (
    DEFAULT_CHECKPOINT,
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    TABDPT_LORA_EXCLUDE,
    TABDPT_LORA_TARGETS,
    TabDPTTabTuneClassifier,
    TabDPTTabTuneModel,
    TabDPTTabTuneRegressor,
    finetune,
)

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_REPO_ID",
    "DEFAULT_REVISION",
    "FullPrediction",
    "OutputType",
    "TABDPT_LORA_EXCLUDE",
    "TABDPT_LORA_TARGETS",
    "TabDPTClassifier",
    "TabDPTRegressor",
    "TabDPTTabTuneClassifier",
    "TabDPTTabTuneModel",
    "TabDPTTabTuneRegressor",
    "distribution_mean",
    "distribution_median",
    "distribution_mode",
    "distribution_quantiles",
    "distribution_sample",
    "finetune",
]
