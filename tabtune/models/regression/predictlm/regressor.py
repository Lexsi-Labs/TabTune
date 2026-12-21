"""PredictLM regression wrapper for TabTune pipeline compatibility.

Mirrors the other regression wrappers: a thin sklearn-friendly adapter that
validates the tuning strategy and drops pipeline-only keyword arguments before
delegating to the vendored estimator, which handles sparse, DataFrame and
categorical inputs itself.
"""
from __future__ import annotations

from tabtune.models.predictlm.tabtune_support import PredictLMTabTuneRegressor


class PredictLMRegressorWrapper(PredictLMTabTuneRegressor):
    """Wrapper for the PredictLM regressor, for TabTune pipeline compatibility."""

    def __init__(self, tuning_strategy: str = "inference", **kwargs):
        if tuning_strategy not in ("inference", "finetune", "peft"):
            raise ValueError(
                f"Regression supports 'inference', 'finetune' or 'peft'. Got: {tuning_strategy!r}"
            )
        filtered = {k: v for k, v in kwargs.items() if k not in ("task_type", "tuning_strategy")}
        super().__init__(tuning_strategy=tuning_strategy, **filtered)
