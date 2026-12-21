"""Nori regression wrapper for TabTune pipeline compatibility.

Mirrors the other regression wrappers: a thin sklearn-friendly adapter that
validates the strategy, drops pipeline-only keys and densifies sparse input
before delegating to the vendored estimator. ``.model`` is the network the
pipeline introspects.
"""
from __future__ import annotations

from tabtune.models.nori.tabtune_support import NoriTabTuneRegressor


class NoriRegressorWrapper(NoriTabTuneRegressor):
    """Wrapper for the Nori regressor, for TabTune pipeline compatibility."""

    def __init__(self, tuning_strategy: str = "inference", **kwargs):
        if tuning_strategy not in ("inference", "finetune", "peft"):
            raise ValueError(
                f"Regression supports 'inference', 'finetune' or 'peft'. Got: {tuning_strategy!r}"
            )
        filtered = {k: v for k, v in kwargs.items() if k not in ("task_type", "tuning_strategy")}
        super().__init__(tuning_strategy=tuning_strategy, **filtered)

    @classmethod
    def _get_param_names(cls):
        # The **kwargs signature hides the estimator's parameters from sklearn's
        # get_params/clone; report the full NoriTabTuneRegressor parameter list.
        return NoriTabTuneRegressor._get_param_names()
