"""Causilo 1.5 regression wrapper for TabTune pipeline compatibility.

The Causilo 1.0 wrapper with the Causilo 1.5 estimator underneath: the same
input normalisation and ``tuning_strategy`` check, ``model_version="1.5"``.
"""
from __future__ import annotations

from tabtune.models.causilo.tabtune_support import Causilo15TabTuneRegressor
from tabtune.models.regression.causilo.regressor import CausiloRegressorWrapper


class Causilo15RegressorWrapper(CausiloRegressorWrapper, Causilo15TabTuneRegressor):
    """Wrapper for the Causilo 1.5 regressor, for TabTune pipeline compatibility."""

    @classmethod
    def _get_param_names(cls):
        return Causilo15TabTuneRegressor._get_param_names()
