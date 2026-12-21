"""TabDPT regression estimator for the TabTune pipeline.

``TabDPTRegressorWrapper`` is :class:`TabDPTTabTuneRegressor` (TabDPT v1.3)
under the name the pipeline, the TuningManager and saved pipelines refer to.
It takes the processed frame from ``TabDPTPreprocessor`` (numeric columns,
raw targets: TabDPT standardises the context targets itself).
"""

import logging

from tabtune.models.tabdpt.tabtune_support import TabDPTTabTuneRegressor

logger = logging.getLogger(__name__)

_STRATEGIES = ("inference", "finetune", "peft")


class TabDPTRegressorWrapper(TabDPTTabTuneRegressor):
    """TabDPT v1.3 regressor with TabTune's constructor conventions.

    ``tuning_strategy`` is ``"inference"``, ``"finetune"`` or ``"peft"``; the
    other parameters are :class:`TabDPTTabTuneRegressor`'s.
    """

    def fit(self, X, y):
        if self.tuning_strategy not in _STRATEGIES:
            raise ValueError(f"TabDPT regression supports tuning_strategy in {set(_STRATEGIES)}")
        return super().fit(X, y)


__all__ = ["TabDPTRegressorWrapper"]
