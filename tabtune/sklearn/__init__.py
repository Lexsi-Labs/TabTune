"""scikit-learn compliant TabTune estimators.

``TabTuneClassifier`` / ``TabTuneRegressor`` pass ``sklearn.utils.estimator_checks``
style contracts (clone, get/set_params, ``n_features_in_``,
``feature_names_in_``, ``classes_``), so any TabTune model works inside
``Pipeline``, ``GridSearchCV``, ``cross_val_score``, DoubleML, EconML ...

``model`` may be a registry name (``"TabICLv2"``), a registered plugin, a
plain sklearn estimator (useful as a stand-in) or a ``TabularAdapter``.
"""

from __future__ import annotations

from .estimators import TabTuneClassifier, TabTuneRegressor

__all__ = ["TabTuneClassifier", "TabTuneRegressor"]
