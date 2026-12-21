"""Model-agnostic explainability for tabular foundation models.

Everything here works on any model :func:`tabtune.adapters.as_adapter`
accepts (registry models, ``TabularPipeline``, ``TabTuneClassifier``,
scikit-learn estimators, plugins).

Public API::

    from tabtune.explain import ICLExplainer
    ex = ICLExplainer(pipe, method="auto", removal="auto").fit(X_ctx, y_ctx)
    e = ex.explain(X_query)                    # Explanation: values (n, d[, K])

    ShapleyInteractions(model).fit(X, y).explain(X_query)       # (n, d, d)
    permutation_importance(model, X, y); partial_dependence(model, X, "age")
    CounterfactualSearch(model, X_ref).find(x, desired_class=1)
    ReasonCodeGenerator(ex, mapping="reasons.yaml").reason_codes(X_query)
    loo_values(model, X_ctx, y_ctx, X_val, y_val); knn_shapley(...)

Nothing heavy is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    # Shapley values
    "ICLExplainer": (".shapley", "ICLExplainer"),
    "Explanation": (".shapley", "Explanation"),
    "exact_shapley": (".shapley", "exact_shapley"),
    "permutation_shapley": (".shapley", "permutation_shapley"),
    "kernel_shapley": (".shapley", "kernel_shapley"),
    "shapley_from_table": (".shapley", "shapley_from_table"),
    "ImputeGame": ("._core", "ImputeGame"),
    "RecontextGame": ("._core", "RecontextGame"),
    "OutputSpec": ("._core", "OutputSpec"),
    # interactions
    "ShapleyInteractions": (".interactions", "ShapleyInteractions"),
    "InteractionExplanation": (".interactions", "InteractionExplanation"),
    "exact_interactions": (".interactions", "exact_interactions"),
    # global
    "permutation_importance": (".global_", "permutation_importance"),
    "partial_dependence": (".global_", "partial_dependence"),
    "PartialDependence": (".global_", "PartialDependence"),
    "feature_effects_report": (".global_", "feature_effects_report"),
    # counterfactuals
    "CounterfactualSearch": (".counterfactual", "CounterfactualSearch"),
    # reason codes
    "ReasonCode": (".reason_codes", "ReasonCode"),
    "ReasonCodeGenerator": (".reason_codes", "ReasonCodeGenerator"),
    "FaithfulnessResult": (".reason_codes", "FaithfulnessResult"),
    # data valuation
    "loo_values": (".valuation", "loo_values"),
    "knn_shapley": (".valuation", "knn_shapley"),
    "tmc_shapley": (".valuation", "tmc_shapley"),
    "ContextValuator": (".valuation", "ContextValuator"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'tabtune.explain' has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
