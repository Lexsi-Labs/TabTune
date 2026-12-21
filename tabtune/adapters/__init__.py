"""Model-agnostic adapter layer.

Every model-agnostic TabTune module (``explain``, ``scale``, ``tasks``,
``manyclass`` ...) talks to models through the small
:class:`TabularAdapter` protocol defined here, so the same algorithm runs on
any registry model, on a third-party plugin, or on a plain scikit-learn
estimator.

Public API::

    from tabtune.adapters import ContextView, as_adapter, create
    view = ContextView(fitted_pipeline)          # cheap context swaps
    view.fit_context(X_subset, y_subset).predict_proba(X_query)

Nothing heavy is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "TabularAdapter": (".protocol", "TabularAdapter"),
    "AdapterCapabilities": (".protocol", "AdapterCapabilities"),
    "ContextSwapError": (".protocol", "ContextSwapError"),
    "ContextView": (".context_view", "ContextView"),
    "EstimatorAdapter": (".estimator", "EstimatorAdapter"),
    "as_adapter": (".estimator", "as_adapter"),
    "PluginSpec": (".plugins", "PluginSpec"),
    "register_plugin": (".plugins", "register_plugin"),
    "unregister_plugin": (".plugins", "unregister_plugin"),
    "load_plugins": (".plugins", "load_plugins"),
    "list_plugins": (".plugins", "list_plugins"),
    "create": (".plugins", "create"),
    "to_pandas": ("._frames", "to_pandas"),
    "to_series": ("._frames", "to_series"),
    "align_proba": ("._align", "align_proba"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'tabtune.adapters' has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
