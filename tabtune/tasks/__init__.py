"""New task types built as reductions onto TabTune's classification/regression heads.

Lazy exports; see :mod:`tabtune.tasks.registry` for the task catalogue.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "TaskWrapper": (".base", "TaskWrapper"),
    "make_base": (".base", "make_base"),
    "TaskSpec": (".registry", "TaskSpec"),
    "register_task": (".registry", "register_task"),
    "list_tasks": (".registry", "list_tasks"),
    "get_task": (".registry", "get_task"),
    "list_models_for_task": (".registry", "list_models_for_task"),
    "BinaryRelevance": (".multilabel", "BinaryRelevance"),
    "ClassifierChain": (".multilabel", "ClassifierChain"),
    "MultiOutputRegressor": (".multioutput", "MultiOutputRegressor"),
    "OrdinalClassifier": (".ordinal", "OrdinalClassifier"),
    "DiscreteTimeSurvival": (".survival", "DiscreteTimeSurvival"),
    "concordance_index": (".survival", "concordance_index"),
    "integrated_brier_score": (".survival", "integrated_brier_score"),
    "brier_score_at": (".survival", "brier_score_at"),
    "time_dependent_auc": (".survival", "time_dependent_auc"),
    "multilabel_metrics": (".multilabel", "multilabel_metrics"),
    "ordinal_mae": (".ordinal", "ordinal_mae"),
    "kaplan_meier": (".survival", "kaplan_meier"),
    "expand_person_period": (".survival", "expand_person_period"),
    "survival_target": (".survival", "survival_target"),
}
__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    try:
        mod, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'tabtune.tasks' has no attribute {name!r}") from None
    value = getattr(importlib.import_module(mod, __name__), attr)
    globals()[name] = value
    return value
