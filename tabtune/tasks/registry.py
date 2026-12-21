"""Registry of task wrappers layered on the classification/regression heads."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

__all__ = ["TaskSpec", "register_task", "list_tasks", "get_task", "list_models_for_task"]


@dataclass(frozen=True)
class TaskSpec:
    """A task TabTune supports through a reduction.

    Attributes:
        name: Task name (``'survival'``, ``'multilabel'`` ...).
        wrapper: ``"module:Class"`` implementing the reduction.
        base_tasks: Heads the reduction needs (``('classification',)`` ...).
        summary: One line description.
    """

    name: str
    wrapper: str
    base_tasks: tuple[str, ...]
    summary: str = ""

    def load(self):
        module, _, attr = self.wrapper.partition(":")
        return getattr(importlib.import_module(module), attr)


_TASKS: dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec, *, overwrite: bool = False) -> TaskSpec:
    if spec.name in _TASKS and not overwrite:
        raise ValueError(f"task {spec.name!r} already registered")
    _TASKS[spec.name] = spec
    return spec


def list_tasks() -> list[str]:
    return sorted(_TASKS)


def get_task(name: str) -> TaskSpec:
    try:
        return _TASKS[name]
    except KeyError:
        raise KeyError(f"unknown task {name!r}; known: {list_tasks()}") from None


def list_models_for_task(task: str, **filters):
    """Registry models able to power ``task`` (union over its base heads)."""
    from ..registry import list_models

    if task in ("classification", "regression"):
        return list_models(task=task, **filters)
    spec = get_task(task)
    seen: dict[str, object] = {}
    for base in spec.base_tasks:
        for m in list_models(task=base, **filters):
            seen.setdefault(m.name, m)
    return list(seen.values())


_BUILTIN = [
    TaskSpec("multilabel", "tabtune.tasks.multilabel:BinaryRelevance", ("classification",),
             "Binary relevance over one classifier per label"),
    TaskSpec("multilabel_chain", "tabtune.tasks.multilabel:ClassifierChain", ("classification",),
             "Classifier chain exploiting label dependencies"),
    TaskSpec("multioutput_regression", "tabtune.tasks.multioutput:MultiOutputRegressor",
             ("regression",), "One regressor per target"),
    TaskSpec("ordinal", "tabtune.tasks.ordinal:OrdinalClassifier", ("classification",),
             "Frank & Hall cumulative-binary ordinal regression"),
    TaskSpec("survival", "tabtune.tasks.survival:DiscreteTimeSurvival", ("classification",),
             "Discrete-time hazard reduction for right-censored data"),
]
for _s in _BUILTIN:
    register_task(_s)
