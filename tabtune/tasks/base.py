"""Base class for task wrappers that reduce new tasks to TabTune heads."""

from __future__ import annotations

from typing import Any, ClassVar

from sklearn.base import BaseEstimator, clone

__all__ = ["TaskWrapper", "make_base"]


def make_base(base: Any, task_type: str):
    """Return a fresh, unfitted sklearn estimator for ``base``.

    ``base`` may be ``None`` (a default ``TabTune*`` estimator on TabICLv2),
    a registry/plugin name, a ``TabularAdapter``, or an sklearn estimator.
    """
    from ..sklearn import TabTuneClassifier, TabTuneRegressor

    cls = TabTuneClassifier if task_type == "classification" else TabTuneRegressor
    if base is None:
        return cls()
    if isinstance(base, str):
        return cls(model=base)
    if isinstance(base, (TabTuneClassifier, TabTuneRegressor)):
        if base._task_type != task_type:
            return cls(**{k: v for k, v in base.get_params(deep=False).items()})
        return clone(base)
    if isinstance(base, BaseEstimator):
        return clone(base)
    if hasattr(base, "fit_context"):
        return cls(model=base)
    raise TypeError(f"unsupported base model {base!r}")


class TaskWrapper(BaseEstimator):
    """A reduction of a new task to classification / regression heads.

    Subclasses set ``task_name`` / ``base_task`` and use :meth:`_make_base`
    to obtain fresh base estimators, so any TabTune model, plugin or sklearn
    estimator can power the task.
    """

    task_name: ClassVar[str] = "task"
    base_task: ClassVar[str] = "classification"

    def __init__(self, base: Any = None) -> None:
        self.base = base

    def _make_base(self, task_type: str | None = None):
        return make_base(self.base, task_type or self.base_task)
