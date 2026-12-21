"""The :class:`TabularAdapter` protocol and its capability record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = ["AdapterCapabilities", "TabularAdapter", "ContextSwapError"]


class ContextSwapError(RuntimeError):
    """A cheap context swap is impossible and a silent refit would be unsafe.

    Raised, for example, when the wrapped pipeline was fine-tuned and the only
    way to change its context would be to fine-tune again.
    """


@dataclass(frozen=True)
class AdapterCapabilities:
    """What an adapter can do cheaply.

    Attributes:
        task_type: ``'classification'`` or ``'regression'``.
        cheap_context_swap: ``fit_context`` reuses weights and preprocessing
            instead of rebuilding the model (in-context learners).
        cheap_feature_subset: ``project(columns)`` is a cheap refit.
        differentiable: A torch forward pass is reachable for gradient-based
            methods (DiagScale, gradient coresets).
        has_embeddings: ``embed(X)`` returns row representations.
        max_rows / max_features / max_classes: Envelope limits, ``None`` when
            unknown or unlimited.
        native_nan: The model accepts missing values without imputation.
        extra: Free-form metadata.
    """

    task_type: str = "classification"
    cheap_context_swap: bool = False
    cheap_feature_subset: bool = False
    differentiable: bool = False
    has_embeddings: bool = False
    max_rows: int | None = None
    max_features: int | None = None
    max_classes: int | None = None
    native_nan: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TabularAdapter(Protocol):
    """Minimal contract every model-agnostic TabTune module relies on.

    ``fit_context`` sets (or replaces) the training context. For in-context
    learners this is a cheap operation; for classical estimators it is an
    ordinary fit. ``predict_proba`` columns are always ordered as
    ``classes_`` and cover the *full* label set seen when the adapter was
    created, even if the current context lacks some classes (those columns
    are zero).
    """

    classes_: np.ndarray | None

    def fit_context(self, X, y) -> TabularAdapter: ...

    def predict(self, X) -> np.ndarray: ...

    def predict_proba(self, X) -> np.ndarray: ...

    @property
    def capabilities(self) -> AdapterCapabilities: ...
