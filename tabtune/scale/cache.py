"""Fit-once / predict-many: reuse the encoded context across query chunks.

Chunked prediction calls the model once per chunk. An in-context learner that
re-encodes its whole training context on every call then pays
``n_chunks x cost(context)``. Several vendored models can instead encode the
context once at ``fit()`` and reuse keys/values (or row representations) for
every later ``predict``; this module switches that on.

**The hook (one attribute on the estimator class).** A model opts in by
declaring how its native cache is enabled::

    class MyTabTuneClassifier(BaseEstimator):
        # constructor parameter + value that make fit() build a reusable context cache
        tabtune_context_cache = ("use_kv_cache", True)

        def __init__(self, ..., use_kv_cache: bool = False): ...

or, when enabling needs logic, a method returning whether it enabled one::

    def tabtune_context_cache(self) -> bool:
        self.fit_mode = "fit_with_cache"
        return True

Set ``tabtune_context_cache = None`` to opt out explicitly. The parameter must
be read in ``fit()``; :func:`enable_context_cache` sets it *before* ``fit``.
The cache must be exact: predictions with and without it must agree (the
Scale tests check this for TabICLv2 with tiny weights).

Models without a native cache still predict once-fitted: TabTune pipelines
keep their preprocessed context (``X_train_processed_`` / the estimator's
stored training matrix) and :class:`~tabtune.scale.ScaledModel` never refits
between chunks; context strategies keep one conditioned copy per slot
(:class:`~tabtune.scale._base.ContextSlots`).
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["HOOK", "KNOWN_CONTEXT_CACHES", "REGISTRY_CONTEXT_CACHES", "supports_context_cache",
           "enable_context_cache", "enable_fitted_context_cache", "native_estimator"]

#: Name of the opt-in attribute / method on an estimator class.
HOOK = "tabtune_context_cache"

#: Vendored estimators with a native context cache that do not (yet) declare
#: the hook themselves, keyed by ``module.qualname`` (subclasses match via
#: their MRO, so the TabTune wrappers are covered).
KNOWN_CONTEXT_CACHES: dict[str, tuple[str, Any]] = {
    "tabtune.models.tabiclv2.sklearn.classifier.TabICLClassifier": ("kv_cache", True),
    "tabtune.models.tabiclv2.sklearn.regressor.TabICLRegressor": ("kv_cache", True),
    "tabtune.models.tabldm._sklearn.classifier.TabLDMClassifier": ("kv_cache", True),
    "tabtune.models.tabldm._sklearn.regressor.TabLDMRegressor": ("kv_cache", True),
    "tabtune.models.causilo.estimators.CausiloClassifier": ("use_kv_cache", True),
    "tabtune.models.causilo.estimators.CausiloRegressor": ("use_kv_cache", True),
    "tabtune.models.tabpfn.classifier.TabPFNClassifier": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfn.regressor.TabPFNRegressor": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv26.classifier.TabPFNClassifier": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv26.regressor.TabPFNRegressor": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv3.classifier.TabPFNClassifier": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv3.regressor.TabPFNRegressor": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv35.classifier.TabPFNClassifier": ("fit_mode", "fit_with_cache"),
    "tabtune.models.tabpfnv35.regressor.TabPFNRegressor": ("fit_mode", "fit_with_cache"),
}

#: Registry names whose default estimator has a native cache (used by
#: :meth:`ScalePlan.explain` before any estimator exists).
REGISTRY_CONTEXT_CACHES: dict[str, str] = {
    "TabICLv2": "kv_cache=True", "TabLDM": "kv_cache=True", "Causilo": "use_kv_cache=True",
    "Causilo15": "use_kv_cache=True",
    "TabPFN": "fit_mode='fit_with_cache'", "TabPFNv26": "fit_mode='fit_with_cache'",
    "TabPFNv3": "fit_mode='fit_with_cache'", "TabPFNv35": "fit_mode='fit_with_cache'",
    "TabPFNv35Fast": "fit_mode='fit_with_cache'",
}

_MISSING = object()


def native_estimator(obj: Any) -> Any:
    """The innermost estimator object that owns the native cache, if any.

    Unwraps ``TabularPipeline`` (``.model``), ``ContextView`` (``.pipeline``),
    ``EstimatorAdapter`` (``.estimator``, the template cloned at fit) and
    ``TabTuneClassifier/Regressor`` adapters.
    """
    for _ in range(6):
        name = type(obj).__name__
        if name == "ContextView":
            obj = obj.pipeline
        elif name == "TabularPipeline":
            return getattr(obj, "model", None)
        elif name in ("EstimatorAdapter", "_ProjectedEstimator"):
            return obj.estimator
        elif name == "ScaledModel":
            obj = obj.model
        else:
            return obj
    return obj


def supports_context_cache(estimator: Any) -> tuple[str, Any] | str | None:
    """How ``estimator`` enables its native context cache, or ``None``.

    Returns the ``(param, value)`` pair, ``'method'`` for a callable hook, or
    ``None`` when the model has no native cache (or opted out).
    """
    est = native_estimator(estimator)
    if est is None:
        return None
    hook = getattr(type(est), HOOK, _MISSING)
    if hook is not _MISSING:
        if hook is None or hook is False:
            return None
        if callable(hook):
            return "method"
        param, value = hook
        return (str(param), value)
    for klass in type(est).__mro__:
        spec = KNOWN_CONTEXT_CACHES.get(f"{klass.__module__}.{klass.__qualname__}")
        if spec is not None:
            return spec
    return None


def enable_context_cache(estimator: Any) -> str | None:
    """Switch on ``estimator``'s native context cache before ``fit``.

    Only unfitted inference-mode models are touched (a fine-tuned pipeline or
    an already fitted estimator keeps its state). Returns a short description
    such as ``'kv_cache=True'`` or ``None`` when nothing was enabled.
    """
    holder = estimator
    if type(holder).__name__ == "ContextView":
        holder = holder.pipeline
    if type(holder).__name__ == "TabularPipeline":
        if getattr(holder, "tuning_strategy", "inference") != "inference":
            return None
        if getattr(holder, "_is_fitted", False):
            return None
    spec = supports_context_cache(estimator)
    if spec is None:
        return None
    est = native_estimator(estimator)
    if spec == "method":
        ok = bool(getattr(est, HOOK)())
        mode = f"{type(est).__name__}.{HOOK}()" if ok else None
    else:
        param, value = spec
        if not hasattr(est, param):
            logger.debug("[Scale] %s has no %r attribute; native cache not enabled",
                         type(est).__name__, param)
            return None
        setattr(est, param, value)
        mode = f"{param}={value!r}"
    if mode:
        logger.info("[Scale] native context cache enabled on %s (%s)", type(est).__name__, mode)
    return mode


def enable_fitted_context_cache(model: Any) -> str | None:
    """Build the native KV cache of an *already fitted* model, when it can be built after fit.

    :func:`enable_context_cache` only works before ``fit``. A fitted model that
    is wrapped for chunked prediction would otherwise re-encode its context on
    every chunk (about 2.3x slower for TabICLv2 on CPU). Estimators whose cache
    is built by a ``_build_kv_cache()`` step at the end of ``fit`` (TabICLv2,
    TabLDM) get that step run now; predictions are unchanged. Only
    inference-mode pipelines are touched, and a failure (for example out of
    memory) leaves the model as it was. Returns a description or ``None``.
    """
    holder = model
    if type(holder).__name__ == "ContextView":
        holder = holder.pipeline
    if type(holder).__name__ == "TabularPipeline":
        if getattr(holder, "tuning_strategy", "inference") != "inference":
            return None
    if supports_context_cache(model) != ("kv_cache", True):
        return None
    est = native_estimator(model)
    build = getattr(est, "_build_kv_cache", None)
    if not callable(build) or not hasattr(est, "ensemble_generator_"):
        return None
    if getattr(est, "model_kv_cache_", None) is not None:
        return "kv_cache=True"
    previous = getattr(est, "kv_cache", False), getattr(est, "cache_mode_", None)
    try:
        est.kv_cache, est.cache_mode_ = True, "kv"
        build()
    except Exception as exc:  # noqa: BLE001 - the uncached path still works
        est.kv_cache, est.cache_mode_ = previous
        est.model_kv_cache_ = None
        logger.warning("[Scale] could not build %s's context cache after fit (%s); "
                       "predicting without it", type(est).__name__, exc)
        return None
    logger.info("[Scale] native context cache built after fit on %s (kv_cache=True)",
                type(est).__name__)
    return "kv_cache=True"
