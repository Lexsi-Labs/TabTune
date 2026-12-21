"""``ScalePlan``: one frozen, explainable decision for running a model at scale.

:meth:`ScalePlan.auto` reads the model's :class:`~tabtune.registry.CapabilityEnvelope`,
the data shape and the hardware, and decides every knob the Scale Engine has.
The rule table (``n`` = training rows, ``d`` = features, ``R`` = row budget,
``F`` = feature cap, ``G`` = class cap)::

    row budget R   = min(envelope max_rows, envelope max_cells // d); ICL / PFN
                     families without a declared limit get a practical 50,000;
                     other families (kernel, hypernetwork, classical) are unlimited
                     (see ``row_limit`` below for the opt-in limits)
    context        n <= R or no limit         -> full context
                   n <= 1.25 R                -> stratified subsample (one bag of R rows)
                   n <= 4 R                   -> SubsampleBagging(n_bags=clip(ceil(n/R), 2, 16))
                   n <= 50 R                  -> RetrievalContext(k=min(R, 1024)) (LoCalPFN)
                   n >  50 R                  -> ContextRouter(n_clusters=clip(ceil(n/R), 2, 64))
                                                 (MixturePFN)
    features       d <= F                     -> all
                   d <= 4F with full / subsample / bagging
                                              -> feature-subspace bagging (fraction F/d)
                   otherwise                  -> FeatureSelect(k=F) (ANOVA-F / r^2)
    classes        K > G                      -> ECOC output codes (tabtune.manyclass)
    devices        torch model                -> every CUDA GPU, else MPS, else CPU
                   plain estimator            -> CPU
    precision      CUDA with bf16 (sm80+)     -> bf16; other CUDA / MPS -> fp16; CPU -> fp32
    chunk size     torch model                -> 'probe' (measured, see tabtune.scale.memory)
                   plain estimator            -> 8,192 rows
    context cache  native cache and one live context (full / subsample / coreset /
                   temporal)                  -> on (see tabtune.scale.cache)

A ``coreset`` context (:class:`~tabtune.scale.ContextDistiller`) is planned only
on request (``strategy='coreset'``); a tight budget (small ``R``) falls through to
the ``n / R`` rows above.

Experimental: ``rules='measured'`` replaces the ``context`` rows above by a table
fitted to paired benchmark runs (see :func:`_measured_rule`): bagging below
``2 R``, retrieval from ``2 R`` on, no coreset / router / single subsample; with
``prefer='balanced'`` and ``n_query=`` it picks retrieval only while its forward
rows stay within 2x bagging's, and ``prefer='speed'`` takes one subsample. The
default stays ``rules='classic'`` (:data:`DEFAULT_RULES`).

``row_limit`` picks which documented row limit the budget uses (see
:class:`~tabtune.registry.CapabilityEnvelope`): ``'validated'`` (default) the
envelope's ``max_rows``; ``'runs'`` the larger operating limit the model's
authors ran it with (``run_rows``), and models that reduce an oversized context
themselves (``manages_context``) get every row. ``'runs'`` does not check device
memory, and the out-of-memory ladder shrinks query chunks, not the context.
``'pretrained'`` budgets rows by ``pretrained_rows`` instead.

Every choice can be overridden (``ScalePlan.auto(..., strategy='router',
chunk_size=512, precision='fp32')``); :meth:`ScalePlan.explain` reports what was
chosen, why, and which envelope limit triggered it. Plans are deterministic
given their inputs (the hardware snapshot is an input).

``ScalePlan.auto(model, X, y=y, tune=True, budget_s=60)`` measures instead of
applying the context rule: the admissible strategies race on a stratified
holdout slice by successive halving within ``budget_s`` (see
:mod:`tabtune.scale.race`); the winner is planned at full scale and the race
is kept in :attr:`ScalePlan.race`. :meth:`ScalePlan.for_forecast` plans time
series forecasting instead (:class:`~tabtune.scale.forecast.ForecastPlan`).
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["ScalePlan", "FrozenDict", "STRATEGIES", "FEATURE_MODES", "CLASS_MODES", "PRECISIONS",
           "CHUNK_MODES"]

STRATEGIES = ("full", "subsample", "bagging", "retrieval", "router", "coreset", "temporal")
FEATURE_MODES = ("all", "subspace", "select")
CLASS_MODES = ("native", "ecoc")
PRECISIONS = ("fp32", "bf16", "fp16")
#: String values of ``chunk_size``: memory probe; memory probe followed by a timing probe.
CHUNK_MODES = ("probe", "probe-time")

PRACTICAL_ICL_ROWS = 50_000
NON_TORCH_CHUNK = 8_192
_ICL_FAMILIES = ("icl", "pfn", "denoising")
_SINGLE_CONTEXT = ("full", "subsample", "coreset", "temporal")
_PLAN_KEYS = ("strategy", "strategy_params", "features", "feature_params", "classes",
              "class_params", "chunk_size", "precision", "precision_check", "devices",
              "context_cache", "oom",
              "safety", "random_state", "wrapper", "max_context_rows", "max_features",
              "max_classes", "row_limit", "rules", "prefer", "n_query")
#: ``row_limit`` values: envelope ``max_rows`` (default), authors' operating limit, pretraining size.
ROW_LIMITS = ("validated", "runs", "pretrained")
DEFAULT_ROW_LIMIT = "validated"
#: Context rule tables: ``'classic'`` (module docstring) and ``'measured'`` (below).
RULE_TABLES = ("classic", "measured")
DEFAULT_RULES = "classic"
PREFERENCES = ("accuracy", "balanced", "speed")
#: ``rules='measured'``: from this n / R on, per-query retrieval replaces bagging. Weakly
#: determined: at 2 R retrieval vs equal-compute bagging was 2 wins / 1 tie / 1 loss on 4
#: datasets, at 4 R 3 / 0 / 1, from 10 R on 3 / 1 / 0; retrieval was not run below 2 R.
MEASURED_RETRIEVAL_RATIO = 2.0
#: ``prefer='balanced'``: retrieval may cost at most this many times bagging's forward rows.
BALANCED_COST_RATIO = 2.0
_RETRIEVAL_GROUP = 32      # RetrievalContext.group_size default
_RETRIEVAL_K = 1_024       # k cap of the default retrieval parameters


class FrozenDict(dict):
    """An immutable, picklable ``dict`` (plan parameters)."""

    def _blocked(self, *args, **kwargs):
        raise TypeError("ScalePlan parameters are frozen; use plan.replace(...)")

    __setitem__ = __delitem__ = update = setdefault = pop = popitem = clear = _blocked  # type: ignore[assignment]

    def __reduce__(self):
        return (FrozenDict, (dict(self),))

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(sorted((k, repr(v)) for k, v in self.items())))

    def __copy__(self) -> FrozenDict:
        return self

    def __deepcopy__(self, memo) -> FrozenDict:
        import copy

        return FrozenDict({k: copy.deepcopy(v, memo) for k, v in self.items()})


def _strategy_class(name: str):
    from .bagging import SubsampleBagging
    from .coreset import ContextDistiller
    from .retrieval import RetrievalContext
    from .router import ContextRouter
    from .temporal import TemporalContext

    return {"subsample": SubsampleBagging, "bagging": SubsampleBagging,
            "retrieval": RetrievalContext, "router": ContextRouter,
            "coreset": ContextDistiller, "temporal": TemporalContext}[name]


def _ctor_params(cls) -> set[str]:
    return {p for p in inspect.signature(cls.__init__).parameters if p not in ("self", "base")}


# ----------------------------------------------------------------- model inspection
@dataclass(frozen=True)
class _ModelInfo:
    label: str = "unknown"
    family: str | None = None
    max_rows: int | None = None
    max_features: int | None = None
    max_classes: int | None = None
    max_cells: int | None = None
    torch: bool = True
    native_cache: str | None = None
    task: str | None = None
    device: str | None = None
    pretrained_rows: int | None = None
    manages_context: bool = False
    run_rows: int | None = None


def _configured_device(value: Any) -> str | None:
    """An explicit device the user configured (``None`` for unset / ``'auto'``)."""
    if isinstance(value, str) and value and value != "auto":
        return value
    return None


def _from_spec(spec, **kw) -> _ModelInfo:
    from .cache import REGISTRY_CONTEXT_CACHES

    env = spec.envelope
    kw.setdefault("native_cache", REGISTRY_CONTEXT_CACHES.get(spec.name))
    kw.setdefault("pretrained_rows", getattr(env, "pretrained_rows", None))
    kw.setdefault("manages_context", bool(getattr(env, "manages_context", False)))
    kw.setdefault("run_rows", getattr(env, "run_rows", None))
    return _ModelInfo(spec.name, spec.family, env.max_rows, env.max_features, env.max_classes,
                      env.max_cells, True, **kw)


def _cache_desc(obj) -> str | None:
    from .cache import supports_context_cache

    spec = supports_context_cache(obj)
    if spec is None:
        return None
    if spec == "method":
        return "tabtune_context_cache()"
    return f"{spec[0]}={spec[1]!r}"


def _inspect(model: Any) -> _ModelInfo:  # noqa: C901 - one branch per wrapper type
    if model is None:
        return _inspect("TabICLv2")
    if isinstance(model, str):
        from ..registry import ModelNotFoundError, get_model_spec

        try:
            return _from_spec(get_model_spec(model))
        except ModelNotFoundError:
            return _ModelInfo(label=model)
    name = type(model).__name__
    if hasattr(model, "envelope") and hasattr(model, "family") and hasattr(model, "aliases"):
        return _from_spec(model)
    if hasattr(model, "max_rows") and hasattr(model, "max_cells") and hasattr(model, "check"):
        return _ModelInfo(name, None, model.max_rows, model.max_features, model.max_classes,
                          model.max_cells,
                          pretrained_rows=getattr(model, "pretrained_rows", None),
                          manages_context=bool(getattr(model, "manages_context", False)),
                          run_rows=getattr(model, "run_rows", None))
    if name == "TabularPipeline":
        info = _inspect(model.model_name)
        dev = _configured_device((getattr(model, "model_params", None) or {}).get("device"))
        return dataclasses.replace(info, task=model.task_type,
                                   native_cache=_cache_desc(model) or None, device=dev)
    if name in ("TabTuneClassifier", "TabTuneRegressor"):
        info = _inspect(model.model)
        dev = _configured_device((model.model_params or {}).get("device")) or info.device
        return dataclasses.replace(info, task=model._task_type, device=dev)
    if name == "ContextView":
        return _inspect(model.pipeline)
    if name == "ScaledModel":
        return _inspect(model.model)
    if name in ("EstimatorAdapter", "_ProjectedEstimator"):
        info = _inspect(model.estimator)
        return dataclasses.replace(info, task=model.task_type)
    if hasattr(model, "fit_context") and hasattr(model, "wrap") and hasattr(model, "base"):
        return _inspect(model.base)  # a strategy: plan for the model it drives
    caps = getattr(model, "capabilities", None)
    extra = getattr(caps, "extra", {}) or {}
    if extra.get("model_name"):
        return _inspect(extra["model_name"])
    torch_backed = type(model).__module__.startswith("tabtune.models") or _holds_torch(model)
    task = None
    try:
        from sklearn.base import is_classifier, is_regressor

        task = "classification" if is_classifier(model) else (
            "regression" if is_regressor(model) else None)
    except Exception:  # noqa: BLE001 - foreign objects
        task = None
    return _ModelInfo(name, None, getattr(caps, "max_rows", None),
                      getattr(caps, "max_features", None), getattr(caps, "max_classes", None),
                      None, torch_backed, _cache_desc(model), task,
                      _configured_device(getattr(model, "device", None)) if torch_backed else None)


def _holds_torch(obj: Any) -> bool:
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return False
    if isinstance(obj, torch.nn.Module):
        return True
    return any(isinstance(v, torch.nn.Module) for v in getattr(obj, "__dict__", {}).values())


def _shape(X: Any) -> tuple[int | None, int | None]:
    if X is None:
        return None, None
    if isinstance(X, tuple) and len(X) == 2 and all(v is None or isinstance(v, int) for v in X):
        return X
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    raise TypeError("X must be a (n_rows, n_features) tuple or a 2-D table")


def _fmt(v: Any) -> str:
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


# ----------------------------------------------------------------- the plan
@dataclass(frozen=True)
class ScalePlan:
    """Everything the Scale Engine will do, decided up front.

    Build with :meth:`auto` (or construct directly to pin every choice) and
    hand it to :class:`~tabtune.scale.ScaledModel` or
    ``TabTuneClassifier(scale=plan)``.

    Attributes:
        model: Label of the model the plan was made for.
        task: ``'classification'`` or ``'regression'``.
        n_rows / n_features / n_classes: Data shape the plan was made for.
        strategy: Context strategy, one of :data:`STRATEGIES`.
        strategy_params: Constructor arguments of the strategy.
        features: ``'all'``, ``'subspace'`` (bagging over feature subsets) or
            ``'select'`` (:class:`~tabtune.scale.FeatureSelect`).
        feature_params: ``{'k', 'method'}`` for ``'select'``.
        classes: ``'native'`` or ``'ecoc'`` (output codes for class caps).
        class_params: ECOC arguments.
        chunk_size: Query rows per forward pass, ``'probe'`` (the largest
            chunk that fits, measured at fit time by
            :class:`~tabtune.scale.MemoryProbe`) or ``'probe-time'`` (the same,
            then a timing probe that takes a smaller chunk when it is at least
            10% faster per row; see :func:`tabtune.scale.memory.probe_throughput`).
            ``RetrievalContext`` and ``ContextRouter`` group the query rows of
            each chunk, so with those strategies the chunk size changes the
            predictions, not only the speed.
        precision: ``'fp32'``, ``'bf16'`` or ``'fp16'`` (``torch.autocast``).
        precision_check: Experimental. Compare the low precision with fp32 on
            the first query rows before the first prediction and fall back to
            fp32 when they disagree (:mod:`tabtune.scale.precision`).
        devices: Devices; more than one shards queries over model replicas.
        context_cache: Enable the model's native context cache.
        oom: ``'backoff'`` (halve chunk -> lower precision -> CPU) or ``'raise'``.
        safety: Fraction of free memory a probed chunk may use.
        random_state: Seed of every randomized strategy.
        wrapper: Optional extra strategy (anything with ``.wrap(adapter)``,
            e.g. ``ECOCClassifier`` or ``TemporalContext``) applied outermost.
        limits: Envelope limits and the row budget used by :meth:`auto`.
        reasons: ``(topic, explanation)`` pairs shown by :meth:`explain`.
        hardware: Description of the hardware the plan was made for.
        race: Rows of the strategy race when planned with ``tune=True``
            (``strategy``, ``params``, ``rung``, ``rows``, ``context``,
            ``score``, ``seconds``, ``status``); empty otherwise.
        race_info: Race metadata (``metric``, ``greater_is_better``,
            ``holdout_rows``, ``seconds``, ``budget_s``, ``stopped_early``).
    """

    model: str = "unknown"
    task: str = "classification"
    n_rows: int | None = None
    n_features: int | None = None
    n_classes: int | None = None
    strategy: str = "full"
    strategy_params: Mapping[str, Any] = field(default_factory=dict)
    features: str = "all"
    feature_params: Mapping[str, Any] = field(default_factory=dict)
    classes: str = "native"
    class_params: Mapping[str, Any] = field(default_factory=dict)
    chunk_size: int | str = "probe"
    precision: str = "fp32"
    precision_check: bool = False
    devices: tuple[str, ...] = ("cpu",)
    context_cache: bool = False
    oom: str = "backoff"
    safety: float = 0.6
    random_state: int = 0
    wrapper: Any = None
    limits: Mapping[str, Any] = field(default_factory=dict)
    reasons: tuple[tuple[str, str], ...] = ()
    hardware: str = ""
    race: tuple[Mapping[str, Any], ...] = ()
    race_info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("strategy_params", "feature_params", "class_params", "limits", "race_info"):
            object.__setattr__(self, name, FrozenDict(getattr(self, name) or {}))
        object.__setattr__(self, "race", tuple(
            FrozenDict({k: FrozenDict(v) if isinstance(v, dict) else v for k, v in dict(r).items()})
            for r in self.race))
        devices = self.devices
        if isinstance(devices, str):
            devices = (devices,)
        object.__setattr__(self, "devices", tuple(str(d) for d in devices))
        object.__setattr__(self, "reasons", tuple((str(a), str(b)) for a, b in self.reasons))
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {self.strategy!r}")
        if self.features not in FEATURE_MODES:
            raise ValueError(f"features must be one of {FEATURE_MODES}, got {self.features!r}")
        if self.classes not in CLASS_MODES:
            raise ValueError(f"classes must be one of {CLASS_MODES}, got {self.classes!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.oom not in ("backoff", "raise"):
            raise ValueError("oom must be 'backoff' or 'raise'")
        if not self.devices:
            raise ValueError("devices must name at least one device")
        if self.chunk_size not in CHUNK_MODES and (isinstance(self.chunk_size, bool) or
                                                   not isinstance(self.chunk_size, int) or
                                                   self.chunk_size < 1):
            raise ValueError(f"chunk_size must be 'probe', 'probe-time' or a positive int, "
                             f"got {self.chunk_size!r}")
        if not 0 < float(self.safety) <= 1:
            raise ValueError("safety must be in (0, 1]")
        if self.task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if self.wrapper is not None and not callable(getattr(self.wrapper, "wrap", None)):
            raise TypeError("wrapper must expose .wrap(adapter)")
        if self.strategy == "temporal" and "time_column" not in self.strategy_params:
            raise ValueError("strategy='temporal' needs strategy_params={'time_column': ...}")

    # ------------------------------------------------------------ derived
    @property
    def context_rows(self) -> int | None:
        """Rows in one conditioned context (``None`` when unknown)."""
        p = self.strategy_params
        if self.strategy == "full":
            return self.n_rows
        if self.strategy in ("subsample", "bagging", "router", "temporal"):
            cap = p.get("max_rows")
            return min(cap, self.n_rows) if cap and self.n_rows else cap or self.n_rows
        if self.strategy == "coreset":
            return p.get("size")
        if self.strategy == "retrieval":
            return p.get("max_context") or p.get("k")
        return None  # pragma: no cover

    def replace(self, **changes: Any) -> ScalePlan:
        """A copy with some fields changed (validated again)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view of the decisions (no reasons, no wrapper object)."""
        return {
            "model": self.model, "task": self.task, "n_rows": self.n_rows,
            "n_features": self.n_features, "n_classes": self.n_classes,
            "strategy": self.strategy, "strategy_params": dict(self.strategy_params),
            "features": self.features, "feature_params": dict(self.feature_params),
            "classes": self.classes, "class_params": dict(self.class_params),
            "chunk_size": self.chunk_size, "precision": self.precision,
            "precision_check": self.precision_check, "devices": list(self.devices),
            "context_cache": self.context_cache,
            "oom": self.oom, "safety": self.safety, "random_state": self.random_state,
            "wrapper": None if self.wrapper is None else type(self.wrapper).__name__,
            "limits": dict(self.limits), "hardware": self.hardware,
            "race": [{k: dict(v) if isinstance(v, Mapping) else v for k, v in r.items()}
                     for r in self.race],
            "race_info": dict(self.race_info),
        }

    def __repr__(self) -> str:
        bits = [f"strategy={self.strategy!r}"]
        if self.strategy_params:
            bits.append(f"strategy_params={dict(self.strategy_params)}")
        if self.features != "all":
            bits.append(f"features={self.features!r}")
        if self.classes != "native":
            bits.append(f"classes={self.classes!r}")
        bits += [f"chunk_size={self.chunk_size!r}", f"precision={self.precision!r}",
                 f"devices={self.devices}", f"context_cache={self.context_cache}"]
        return f"ScalePlan({self.model}: " + ", ".join(bits) + ")"

    def explain(self) -> str:
        """Human-readable reasoning behind every choice."""
        shape = []
        if self.n_rows is not None:
            shape.append(f"{_fmt(self.n_rows)} rows")
        if self.n_features is not None:
            shape.append(f"{_fmt(self.n_features)} features")
        if self.n_classes is not None:
            shape.append(f"{_fmt(self.n_classes)} classes")
        lim = self.limits
        lines = [f"ScalePlan for {self.model} ({lim.get('family') or 'unknown family'}), "
                 f"{self.task}" + (f": {' x '.join(shape)}" if shape else "")]
        if self.hardware:
            lines.append(f"  hardware      {self.hardware}")
        env = ", ".join(f"{k}={_fmt(lim.get(k))}" for k in
                        ("max_rows", "max_features", "max_classes", "max_cells"))
        lines.append(f"  envelope      {env}")
        meta = [f"{k}={_fmt(lim[k])}" for k in ("pretrained_rows", "run_rows")
                if lim.get(k) is not None]
        if lim.get("manages_context"):
            meta.append("manages_context=True")
        if meta:
            lines.append(f"  {'':<13} {', '.join(meta)} (row_limit={lim.get('row_limit')!r})")
        if lim.get("row_budget") is not None:
            lines.append(f"  row budget    R={_fmt(lim['row_budget'])} ({lim.get('row_budget_source')})")
        params = ", ".join(f"{k}={_fmt(v)}" for k, v in self.strategy_params.items())
        summary = {
            "context": f"{self.strategy}" + (f"({params})" if params else ""),
            "features": self.features + (f"({', '.join(f'{k}={_fmt(v)}' for k, v in self.feature_params.items())})"
                                         if self.feature_params else ""),
            "classes": self.classes + (f"({', '.join(f'{k}={v}' for k, v in self.class_params.items())})"
                                       if self.class_params else ""),
            "chunk_size": str(self.chunk_size),
            "precision": self.precision + (" (checked against fp32 on the first query rows)"
                                           if self.precision_check else ""),
            "devices": ", ".join(self.devices),
            "context_cache": "on" if self.context_cache else "off",
            "oom": self.oom,
            "wrapper": type(self.wrapper).__name__ if self.wrapper is not None else None,
        }
        why: dict[str, list[str]] = {}
        for topic, text in self.reasons:
            why.setdefault(topic, []).append(text)
        for topic, value in summary.items():
            if value is None:
                continue
            reasons = why.get(topic, [])
            lines.append(f"  {topic:<13} {value}")
            for r in reasons:
                lines.append(f"  {'':<13}   - {r}")
        if self.race:
            lines.extend(self._explain_race())
        return "\n".join(lines)

    def _explain_race(self) -> list[str]:
        info = self.race_info
        direction = "higher" if info.get("greater_is_better") else "lower"
        lines = [f"  {'race':<13} successive halving, {info.get('metric', '?')} ({direction} is "
                 f"better) on {_fmt(info.get('holdout_rows', 0))} holdout rows, "
                 f"{info.get('seconds', 0.0):.1f}s of {info.get('budget_s', 0.0):g}s budget"
                 + (" (stopped early)" if info.get("stopped_early") else "")]
        lines.append(f"  {'':<13} {'rung':>4}  {'strategy':<10} {'rows':>7} {'R':>6} "
                     f"{'score':>9} {'seconds':>8}  status / params")
        for r in self.race:
            rung = "-" if r.get("rung") is None else str(r["rung"])
            score = "-" if r.get("score") is None else f"{r['score']:.4f}"
            ctx = "-" if r.get("context") is None else _fmt(r["context"])
            params = ", ".join(f"{k}={_fmt(v)}" for k, v in dict(r.get("params") or {}).items())
            tail = r.get("status", "") + (f"  ({params})" if params else "")
            rows = "-" if not r.get("rows") else _fmt(r["rows"])
            lines.append(f"  {'':<13} {rung:>4}  {r.get('strategy', '?'):<10} "
                         f"{rows:>7} {ctx:>6} {score:>9} "
                         f"{r.get('seconds', 0.0):>8.2f}  {tail}")
        return lines

    # ------------------------------------------------------------ build
    def build(self, base: Any) -> Any:
        """Wrap the adapter ``base`` in the planned strategies.

        Order (inside out): context strategy -> ECOC -> FeatureSelect ->
        ``wrapper``. Returns ``base`` itself for a plain full-context plan.
        """
        adapter = base
        if self.strategy != "full":
            cls = _strategy_class(self.strategy)
            params = dict(self.strategy_params)
            if "random_state" in _ctor_params(cls):
                params.setdefault("random_state", self.random_state)
            adapter = cls(base=adapter, **params)
        if self.classes == "ecoc":
            from ..manyclass import ECOCClassifier

            params = dict(self.class_params)
            params.setdefault("random_state", self.random_state)
            adapter = ECOCClassifier(base=adapter, **params)
        if self.features == "select":
            from .features import FeatureSelect

            adapter = FeatureSelect(base=adapter, **dict(self.feature_params))
        if self.wrapper is not None:
            adapter = self.wrapper.wrap(adapter)
        return adapter

    # ------------------------------------------------------------ auto
    @classmethod
    def auto(cls, model: Any, X: Any = None, task: str | None = None, hardware: Any = None,
             *, y: Any = None, n_classes: int | None = None, tune: bool = False,
             budget_s: float = 60.0, metric: Any = None, race_rows: int = 20_000,
             holdout_rows: int = 2_000, **overrides: Any) -> ScalePlan:
        """Plan for ``model`` on data shaped like ``X`` (see the module rule table).

        Args:
            model: Registry name, ``ModelSpec``, ``CapabilityEnvelope``,
                ``TabularPipeline``, ``TabTuneClassifier/Regressor``, adapter,
                strategy or sklearn estimator.
            X: Training data or its ``(n_rows, n_features)`` shape; ``None``
                plans prediction only (no context strategy).
            task: ``'classification'`` / ``'regression'`` (inferred from the
                model, then ``y``, when omitted).
            hardware: A :class:`~tabtune.scale.Hardware`; detected when ``None``.
            y: Targets (only used for the task and the class count).
            n_classes: Class count, when ``y`` is not given.
            tune: Race the admissible context strategies on a holdout slice of
                ``(X, y)`` (successive halving, :mod:`tabtune.scale.race`)
                instead of applying the context rule; needs a real table and
                labels. Ignored when ``strategy`` is given.
            budget_s: Wall-time budget of the race in seconds.
            metric: Race metric: ``'log_loss'`` (classification default),
                ``'accuracy'``, ``'balanced_accuracy'``, ``'rmse'`` (regression
                default), ``'mae'``, ``'r2'`` or a callable
                ``(y_true, y_pred) -> loss``.
            race_rows: Training rows of the race's last rung.
            holdout_rows: Upper bound of the race's holdout slice.
            **overrides: Any field of the plan (``strategy``,
                ``strategy_params``, ``features``, ``chunk_size``, ``precision``,
                ``devices``, ``context_cache``, ``oom``, ``safety``,
                ``random_state``, ``wrapper``), the budgets ``max_context_rows``
                / ``max_features`` / ``max_classes``, ``row_limit``
                (``'validated'``, the default, ``'runs'`` or ``'pretrained'``;
                see the module docstring), ``precision_check`` (experimental),
                the rule table ``rules`` (``'classic'``, the default, or the
                experimental ``'measured'``; with the latter ``prefer`` =
                ``'accuracy'`` / ``'balanced'`` / ``'speed'`` and ``n_query``,
                the expected number of query rows), or constructor arguments
                of the chosen strategy (e.g. ``k=256``).
        """
        from .hardware import Hardware

        if type(model).__name__ == "TimeSeriesPipeline":
            return cls.for_forecast(model, X, hardware=hardware, **overrides)
        if tune and "strategy" not in overrides:
            return cls._tuned(model, X, task, hardware, y=y, n_classes=n_classes,
                              budget_s=budget_s, metric=metric, race_rows=race_rows,
                              holdout_rows=holdout_rows, overrides=overrides)
        n_rows, n_features = _shape(X)
        info = _inspect(model)
        if task is None:
            task = info.task
        if task is None and y is not None:
            from ._base import infer_task_type

            task = infer_task_type(y)
        task = task or "classification"
        if n_classes is None and y is not None and task == "classification":
            import pandas as pd

            n_classes = int(pd.Series(y).nunique(dropna=True))
        hw = hardware if hardware is not None else Hardware.detect()

        plan_kw = {k: overrides.pop(k) for k in list(overrides) if k in _PLAN_KEYS}
        extra_strategy_params = overrides  # validated once the strategy is known
        reasons: list[tuple[str, str]] = []
        seed = int(plan_kw.get("random_state", 0))

        # ---- row budget
        row_limit = plan_kw.get("row_limit", DEFAULT_ROW_LIMIT)
        if row_limit not in ROW_LIMITS:
            raise ValueError(f"row_limit must be one of {ROW_LIMITS}, got {row_limit!r}")
        budget, source = None, None
        if info.max_rows is not None:
            budget, source = info.max_rows, "envelope max_rows"
        if row_limit == "runs" and info.run_rows is not None:
            budget, source = info.run_rows, "envelope run_rows (row_limit='runs')"
        if info.max_cells is not None and n_features:
            by_cells = max(1, info.max_cells // n_features)
            if budget is None or by_cells < budget:
                budget = by_cells
                source = f"envelope max_cells {_fmt(info.max_cells)} / {_fmt(n_features)} features"
        if (row_limit == "pretrained" and info.pretrained_rows is not None
                and (budget is None or info.pretrained_rows < budget)):
            budget = info.pretrained_rows
            source = "envelope pretrained_rows (row_limit='pretrained')"
        forced = plan_kw.get("max_context_rows") is not None
        if forced:
            budget, source = int(plan_kw["max_context_rows"]), "max_context_rows override"
        icl = info.family is not None and any(f in info.family for f in _ICL_FAMILIES)
        self_managed = info.manages_context and budget is None and row_limit == "runs"
        if budget is None and icl and not self_managed:
            budget = PRACTICAL_ICL_ROWS
            source = (f"no declared row limit for an in-context family ({info.family}): "
                      f"practical budget")
            if info.manages_context and row_limit == "validated":
                source += ("; the model reduces an oversized context itself, row_limit='runs' "
                           "gives it every row")
        limits = {"family": info.family, "max_rows": info.max_rows,
                  "max_features": info.max_features, "max_classes": info.max_classes,
                  "max_cells": info.max_cells, "pretrained_rows": info.pretrained_rows,
                  "manages_context": info.manages_context, "run_rows": info.run_rows,
                  "row_limit": row_limit, "row_budget": budget, "row_budget_source": source}

        # ---- context strategy
        ratio = (n_rows / budget) if (n_rows and budget) else None
        rules = plan_kw.get("rules", DEFAULT_RULES)
        if rules not in RULE_TABLES:
            raise ValueError(f"rules must be one of {RULE_TABLES}, got {rules!r}")
        prefer, n_query = plan_kw.get("prefer"), plan_kw.get("n_query")
        if prefer is not None and prefer not in PREFERENCES:
            raise ValueError(f"prefer must be one of {PREFERENCES}, got {prefer!r}")
        if rules != "measured" and (prefer is not None or n_query is not None):
            raise ValueError("prefer= and n_query= belong to rules='measured'")
        if rules == "measured":
            from ._base import experimental_notice

            experimental_notice("rules='measured'", f"prefer={prefer or 'accuracy'!r}")
        if "strategy" in plan_kw:
            strategy = plan_kw["strategy"]
            reasons.append(("context", f"strategy={strategy!r} requested"))
        elif n_rows is None:
            strategy = "full"
            reasons.append(("context", "no training shape given: predict-only plan, the model's "
                                       "own context is used as is"))
        elif budget is None and self_managed:
            strategy = "full"
            reasons.append(("context", f"{info.label} reduces an oversized context itself "
                                       "(per-query retrieval or per-member subsampling inside "
                                       "the model): it is given every row; an outer context "
                                       "strategy would fragment the table a second time"))
        elif budget is None:
            strategy = "full"
            reasons.append(("context", f"{info.label} declares no row limit "
                                       f"(family {info.family or 'unknown'}): full context"))
        elif n_rows <= budget:
            strategy = "full"
            reasons.append(("context", f"n={_fmt(n_rows)} <= R={_fmt(budget)}: the full context fits"))
            if (info.pretrained_rows is not None and n_rows > info.pretrained_rows
                    and not forced and row_limit != "pretrained"):
                reasons.append(("context", f"n exceeds the {_fmt(info.pretrained_rows)} rows "
                                           f"{info.label} was pretrained / validated on (length "
                                           "generalisation); row_limit='pretrained' plans a "
                                           "context strategy at that size instead"))
        elif rules == "measured":
            strategy, why = _measured_rule(n_rows, budget, prefer or "accuracy", n_query)
            reasons.extend(("context", f"rules='measured' (experimental): {text}")
                           for text in why)
        elif ratio <= 1.25:
            strategy = "subsample"
            reasons.append(("context", f"n={_fmt(n_rows)} exceeds R={_fmt(budget)} by only "
                                       f"{ratio:.2f}x: one stratified subsample keeps >= 80% of "
                                       "the rows at the cost of one forward pass"))
        elif ratio <= 4:
            strategy = "bagging"
            reasons.append(("context", f"R < n <= 4R (n/R = {ratio:.2f}): bagging stratified "
                                       "subsamples covers every row with a few forward passes"))
        elif ratio <= 50:
            strategy = "retrieval"
            reasons.append(("context", f"4R < n <= 50R (n/R = {ratio:.1f}): per-query kNN "
                                       "contexts - locality beats coverage at this scale "
                                       "(LoCalPFN, arXiv:2406.05207)"))
        else:
            strategy = "router"
            reasons.append(("context", f"n > 50R (n/R = {ratio:.0f}): cluster-routed contexts "
                                       "bound the number of distinct contexts "
                                       "(MixturePFN, arXiv:2405.16156)"))
        if strategy != "full" and source:
            reasons.append(("context", f"triggered by R={_fmt(budget)} from {source}"))
        params = _default_params(strategy, budget, ratio, n_rows)
        params.update(dict(plan_kw.get("strategy_params") or {}))
        if extra_strategy_params:
            if strategy == "full":
                raise TypeError(f"unknown ScalePlan.auto argument(s) {sorted(extra_strategy_params)}; "
                                f"valid: {sorted(_PLAN_KEYS)} or parameters of a non-full strategy")
            allowed = _ctor_params(_strategy_class(strategy))
            bad = sorted(set(extra_strategy_params) - allowed)
            if bad:
                raise TypeError(f"unknown argument(s) {bad} for strategy {strategy!r}; plan fields: "
                                f"{sorted(_PLAN_KEYS)}; strategy parameters: {sorted(allowed)}")
            params.update(extra_strategy_params)

        # ---- features
        F = plan_kw.get("max_features", info.max_features)
        features, fparams = "all", {}
        if "features" in plan_kw:
            features = plan_kw["features"]
            reasons.append(("features", f"features={features!r} requested"))
            if features == "select":
                fparams = {"k": F or n_features, "method": "f_score"}
            elif features == "subspace" and F and n_features:
                params["feature_fraction"] = round(min(1.0, F / n_features), 6)
        elif F is None or n_features is None:
            reasons.append(("features", "no feature cap declared" if F is None
                            else "feature count unknown"))
        elif n_features <= F:
            reasons.append(("features", f"d={_fmt(n_features)} <= max_features={_fmt(F)}"))
        elif n_features <= 4 * F and strategy in ("full", "subsample", "bagging"):
            features = "subspace"
            frac = round(F / n_features, 6)
            n_bags = int(min(max(2 * math.ceil(n_features / F), 2), 16))
            if strategy != "bagging":
                reasons.append(("context", f"switched to bagging to carry feature subspaces "
                                           f"(was {strategy})"))
                strategy = "bagging"
                cap = budget if budget is not None else n_rows
                params = {"n_bags": n_bags, "max_rows": int(min(cap, n_rows or cap))}
            else:
                params["n_bags"] = max(int(params.get("n_bags", 2)), n_bags)
            params["feature_fraction"] = frac
            reasons.append(("features", f"max_features={_fmt(F)} < d={_fmt(n_features)} <= 4F: "
                                        f"each bag sees a random {frac:.3f} column subspace and the "
                                        "bags together see every column"))
        else:
            features = "select"
            fparams = {"k": int(F), "method": "f_score"}
            reasons.append(("features", f"d={_fmt(n_features)} > max_features={_fmt(F)}"
                            + (" and > 4F" if n_features > 4 * F else
                               f" with a {strategy} context") +
                            f": keep the {_fmt(F)} columns with the highest ANOVA-F / r^2 score"))
        fparams.update(dict(plan_kw.get("feature_params") or {}))

        # ---- classes
        G = plan_kw.get("max_classes", info.max_classes)
        classes, cparams = "native", {}
        if "classes" in plan_kw:
            classes = plan_kw["classes"]
            reasons.append(("classes", f"classes={classes!r} requested"))
            if classes == "ecoc":
                cparams = {"max_classes": G or 10, "code": "ecoc"}
        elif task == "classification" and n_classes is not None and G is not None and n_classes > G:
            classes = "ecoc"
            cparams = {"max_classes": int(G), "code": "ecoc"}
            reasons.append(("classes", f"K={n_classes} > max_classes={G}: error-correcting output "
                                       "codes over sub-problems of <= G classes"))
        elif task == "classification" and G is not None:
            reasons.append(("classes", f"K={n_classes if n_classes is not None else '?'} within "
                                       f"max_classes={G}"))
        cparams.update(dict(plan_kw.get("class_params") or {}))

        # ---- devices & precision
        accel = hw.kind
        if "devices" in plan_kw:
            devices = tuple(plan_kw["devices"]) if not isinstance(plan_kw["devices"], str) \
                else (plan_kw["devices"],)
            reasons.append(("devices", "devices requested"))
        elif not info.torch:
            devices = ("cpu",)
            reasons.append(("devices", f"{info.label} is not a torch model: runs on the CPU"))
        elif info.device is not None:
            devices = (info.device,)
            reasons.append(("devices", f"the model is configured for device {info.device!r}"))
        else:
            devices = hw.names
            if len(devices) > 1:
                reasons.append(("devices", f"{len(devices)} {accel} devices: queries are sharded, "
                                           "one model replica per device"))
            else:
                reasons.append(("devices", f"single {accel} device"))
        kind0 = _kind(devices[0])
        precision_check = bool(plan_kw.get("precision_check", False))
        if "precision" in plan_kw:
            precision = plan_kw["precision"]
            reasons.append(("precision", f"precision={precision!r} requested"))
        elif not info.torch:
            precision = "fp32"
            reasons.append(("precision", "no torch model: autocast does not apply"))
        elif kind0 == "cuda":
            bf16 = any(d.bf16 for d in hw.devices if d.name in devices)
            precision = "bf16" if bf16 else "fp16"
            reasons.append(("precision", "CUDA with native bf16 (sm80+): bf16 autocast halves "
                                         "activation memory with fp32 range" if bf16 else
                            "CUDA without bf16: fp16 autocast"))
        elif kind0 == "mps":
            precision = "fp16"
            reasons.append(("precision", "MPS: fp16 autocast"))
        else:
            precision = "fp32"
            reasons.append(("precision", "CPU: fp32 (low-precision CPU matmuls are rarely "
                                         "faster without AMX)"))

        if precision_check:
            reasons.append(("precision", "precision_check (experimental): the first query rows "
                                         f"are predicted in fp32 and in {precision} before the "
                                         "first prediction; fp32 is used when they disagree"
                            if precision != "fp32" else
                            "precision check requested: nothing to check in fp32; the "
                            "out-of-memory ladder will not lower the precision unchecked"))

        # ---- chunk size
        if "chunk_size" in plan_kw:
            chunk = plan_kw["chunk_size"]
            reasons.append(("chunk_size", f"chunk_size={chunk!r} requested"))
        elif info.torch:
            chunk = "probe"
            reasons.append(("chunk_size", "measured at fit time: peak memory of three small "
                                          "query chunks, linear or quadratic fit, largest chunk "
                                          "under safety x free memory (tabtune.scale.memory)"))
        else:
            chunk = NON_TORCH_CHUNK
            reasons.append(("chunk_size", f"no torch model to probe: fixed {_fmt(chunk)}-row "
                                          "chunks bound host memory"))

        # ---- context cache
        if "context_cache" in plan_kw:
            cache = bool(plan_kw["context_cache"])
            reasons.append(("context_cache", f"context_cache={cache} requested"))
        elif info.native_cache is None:
            cache = False
            reasons.append(("context_cache", f"{info.label} has no native context cache; the "
                                             "fitted (preprocessed) context is reused across chunks"))
        elif strategy in _SINGLE_CONTEXT:
            cache = True
            reasons.append(("context_cache", f"native cache ({info.native_cache}) built once at "
                                             "fit and reused by every chunk"))
        else:
            cache = False
            reasons.append(("context_cache", f"native cache available ({info.native_cache}) but "
                                             f"{strategy} keeps many contexts alive; caching each "
                                             "would multiply memory"))

        oom = plan_kw.get("oom", "backoff")
        if oom == "backoff":
            lower = "bf16/fp16 -> " if (info.torch and precision == "fp32") else ""
            reasons.append(("oom", f"on out-of-memory: halve chunk -> {lower}"
                                   f"{'CPU fallback' if kind0 != 'cpu' else 're-raise'}"))
        return cls(
            model=info.label, task=task, n_rows=n_rows, n_features=n_features,
            n_classes=n_classes, strategy=strategy, strategy_params=params,
            features=features, feature_params=fparams, classes=classes, class_params=cparams,
            chunk_size=chunk, precision=precision, precision_check=precision_check,
            devices=devices, context_cache=cache,
            oom=oom, safety=float(plan_kw.get("safety", 0.6)), random_state=seed,
            wrapper=plan_kw.get("wrapper"), limits=limits, reasons=tuple(reasons),
            hardware=hw.describe(),
        )

    # ------------------------------------------------------------ race
    @classmethod
    def _tuned(cls, model: Any, X: Any, task: str | None, hardware: Any, *, y: Any,
               n_classes: int | None, budget_s: float, metric: Any, race_rows: int,
               holdout_rows: int, overrides: dict[str, Any]) -> ScalePlan:
        """The rule-table plan with its context strategy chosen by a race."""
        from .hardware import Hardware
        from .race import race_strategies

        if y is None:
            raise ValueError("tune=True races strategies on labelled data: pass y=")
        if X is None or isinstance(X, tuple):
            raise ValueError("tune=True needs the training table X, not its shape")
        if budget_s <= 0:
            raise ValueError("budget_s must be positive")
        hw = hardware if hardware is not None else Hardware.detect()
        base = cls.auto(model, X, task, hw, y=y, n_classes=n_classes, **dict(overrides))
        plan_kw = {k: v for k, v in overrides.items() if k in _PLAN_KEYS}
        result = race_strategies(model, X, y, task=base.task, hardware=hw, plan=base,
                                 plan_kw=plan_kw, budget_s=budget_s, metric=metric,
                                 race_rows=race_rows, holdout_rows=holdout_rows,
                                 random_state=int(plan_kw.get("random_state", 0)))
        info = {"metric": result.metric, "greater_is_better": result.greater_is_better,
                "holdout_rows": result.holdout_rows, "seconds": round(result.seconds, 3),
                "budget_s": float(budget_s), "stopped_early": result.stopped_early,
                "winner": result.winner}
        if result.winner is None:
            reasons = base.reasons + (("context", "strategy race produced no complete run: "
                                                  "kept the rule-table choice"),)
            return base.replace(race=tuple(result.rows), race_info=info, reasons=reasons)
        strategy = result.winner
        budget = base.limits.get("row_budget")
        if strategy == "bagging" and budget and base.n_rows and base.n_rows <= 1.25 * budget:
            strategy = "subsample"
        extra = {k: v for k, v in overrides.items() if k not in _PLAN_KEYS}
        kw = {k: v for k, v in overrides.items() if k in _PLAN_KEYS}
        if strategy != base.strategy and extra:
            allowed = _ctor_params(_strategy_class(strategy)) if strategy != "full" else set()
            dropped = sorted(set(extra) - allowed)
            if dropped:
                logger.info("[Scale] race winner %s does not take %s; dropped", strategy,
                            dropped)
            extra = {k: v for k, v in extra.items() if k in allowed}
        tuned = cls.auto(model, X, task, hw, y=y, n_classes=n_classes, strategy=strategy,
                         **kw, **extra)
        reasons = tuple(r for r in tuned.reasons
                        if r != ("context", f"strategy={strategy!r} requested"))
        reasons = (("context", result.summary()),) + reasons
        if strategy != base.strategy:
            reasons += (("context", f"the rule table would have chosen {base.strategy!r}"),)
        return tuned.replace(race=tuple(result.rows), race_info=info, reasons=reasons)

    # ------------------------------------------------------------ forecasting
    @classmethod
    def for_forecast(cls, model: Any, data: Any = None, *, hardware: Any = None,
                     **overrides: Any):
        """Plan time series forecasting at scale (context trim, item batches, devices).

        A thin entry point to :meth:`tabtune.scale.forecast.ForecastPlan.auto`;
        see there for ``data`` and the overrides. Returns a
        :class:`~tabtune.scale.forecast.ForecastPlan` (it has its own
        :meth:`~tabtune.scale.forecast.ForecastPlan.explain`).
        """
        from .forecast import ForecastPlan

        return ForecastPlan.auto(model, data, hardware=hardware, **overrides)


def _kind(name: str) -> str:
    from .hardware import device_kind

    return device_kind(name)


def forward_rows(strategy: str, n_rows: int, budget: int, n_query: int) -> int:
    """Rows a strategy pushes through the model to predict ``n_query`` rows.

    Counts context rows plus query rows of every forward pass with the default
    parameters (:func:`_default_params`): one context for ``subsample``,
    ``n_bags`` contexts that each see every query for ``bagging``, one context
    per group of 32 queries for ``retrieval``. On CPU with TabICLv2 the wall
    time of the three follows this count within about 10%.
    """
    R = int(min(budget, n_rows))
    if strategy == "subsample":
        return R + n_query
    if strategy == "bagging":
        bags = int(min(max(math.ceil(n_rows / budget), 2), 16))
        return bags * (R + n_query)
    if strategy == "retrieval":
        groups = math.ceil(n_query / _RETRIEVAL_GROUP)
        context = int(min(R, _RETRIEVAL_GROUP * min(R, _RETRIEVAL_K)))
        return groups * context + n_query
    raise ValueError(f"no forward-row model for strategy {strategy!r}")


def _measured_rule(n_rows: int, budget: int, prefer: str,
                   n_query: int | None) -> tuple[str, list[str]]:
    """The ``rules='measured'`` context choice for ``n_rows > budget`` and its reasons.

    Fitted to paired CPU runs of TabICLv2 (``n_estimators=1``): 9 datasets at
    R = 1,000 and 2,048 with n / R of 10 and 20, and 4 datasets at R = 1,000
    with n / R from 1.25 to 50::

        prefer='speed'                      -> subsample (one forward pass)
        n <  2 R                            -> bagging (2 bags)
        n >= 2 R, prefer='accuracy'         -> retrieval
        n >= 2 R, prefer='balanced'         -> retrieval when its forward rows for
                                               n_query queries are <= 2x bagging's,
                                               else bagging (bagging when n_query
                                               is unknown)

    A single subsample is only chosen on request: two bags beat one in 4 of 4
    datasets even at n = 1.25 R. ``coreset`` and ``router`` are never chosen:
    in those runs they lost to retrieval or bagging in nearly every cell. The
    2 R threshold is weakly determined (see ``MEASURED_RETRIEVAL_RATIO``): on
    data without local structure retrieval never beats bagging, at any ratio.
    """
    ratio = n_rows / budget
    why: list[str] = []
    cost = ""
    if n_query:
        fr = {s: forward_rows(s, n_rows, budget, int(n_query))
              for s in ("subsample", "bagging", "retrieval")}
        cost = (f" Forward rows for {_fmt(int(n_query))} queries: subsample "
                f"{_fmt(fr['subsample'])}, bagging {_fmt(fr['bagging'])}, retrieval "
                f"{_fmt(fr['retrieval'])}.")
    if prefer == "speed":
        why.append(f"prefer='speed' (n/R = {ratio:.2f}): one stratified subsample of R rows, a "
                   "single forward pass; in the measured runs it was the least accurate of "
                   "the three choices." + cost)
        return "subsample", why
    if ratio < MEASURED_RETRIEVAL_RATIO:
        why.append(f"n/R = {ratio:.2f} < {MEASURED_RETRIEVAL_RATIO:g}: bagging stratified "
                   "subsamples (measured rule: two bags beat one subsample even at n = 1.25 R; "
                   "retrieval was not measured below 2 R)." + cost)
        return "bagging", why
    if prefer == "balanced":
        if not n_query:
            why.append(f"n/R = {ratio:.1f}, prefer='balanced' and no n_query given: bagging "
                       "(its cost does not grow with one context per 32 queries; pass "
                       "n_query= to compare the two)")
            return "bagging", why
        if fr["retrieval"] > BALANCED_COST_RATIO * fr["bagging"]:
            why.append(f"n/R = {ratio:.1f}, prefer='balanced': retrieval would cost "
                       f"{fr['retrieval'] / fr['bagging']:.1f}x bagging's forward rows "
                       f"(limit {BALANCED_COST_RATIO:g}x): bagging." + cost)
            return "bagging", why
    why.append(f"n/R = {ratio:.1f} >= {MEASURED_RETRIEVAL_RATIO:g}: per-query kNN contexts "
               "(measured rule: at equal forward rows retrieval beat bagging on 3 of 4 "
               "datasets from n/R = 4 on and never lost from n/R = 10 on; it conditions the "
               "model once per 32 queries, 10-30x the forward calls of one context; "
               "prefer='balanced' or 'speed' trades accuracy for cost)." + cost)
    return "retrieval", why


def _default_params(strategy: str, budget: int | None, ratio: float | None,
                    n_rows: int | None) -> dict[str, Any]:
    R = budget or n_rows or 10_000
    r = ratio or 1.0
    if strategy == "subsample":
        return {"n_bags": 1, "max_rows": int(R)}
    if strategy == "bagging":
        return {"n_bags": int(min(max(math.ceil(r), 2), 16)), "max_rows": int(R)}
    if strategy == "retrieval":
        return {"k": int(min(R, 1024)), "max_context": int(R)}
    if strategy == "router":
        return {"n_clusters": int(min(max(math.ceil(r), 2), 64)), "max_rows": int(R)}
    if strategy == "coreset":
        return {"size": int(R), "method": "kmeans"}
    if strategy == "temporal":
        return {"max_rows": int(R)}
    return {}
