"""Third-party tabular model plugins.

A plugin is a :class:`PluginSpec` pairing a registry :class:`ModelSpec`
(capability envelope, licence ...) with an adapter class implementing
:class:`~tabtune.adapters.TabularAdapter`. Plugins are registered in code or
advertised through the ``tabtune.models`` entry-point group::

    # pyproject.toml of a third-party package
    [project.entry-points."tabtune.models"]
    mymodel = "my_pkg.tabtune_plugin:PLUGIN"

The entry point may resolve to a ``PluginSpec``, a list of them, or a
zero-argument callable returning either. Discovery is lazy: it runs on the
first :func:`create` / :func:`list_plugins` call, never on import.
"""

from __future__ import annotations

import importlib
import logging
import threading
from dataclasses import dataclass
from typing import Any

from ..registry.spec import ModelSpec

__all__ = ["PluginSpec", "register_plugin", "unregister_plugin", "load_plugins",
           "list_plugins", "get_plugin", "create", "ENTRY_POINT_GROUP"]

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "tabtune.models"
_PLUGINS: dict[str, PluginSpec] = {}
_LOADED = False
_LOCK = threading.RLock()


@dataclass(frozen=True)
class PluginSpec:
    """A tabular model contributed outside TabTune's built-in dispatch.

    Attributes:
        spec: Registry metadata; registered with
            :func:`tabtune.registry.register_model` so licence and envelope
            checks work for the plugin like for built-in models.
        adapter: ``"package.module:Class"`` or the class itself. The class is
            instantiated as ``Class(task_type=..., **model_params)`` and must
            implement the :class:`TabularAdapter` protocol.
        dependency_extra: pip extra that provides the adapter's dependencies,
            used in the error message when the import fails.
    """

    spec: ModelSpec
    adapter: Any
    dependency_extra: str | None = None

    @property
    def name(self) -> str:
        return self.spec.name


def register_plugin(plugin: PluginSpec, *, overwrite: bool = False) -> PluginSpec:
    """Register ``plugin`` (and its ``ModelSpec``) under ``plugin.spec.name``."""
    from ..registry import register_model

    if not isinstance(plugin, PluginSpec):
        raise TypeError(f"expected PluginSpec, got {type(plugin).__name__}")
    with _LOCK:
        if plugin.name in _PLUGINS and not overwrite:
            raise ValueError(f"plugin {plugin.name!r} is already registered")
        register_model(plugin.spec, overwrite=overwrite or plugin.name in _PLUGINS)
        _PLUGINS[plugin.name] = plugin
        for alias in plugin.spec.aliases:
            _PLUGINS.setdefault(alias, plugin)
    return plugin


def unregister_plugin(name: str) -> None:
    """Remove a plugin registration (the registry entry is left in place)."""
    with _LOCK:
        plugin = _PLUGINS.pop(name, None)
        if plugin is not None:
            for key in [k for k, v in _PLUGINS.items() if v is plugin]:
                _PLUGINS.pop(key, None)


def _entry_points():
    from importlib.metadata import entry_points

    try:
        return list(entry_points(group=ENTRY_POINT_GROUP))
    except TypeError:  # pragma: no cover - Python < 3.10 API
        return list(entry_points().get(ENTRY_POINT_GROUP, []))


def load_plugins(*, force: bool = False) -> list[str]:
    """Discover ``tabtune.models`` entry points; returns newly registered names.

    Broken entry points are logged and skipped so one faulty package cannot
    break TabTune.
    """
    global _LOADED
    with _LOCK:
        if _LOADED and not force:
            return []
        _LOADED = True
        added: list[str] = []
        for ep in _entry_points():
            try:
                obj = ep.load()
                if callable(obj) and not isinstance(obj, PluginSpec):
                    obj = obj()
                items = obj if isinstance(obj, (list, tuple)) else [obj]
                for item in items:
                    if item.name not in _PLUGINS:
                        register_plugin(item)
                        added.append(item.name)
            except Exception as exc:
                logger.warning("[Adapters] could not load tabtune plugin %r: %s", ep.name, exc)
        return added


def list_plugins() -> list[str]:
    """Names of registered plugins (primary names only)."""
    load_plugins()
    return sorted({p.name for p in _PLUGINS.values()})


def get_plugin(name: str) -> PluginSpec | None:
    load_plugins()
    return _PLUGINS.get(name)


def _resolve_adapter_class(plugin: PluginSpec):
    target = plugin.adapter
    if isinstance(target, type):
        return target
    module_path, _, attribute = str(target).partition(":")
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        hint = (f" Install it with: pip install 'tabtune[{plugin.dependency_extra}]'"
                if plugin.dependency_extra else "")
        raise ImportError(f"plugin {plugin.name!r} is not available: {exc}.{hint}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ImportError(f"plugin {plugin.name!r}: {module_path} has no {attribute!r}") from exc


def create(model: Any, task_type: str = "classification", **pipeline_kwargs):
    """Build an (unfitted) adapter for ``model``.

    * a registered plugin name → the plugin's adapter class;
    * any other string → ``ContextView(TabularPipeline(model, task_type, **kw))``,
      fitted by the first ``fit_context`` call;
    * an estimator / adapter / pipeline → :func:`as_adapter`.
    """
    if isinstance(model, str):
        plugin = get_plugin(model)
        if plugin is not None:
            cls = _resolve_adapter_class(plugin)
            params = dict(pipeline_kwargs.pop("model_params", None) or {})
            return cls(task_type=task_type, **params)
        from ..TabularPipeline.pipeline import TabularPipeline
        from .context_view import ContextView

        view_kwargs = {k: pipeline_kwargs.pop(k) for k in ("mode", "pipeline_factory", "verify")
                       if k in pipeline_kwargs}
        pipe = TabularPipeline(model, task_type=task_type, **pipeline_kwargs)
        return ContextView(pipe, **view_kwargs)
    from .estimator import as_adapter

    return as_adapter(model, task_type=task_type)
