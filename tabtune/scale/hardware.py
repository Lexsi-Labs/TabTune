"""Devices the Scale Engine can plan for, and how to put a model on one.

:class:`Hardware` is an immutable snapshot (so a :class:`~tabtune.scale.ScalePlan`
built from it is deterministic); :meth:`Hardware.detect` reads the live machine
and :meth:`Hardware.cpu` builds an emulated multi-device CPU host for tests.

:func:`move_to_device` is the one place that knows how to relocate a fitted
TabTune model (pipeline, adapter, strategy or sklearn-style estimator holding
torch modules, tensors and KV caches) to another device.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["DeviceInfo", "Hardware", "available_memory", "move_to_device", "torch_device_name",
           "device_kind"]


@dataclass(frozen=True)
class DeviceInfo:
    """One compute device.

    Attributes:
        name: ``'cuda:0'``, ``'mps'`` or ``'cpu'`` (``'cpu:N'`` for emulated
            CPU devices; they all map to torch's ``'cpu'``).
        kind: ``'cuda'``, ``'mps'`` or ``'cpu'``.
        total_memory: Device memory in bytes (system RAM for CPU), if known.
        bf16: The device runs bfloat16 matmuls natively.
        label: Human-readable name (GPU model).
    """

    name: str
    kind: str
    total_memory: int | None = None
    bf16: bool = False
    label: str = ""


def device_kind(name: str) -> str:
    """``'cuda'`` / ``'mps'`` / ``'cpu'`` for a device name."""
    name = str(name)
    for kind in ("cuda", "mps", "xpu"):
        if name.startswith(kind):
            return kind
    return "cpu"


def torch_device_name(name: str) -> str:
    """The torch device string for ``name`` (emulated ``'cpu:N'`` -> ``'cpu'``)."""
    return "cpu" if device_kind(name) == "cpu" else str(name)


def _ram_bytes() -> tuple[int | None, int | None]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:  # pragma: no cover - psutil is a core dependency
        return None, None


def _torch():
    """``torch`` if installed (imported on demand), else ``None``."""
    if "torch" in sys.modules:
        return sys.modules["torch"]
    if importlib.util.find_spec("torch") is None:  # pragma: no cover
        return None
    import torch

    return torch


@dataclass(frozen=True)
class Hardware:
    """Snapshot of the devices available for prediction.

    Attributes:
        devices: Compute devices, fastest kind first (all CUDA GPUs, else MPS,
            else CPU).
        cpu_count: Logical CPU cores.
        ram_total: System memory in bytes.
    """

    devices: tuple[DeviceInfo, ...]
    cpu_count: int = 1
    ram_total: int | None = None

    @classmethod
    def detect(cls) -> Hardware:
        """Inspect the live machine (honours ``CUDA_VISIBLE_DEVICES``)."""
        total, _ = _ram_bytes()
        cpu = DeviceInfo("cpu", "cpu", total, bf16=False, label="cpu")
        devices: list[DeviceInfo] = []
        torch = _torch()
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(i)
                        devices.append(DeviceInfo(
                            f"cuda:{i}", "cuda", int(props.total_memory),
                            bf16=props.major >= 8, label=str(props.name)))
                elif getattr(torch.backends, "mps", None) is not None and \
                        torch.backends.mps.is_available():
                    devices.append(DeviceInfo("mps", "mps", total, bf16=False, label="mps"))
            except Exception as exc:  # pragma: no cover - broken driver
                logger.warning("[Scale] accelerator detection failed (%s); planning for CPU", exc)
                devices = []
        if not devices:
            devices = [cpu]
        return cls(tuple(devices), os.cpu_count() or 1, total)

    @classmethod
    def cpu(cls, n_devices: int = 1, memory_gb: float | None = None) -> Hardware:
        """A CPU-only host, optionally emulating ``n_devices`` devices.

        Emulated devices are named ``cpu:0 .. cpu:{n-1}``; each gets its own
        model replica and worker thread, which exercises the sharded
        multi-device path without accelerators.
        """
        if n_devices < 1:
            raise ValueError("n_devices must be >= 1")
        total = int(memory_gb * 1024**3) if memory_gb is not None else _ram_bytes()[0]
        if n_devices == 1:
            devs = (DeviceInfo("cpu", "cpu", total, False, "cpu"),)
        else:
            devs = tuple(DeviceInfo(f"cpu:{i}", "cpu", total, False, "cpu (emulated)")
                         for i in range(n_devices))
        return cls(devs, os.cpu_count() or 1, total)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.devices)

    @property
    def kind(self) -> str:
        return self.devices[0].kind

    def describe(self) -> str:
        parts = []
        for d in self.devices:
            mem = f", {d.total_memory / 1024**3:.1f} GiB" if d.total_memory else ""
            parts.append(f"{d.name} ({d.label or d.kind}{mem}{', bf16' if d.bf16 else ''})")
        return f"{len(self.devices)} device(s): " + "; ".join(parts) + f"; {self.cpu_count} CPU cores"


def available_memory(device: str) -> int | None:
    """Free memory in bytes on ``device`` right now (``None`` if unknown)."""
    kind = device_kind(device)
    if kind == "cuda":
        torch = _torch()
        try:
            free, _ = torch.cuda.mem_get_info(torch.device(device))
            return int(free)
        except Exception:  # pragma: no cover - no CUDA here
            return None
    if kind == "mps":  # unified memory: bounded by what macOS recommends
        torch = _torch()
        try:
            return int(torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory())
        except Exception:  # pragma: no cover
            return _ram_bytes()[1]
    return _ram_bytes()[1]


# ------------------------------------------------------------------ moving models
_DEVICE_ATTRS = ("device", "device_", "_device")
_MAX_DEPTH = 6


def move_to_device(obj: Any, device: str) -> Any:
    """Move a fitted model and everything it holds to ``device`` (in place).

    Objects with their own ``to(device)`` (``torch.nn.Module``, KV-cache
    containers) are moved with it; ``device`` / ``device_`` attributes are
    rewritten so later forwards allocate on the new device; pipelines,
    adapters, strategies and estimators are walked recursively (dicts, lists
    and tuples included). Arrays, frames and the registry are never touched.

    Returns ``obj`` (or the moved object for immutable tensors).
    """
    torch = sys.modules.get("torch")
    target = torch_device_name(device)
    seen: set[int] = set()

    def visit(value: Any, depth: int) -> Any:
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return value
        if id(value) in seen or depth > _MAX_DEPTH:
            return value
        seen.add(id(value))
        if torch is not None:
            if isinstance(value, torch.Tensor):
                return value.to(target)
            if isinstance(value, torch.nn.Module):
                return value.to(target)
            if isinstance(value, torch.device):
                return torch.device(target)
        mod = type(value).__module__ or ""
        if mod.startswith(("numpy", "pandas", "pyarrow", "scipy", "sklearn.utils")):
            return value
        if isinstance(value, dict):
            for k in list(value):
                value[k] = visit(value[k], depth + 1)
            return value
        if isinstance(value, list):
            for i, v in enumerate(value):
                value[i] = visit(v, depth + 1)
            return value
        if isinstance(value, tuple):
            moved = tuple(visit(v, depth + 1) for v in value)
            try:
                return type(value)(*moved) if hasattr(value, "_fields") else type(value)(moved)
            except TypeError:
                return value
        if mod.startswith("tabtune") and callable(getattr(value, "to", None)) \
                and _is_cache_like(value):
            try:
                return value.to(target)
            except Exception:  # pragma: no cover - best effort
                return value
        attrs = getattr(value, "__dict__", None)
        if not isinstance(attrs, dict):
            return value
        if not mod.startswith(("tabtune", "__main__", "sklearn")) and not _looks_like_model(value):
            return value
        for name in list(attrs):
            current = attrs[name]
            if name in _DEVICE_ATTRS and (isinstance(current, str) or (
                    torch is not None and isinstance(current, torch.device))):
                attrs[name] = target if isinstance(current, str) else torch.device(target)
                continue
            if name.startswith("__"):
                continue
            new = visit(current, depth + 1)
            if new is not current:
                try:
                    attrs[name] = new
                except Exception:  # pragma: no cover - read-only slot
                    pass
        return value

    result = visit(obj, 0)
    logger.debug("[Scale] moved %s to %s", type(obj).__name__, target)
    return result


def _is_cache_like(value: Any) -> bool:
    name = type(value).__name__.lower()
    return "cache" in name


def _looks_like_model(value: Any) -> bool:
    """Third-party estimators that carry torch state (``model_`` / ``device``)."""
    attrs = getattr(value, "__dict__", {})
    return any(k in attrs for k in ("model_", "model", "device", "device_", "estimator_"))
