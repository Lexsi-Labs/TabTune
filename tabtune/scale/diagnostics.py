"""Environment diagnostics: ``tabtune tabular doctor`` / :func:`tabtune.scale.doctor`.

:func:`doctor` collects everything a bug report about TabTune usually needs
(Python, platform, CPU/RAM, torch and accelerator status, attention backends,
optional extras and the Hugging Face cache) without any network access.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import platform
import sys
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["doctor", "print_doctor", "EXTRAS"]

#: extra name -> modules it provides (checked with ``find_spec``, never imported).
EXTRAS: dict[str, tuple[str, ...]] = {
    "hub": ("huggingface_hub",),
    "serving": ("onnx", "onnxruntime"),
    "explain": ("shapiq",),
    "survival": ("sksurv",),
}

_DIST_NAMES = {"sksurv": "scikit-survival"}


def _version(module: str) -> str | None:
    try:
        return importlib.metadata.version(_DIST_NAMES.get(module, module))
    except importlib.metadata.PackageNotFoundError:
        return None


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _ram_gb() -> tuple[float | None, float | None]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / 1024**3, vm.available / 1024**3
    except Exception:
        pass
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        avail = os.sysconf("SC_AVPHYS_PAGES")
        return pages * size / 1024**3, avail * size / 1024**3
    except (ValueError, OSError, AttributeError):
        return None, None


def _torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False}
    if not _installed("torch"):
        return info
    try:
        import torch
    except Exception as exc:  # pragma: no cover - broken install
        return {"installed": False, "error": str(exc)}
    info.update(installed=True, version=torch.__version__,
                cuda_available=bool(torch.cuda.is_available()),
                cuda_version=getattr(torch.version, "cuda", None),
                num_threads=torch.get_num_threads())
    mps = getattr(torch.backends, "mps", None)
    info["mps_available"] = bool(mps is not None and mps.is_available())
    devices = []
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            devices.append({"index": i, "name": props.name,
                            "memory_gb": round(props.total_memory / 1024**3, 2)})
    info["cuda_devices"] = devices
    backends: dict[str, Any] = {}
    cuda_backend = getattr(torch.backends, "cuda", None)
    if info["cuda_available"] and cuda_backend is not None:
        for flag in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled",
                     "cudnn_sdp_enabled"):
            fn = getattr(cuda_backend, flag, None)
            if callable(fn):
                try:
                    backends[flag.replace("_enabled", "")] = bool(fn())
                except Exception:  # pragma: no cover
                    backends[flag.replace("_enabled", "")] = None
    else:
        backends["math_sdp"] = True
    info["attention_backends"] = backends
    return info


def _hf_cache() -> str:
    try:
        from huggingface_hub import constants

        return str(constants.HF_HUB_CACHE)
    except Exception:
        home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache",
                                                      "huggingface"))
        return os.path.join(home, "hub")


def doctor() -> dict[str, Any]:
    """Collect an offline environment report.

    Returns:
        A JSON-serialisable dict with keys ``tabtune``, ``python``,
        ``platform``, ``cpu_count``, ``ram_total_gb``, ``ram_available_gb``,
        ``torch``, ``extras`` (extra -> {installed, modules}), ``hf_cache`` and
        ``known_issues`` (list of strings).
    """
    try:
        from .. import __version__ as tabtune_version
    except Exception:  # pragma: no cover
        tabtune_version = "unknown"
    total, avail = _ram_gb()
    torch_info = _torch_info()
    extras = {}
    for extra, modules in EXTRAS.items():
        status = {m: _version(m) if _installed(m) else None for m in modules}
        extras[extra] = {"installed": all(_installed(m) for m in modules), "modules": status}

    issues: list[str] = []
    if not torch_info.get("installed"):
        issues.append("torch is not installed: transformer models cannot run.")
    else:
        if torch_info.get("mps_available"):
            issues.append("MPS: contexts above ~10k rows can exceed unified memory; wrap the "
                          "model in tabtune.scale.ScaledModel (measured chunks, OOM backoff).")
        if not torch_info.get("cuda_available") and not torch_info.get("mps_available"):
            issues.append("No GPU detected: large-context ICL models run on CPU and may be slow; "
                          "see `tabtune tabular plan` for a scale plan, or prefer XRFM / "
                          "distilled students.")
    if total is not None and total < 8:
        issues.append(f"Only {total:.1f} GB RAM: large checkpoints may not load.")
    if sys.version_info >= (3, 14):
        issues.append("Python >= 3.14 is untested with several model backends.")

    report = {
        "tabtune": tabtune_version,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": None if total is None else round(total, 2),
        "ram_available_gb": None if avail is None else round(avail, 2),
        "torch": torch_info,
        "extras": extras,
        "hf_cache": _hf_cache(),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true", "True"),
        "known_issues": issues,
    }
    logger.debug("[Scale] doctor report collected")
    return report


def _plain_lines(report: dict[str, Any]) -> list[str]:
    t = report["torch"]
    lines = [
        f"TabTune     {report['tabtune']}",
        f"Python      {report['python']} ({report['platform']})",
        f"CPU / RAM   {report['cpu_count']} cores, {report['ram_total_gb']} GB total, "
        f"{report['ram_available_gb']} GB free",
        f"torch       {t.get('version', 'not installed')}  cuda={t.get('cuda_available')} "
        f"mps={t.get('mps_available')}",
        f"attention   {t.get('attention_backends', {})}",
        f"HF cache    {report['hf_cache']}",
        "extras:",
    ]
    for extra, status in report["extras"].items():
        mark = "ok " if status["installed"] else "-- "
        mods = ", ".join(f"{m}={v or 'missing'}" for m, v in status["modules"].items())
        lines.append(f"  {mark}{extra:<10} {mods}")
    lines.append("known issues:")
    lines.extend(f"  * {issue}" for issue in report["known_issues"] or ["none"])
    return lines


def print_doctor(report: dict[str, Any] | None = None, *, use_rich: bool = True) -> None:
    """Print :func:`doctor` output, as a rich table when ``rich`` is installed."""
    report = report or doctor()
    if use_rich:
        try:
            from rich.console import Console
            from rich.table import Table
        except ImportError:
            use_rich = False
    if not use_rich:
        print("\n".join(_plain_lines(report)))
        return
    console = Console()
    t = report["torch"]
    summary = Table(title="TabTune doctor", show_header=False)
    for key, value in (
        ("TabTune", report["tabtune"]),
        ("Python", f"{report['python']} ({report['platform']})"),
        ("CPU / RAM", f"{report['cpu_count']} cores, {report['ram_total_gb']} GB"),
        ("torch", f"{t.get('version', 'not installed')} cuda={t.get('cuda_available')} "
                  f"mps={t.get('mps_available')}"),
        ("attention", str(t.get("attention_backends", {}))),
        ("HF cache", report["hf_cache"]),
    ):
        summary.add_row(key, str(value))
    console.print(summary)
    extras = Table(title="Optional extras")
    extras.add_column("extra")
    extras.add_column("status")
    extras.add_column("modules")
    for extra, status in report["extras"].items():
        extras.add_row(extra, "ok" if status["installed"] else "missing",
                       ", ".join(f"{m}={v or '-'}" for m, v in status["modules"].items()))
    console.print(extras)
    for issue in report["known_issues"]:
        console.print(f"[yellow]* {issue}[/yellow]")
