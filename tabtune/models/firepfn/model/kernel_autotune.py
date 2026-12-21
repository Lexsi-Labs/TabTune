# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Shipped Triton launch configurations instead of autotuning at runtime.

The vendored kernels (firepfn/_vendor) were decorated with ``@triton.autotune``: on the first
call with a new key, Triton benchmarks every candidate configuration (num_warps, num_stages,
block sizes, ...) and keeps the fastest. Triton does not keep these results across processes,
so every fresh process paid several seconds (up to ~30 s with a cold compile cache) before the
first prediction, although the choice only depends on the GPU, the kernel and its key -- for a
given model, a handful of keys.

``autotune`` takes the same arguments as ``triton.autotune`` and returns an Autotuner that looks
the key up, in this order:

1. the table shipped for the current GPU architecture,
   ``firepfn/model/kernel_configs/<sm_XY>.json``;
2. the machine's own table, ``$HF_HOME/tabtune/firepfn/kernel_configs/<sm_XY>.json``
   (TabTune: upstream used ``~/.cache/firepfn``; ``FIREPFN_KERNEL_CACHE`` still overrides it),
   which holds what earlier processes on this machine autotuned;
3. Triton's usual autotuning. The result is used for the rest of the process and added to the
   machine's table, so a GPU without a shipped table autotunes each key once per machine, not
   once per process.

The machine's table has the format of the shipped ones: to ship it for an architecture, copy it
to ``firepfn/model/kernel_configs/`` (or, for a complete table, run the ``tune`` sweep below).

Only configurations that are among the kernel's own candidates are taken from a table, so a table
can make a kernel slower on another GPU of the same architecture but never invalid. Stale entries
(after a kernel's candidates changed) are ignored and autotuned again.

Environment:

* ``FIREPFN_AUTOTUNE=table`` (default) as above; ``runtime`` ignores both tables and stores
  nothing (upstream behaviour); ``strict`` uses only the shipped table and raises
  ``KernelConfigMissing`` on a miss (for tests and CI).
* ``FIREPFN_KERNEL_CACHE=<dir>`` moves the machine's table; ``off`` (or ``0``) disables it.
* ``FIREPFN_AUTOTUNE_RECORD=<path.json>`` writes every configuration used in this process
  (table hits and autotuned misses) to <path> at exit, merged with what is there already.

Commands (``python -m firepfn.model.kernel_autotune ...``):

* ``tune``  runs a sweep of context sizes, each in a fresh process with recording on and the
  tables ignored, and updates the shipped table of the current GPU;
* ``check`` runs the same sweep against the shipped table alone and lists every key it misses
  (exit code 1 if any), i.e. what a fresh process on this GPU would autotune.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import warnings
from pathlib import Path

from triton.runtime.autotuner import Autotuner, Config
from triton.runtime.jit import JITFunction

TABLE_DIR = Path(__file__).with_name("kernel_configs")
_lock = threading.Lock()
_tables: dict[tuple[str, str], dict] = {}   # (source, arch) -> {kernel: {key: config}}
_recorded: dict[str, dict] = {}             # kernel -> {key: config}
_stats = {"hits": 0, "cache_hits": 0, "misses": 0}
_missed: list[tuple[str, str]] = []         # (kernel, key) autotuned in this process
_warned: set[str] = set()


class KernelConfigMissing(RuntimeError):
    """FIREPFN_AUTOTUNE=strict: a kernel key is not in the shipped table."""


class FirePFNKernelConfigWarning(UserWarning):
    """No launch configurations are shipped for this GPU architecture."""


def _arch() -> str:
    import torch
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def user_cache_dir() -> Path | None:
    """Directory of the machine's tables, or None when disabled (FIREPFN_KERNEL_CACHE=off)."""
    value = os.environ.get("FIREPFN_KERNEL_CACHE")
    if value is not None and value.strip().lower() in ("", "0", "off", "false", "no", "none"):
        return None
    if value:
        return Path(value).expanduser()
    # TabTune: keep the table under the Hugging Face cache (honours $HF_HOME / $XDG_CACHE_HOME)
    # next to the downloaded weights, instead of upstream's ~/.cache/firepfn.
    try:
        from huggingface_hub import constants as _hf_constants
        base = Path(_hf_constants.HF_HOME)
    except Exception:  # pragma: no cover - huggingface_hub is a TabTune dependency
        import tempfile
        base = Path(tempfile.gettempdir())
    return base / "tabtune" / "firepfn" / "kernel_configs"


def _read_kernels(path: Path) -> dict:
    try:
        return json.loads(path.read_text())["kernels"]
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError) as e:    # a damaged cache must not stop a fit
        warnings.warn(f"ignoring unreadable kernel configuration table {path}: {e}",
                      FirePFNKernelConfigWarning, stacklevel=3)
        return {}


def _read_covered(path: Path) -> list[str]:
    try:
        return list(json.loads(path.read_text()).get("warmup_covered", []))
    except (OSError, ValueError, AttributeError):
        return []


def warmup_signature(**settings) -> str:
    """What a warm-up ladder covers: the settings that shape the kernel keys, and the software
    that defines the kernels and their candidates."""
    import triton
    from ..__about__ import __version__
    env = {k: os.environ.get(k) for k in ("FIREPFN_MEMBER_BATCH_ROWS", "FIREPFN_MEMBER_BATCH",
                                          "FIREPFN_STREAM_CTX_ROWS", "FIREPFN_QUERY_CHUNK_ROWS",
                                          "FIREPFN_FLA_NB_BUCKET")}
    return json.dumps({"firepfn": __version__, "triton": triton.__version__,
                       **settings, "env": env}, sort_keys=True)


def warmup_covered(signature: str) -> bool:
    """Whether a warm-up ladder with this signature already ran on this machine (and every key it
    autotuned is in the machine's table)."""
    d = user_cache_dir()
    return _MODE == "table" and d is not None and signature in _read_covered(d / f"{_arch()}.json")


def mark_warmup_covered(signature: str) -> None:
    d = user_cache_dir()
    if _MODE != "table" or d is None:
        return
    try:
        _write_table(d / f"{_arch()}.json", {}, covered=(signature,))
    except OSError as e:
        warnings.warn(f"could not update the kernel configuration table in {d}: {e}",
                      FirePFNKernelConfigWarning, stacklevel=2)


def _table(arch: str) -> dict:
    """The shipped table of `arch` ({} and a one-time warning when there is none)."""
    with _lock:
        if ("shipped", arch) not in _tables:
            path = TABLE_DIR / f"{arch}.json"
            _tables["shipped", arch] = _read_kernels(path)
            if not path.exists() and arch not in _warned:
                _warned.add(arch)
                _warn_no_table(arch)
        return _tables["shipped", arch]


def _user_table(arch: str) -> dict:
    with _lock:
        if ("user", arch) not in _tables:
            d = user_cache_dir()
            _tables["user", arch] = _read_kernels(d / f"{arch}.json") if d else {}
        return _tables["user", arch]


def _warn_no_table(arch: str) -> None:
    import torch
    d = user_cache_dir()
    where = (f"autotunes each kernel key once on this machine and keeps the result in {d}"
             if d else "autotunes the kernels in every process (FIREPFN_KERNEL_CACHE is off)")
    warnings.warn(
        f"FirePFN ships no Triton launch configurations for {torch.cuda.get_device_name()} "
        f"({arch}): the first fit {where}. To ship a table for this GPU, run "
        f"`python -m firepfn.model.kernel_autotune tune` and contribute "
        f"firepfn/model/kernel_configs/{arch}.json.",
        FirePFNKernelConfigWarning, stacklevel=4)


def _config_dict(cfg: Config) -> dict:
    d = {k: v for k, v in cfg.all_kwargs().items() if k != "ir_override"}
    return json.loads(json.dumps(d))     # plain JSON types


def _kernel_id(fn) -> str:
    while not isinstance(fn, JITFunction):
        fn = fn.fn
    return f"{fn.fn.__module__}.{fn.fn.__qualname__}"


def _write_table(path: Path, entries: dict[str, dict], covered: tuple[str, ...] = ()) -> None:
    """Merge {kernel: {key: config}} (and `covered` warm-up signatures) into the table at `path`
    (atomic replace; file lock where available, so processes sharing a cache directory do not
    lose each other's entries)."""
    import torch
    import triton
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:                   # no fcntl (Windows): last writer wins
            pass
        kernels = _read_kernels(path)
        for kernel, keys in entries.items():
            kernels.setdefault(kernel, {}).update(keys)
        data = {"arch": _arch(), "device": torch.cuda.get_device_name(),
                "triton": triton.__version__,
                "kernels": {k: dict(sorted(v.items())) for k, v in sorted(kernels.items())}}
        warmed = sorted(set(_read_covered(path)) | set(covered))
        if warmed:
            data["warmup_covered"] = warmed
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        tmp.replace(path)


def _store_user(kernel: str, key: str, config: dict) -> None:
    """Add an autotuned configuration to the machine's table (best effort)."""
    d = user_cache_dir()
    if d is None:
        return
    arch = _arch()
    try:
        _write_table(d / f"{arch}.json", {kernel: {key: config}})
    except OSError as e:
        warnings.warn(f"could not store the autotuned configuration in {d}: {e}",
                      FirePFNKernelConfigWarning, stacklevel=3)
        return
    with _lock:
        _tables.setdefault(("user", arch), {}).setdefault(kernel, {})[key] = config


class TableAutotuner(Autotuner):
    def run(self, *args, **kwargs):
        if len(self.configs) > 1:
            all_args = {**dict(zip(self.arg_names, args)), **kwargs}
            _args = {k: v for k, v in all_args.items() if k in self.arg_names}
            key = [_args[k] for k in self.keys if k in _args]
            key += [str(a.dtype) for a in _args.values() if hasattr(a, "dtype")]
            key = tuple(key)              # exactly as Autotuner.run computes it
            missed = False
            if key not in self.cache:
                cfg, source = self._lookup(key)
                if cfg is not None:
                    self.cache[key] = cfg
                    _stats["hits" if source == "shipped" else "cache_hits"] += 1
                else:
                    if _MODE == "strict":
                        raise KernelConfigMissing(
                            f"{_kernel_id(self.fn)} {key!r} is not in the shipped table "
                            f"for {_arch()} (FIREPFN_AUTOTUNE=strict)")
                    missed = True
                    _stats["misses"] += 1
            out = super().run(*args, **kwargs)
            if key in self.cache and (missed or _RECORD):
                entry = (_kernel_id(self.fn), repr(key))
                config = _config_dict(self.cache[key])
                if missed:
                    _missed.append(entry)
                    if _MODE == "table":
                        _store_user(*entry, config)
                if _RECORD:
                    with _lock:
                        _recorded.setdefault(entry[0], {})[entry[1]] = config
            return out
        return super().run(*args, **kwargs)

    def _lookup(self, key) -> tuple[Config | None, str | None]:
        if _MODE == "runtime":
            return None, None
        arch, kernel = _arch(), _kernel_id(self.fn)
        sources = [("shipped", _table(arch))]
        if _MODE == "table":
            sources.append(("user", _user_table(arch)))
        for source, table in sources:
            entry = table.get(kernel, {}).get(repr(key))
            if entry is None:
                continue
            for cfg in self.configs:          # only the kernel's own candidates
                if _config_dict(cfg) == entry:
                    return cfg, source
        return None, None


def autotune(configs, key, prune_configs_by=None, reset_to_zero=None, restore_value=None,
             pre_hook=None, post_hook=None, warmup=None, rep=None, use_cuda_graph=False,
             do_bench=None, cache_results=False):
    """Drop-in for ``triton.autotune`` (same signature, Triton 3.x)."""
    def decorator(fn):
        return TableAutotuner(fn, fn.arg_names, configs, key, reset_to_zero, restore_value,
                              pre_hook=pre_hook, post_hook=post_hook,
                              prune_configs_by=prune_configs_by, warmup=warmup, rep=rep,
                              use_cuda_graph=use_cuda_graph, do_bench=do_bench,
                              cache_results=cache_results)
    return decorator


def stats() -> dict:
    """This process so far: shipped-table hits, machine-table hits (``cache_hits``), misses
    (autotuned keys) and the missed ``(kernel, key)`` pairs."""
    return {**_stats, "missed": [list(m) for m in _missed]}


# ---------------------------------------------------------------------------------------------- #
#  Recording, the tuning sweep and the coverage check
# ---------------------------------------------------------------------------------------------- #

_MODE = os.environ.get("FIREPFN_AUTOTUNE", "table").strip().lower()
if _MODE not in ("table", "runtime", "strict"):
    raise ValueError(f"FIREPFN_AUTOTUNE must be table, runtime or strict, got {_MODE!r}")
_RECORD = os.environ.get("FIREPFN_AUTOTUNE_RECORD")


def _write_record():
    if _recorded:
        _write_table(Path(_RECORD), _recorded)


if _RECORD:
    atexit.register(_write_record)


# Doubling row counts: fla's norm kernels key on NB = cdiv(rows, 2048), bucketed to powers of two
# (fla_autotune.py), so each doubling reaches the next bucket.
SWEEP_ROWS = (64, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
SWEEP_FEATURES = (4, 32, 200)
SWEEP_CLASSES = (2, 7)
_STATS_MARK = "FIREPFN_KERNEL_STATS "


def _run_shape(n_rows, n_features, n_classes, env):
    """One fit + predict in a fresh process with `env`; -> its stats()."""
    import subprocess
    import sys
    code = (
        "import json\n"
        "import numpy as np\n"
        "from tabtune.models.firepfn import FirePFNClassifier\n"
        "from tabtune.models.firepfn.model import kernel_autotune\n"
        f"rng = np.random.default_rng(0); n = {n_rows}\n"
        f"X = rng.normal(size=(n + 256, {n_features})).astype('float32')\n"
        f"y = rng.integers(0, {n_classes}, n + 256)\n"
        "FirePFNClassifier().fit(X[:n], y[:n]).predict_proba(X[n:])\n"
        f"print({_STATS_MARK!r} + json.dumps(kernel_autotune.stats()))\n")
    out = subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, **env},
                         stdout=subprocess.PIPE, text=True).stdout
    line = next(ln for ln in out.splitlines() if ln.startswith(_STATS_MARK))
    return json.loads(line[len(_STATS_MARK):])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Tune the vendored kernels for this GPU, or check "
                                             "the shipped table's coverage.")
    ap.add_argument("cmd", choices=["tune", "check"])
    ap.add_argument("--rows", type=int, nargs="+", default=list(SWEEP_ROWS))
    ap.add_argument("--features", type=int, nargs="+", default=list(SWEEP_FEATURES))
    ap.add_argument("--classes", type=int, nargs="+", default=list(SWEEP_CLASSES))
    ap.add_argument("--output", type=Path, default=None,
                    help="tune: table to update (default: the shipped table of this GPU)")
    args = ap.parse_args(argv)
    path = args.output or TABLE_DIR / f"{_arch()}.json"
    shapes = [(n, d, k) for n in args.rows for d in args.features for k in args.classes]

    if args.cmd == "tune":
        env = {"FIREPFN_AUTOTUNE": "runtime", "FIREPFN_AUTOTUNE_RECORD": str(path)}
        for n, d, k in shapes:
            print(f"tuning: {n} rows, {d} features, {k} classes", flush=True)
            _run_shape(n, d, k, env)
        data = json.loads(path.read_text())
        print(f"{path}: {sum(len(v) for v in data['kernels'].values())} keys, "
              f"{len(data['kernels'])} kernels")
        return 0

    # check: the shipped table alone (machine table off), each shape in a fresh process
    env = {"FIREPFN_AUTOTUNE": "table", "FIREPFN_KERNEL_CACHE": "off"}
    missing: dict[tuple[str, str], list] = {}
    for n, d, k in shapes:
        s = _run_shape(n, d, k, env)
        print(f"check: {n} rows, {d} features, {k} classes: {s['hits']} hits, "
              f"{s['misses']} misses", flush=True)
        for kernel, key in s["missed"]:
            missing.setdefault((kernel, key), []).append((n, d, k))
    table = TABLE_DIR / f"{_arch()}.json"
    if not missing:
        print(f"{table}: complete for {len(shapes)} shapes.")
        return 0
    print(f"{table}: {len(missing)} keys missing (autotuned in every fresh process):")
    for (kernel, key), where in sorted(missing.items()):
        print(f"  {kernel} {key}  (first at {where[0][0]} rows, {where[0][1]} features, "
              f"{where[0][2]} classes)")
    print("Run `python -m firepfn.model.kernel_autotune tune` to add them.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
