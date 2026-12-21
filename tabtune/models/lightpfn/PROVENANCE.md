# LightPFN provenance

## Code

- Source: https://github.com/GioOtto/LightPFN
- Commit: `81692e4043ed2138cc5234c7b057991f7131933c` (2026-12-14, "LightPFN 2.0.2: very wide tables on CUDA, PyTorch fallbacks, out-of-memory in prediction")
- Release: `lightpfn` 2.0.2 on PyPI. Every file in the 2.0.2 wheel is byte-identical to the
  same file at this commit, so the tree matches both the wheel and the commit.
- Licence: Apache-2.0 (`LICENSE`, `NOTICE` copied from the repository root).
- Size: 15 files, about 14.5k lines, 0.76 MB, under `_lightpfn/`.

## What was copied

Copied from `lightpfn/` at the commit: `__init__.py`, `checkpoint.py`, `device.py`, `multiclass.py`,
`precision.py`, `pretrained.json`, `regressor.py`, `sklearn.py`, `views.py`, and `model/__init__.py`,
`model/_triton_ops.py`, `model/catstats.py`, `model/layers.py`, `model/lightpfn.py`,
`model/regression.py`.

Left out:

- `vulkan/`, the optional Vulkan inference backend. It is never reached unless
  `device="vulkan"` is set, and that now raises a clear error.
- `_warmup.py`, a Triton warm-up helper.
- `train.py`, `train_stability.py`, `prior/`, `eval/` and `model_v2/`, which are training, prior and
  evaluation code. These are also absent from the PyPI wheel.

## Edits

Every file:

- Absolute `lightpfn.` / `lightpfn.model.` imports were rewritten to relative imports.
- No other changes, except for the files listed below.

Specific files:

| file | change |
|---|---|
| `__init__.py` | Docstring notes the vendoring; the `_warmup` export was removed. |
| `device.py` | `"auto"` resolves to `cuda` or `cpu` and never probes Vulkan. An explicit `"vulkan"` raises `ValueError`. |
| `checkpoint.py` | `pretrained_spec()` reads `pretrained.json` through `files(__package__)` instead of `files("lightpfn")`. |
| `pretrained.json` | HF revision updated from `9bada83…` to `3801e7d082e7c48353f2ae3a5a05ac466dace4ae`. The weight files are identical at both revisions (see below). |
| `model/_triton_ops.py` | Triton is imported on first use (`_load_triton()`, CUDA only) instead of at import time. The kernel definitions moved verbatim into `_define_kernels()`. On CPU, the PyTorch fallbacks run exactly as upstream does when Triton is missing. |

The two `from .vulkan import VulkanLightPFN` lines in `sklearn.py` and `regressor.py` sit inside
`kind == "vulkan"` branches that `device.py` makes unreachable.

## Weights

- Hugging Face `ueuegio/LightPFN`, pinned at revision `3801e7d082e7c48353f2ae3a5a05ac466dace4ae`.
- Licence: Apache-2.0, per the model card plus `LICENSE`/`NOTICE` in the repository. Pretrained on synthetic data only.
- `classifier/model.safetensors`: LFS sha256 `177ef132…`, 110,062,080 bytes, 27.5M parameters.
- `regressor/model.safetensors`: LFS sha256 `be455e7c…`, 110,850,428 bytes, 27.7M parameters, 999 quantiles.
- Upstream 2.0.2 pins `9bada8372358f06ff6db9a4e283f59c6928929ba`. Both files have the same LFS oids at
  that revision. Later commits changed only the model card and moved legacy (1.x) weights to `legacy/`.

The weights load with `safetensors` (no pickle). `model_path=` loads a local
checkpoint directory, and `cache_dir=` / `local_files_only=` support offline use.
