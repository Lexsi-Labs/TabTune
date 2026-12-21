# Code Provenance

## Inpriora

Source repository: https://github.com/ai-for-data/inpriora (Apache-2.0, Copyright 2026 Ant Group).

Copied from commit `4b0d403c22100751e38765388273d3f32858d61c`
("Add classifier predict_logits interface", 2026-11-19), package version `0.1.0`
(`src/inpriora/_version.py`). The package is not published on PyPI; upstream installs it
from the repository.

https://github.com/ai-for-data/inpriora/commit/4b0d403c22100751e38765388273d3f32858d61c

The tree under `tabtune/models/inpriora/` is upstream's `src/inpriora/` (about 5,400 lines).
Upstream already uses package-relative imports, so no import had to be rewritten.
`LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` are upstream's repository-root files,
copied unchanged.

### Weights

Hugging Face repository `ai-for-data/inpriora`, pinned to revision
`8c41fb1a17dc775cf5c2d76bbe91097d55a040c9` (`INPRIORA_REVISION` in `tabtune_support.py`).
The model card declares `license: apache-2.0` and ships an Apache-2.0 `LICENSE` and a
`NOTICE` ("inpriora, Copyright 2026 Ant Group").

| File | Parameters | SHA-256 (model card, verified on download) |
|---|---:|---|
| `classifier/model.safetensors` | 118.03M | `415dff13b63b75bcb86df21d09439c518a1d61a748ffe807974084dd3dd5163f` |
| `regressor/model.safetensors` | 121.11M | `17acc568fc6da8b8f8ff48e49a99c477bb6724f4cd902bf02f28b9288e02c62f` |

Weights are loaded with `safetensors.torch.load_file` only.

### Third-party portions (from upstream's `THIRD_PARTY_NOTICES.md`)

- Model architecture, preprocessing and estimator organisation are based on TabICL
  (https://github.com/soda-inria/tabicl), Copyright (c) 2025 Soda team @ Inria, BSD-3-Clause.
  The BSD notice is reproduced in `THIRD_PARTY_NOTICES.md`.
- `core/distribution.py` adapts the bucket distribution and spline borders from TabPFN 3.5
  (https://github.com/PriorLabs/TabPFN), Copyright (c) 2026 Prior Labs GmbH, Apache-2.0.

### Files copied verbatim

`_version.py`, `device.py`,
`core/__init__.py`, `core/cache.py`, `core/config.py`, `core/distribution.py`,
`core/embedding.py`, `core/heads.py`, `core/hierarchical.py`, `core/layers.py`,
`core/model.py`, `core/normalize.py`, `core/ops.py`, `core/precision.py`, `core/runner.py`,
`core/scaling.py`, `core/stages.py`,
`estimators/__init__.py`, `estimators/base.py`, `estimators/classifier.py`,
`estimators/regressor.py`,
`features/__init__.py`, `features/encode.py`, `features/ensemble.py`, `features/pipeline.py`,
`features/rank.py`, `features/target.py`, `features/validation.py`,
`kernels/__init__.py`.

### Files modified

- `__init__.py`: TabTune docstring; also exports the TabTune estimators, LoRA tables and
  `finetune` from `tabtune_support`, and `VENDORED_FROM`. Upstream's exports are unchanged.
- `kernels/rmsnorm.py`, `kernels/swiglu.py`: the tensor checks (CUDA, half precision, width)
  now run before `_kernel()`. Upstream built the kernel first, which imports `triton` on the
  first no-grad call even for CPU tensors. Behaviour on CUDA is unchanged.
- `estimators/loading.py`: `_download`, `resolve_artifact` and `load_model` take an optional
  `cache_dir` that is passed to `hf_hub_download` (TabTune's `cache_dir=` parameter). The
  default (`None`) is upstream's behaviour.

Each change carries a `# TabTune:` comment.

### TabTune additions

- `tabtune_support.py`: `InprioraTabTuneClassifier` / `InprioraTabTuneRegressor` (subclasses
  of the vendored estimators with a pinned `revision`, `cache_dir`, a `random_state` alias for
  `random_seed`, `tuning_strategy` / `task_type`, a `model` property that raises before fit,
  and fine-tuned weights kept across refits), episodic fine-tuning (`finetune`,
  `episode_loss`, `bar_distribution_nll`) and the LoRA target tables.
- `PROVENANCE.md` (this file).

### Not vendored

Upstream's `examples/`, `tests/`, `docs/` (images) and packaging files. Upstream publishes no
training or prior code.

### Hygiene review

No telemetry, network calls other than `hf_hub_download`, `torch.load`, or writes outside
the Hugging Face cache. Triton is optional and imported lazily, only for CUDA half-precision
tensors without gradients. `ops.ieee_matmul` toggles `torch.backends.cuda.matmul.allow_tf32`
inside a context manager and restores it. `estimators/loading.py` keeps a process-wide LRU of
up to eight loaded networks that is shared between estimator instances; TabTune's
fine-tuning deep-copies the network before changing it, so the shared copy stays pretrained.
Environment switches read by upstream: `INPRIORA_DISABLE_TRITON`, `INPRIORA_DISABLE_MODEL_CACHE`,
`INPRIORA_OFFLINE` (as well as `HF_HUB_OFFLINE`) and `INPRIORA_TORCH_PREPROCESS`.
