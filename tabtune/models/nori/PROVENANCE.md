# Code provenance

## Source

| | |
|---|---|
| Package | `synthefy-nori` **0.25.0** (PyPI wheel; identical to the GitHub source tree `Synthefy/synthefy-nori`, apart from READMEs) |
| Second package | `synthefy` **10.0.0** (PyPI; identical to `libs/synthefy` in the same repository) — only `featurize.py` and `text_features.py` |
| Licence | Apache-2.0 for both (`LICENSE`, `licenses/Apache-2.0.txt`). The `synthefy-nori` LICENSE's appendix line reads "Copyright 2025 StableAI", inherited from the LimiX fork; it is copied verbatim. |
| Upstream NOTICE | see `NOTICE` (LimiX attribution; TabICL / tabpfn-time-series / AutoGluon / Chronos credit files that are **not** in this subset) |
| Vendored size | 839,703 bytes of code and JSON (31 files) |

Only the **tabular regression inference closure** is vendored: the estimator
(`api.py`), the predictor and its per-member preprocessing (`inference/`), the
network (`model/`), checkpoint loading (`utils/`), the two bundled inference
configs, and the DataFrame featurisation the estimator imports from
`synthefy`. Not vendored: `training/`, `evaluation/`, `causal/`,
`interpretability/`, `explainability/`, `nori_ts/` (time series),
`embedding/`, `pricing.py`, `_legacy_text_features.py`, the package
`__init__.py`, the `synthefy` API client, `configs/model_base.json` (training
config) and the `featurize.py` re-export shim.

`__init__.py` and `tabtune_support.py` are TabTune's own code.

## Files

The hash is the first 12 hex digits of the SHA-256 of the upstream file.

| Vendored file | Upstream file | sha256 | Status |
|---|---|---|---|
| `api.py` | `synthefy_nori/api.py` | `1e30b05cf647` | modified |
| `configs/__init__.py` | `synthefy_nori/configs/__init__.py` | `a0634c668d26` | modified |
| `configs/default_inference.json` | `synthefy_nori/configs/default_inference.json` | `6710b2f09a6c` | unchanged |
| `configs/model_v3_inference.json` | `synthefy_nori/configs/model_v3_inference.json` | `cd8e85792f60` | unchanged |
| `discretize.py` | `synthefy_nori/discretize.py` | `65bca07c3a2d` | unchanged |
| `entity_ids.py` | `synthefy_nori/entity_ids.py` | `8c5d4ad7a611` | unchanged |
| `featurize.py` | `synthefy/featurize.py` | `cf9837fba0dc` | modified |
| `hf.py` | `synthefy_nori/hf.py` | `b0c3fe04b721` | modified |
| `inference/__init__.py` | `synthefy_nori/inference/__init__.py` | `a8e2be22286e` | unchanged |
| `inference/degradation.py` | `synthefy_nori/inference/degradation.py` | `353f2957eb4c` | modified |
| `inference/inference_method.py` | `synthefy_nori/inference/inference_method.py` | `b8bb215c0d86` | modified |
| `inference/large_context.py` | `synthefy_nori/inference/large_context.py` | `a424ec4b8411` | modified |
| `inference/memory_policy.py` | `synthefy_nori/inference/memory_policy.py` | `6aa146179496` | unchanged |
| `inference/policies.py` | `synthefy_nori/inference/policies.py` | `6eeda5ac8eae` | modified |
| `inference/predictor.py` | `synthefy_nori/inference/predictor.py` | `7dec2933fafc` | modified |
| `inference/preprocess.py` | `synthefy_nori/inference/preprocess.py` | `a75dce5a4324` | modified |
| `model/__init__.py` | `synthefy_nori/model/__init__.py` | `fd9597d02e5c` | modified |
| `model/attention_policy.py` | `synthefy_nori/model/attention_policy.py` | `08541780beb2` | unchanged |
| `model/encoders.py` | `synthefy_nori/model/encoders.py` | `8f28f19a06b6` | modified |
| `model/kv_cache_scaling.py` | `synthefy_nori/model/kv_cache_scaling.py` | `e71e90937850` | unchanged |
| `model/layer.py` | `synthefy_nori/model/layer.py` | `2dae677b695f` | modified |
| `model/quantile_dist.py` | `synthefy_nori/model/quantile_dist.py` | `757380471b87` | unchanged |
| `model/transformer.py` | `synthefy_nori/model/transformer.py` | `a381e6c6d295` | modified |
| `model/two_phase.py` | `synthefy_nori/model/two_phase.py` | `d6152e9fa9e7` | modified |
| `multi_target.py` | `synthefy_nori/multi_target.py` | `00d9575bef02` | unchanged |
| `text_features.py` | `synthefy/text_features.py` | `f1ae3d91fbbe` | modified |
| `utils/__init__.py` | `synthefy_nori/utils/__init__.py` | `04e5d7c31bad` | unchanged |
| `utils/data_utils.py` | `synthefy_nori/utils/data_utils.py` | `74479db7cb13` | unchanged |
| `utils/inference_utils.py` | `synthefy_nori/utils/inference_utils.py` | `dfeeb12ff778` | unchanged |
| `utils/loading.py` | `synthefy_nori/utils/loading.py` | `733b583aa5eb` | modified |

## Modifications (Apache-2.0 section 4(b))

All "modified" files had their absolute `synthefy_nori.` / `synthefy.` imports
rewritten to relative imports inside this package. Files with further changes
(each marked with a `# TabTune:` comment where it is code):

- `hf.py` — rewritten. Kept: the released-model table (`NORI_MODELS`),
  `resolve_model_repo`, `CheckpointAccessError` and `download_checkpoint`.
  Added `NORI_REVISIONS` (every checkpoint pinned to a Hub commit; downloads use
  the pinned revision unless the caller passes one). Removed: the extra
  `config.json` download that upstream performs purely as a Hub download
  counter, the environment-variable repo overrides, the LimiX-2M filter
  download, push/upload helpers and the CLI.
- `api.py` — `pyvinecopulib` is imported lazily (`_import_pyvinecopulib`),
  only for multi-target `strategy="copula"`, with an install hint.
- `inference/preprocess.py` — `kditransform` is imported lazily: the `KDIX`
  class is built by the cached factory `_kdix_class()` on first use (module
  `__getattr__` keeps it picklable). The bundled configs never use the KDI
  rebalancing tags.
- `inference/predictor.py` — the CPU mixed-precision notice is logged instead
  of printed; one in-function absolute import made relative.
- `utils/loading.py` — checkpoints load with `weights_only=True` only. The
  upstream fallback that allow-lists the training package's `TrainingConfig`
  was removed (that package is not vendored); a non-slim checkpoint raises
  `pickle.UnpicklingError` with a conversion hint.
- `configs/__init__.py` — resources are resolved with `files(__name__)`; the
  `DEFAULT_MODEL_CONFIG` training-config constant and its documentation were
  removed (the training config is not vendored).
- `text_features.py` — install hints name plain `pip` packages;
  `SentenceTransformer` is created with `trust_remote_code=False` (upstream: True).

No numerical code was changed: on the released Nori 1.5 and Nori 6M weights
the vendored estimator reproduces upstream's predictions and quantiles
exactly (see the TabTune integration report and
`tests/test_nori_integration.py::TestUpstreamParity`).

## Pinned checkpoints

| `checkpoint=` | Hub repo | File | Revision |
|---|---|---|---|
| `nori-1-5` (default) | `Synthefy/Nori-1-5` | `nori.pt` | `67cfc16070d439990522e2a394fbb4f19273baaa` |
| `nori-6m` | `Synthefy/Nori` | `nori.pt` | `1aca005143362552bb56c62e110ab77767cf4f77` |
| `nori-30m` | `Synthefy/Nori-30M` | `nori.pt` | `63c9f7facf9fb32c37ce3fc2fba331d524696318` |
| `nori-100m` | `Synthefy/Nori-100M` | `nori.pt` | `467ae9704fb0ab328c0d2f850602c27123928b48` |

All four model cards declare `license: apache-2.0`; none is gated.
