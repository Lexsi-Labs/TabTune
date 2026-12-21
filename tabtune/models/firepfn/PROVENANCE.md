# FirePFN vendoring provenance

| | |
|---|---|
| Upstream | https://github.com/LUH-AI/FirePFN |
| Commit | `98ea518e7c9c8118724da8140d8ac46624b3bf5e` (main, 2026-12-14, "Merge pull request #13 from LUH-AI/disjoint-subsets") |
| Package version | `firepfn` 0.0.4 (`__about__.py`) |
| Weights | Hugging Face `LUHAI/FirePFN`, file `fire-pfn.ckpt`, pinned revision `c8316693a5d194eed061b16795769a60e4581ee7` (sha256 `26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238`, 223,007,524 bytes, format `firepfn-v1`, 55,722,958 parameters) |
| Paper | Koch, Mladenovic, Lindauer, Tischler, Wever (2026), arXiv:2612.05628 |
| Licences | Code: BSD-3-Clause (`LICENSE`), with Apache-2.0 (`_vendor/fla`, `_vendor/mamba_ssm`, `LICENSES/Apache-2.0.txt`), MIT (Hydra, `LICENSES/MIT-Hydra.txt`) and BSD-3-Clause (TabICL-derived parts, `LICENSES/BSD-3-Clause-TabICL.txt`) parts; see `NOTICE` and `THIRD_PARTY_LICENSES.md`. Weights: BSD-3-Clause, except `table_encoder.*` (NVIDIA Kumo-Tabular encoder, frozen), which is OpenMDW-1.1 (`LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt`). |

The uploaded source tree was byte-identical (`diff -rq`) to the commit above. The weights file is
identical at upstream's pinned revision (`30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6`) and at the
current HEAD (`c8316693…`); TabTune pins the latter.

## What was copied

The `firepfn/` package (classifier, preprocessing, ensemble, class tree / ECOC / OvR many-class
handling, ordinal encoding, model, loader) and the subset of `firepfn/_vendor/{fla,mamba_ssm}`
that the classifier imports. The licence files at the repository root (`LICENSE`, `NOTICE`,
`AUTHORS`, `THIRD_PARTY_LICENSES.md`, `LICENSES/`) were copied into this directory.

Every absolute `firepfn.` import was rewritten package-relative (206 rewrites; docstring examples
keep `from firepfn import ...`). Files whose only change is that rewrite are listed as
"imports only". The vendored `fla` / `mamba_ssm` files carry upstream's own
`# Modified: imports point at firepfn._vendor...` headers.

### Not vendored

| Upstream path | Reason |
|---|---|
| `eval/` (5 files), `train/` (8 files) | benchmark and training harnesses; TabTune's episodic driver replaces training |
| `regressor.py` | no released regression checkpoint; TabTune registers classification only. `model/regression.py` stays because `model/fire_pfn.py` imports it |
| `_vendor/fla/ops/cp/` (7 files), `_vendor/fla/modules/causal_conv1d/cp.py`, `_vendor/fla/modules/causal_conv1d/backends/cuda/cp.py` | context-parallel (multi-GPU) code paths, never used by FirePFN. Imports of them point at the stub `_vendor/fla/ops/_no_cp.py`, which raises `NotImplementedError` |
| `_vendor/fla/models/` (2 files), `_vendor/fla/modules/norm/layernorm.py`, `_vendor/fla/ops/utils/padding.py` | unused by FirePFN |

### Verbatim (40 files)

`class_tree.py`, `encoding.py`, `ensemble.py`, `many_class.py`, `preprocessing.py`,
`model/_mamba_block.py`, `model/triton_kumo_block.py`, `model/triton_rope.py`,
`model/kernel_configs/*.json` (6), `_vendor/__init__.py`, `_vendor/VENDORED.md`,
`_vendor/fla/{LICENSE,__init__.py}`, `_vendor/fla/{layers,modules,modules/norm,modules/causal_conv1d,modules/causal_conv1d/backends,modules/causal_conv1d/backends/cuda,ops,ops/common,ops/gated_delta_rule,ops/utils,utils}/__init__.py`,
`_vendor/fla/ops/utils/{cache,constant,graph}.py`, `_vendor/fla/utils/env.py`,
`_vendor/mamba_ssm/{LICENSE,__init__.py}`, `_vendor/mamba_ssm/ops/{,triton/,triton/mamba3/}__init__.py`,
`_vendor/mamba_ssm/ops/triton/layernorm_gated.py`, `_vendor/mamba_ssm/ops/triton/mamba3/utils.py`.

### Imports only (35 files)

`model/{__init__,deltanet,fire_pfn,kumo_lean,linear_attention,regression,stream_infer,triton_rmsnorm}.py`,
`_vendor/fla/backends.py`, `_vendor/fla/modules/causal_conv1d/{ops,backends/cuda/ops}.py`,
`_vendor/fla/modules/norm/{fused_norm_gate,l2norm}.py`,
`_vendor/fla/ops/common/{chunk_delta_h,chunk_o,chunk_scaled_dot_kkt,gate}.py`,
`_vendor/fla/ops/gated_delta_rule/{chunk,chunk_bwd,chunk_bwd_wy,chunk_fwd,chunk_fwd_intra,chunk_fwd_wy,fused_recurrent}.py`
(the `ops.cp` imports in `causal_conv1d/ops.py` and `chunk{,_fwd,_bwd}.py` point at `_no_cp`),
`_vendor/fla/ops/utils/{cumsum,index,op,softplus,solve_tril}.py`,
`_vendor/fla/utils/{decorators,hardware}.py`,
`_vendor/mamba_ssm/ops/triton/mamba3/{angle_dt,mamba3_siso_bwd,mamba3_siso_combined,mamba3_siso_fwd}.py`.

### Modified (13 files)

| File | Change | Why |
|---|---|---|
| `model/int32_safe.py` | `patch()` (which replaced `torch.nn.LayerNorm.forward` process-wide) became `class LayerNorm(nn.LayerNorm)` with the same chunked no-grad forward for tensors of 2**31 or more elements | a library must not monkeypatch torch globally |
| `model/backbone.py`, `model/cross_attention.py` | block norms, `norm_f`, `norm_q`, `norm_kv` use that `LayerNorm` | scope the int32 fix to FirePFN's own modules |
| `model/hydra2.py` | `_int32_safe.patch()` removed; `RMSNormGated` and `mamba3_siso_combined` come from `model/kernels.py` | scoped LayerNorm; lazy Triton with a torch fallback |
| `model/kumo.py` | eager Triton helper imports replaced by lazy shims; the lean Kumo path is used only when Triton is present and `TABTUNE_FIREPFN_KERNELS` is not `torch` | importing must not import Triton |
| `_vendor/fla/layers/gated_deltanet.py` | the layer's kernels (`ShortConvolution`, `FusedRMSNormGated`, `RMSNorm`, `causal_conv1d`, `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`) come from `model/kernels.py` | lazy Triton with a torch fallback |
| `_vendor/fla/layers/utils.py` | the variable-length (mask unpadding) helpers raise `NotImplementedError`; the `index` / `padding` / `decorators` imports are removed | those imports pull in Triton; FirePFN never passes an attention mask |
| `model/kernel_autotune.py` | the default cache is `$HF_HOME/tabtune/firepfn/kernel_configs` (a temp dir if `huggingface_hub` is missing); `FIREPFN_KERNEL_CACHE` still overrides it; the subprocess code uses `tabtune.models.firepfn` | no writes to `~/.cache/firepfn` |
| `model/fla_autotune.py` | module prefix derived from `__name__` | the package moved |
| `model/kernel_sweep.py` | hooks also match the `kernels.py` stand-ins | `isinstance` checks against the moved classes |
| `classifier.py` | `fla_autotune.patch` runs only on CUDA with Triton available | CPU / no-Triton runs |
| `loading.py` | `torch.load(weights_only=True)` only; no `weights_only=False` fallback (a clear `RuntimeError` instead); a training checkpoint is accepted only if it is `weights_only`-safe; HF revision pinned to `c8316693…`; `default_model_path(cache_dir, revision, local_files_only)` with the `FIREPFN_MODEL_PATH` override; regressor helpers, `export_release_checkpoint` and `_sha256` removed | security; TabTune cache handling |
| `__init__.py` | exports the classifier, the TabTune estimator and fine-tuning helpers, `__version__`; no regressor | classification only |

### Added

| File | Purpose |
|---|---|
| `__about__.py` | `__version__ = "0.0.4"` |
| `model/kernels.py` | dispatch: the vendored Triton kernels for CUDA tensors when Triton is installed, the pure-torch references otherwise. `TABTUNE_FIREPFN_KERNELS=auto\|torch\|triton` forces either path; all Triton imports are lazy |
| `model/torch_ref.py` | pure-torch, differentiable references: Mamba-3 SISO (chunked SSD with RoPE, GQA, D, Z gate, input and final states), gated RMSNorm (mamba and fla variants), L2 norm, causal depthwise conv with cache, and the gated delta rule (chunked WY form with gate / beta / L2 norm in kernel, initial and final state, V-first state layout) |
| `_vendor/fla/ops/_no_cp.py` | stubs for the removed context-parallel functions |
| `tabtune_support.py` | `FirePFNTabTuneClassifier` (checkpoint and HF cache handling, CPU guard, categorical encoding, shared-model refits), episodic fine-tuning (`finetune`), LoRA targets, upstream optimiser groups and adaptive clipping |
| `LICENSE`, `NOTICE`, `AUTHORS`, `THIRD_PARTY_LICENSES.md`, `LICENSES/` | copied from the upstream repository root |
| `PROVENANCE.md` | this file |

## Validation of the pure-torch path

There is no GPU on the integration machine, so the vendored Triton kernels were run under
`TRITON_INTERPRET=1` on CPU (scratch copy, one autotune config).

The Triton 3.9 interpreter mishandles bf16: a bf16 tensor-descriptor round trip and a bf16
`tl.dot` both give wrong values. The Mamba-3 kernel was therefore compared on a copy in which
every bf16 cast is replaced by fp16, against the reference with the same substitution. The fla
kernels run in fp32 and needed no change.

| Check | max abs diff |
|---|---|
| Mamba-3 fwd, ref vs kernel (no RoPE, L=150, chunk 64) | 1.95e-3 (rel 4.0e-4) |
| Mamba-3 fwd with D, Z, GQA, ref vs kernel | 3.9e-3 (rel 5.4e-4) |
| Mamba-3 segmented (100+50 with state passing) vs full, ref / kernel | 9.8e-4 / 9.8e-4 |
| Mamba-3 final states (angle, SSM, k, v), ref vs kernel | 0, 2.2e-4, 0, 0 |
| Mamba-3 with RoPE, ref vs naive rotated recurrence (the kernel's PTX `cos`/`sin` cannot run in the interpreter) | 9.6e-4 |
| mamba `rmsnorm_fn` (gated) vs ref | 2.9e-6 |
| fla `rms_norm_gated` (swish) vs ref | 1.9e-6 |
| fla `causal_conv1d` (silu), with and without cache, outputs / final states | 7.2e-7 / 0 |
| GDN chunk kernel vs ref: output, final state, with initial state | 3.9e-7, 1.0e-7, 6.3e-7 |
| GDN fused-recurrent kernel vs ref (initial state): output, final state | 5.3e-7, 1.0e-6 |
| GDN ref vs naive token-by-token recurrence | 5.8e-7 |
| Gradients through the references | finite |

Real weights on CPU: the checkpoint loads with `strict=True` (353 tensors, no missing or
unexpected keys, all shapes equal). Model-level parity against upstream `firepfn` (interpreter
kernels, fp16 substitution on both sides), with `n_estimators=2` and `random_state=0`:

| Dataset (train / test rows) | max abs diff in probabilities, vendored fp16 vs upstream | vendored as shipped (bf16) vs upstream | argmax agreement |
|---|---|---|---|
| breast_cancer subset (150 / 100) | 4.5e-6 | 5.6e-5 | 100% |
| wine (124 / 54) | 9.8e-6 | 1.6e-4 | 100% |
