# Third-party code, weights and licenses

FirePFN's own code is licensed under the **BSD 3-Clause License** ([LICENSE](LICENSE)). The files
below contain code adapted from other projects. They keep their original license and are marked
with an `SPDX-License-Identifier` header that names the origin and states that they were modified.
All of these licenses allow redistribution within a BSD-3-Clause project.

## Code in this repository

| File | Origin | License |
|---|---|---|
| `firepfn/model/kumo.py` | Re-implementation of the Kumo-Tabular row embedding from [NVIDIA structured-data-models](https://github.com/NVIDIA/structured-data-models) (`sdm/models/kumo/tabular/{row_embedding,cell_embedding,block}.py`, `sdm/models/tabfm/cell_embedding.py`, `sdm/nn/{attention,scaling,set_transformer,rope}.py`) | Apache-2.0 |
| `firepfn/model/hydra2.py` | [goombalab/hydra](https://github.com/goombalab/hydra) `hydra.py`, built on [state-spaces/mamba](https://github.com/state-spaces/mamba) (Mamba-2/3) | MIT AND Apache-2.0 |
| `firepfn/model/_mamba_block.py` | state-spaces/mamba `mamba_ssm/modules/block.py` (Block), `mamba_ssm/models/mixer_seq_simple.py` (`_init_weights`) | Apache-2.0 |
| `firepfn/train/_tabicl_dataset.py` | [TabICL](https://github.com/soda-inria/tabicl) 2.2.0 `src/tabicl/prior/_dataset.py` (prior dataset / batching; modified: forced per-call shapes for the context-bucket schedule, number of classes per subgroup, bounded rejection loop) | BSD-3-Clause |
| `firepfn/_vendor/mamba_ssm/` | [state-spaces/mamba](https://github.com/state-spaces/mamba) 2.3.2.post1: Mamba-3 SISO Triton scan (`ops/triton/mamba3/`), gated RMSNorm (`ops/triton/layernorm_gated.py`); vendored by `tools/vendor_kernels.py` (modified: imports, `triton.autotune` replaced by shipped launch configurations) | Apache-2.0 |
| `firepfn/_vendor/fla/` | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 0.6.1: Gated DeltaNet layer and the kernels it uses (list in `firepfn/_vendor/VENDORED.md`); vendored by `tools/vendor_kernels.py` (modified: imports, `triton.autotune` replaced by shipped launch configurations, no optional backends for string-dispatched ops) | MIT |
| `firepfn/ensemble.py` | [TabPFN v1](https://github.com/PriorLabs/TabPFN/tree/aacce02) (2022) `tabpfn/scripts/transformer_prediction_interface.py`: ensemble members built from class and feature shifts | Apache-2.0 |

The TabPFN v1 code was released under plain Apache-2.0 (LICENSE added 2022-10-25, upstream commit
`aacce02`). The "Prior Labs License", which has an extra attribution and naming clause, only covered
the TabPFN **v2** code between January 2025 and September 2026. Since 2026-09-14 (upstream commit
`bcb6e2a`) the whole TabPFN repository is Apache-2.0 again. No TabPFN v2+ code or weights are used.

Every other file in `firepfn/` is original work under BSD-3-Clause. The design of the regression
head (`firepfn/model/regression.py`: context-only target normalization, linear label embedding and
task vector, retrieved target moments, 999-quantile head, pinball loss) and of the regressor's
target-transform ensemble (`firepfn/regressor.py`) follows
[LightPFN 1.5](https://github.com/GioOtto/LightPFN) (Apache-2.0). Both are our own implementations;
no LightPFN code is included.

## Runtime dependencies (not included; installed via pip)

| Package | License | Used for |
|---|---|---|
| `torch`, `triton` | BSD-3 / MIT | everything |
| `tabicl` == 2.2.0 (training only) | BSD-3-Clause | TabICLv2 `graph_scm` synthetic prior (all prior modules except `_dataset.py`, which is in this repo) |
| `numpy`, `scikit-learn`, `einops`, `packaging` | BSD / MIT / Apache-2.0 or BSD | |
| `tabarena` (evaluation only, from GitHub) | Apache-2.0 | TabArena tasks and official splits |
| `openml`, `pandas`, `matplotlib`, `adjustText` (evaluation only) | BSD-3 / BSD-3 / PSF-based / MIT | data download, analysis, plots |

## Result data

`results/` holds per-split results produced by the FirePFN authors with this evaluation
harness, for FirePFN and the baselines on TabArena, TALENT, BeyondArena and RamanBench, plus the
runtime scaling grid (numbers only; no third-party code, weights or benchmark data). Task and
dataset names identify the benchmarks' public tasks.

## Model weights

The parameters trained for FirePFN are licensed under the **BSD 3-Clause License**
([LICENSE](LICENSE)), like the code. The released checkpoints also contain the **frozen
Kumo-Tabular large classifier encoder** (`nvidia/Kumo-Tabular`, `large/classifier.pt`, revision
`v1.0.1`; the regression checkpoint: `large/regressor.pt`, same revision), stored under the
`table_encoder.*` keys. Those parameters are licensed under the
**OpenMDW License Agreement 1.1**
([LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt](LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt)),
which requires redistributions to keep that license text and NVIDIA's copyright notice. The model
card of the released weights names both licenses: BSD-3-Clause for the trained parameters, and
OpenMDW-1.1 for the embedded Kumo-Tabular encoder. The checkpoint's `meta["license"]` says the same.
