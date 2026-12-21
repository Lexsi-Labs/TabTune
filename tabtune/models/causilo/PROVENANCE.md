# Provenance of `tabtune.models.causilo`

- Upstream project: `causilo` by Nums AI, <https://github.com/nums-ai/causilo>
- Upstream version: **1.5.1** (identical to the PyPI wheel `causilo==1.5.1`)
- Upstream code licence: Apache-2.0 (`LICENSE`, copied unchanged)
- Weights licences: see `NOTICE` (non-commercial)
- Replaces: the flat vendored copy of causilo 1.0.2 shipped with TabTune 0.2.4

The upstream `src/causilo/` tree is copied in full: the shared estimator layer
(`estimators.py`, `model_selection.py`, `serialization.py`, `checkpoint_io.py`,
`checkpoints.py`, `batch.py`, `validation.py`) and both runtimes, `v1_0/`
(Causilo 1.0) and `v1_5/` (Causilo 1.5). Every file not listed below is
byte-identical to upstream.

## Files TabTune changed

| File | Change |
|---|---|
| `__init__.py` | Extended. Keeps upstream's `__version__ = "1.5.1"` and exports, and additionally exports TabTune's wrappers, LoRA constants and `finetune` from `tabtune_support.py`. |
| `model_selection.py` | `RUNTIME15_REVISION` pinned to Hugging Face commit `669e341ffaaa1c0d2373aa952dd514ecce23516f` of `nums-ai/causilo-1.5` (upstream pins `4ca2275b…`). Both commits hold byte-identical weight and config files (same LFS sha256); the newer commit carries the current model card and licence text. The 1.0 pin (`nums-ai/causilo@94f2bd91…`) is unchanged, so Causilo 1.0 outputs are unchanged. |
| `v1_5/nn/layers/functional.py` | Three absolute imports `from causilo.v1_5.kernels.triton…` rewritten as relative imports (`from ...kernels.triton…`). They are only executed on CUDA with Triton available. |

## Files TabTune added

| File | Purpose |
|---|---|
| `tabtune_support.py` | TabTune estimators (`CausiloTabTune*` for 1.0, `Causilo15TabTune*` for 1.5) with `model_path` / `cache_dir` / `local_files_only`, the differentiable training forward for both runtimes, LoRA targets and fine-tuning through `tabtune._internal.episodic_finetune`. |
| `LICENSE` | Upstream Apache-2.0 licence, unchanged. |
| `NOTICE` | Code and weights licence summary. |
| `PROVENANCE.md` | This file. |

## Updating

1. Copy the new upstream `src/causilo/` over this directory, keeping the
   TabTune-added files above.
2. Re-apply the three changes in the first table (`grep -rn "from causilo\|import causilo"`
   must return nothing).
3. Re-run `tests/test_causilo_integration.py`, `tests/test_causilo15_integration.py`
   and the real-weight parity check (`-m "slow and requires_weights"` with upstream
   `causilo` on `PYTHONPATH`).
