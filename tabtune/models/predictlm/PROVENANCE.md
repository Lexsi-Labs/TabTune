# Code Provenance

## Source

PredictLM v11 by ZeroOne Research, Apache-2.0 (`LICENSE`, Copyright 2026 ZeroOne Research).

The model code ships inside the Hugging Face model repositories, which also hold the weights:

- `zerooneresearch/predictlm-base-26m`, commit `d4ededf7525e97ef9bc9ee1f3acac1ffbd3dbf97`
  (`v11_final.pt`, SHA-256 `e787b783f4ad06c55367d1912ec105626e94c82d399909aa98d93c446dc03e26`)
- `zerooneresearch/predictlm-mini-13m`, commit `b8464497a3c5c9d3f8688d5a52275587b1d05699`
  (`v11_06_tiny_final.pt`, SHA-256 `e27c8af6cda7a3426ffed33cb98eb8338966a8190712b5d37ff9e5f442b75a17`)

`predictlm_v11/` in both repos is byte-identical. It matches the PyPI wheel
`predictlm-11.1.0-py3-none-any.whl` (SHA-256
`9e7fee8e8ed9794aa7f38e0dced43afb0a8d7cd7488e7f067634cad90ceda9c1`, top-level package `predictlm`)
except for the package name in three docstrings. The upstream training repository
(github.com/zerooneresearch/predictlm-v11) was not reachable for this check; the repos above are
the published sources. Copied 2026-12-15.

## Files

| File | Status | SHA-256 of the upstream file |
|---|---|---|
| `predictlm_v11/__init__.py` | verbatim | `e273d7f0a6915f413e953c02b4bd1318bd01506ee25d3828395c19a9ab998088` |
| `predictlm_v11/model.py` | verbatim | `233fccc2b80ea0f5e673379e415c02d656755d3cec813da21d27100833d88708` |
| `predictlm_v11/heads.py` | verbatim | `e96e9a08553f65f6160c4b0a540baea0f4438bdf30d3c491745b8c0fec5d36c4` |
| `predictlm_v11/inference.py` | modified (lines marked `TabTune:`) | `e21e8aaf7c682cb324cc10d48bdcb2bb5341bc68fcf4468aad76d8300ca461c6` |
| `LICENSE` | verbatim | `005f37bf558fbb7373a7df30aa74d03d47171310e4ba353741b4a9cc905bbef8` |

Upstream already uses package-relative imports, so no import was rewritten. Upstream ships no
`NOTICE` file.

## Changes to `inference.py`

1. Checkpoints load with `torch.load(weights_only=True)` (upstream: `weights_only=False`). The
   published checkpoints are plain dicts of tensors, so upstream's `_setup_v8_compat_stubs`, which
   inserted placeholder `predictlm.*` modules into `sys.modules` process-wide, is removed.
2. New `config_from_checkpoint` / `load_checkpoint`: the `V11Config` is built from every
   architecture key the checkpoint stores, and the state dict must match it (only the
   deterministic buffers `y_embed.freqs`, `reg_head.bin_edges`, `reg_head.bin_centers` may be
   absent). Upstream copied six keys only and loaded with `strict=False`. For Mini this dropped
   `share_factor=2`: upstream built a 16-block network, loaded 8 blocks and left
   `shared_layers.4-7`, `reg_layers.2-3` and `cls_layers.2-3` at random initialisation, so Mini's
   predictions changed with the torch RNG state. Base (share_factor 1) is unaffected.
3. `auto_duo` defaults to `False`. Upstream's default made `predict()` on a model loaded from the
   Hub silently download the partner checkpoint and run test-time training on both models.
   `duo_ttt_predict` and `fit_and_predict_with_ttt` are kept and still work when asked for.
4. `from_pretrained` downloads the two published repos at the pinned commits above.
5. The 1,024-row context subsample seed is read from `self._context_seed` (default 42, upstream's
   constant), so TabTune's `random_state` controls it.

## TabTune additions (not upstream)

`__init__.py`, `tabtune_support.py`, `PROVENANCE.md`, and outside this directory
`tabtune/models/regression/predictlm/` and `tabtune/Dataprocess/predictlm_preprocessor.py`.

## Weights

Both model cards state Apache-2.0 for the weights and permit commercial use. Base was trained
from scratch on synthetic SCM and Gaussian-copula tasks; Mini was distilled from Base.
