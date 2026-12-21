# Provenance of `tabtune/models/chronos/chronos3`

| | |
|---|---|
| Upstream | https://github.com/amazon-science/chronos-forecasting, package `chronos.chronos3` |
| Version | `chronos-forecasting==3.0.0` (PyPI), commit `e92ce1f306e69c4a2f734057178dc33b7d11e218`. The PyPI sdist and wheel `src/chronos/chronos3` are identical to each other. |
| Code licence | Apache-2.0 (`LICENSE`, copied from the sdist; same text and `NOTICE` as `../LICENSE`, `../NOTICE`) |
| Weights | `amazon/chronos-3-{tiny,mini,small,base,large}` on Hugging Face, Apache-2.0 (model cards). The adapter pins each to a revision, listed below. |
| Text encoder | `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0), named by the checkpoint's `text_config.embedding_model_id`; loaded only when text is passed. Not pinned (upstream does not pin it either); `model_params["text_model_id"]` points it at a local copy. |
| Runtime | Upstream needs transformers >= 5. TabTune runs it on transformers 4.x through `_compat.py` (below). Checked bit-exact against upstream 3.0.0 on transformers 5.27.1 (see the parity script). |

## Pinned checkpoint revisions (`tabtune/models/TimeSeries/chronos3.py`, `REVISIONS`)

| Checkpoint | Revision |
|---|---|
| `amazon/chronos-3-tiny` | `2e83f1493447bff4ff28c9e810298afca3d52273` |
| `amazon/chronos-3-mini` | `5cb6b99d5bc3d8c2817dd54045e683835aba4746` |
| `amazon/chronos-3-small` | `807c03969daac1d7048aa2af2b7dadcee11d4747` |
| `amazon/chronos-3-base` | `82143e8cca0640097599f53020829e66423e1f20` |
| `amazon/chronos-3-large` | `7145d9f8c5e26d06b13dd03a26cb3276e22be9f6` |

A `revision` in `model_params` overrides the pin; local paths are not pinned.

## Files

| File | Status | Notes |
|---|---|---|
| `aggregation.py` | verbatim | |
| `kernels.py` | verbatim | A Triton kernel for the attention's query/key normalisation and rotation. `layers.py` imports it lazily, only for CUDA inference without gradients, and falls back to the PyTorch code if `triton` is missing or the kernel fails; CPU runs and fine-tuning never import it. |
| `layers.py` | verbatim | |
| `text_layers.py` | verbatim | The model builds its text layers from it even when no text is passed. |
| `trend.py` | verbatim | |
| `config.py` | modified | One comment on `text_version` no longer names the `Translator`. |
| `model.py` | modified | `from transformers import initialization as init` becomes a version switch: transformers >= 5 uses it, older releases use `_compat`. |
| `pipeline.py` | modified | Import rewrites (`chronos.base`/`df_utils`/`utils` -> `..`, `chronos.chronos2.X` -> `..chronos2.X`). The class docstring, the `predict_df(text=...)` docstring and its example, and one error message refer to a hand-written `ForecastTexts` instead of `Translator`. No code changes. |
| `__init__.py` | modified | Exports `ItemTranslation` and `Statement` instead of `Translator` and `BedrockTranslator`. |
| `text/__init__.py` | modified | Exports the encoder and the statement types only. |
| `text/encoding.py` | modified | Import rewrites, and `.translation` -> `.statements`. |
| `text/_position_rows.py` | modified | `.translation` -> `.statements`. |
| `text/statements.py` | modified | Upstream `text/translation.py` lines 1-156: `StatementType`, `Statement`, `ItemTranslation`, `ForecastTexts`, code verbatim. The `Translator` and `TranslationError` that follow are cut, with their imports; the module docstring, three docstrings and three error messages say "written" where they said "translated". |
| `_compat.py` | TabTune | `normal_`, `zeros_`, `ones_` from `torch.nn.init`, and a `copy_` under `no_grad`: the `transformers.initialization` functions `_init_weights` calls. |
| `LICENSE` | verbatim | |
| `NOTICE` | TabTune | Attribution and weights licence. |
| `PROVENANCE.md` | TabTune | This file. |

Every modified file starts with a "TabTune vendoring note" that says what changed.

### Outside this directory

- `../chronos2/preprocess.py`: `prepare_inputs` backported from 3.0.0 (body verbatim; it imports
  `validate_prepared_schema` lazily from `dataset.py`, where v2.3.2 keeps it, to avoid a cycle).
- `../df_utils.py`: `get_series_lengths` backported verbatim from 3.0.0.
- `../__init__.py`: re-exports `Chronos3Config`, `Chronos3Model`, `Chronos3Pipeline` and records
  `CHRONOS3_UPSTREAM_VERSION` / `CHRONOS3_UPSTREAM_COMMIT`. `AutoConfig.register` for the
  `chronos3` model type happens in this package's `__init__.py`, as upstream does.
- Chronos-3 uses the vendored Chronos-2 v2.3.2 `chronos2/dataset.py` rather than 3.0.0's; the
  parts it calls are unchanged between the two (bit-exact parity below confirms it).

## Not vendored

TabTune never calls an LLM, so upstream's free-text translator and everything only it uses is
left out:

- `text/bedrock.py` (`BedrockTranslator`, AWS Bedrock through `boto3`)
- `text/translation.py` after line 156 (`Translator`, `TranslationError`); the rest is
  `text/statements.py`
- `text/_prompt.py`, `text/_reply.py`
- `text/prompts/v1/{system.md,user.md,tool.json,clauses.json}`

Text steering still works: the caller writes `Statement`s in a `ForecastTexts` (or loads one
saved by upstream's translator as JSON), and the checkpoint's own encoder embeds them locally.

Also not vendored: `chronos/boto_utils.py` (so an `s3://` checkpoint path raises `ImportError`),
upstream's tests, scripts, notebooks and docs. Upstream ships no fine-tuning for Chronos-3;
TabTune's (`tabtune/models/TimeSeries/chronos3.py`) uses the model's own `forward` loss.

## Behaviour that differs from calling upstream directly (all in the TabTune adapter)

- `cross_learning` defaults to `False` (upstream `predict`: `True`), as for Chronos-2 in TabTune.
- The model is loaded in float32 and then cast as `from_pretrained(dtype=...)` would cast it
  (float16 keeps `_keep_in_fp32_modules` in float32), so fine-tuned weights restore unrounded.
- `trend_differencing` follows the series frequency (daily or coarser) unless set, as
  `predict_df` does; upstream's array API leaves it off.

## Parity

`parity_chronos3.py` (delivered with this integration, not in the package) runs upstream 3.0.0
(transformers 5.27.1) and this copy (transformers 4.57.6) in separate isolated processes on
`chronos-3-tiny` and `chronos-3-mini`: univariate, multivariate with past and known covariates,
`cross_learning` on/off, trend differencing, raw native quantiles, horizons past the decoder,
sum/max/min aggregates over the full horizon and selected steps, embeddings, and TabTune's
`TimeSeriesPipeline` end to end. Every value matched exactly (max |delta| = 0, CPU, float32).
