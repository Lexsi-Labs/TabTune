# Provenance of `tabtune/models/tabdpt`

| | |
|---|---|
| Upstream | https://github.com/layer6ai-labs/TabDPT-inference |
| Version | `tabdpt==1.3.2` (PyPI), tag `v1.3.2`, commit `bd03b004cd66fb45f77539036fdd9c187c3f5493` (2026-11-02). The PyPI sdist/wheel `src/tabdpt` is byte-identical to the tag. |
| Code licence | Apache-2.0 (`LICENSE`, copied from the repository) |
| Weights | https://huggingface.co/Layer6/TabDPT, file `tabdpt1_3.safetensors` (252,233,296 bytes, sha256 `97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb`), revision pinned to `a5ca6e01c0fa09ec68c73e958e5199d1932abb3a`. Apache-2.0 (model card). |
| Replaces | TabTune <= 0.2.4 vendored `tabdpt` 1.1.11 (`tabdpt1_1.safetensors`) with TabTune edits made directly in the upstream files. |

Upstream `main` after `v1.3.2` (`3cef828`, 2026-11-12) only adds `self_training.py` (few-shot
pseudo-labelling) and an example; it does not change the files vendored here.

## Files

| File | Status | Notes |
|---|---|---|
| `estimator.py` | verbatim | |
| `classifier.py` | verbatim | |
| `regressor.py` | verbatim | |
| `bar_distribution.py` | verbatim | |
| `model.py` | modified | `TabDPTModel.load` builds `cls(...)` instead of `TabDPTModel(...)`, so TabTune's subclass loads through it (1 line + comment). |
| `utils.py` | modified | `import faiss` moved from module level into `FAISS.__init__` with an `ImportError` hint, so importing TabTune does not import faiss (only `context_reduction="retrieval"` needs it). |
| `LICENSE` | verbatim | |
| `NOTICE` | TabTune | Attribution and weights licence. |
| `__init__.py` | TabTune | Exports upstream's public names plus TabTune's classes. |
| `tabtune_support.py` | TabTune | Estimators, lazy pinned loading, legacy call convention, episodic fine-tuning, LoRA tables. |

Not vendored: `explain.py` (integrated gradients; needs `captum`), the examples, tests,
`paper_evaluation.py` and `tabdpt_datasets/`.

## Behaviour that differs from calling upstream directly (all in `tabtune_support.py`)

- The checkpoint is read on first use of `.model` (fit, predict, or a fine-tuner), not in
  `__init__`; it is downloaded with `hf_hub_download(revision=DEFAULT_REVISION, cache_dir=...)`
  or read from `model_path` / `model_weight_path`; `allow_auto_download=False` forbids network.
  A v1.1 or v1.2 checkpoint is refused with a clear error (their parameter names differ).
- Upstream's `_get_faiss_knn_indices` sets `index.seed` on a flat faiss index; faiss >= 1.13
  rejects unknown attributes (upstream pins faiss < 1.13). The override builds the same exact
  index without that assignment (flat search is deterministic, so results are unchanged).
  This replaces TabTune 0.2.x's import-time monkeypatch of `faiss.IndexFlatL2/IP`.
- `n_ensembles`, `temperature`, `context_size`, `permute_classes`, `seed` and `batch_size` are
  constructor parameters and the defaults of `predict` / `predict_proba` /
  `ensemble_predict_proba`. `context_size` defaults to 2048 (upstream: all rows) and `seed` to
  0 (upstream: `None`, i.e. a fresh random ensemble every call); `verbose` defaults to `False`.
- `TabDPTTabTuneClassifier.predict_proba` is the ensembled prediction (upstream's is a single
  forward pass; that path is still used for `return_logits` / `class_perm` and inside the
  ensemble). Labels are encoded at `fit` and decoded by `predict`.
- `TabDPTTabTuneModel.forward` additionally accepts the v1.1 convention
  `forward(x_src, y_src[..., None], task="cls"|"reg")` used by TabTune's existing `sft`,
  `meta-learning` and `turn_by_turn` fine-tuners.
