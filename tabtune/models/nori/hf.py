"""Hugging Face checkpoint helpers (TabTune-trimmed copy of ``synthefy_nori.hf``).

TabTune changes, relative to synthefy-nori 0.25.0:

* every released checkpoint is pinned to the exact Hub commit it was verified at
  (:data:`NORI_REVISIONS`), so a re-uploaded ``nori.pt`` cannot change predictions;
* the extra ``config.json`` request that upstream makes after every checkpoint
  download, only so the Hub counts the download, is removed (no download counting);
* the ``SYNTHEFY_NORI_HF_REPO`` / ``SYNTHEFY_NORI_HF_FILENAME`` environment overrides,
  the upload/CLI helpers and the LimiX training-filter download are not vendored.
"""

from __future__ import annotations

DEFAULT_CHECKPOINT_FILENAME = "nori.pt"

# Model-variant registry: friendly name -> Hugging Face repo id. Upstream requires a size;
# TabTune's estimator defaults to "nori-1-5". An unknown name is treated as a raw repo id.
NORI_MODELS = {
    "nori-6m": "Synthefy/Nori",  # ~5.9M base
    # Nori 1.5: ~20.8M Model v3 (two-phase encoder).
    "nori-1-5": "Synthefy/Nori-1-5",
    "nori-30m": "Synthefy/Nori-30M",  # ~29.2M scaling-law variant
    "nori-100m": "Synthefy/Nori-100M",  # ~98.3M scaling-law variant
}

#: Hub commit each released repo is pinned to (checked 2026-12-15 via the Hub API).
NORI_REVISIONS = {
    "Synthefy/Nori": "1aca005143362552bb56c62e110ab77767cf4f77",
    "Synthefy/Nori-1-5": "67cfc16070d439990522e2a394fbb4f19273baaa",
    "Synthefy/Nori-30M": "63c9f7facf9fb32c37ce3fc2fba331d524696318",
    "Synthefy/Nori-100M": "467ae9704fb0ab328c0d2f850602c27123928b48",
}


def _is_thinking_model(model: str) -> bool:
    """Return ``True`` if ``model`` names a Nori Thinking (hosted-API-only) variant."""
    return "thinking" in model.lower()


def resolve_model_repo(model: str | None) -> str:
    """Map a variant name to its HF repo id; anything else is returned unchanged.

    ``None`` or a bare ``"nori"`` raises (pick one of :data:`NORI_MODELS`), as does a Nori
    Thinking selector, which has no downloadable checkpoint.
    """
    if model is None or model == "nori":
        raise ValueError(
            "model is required and must name a size -- choose one of: "
            f"{', '.join(NORI_MODELS)}. There is no bare 'nori' default."
        )
    if _is_thinking_model(model):
        raise ValueError(
            f"model={model!r} selects a Nori Thinking (test-time-compute) variant, which runs "
            "only on the hosted Synthefy API and has no local checkpoint. Select one of "
            f"{', '.join(repr(name) for name in NORI_MODELS)}."
        )
    return NORI_MODELS.get(model, model)


class CheckpointAccessError(RuntimeError):
    """Raised when the Hugging Face checkpoint cannot be downloaded due to auth."""


def _access_error_message(repo_id: str) -> str:
    return (
        f"Could not download '{repo_id}' from the Hugging Face Hub: access denied.\n"
        f"Provide a token via `export HF_TOKEN=hf_...`, `hf auth login` or token=..., "
        f"or pass model_path=... to load a local checkpoint."
    )


def download_checkpoint(
    repo_id: str | None = None,
    filename: str = DEFAULT_CHECKPOINT_FILENAME,
    *,
    model: str | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> str:
    """Download (or find in the cache) a checkpoint and return its local path.

    ``model`` selects a registry variant (e.g. ``"nori-6m"``) and overrides ``repo_id``.
    ``revision=None`` uses the pinned commit for released repos.
    """
    if model is not None:
        repo_id = resolve_model_repo(model)
    elif repo_id is None:
        raise ValueError(
            "download_checkpoint requires model= "
            f"({'/'.join(repr(name) for name in NORI_MODELS)}) or an explicit repo_id="
        )
    if revision is None:
        revision = NORI_REVISIONS.get(repo_id)
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError as exc:
        raise ImportError("Install huggingface-hub to download checkpoints.") from exc

    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            force_download=force_download,
            local_files_only=local_files_only,
        )
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        raise CheckpointAccessError(_access_error_message(repo_id)) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise CheckpointAccessError(_access_error_message(repo_id)) from exc
        raise


__all__ = [
    "CheckpointAccessError",
    "DEFAULT_CHECKPOINT_FILENAME",
    "NORI_MODELS",
    "NORI_REVISIONS",
    "download_checkpoint",
    "resolve_model_repo",
]
