# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Load FirePFN checkpoints.

Release checkpoints: ``{"format": "firepfn-v1", "config": {...}, "meta": {...},
"state_dict": {...}}`` -- plain tensors, the complete model config and string metadata, loaded
with ``weights_only=True``.

TabTune modifications (see PROVENANCE.md): ``torch.load`` always uses ``weights_only=True`` (the
upstream fallback to ``weights_only=False`` for training checkpoints is removed); the Hub
revision is pinned to the current commit of ``LUHAI/FirePFN`` and ``cache_dir`` /
``local_files_only`` are forwarded to ``hf_hub_download``; regressor-weight helpers and the
release-export tool are dropped.
"""
from __future__ import annotations

import contextlib
import os

import torch
from torch import nn

from .model import FirePFN

RELEASE_FORMAT = "firepfn-v1"

# Released weights on the Hugging Face Hub (used when no model_path is given).
HF_REPO_ID = "LUHAI/FirePFN"
HF_FILENAME = "fire-pfn.ckpt"
# TabTune: current Hub commit (2026-11-28). The checkpoint blob is byte-identical to upstream's
# pin 30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6 (same sha256 etag); later commits only changed
# README/LICENSE files.
HF_REVISION = "c8316693a5d194eed061b16795769a60e4581ee7"
HF_CHECKPOINT_SHA256 = "26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238"


def default_model_path(cache_dir: str | None = None, revision: str | None = None,
                       local_files_only: bool = False) -> str:
    """Local path of the released checkpoint, downloaded from the Hugging Face Hub on first use
    (cached by huggingface_hub). ``FIREPFN_MODEL_PATH`` overrides it with a local file."""
    local = os.environ.get("FIREPFN_MODEL_PATH")
    if local:
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, revision=revision or HF_REVISION,
                           cache_dir=cache_dir, local_files_only=local_files_only)


def _read(path: str) -> tuple[dict, dict, dict]:
    """-> (config, state_dict, meta) of a release checkpoint (``weights_only=True`` only)."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # TabTune: no weights_only=False fallback
        raise RuntimeError(
            f"Could not load FirePFN checkpoint {path!r} with torch.load(weights_only=True): {e}. "
            "Only release checkpoints (format 'firepfn-v1': tensors, config and string metadata) "
            "are supported; training checkpoints that need full unpickling are not."
        ) from e
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"{path!r} is not a FirePFN checkpoint (got {type(ckpt).__name__})")
    if ckpt.get("format") == RELEASE_FORMAT:
        return dict(ckpt["config"]), ckpt["state_dict"], dict(ckpt.get("meta", {}))
    if "model_state_dict" in ckpt:  # a training checkpoint that happens to be weights_only-safe
        state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
                 for k, v in ckpt["model_state_dict"].items() if not k.startswith("criterion.")}
        return dict(ckpt["config"]), state, {}
    raise RuntimeError(f"{path!r}: unknown checkpoint layout (keys: {sorted(ckpt)[:8]})")


@contextlib.contextmanager
def _skip_init():
    """No-op ``torch.nn.init`` while building a model whose tensors are all replaced by the
    checkpoint's (or re-initialised by ``init_nonpersistent_buffers``)."""
    names = [n for n in dir(nn.init)
             if n.endswith("_") and not n.startswith("_") and callable(getattr(nn.init, n))]
    saved = {n: getattr(nn.init, n) for n in names}
    for n in names:
        setattr(nn.init, n, lambda tensor, *args, **kwargs: tensor)
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(nn.init, n, fn)


def load_model(path: str, device: str = "cpu") -> tuple[FirePFN, dict]:
    """-> (model in eval mode on `device`, complete model config)."""
    config, state, _ = _read(path)
    # The random initialisation in from_config (~0.16 s for 56M parameters) would be overwritten:
    # build with torch.nn.init skipped (parameters are allocated, not filled) and take the
    # checkpoint's tensors (assign=True). Built on the CPU, not the meta device: Python-level
    # arithmetic on meta tensors runs through torch._refs, which imports all of torch._dynamo
    # (~0.7 s of every fresh process).
    with _skip_init():
        model = FirePFN.from_config(config)
    model.load_state_dict(state, strict=True, assign=True)    # every parameter / persistent buffer
    left = []
    for name, module in model.named_modules():   # buffers that checkpoints do not store
        if hasattr(module, "init_nonpersistent_buffers"):
            module.init_nonpersistent_buffers()
        elif module._non_persistent_buffers_set:
            left += [f"{name}.{b}" for b in module._non_persistent_buffers_set]
    if left:
        raise RuntimeError(f"not in the checkpoint and not re-initialised: {left}")
    model.to(device).eval()
    return model, FirePFN.resolve_config(config)
