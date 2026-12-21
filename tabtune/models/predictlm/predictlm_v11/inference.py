# Modified for TabTune (2026-12) from predictlm 11.1.0 / the Hugging Face repos
# zerooneresearch/predictlm-{base-26m,mini-13m}; see ../PROVENANCE.md. Changes are
# marked "TabTune:". Copyright 2026 ZeroOne Research, Apache-2.0 (see ../LICENSE).
"""
v11 inference API — sklearn-style ergonomics for in-context learning.

This is the single front-door users see. Two ways to call it:

    # sklearn-style (recommended for most users)
    from predictlm_v11 import PredictLM
    model = PredictLM.from_pretrained("path/to/v11_step250000.pt")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)              # reg → mean prediction; cls → argmax label
    probs = model.predict_proba(X_test)        # cls → softmax over valid classes

    # one-shot ICL (no .fit() — pass context every call)
    preds = model.predict_with_context(X_train, y_train, X_test)

Auto-detect:
  - y dtype int / low-cardinality → classification
  - y dtype float / high-cardinality → regression
Override with `task_type="regression"` or `"classification"` to fit().

Feature handling:
  - n_features < max_features  → padded with zeros + feature_mask
  - n_features > max_features  → truncated to first max_features columns

Designed to be the import target for HuggingFace Hub downloads. After
publishing the v11 weights, `from_pretrained("zerooneresearch/predictlm-v11")`
will fetch from the hub via `huggingface_hub`.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from .model import PredictLMv11, V11Config
from .heads import (
    standardize_y_per_task,
    decode_bar_distribution,
    cls_predict,
    cls_probs,
)


# TabTune: upstream's ``_setup_v8_compat_stubs`` (which inserted placeholder
# ``predictlm.*`` modules into ``sys.modules`` so pickled v8 config classes could be
# unpickled with ``weights_only=False``) is removed. Checkpoints load with
# ``weights_only=True`` through ``load_checkpoint`` below.

# TabTune: the published checkpoints, pinned to the Hugging Face commits TabTune verified.
HF_CHECKPOINTS = {
    "zerooneresearch/predictlm-base-26m": (
        "v11_final.pt", "d4ededf7525e97ef9bc9ee1f3acac1ffbd3dbf97"),
    "zerooneresearch/predictlm-mini-13m": (
        "v11_06_tiny_final.pt", "b8464497a3c5c9d3f8688d5a52275587b1d05699"),
}

# TabTune: buffers that are rebuilt deterministically in __init__ and are absent
# from the published state dicts.
_NON_CHECKPOINT_BUFFERS = frozenset({"y_embed.freqs", "reg_head.bin_edges", "reg_head.bin_centers"})


def config_from_checkpoint(cfg_dict: dict) -> V11Config:
    """TabTune: build a V11Config from every architecture key the checkpoint stores.

    Upstream copied only d_model / n_layers / n_heads / max_features / max_classes /
    n_bins. The Mini checkpoint also stores ``share_factor=2`` (ALBERT-style layer
    sharing); dropping it built a 16-block model whose 8 unshared blocks stayed at
    random initialisation, so Mini predictions depended on the torch RNG state.
    """
    names = {f.name for f in fields(V11Config)}
    return V11Config(**{k: v for k, v in dict(cfg_dict).items() if k in names})


def load_checkpoint(path: Union[str, Path], map_location="cpu"):
    """TabTune: load a v11 checkpoint safely and strictly.

    Returns ``(model, cfg, step)``. Uses ``torch.load(weights_only=True)`` and the
    EMA weights when present (as upstream). Every parameter must be present.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not (isinstance(payload, dict) and "cfg" in payload and "model" in payload):
        raise ValueError(
            "Checkpoint format not recognized. Expected v11 ckpt with "
            "{'cfg': {...}, 'model': state_dict, 'ema': state_dict, ...}."
        )
    cfg = config_from_checkpoint(payload["cfg"])
    state = payload.get("ema", payload["model"])
    model = PredictLMv11(cfg)
    result = model.load_state_dict(state, strict=False)
    missing = set(result.missing_keys) - _NON_CHECKPOINT_BUFFERS
    if missing or result.unexpected_keys:
        raise ValueError(
            f"Checkpoint {path} does not match its config: missing={sorted(missing)[:5]}, "
            f"unexpected={sorted(result.unexpected_keys)[:5]}"
        )
    return model, cfg, int(payload.get("step", 0))


@dataclass
class PredictLMOutput:
    """Convenience container for a single prediction call."""
    predictions: np.ndarray       # shape [n_query]; reg → float, cls → int label
    probabilities: Optional[np.ndarray] = None   # cls only: [n_query, n_classes]
    task_type: str = "regression"
    n_classes: int = 1


class PredictLM:
    """
    Unified in-context-learning model for tabular regression and classification.

    Usage:
        model = PredictLM.from_pretrained("path/to/checkpoint.pt")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    The model handles regression and classification in one architecture — the
    task type is detected automatically from `y_train`'s dtype and cardinality.

    Performance characteristics:
      - Inference is ~10-50 ms per query batch on a single GPU (A100/H100)
      - Context (X_train, y_train) is cached in memory; no per-query refetch
      - For large `n_test`, calls are batched internally
    """

    DEFAULT_DTYPE = torch.float32
    MAX_CONTEXT_ROWS = 1024
    MAX_QUERY_ROWS_PER_BATCH = 256

    # Auto-Duo: when a PredictLM is loaded from one of these HF repos, the
    # default `.predict()` path silently downloads the partner repo (cached
    # by huggingface_hub) and returns the published Duo+TTT recipe — the
    # 0.751 cls / 0.609 reg result. Disable via `auto_duo=False` to get the
    # raw single-model in-context prediction instead.
    _PARTNER_REPOS = {
        "zerooneresearch/predictlm-mini-13m": "zerooneresearch/predictlm-base-26m",
        "zerooneresearch/predictlm-base-26m": "zerooneresearch/predictlm-mini-13m",
    }

    def __init__(self, model: PredictLMv11, cfg: V11Config, step: int = 0,
                 device: Optional[Union[str, torch.device]] = None,
                 auto_duo: bool = False):  # TabTune: opt-in (upstream default True)
        self._model = model
        self._cfg = cfg
        self._step = step
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        self._device = torch.device(device)
        self._model.to(self._device).eval()
        # Context cache (set by fit())
        self._X_ctx: Optional[np.ndarray] = None
        self._y_ctx: Optional[np.ndarray] = None
        self._task_type: Optional[str] = None
        self._n_classes: int = 1
        self._class_label_map: Optional[dict] = None     # for cls: original label → int
        self._class_label_inv: Optional[dict] = None     # for cls: int → original label
        # Auto-Duo state: set by from_pretrained() when loaded from a known
        # HF repo; raw cache populated by fit(); partner lazy-loaded on
        # first predict() call.
        self._auto_duo: bool = auto_duo
        self._repo_id: Optional[str] = None
        self._partner_cached: Optional["PredictLM"] = None
        self._X_raw_cache: Optional[np.ndarray] = None
        self._y_raw_cache: Optional[np.ndarray] = None

    # ──────────────────────────────────────────────────────────────
    # Loading
    # ──────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        auto_duo: bool = False,  # TabTune: opt-in (upstream default True)
    ) -> "PredictLM":
        """
        Load a v11 checkpoint. Path can be:
          - Local file path: "/path/to/v11_step250000.pt"
          - HuggingFace Hub repo: "zerooneresearch/predictlm-mini-13m"
                                  "zerooneresearch/predictlm-base-26m"

        `auto_duo` (default True): when loading from one of the published
        HF repos, the default `.predict()` path silently downloads the
        partner repo and returns the published Duo+TTT recipe (0.751 cls /
        0.609 reg). Set False to get raw single-model in-context inference.
        """
        # Track the original HF repo id BEFORE we rewrite `path` to the
        # downloaded local file. This lets the auto-Duo path know which
        # partner ckpt to fetch on first .predict().
        orig_repo_id: Optional[str] = None
        if isinstance(path, str) and "/" in path and not Path(path).exists():
            orig_repo_id = path
            try:
                from huggingface_hub import hf_hub_download
                # TabTune: the published repos download at a pinned commit.
                if orig_repo_id in HF_CHECKPOINTS:
                    filename, revision = HF_CHECKPOINTS[orig_repo_id]
                    path = hf_hub_download(
                        repo_id=orig_repo_id, filename=filename, revision=revision
                    )
                else:
                    # Mini ships with v11_06_tiny_final.pt; Base ships with
                    # v11_final.pt. Try the Mini filename first; fall back to
                    # Base's so this loader works against either repo.
                    try:
                        path = hf_hub_download(
                            repo_id=orig_repo_id, filename="v11_06_tiny_final.pt"
                        )
                    except Exception:
                        path = hf_hub_download(
                            repo_id=orig_repo_id, filename="v11_final.pt"
                        )
            except ImportError:
                raise ImportError(
                    "To load from HuggingFace Hub, `pip install huggingface_hub`. "
                    "Or pass a local file path instead."
                )

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # TabTune: weights_only=True, full config (incl. share_factor), strict keys.
        model, cfg, step = load_checkpoint(path, map_location="cpu")

        instance = cls(model, cfg, step=step, device=device, auto_duo=auto_duo)
        instance._repo_id = orig_repo_id
        return instance

    @property
    def step(self) -> int:
        """Training step the loaded checkpoint was saved at."""
        return self._step

    @property
    def cfg(self) -> V11Config:
        """Model configuration."""
        return self._cfg

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def max_features(self) -> int:
        return self._cfg.max_features

    @property
    def max_classes(self) -> int:
        return self._cfg.max_classes

    @property
    def max_context(self) -> int:
        return min(self._cfg.max_context, self.MAX_CONTEXT_ROWS)

    # ──────────────────────────────────────────────────────────────
    # Auto-detection helpers
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _detect_task_type(y: np.ndarray, threshold: int = 10) -> str:
        """Heuristic: int / string / few-unique-values → cls; numeric continuous → reg."""
        y_arr = np.asarray(y)
        # String / object labels are always classification
        if y_arr.dtype.kind in ("U", "S", "O"):
            return "classification"
        # Bool / int dtypes are usually classification (rare exception: large-range int regression)
        if y_arr.dtype.kind in ("i", "u", "b"):
            n_unique = int(np.unique(y_arr).size)
            return "classification" if n_unique <= threshold else "regression"
        # Float: cls only if values are integer-valued AND have few unique values
        valid = y_arr[~np.isnan(y_arr)]
        n_unique = int(np.unique(valid).size)
        if n_unique <= threshold and np.allclose(valid, np.round(valid)):
            return "classification"
        return "regression"

    # ──────────────────────────────────────────────────────────────
    # sklearn-style API
    # ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        task_type: str = "auto",
    ) -> "PredictLM":
        """
        Cache training context for in-context learning.

        Args:
            X: [n_train, n_features] feature matrix (numeric only)
            y: [n_train] labels — float for regression, int/string for cls
            task_type: "auto", "regression", or "classification"
        """
        X_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y)

        # Cache raw inputs so the auto-Duo path can re-pass them through
        # both models' own fit() (each does its own standardization +
        # label encoding). Cheap copies; sizes are at most ~1500 rows.
        self._X_raw_cache = X_arr.copy()
        self._y_raw_cache = np.asarray(y).copy()

        if task_type == "auto":
            task_type = self._detect_task_type(y_arr)
        if task_type not in ("regression", "classification"):
            raise ValueError(f"task_type must be 'auto', 'regression', or 'classification'")

        # Encode cls labels to consecutive ints if needed
        if task_type == "classification":
            unique_labels = sorted(np.unique(y_arr).tolist(), key=lambda x: str(x))
            n_classes = len(unique_labels)
            if n_classes > self._cfg.max_classes:
                raise ValueError(
                    f"Cls task has {n_classes} classes; model supports up to "
                    f"{self._cfg.max_classes}. Reduce class count or use a v12+ model."
                )
            self._class_label_map = {orig: i for i, orig in enumerate(unique_labels)}
            self._class_label_inv = {i: orig for i, orig in enumerate(unique_labels)}
            y_arr = np.array([self._class_label_map[v] for v in y_arr], dtype=np.int64)
            self._n_classes = n_classes
        else:
            self._n_classes = 1
            y_arr = y_arr.astype(np.float32)

        # Standardize X (z-score per feature, fit-time only — query rows are
        # standardized using fit-time stats to avoid distribution shift)
        self._X_mean = X_arr.mean(axis=0, keepdims=True)
        self._X_std = X_arr.std(axis=0, keepdims=True) + 1e-8
        self._X_ctx = np.clip((X_arr - self._X_mean) / self._X_std, -10.0, 10.0)
        self._y_ctx = y_arr
        self._task_type = task_type
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Return point predictions for test rows.

        Reg: returns float predictions (in original y scale).
        Cls: returns the predicted class labels (in original label set).

        When loaded from a published HF repo and `auto_duo=True` (default),
        this runs the released Duo + TTT configuration (a Mini + Base
        ensemble with test-time training; 0.751 classification / 0.609
        regression on the 25-dataset OpenML evaluation). Set `auto_duo=False` at load time
        to disable and get raw single-model in-context prediction.
        """
        if self._can_auto_duo():
            return self._predict_auto_duo(X_test, return_probs=False)
        out = self._predict_internal(X_test, return_probs=False)
        return out.predictions

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """For classification only: return [n_test, n_classes] probability matrix.

        Class index ordering matches `self.classes_`. See `predict()` for
        the auto-Duo behavior on HF-loaded models.
        """
        if self._task_type != "classification":
            raise ValueError("predict_proba() is for classification tasks only.")
        if self._can_auto_duo():
            return self._predict_auto_duo(X_test, return_probs=True)
        out = self._predict_internal(X_test, return_probs=True)
        return out.probabilities

    # ──────────────────────────────────────────────────────────────
    # Auto-Duo: .predict() uses the released Duo + TTT configuration
    # ──────────────────────────────────────────────────────────────

    def _can_auto_duo(self) -> bool:
        return (
            self._auto_duo
            and self._repo_id in self._PARTNER_REPOS
            and self._X_raw_cache is not None
            and self._y_raw_cache is not None
        )

    def _get_or_load_partner(self) -> "PredictLM":
        """Lazy-load the partner ckpt from HF on first predict()."""
        if self._partner_cached is None:
            partner_repo = self._PARTNER_REPOS[self._repo_id]
            # Load partner with auto_duo=False to prevent recursive Duo loops.
            self._partner_cached = PredictLM.from_pretrained(
                partner_repo, device=self._device, auto_duo=False
            )
        return self._partner_cached

    def _predict_auto_duo(self, X_test: np.ndarray, return_probs: bool = False):
        """Predict with the released Duo + TTT configuration."""
        partner = self._get_or_load_partner()
        # Figure out which is the Mini-side and which is the Base-side so
        # `w` (Mini weight) lands on the right model. Reuses the module-
        # level `duo_ttt_predict` to keep the recipe in one place.
        if "mini" in (self._repo_id or ""):
            mini, base = self, partner
        else:
            mini, base = partner, self
        return duo_ttt_predict(
            mini, base,
            self._X_raw_cache, self._y_raw_cache, X_test,
            return_probs=return_probs,
        )

    @property
    def classes_(self) -> np.ndarray:
        """sklearn-compatible: original class labels in canonical order."""
        if self._task_type != "classification" or self._class_label_inv is None:
            raise ValueError("classes_ is only defined after fit() on a cls task.")
        return np.array([self._class_label_inv[i] for i in range(self._n_classes)])

    # ──────────────────────────────────────────────────────────────
    # Single-call form (skips .fit() — useful for benchmark loops)
    # ──────────────────────────────────────────────────────────────

    def predict_with_context(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        task_type: str = "auto",
        return_probs: bool = False,
    ) -> Union[np.ndarray, PredictLMOutput]:
        """
        One-shot ICL: predict on X_test using (X_train, y_train) as context,
        without permanently modifying internal state.

        Useful for benchmarking loops that iterate over many tasks.
        """
        # Save and restore state so we don't leak between calls
        saved = (self._X_ctx, self._y_ctx, self._task_type, self._n_classes,
                 self._class_label_map, self._class_label_inv,
                 getattr(self, "_X_mean", None), getattr(self, "_X_std", None))
        try:
            self.fit(X_train, y_train, task_type=task_type)
            if return_probs and self._task_type == "classification":
                return self.predict_proba(X_test)
            return self.predict(X_test)
        finally:
            (self._X_ctx, self._y_ctx, self._task_type, self._n_classes,
             self._class_label_map, self._class_label_inv,
             self._X_mean, self._X_std) = saved

    # ──────────────────────────────────────────────────────────────
    # Test-Time Training recipe (Real-TabPFN / TabPFN-2.5 style)
    # ──────────────────────────────────────────────────────────────

    def fit_and_predict_with_ttt(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        n_inner: int = 15,
        lr: float = 1e-4,
        inner_train_frac: float = 0.8,
        task_type: str = "auto",
        return_probs: bool = False,
        grad_clip: float = 1.0,
    ) -> Union[np.ndarray, PredictLMOutput]:
        """Test-time training (TTT) inference: fine-tune the model on the
        user-provided training set for `n_inner` inner Adam steps, then
        predict on `X_test`. Model state is RESTORED after, so calling
        this twice with different (X_train, y_train) does not leak.

        Compared to plain `.fit().predict()`, TTT specializes the model
        per task. On the locked 25-dataset OpenML eval, this lifts the
        mean classification accuracy from 0.673 → 0.742 (Mini-v1) /
        0.685 → 0.748 (Base) with no other changes. See model card for
        details.

        Args:
            X_train: [n_train, n_features] feature matrix (numeric only).
            y_train: [n_train] labels — float for reg, int / str for cls.
            X_test:  [n_test, n_features] held-out features to predict on.
            n_inner: Number of inner Adam steps (default 15). 15 is the
                     sweet spot for our 25-task benchmark; values 5-30 work.
            lr: Inner Adam learning rate (default 1e-4 per TabPFN-2.5).
            inner_train_frac: Fraction of X_train used as inner-context
                              during fine-tuning; the rest is inner-val
                              (the model is fit to predict inner-val from
                              inner-train). Default 0.8.
            task_type: "auto", "regression", or "classification".
            return_probs: Cls only — return softmax probs instead of labels.
            grad_clip: Inner-step gradient clipping (default 1.0). Light
                       clip stabilizes TTT.

        Returns:
            Predictions in the same format as `.predict()`. Original
            model state is restored before return.
        """
        import torch.nn.functional as F
        from .heads import (
            standardize_y_per_task, decode_bar_distribution, cls_predict,
            bar_distribution_loss,
        )

        if n_inner <= 0:
            # Degenerates to plain in-context inference
            return self.predict_with_context(
                X_train, y_train, X_test, task_type=task_type,
                return_probs=return_probs)

        # 1. Cache a snapshot of all trainable weights so we can restore.
        orig_state = {
            k: v.detach().clone()
            for k, v in self._model.state_dict().items()
        }

        # 2. Set up the user context the same way `.fit` does (so X is
        #    standardized and y labels are encoded). We piggyback on
        #    self.fit() because it already does the bookkeeping.
        saved = (self._X_ctx, self._y_ctx, self._task_type, self._n_classes,
                 self._class_label_map, self._class_label_inv,
                 getattr(self, "_X_mean", None), getattr(self, "_X_std", None))
        self.fit(X_train, y_train, task_type=task_type)
        X_ctx_full = self._X_ctx          # already standardized
        y_ctx_full = self._y_ctx          # cls: int-encoded; reg: float
        tt = self._task_type
        n_cls = self._n_classes
        n_train = len(X_ctx_full)
        n_feat = min(X_ctx_full.shape[1], self._cfg.max_features)
        X_ctx_full = X_ctx_full[:, :n_feat]

        # 3. Set up inner optimizer (fresh each call; never carries state)
        try:
            optimizer = torch.optim.Adam(
                [p for p in self._model.parameters() if p.requires_grad],
                lr=lr,
            )
            rng = np.random.RandomState(123)
            n_inner_ctx = min(int(inner_train_frac * n_train), 384)
            n_inner_val = max(1, n_train - n_inner_ctx)

            self._model.train()
            for step in range(n_inner):
                perm = rng.permutation(n_train)
                idx_ctx = perm[:n_inner_ctx]
                idx_val = perm[n_inner_ctx:n_inner_ctx + n_inner_val]
                X_in_ctx = X_ctx_full[idx_ctx]
                y_in_ctx = y_ctx_full[idx_ctx]
                X_in_val = X_ctx_full[idx_val]
                y_in_val = y_ctx_full[idx_val]

                X_in_ctx_t = torch.from_numpy(X_in_ctx).float().unsqueeze(0).to(self._device)
                X_in_val_t = torch.from_numpy(X_in_val).float().unsqueeze(0).to(self._device)
                feat_mask = torch.zeros(1, n_feat, dtype=torch.bool, device=self._device)

                if tt == "regression":
                    y_in_ctx_t = torch.from_numpy(y_in_ctx).float().unsqueeze(0).to(self._device)
                    y_in_val_t = torch.from_numpy(y_in_val).float().unsqueeze(0).to(self._device)
                    y_ctx_s, y_val_s, mu, sigma = standardize_y_per_task(
                        y_in_ctx_t.float(), y_in_val_t.float())
                    logits = self._model(X_in_ctx_t, y_ctx_s, X_in_val_t,
                                          feat_mask, task_type="regression")
                    loss = bar_distribution_loss(logits, y_val_s,
                                                  self._model.reg_head)
                else:
                    y_in_ctx_t = torch.from_numpy(
                        y_in_ctx.astype(np.int64)).long().unsqueeze(0).to(self._device)
                    y_in_val_t = torch.from_numpy(
                        y_in_val.astype(np.int64)).long().unsqueeze(0).to(self._device)
                    logits = self._model(X_in_ctx_t, y_in_ctx_t, X_in_val_t,
                                          feat_mask, task_type="classification")
                    B, N, C = logits.shape
                    arange_C = torch.arange(C, device=self._device)[None, :]
                    valid = arange_C < n_cls
                    valid_full = valid[:, None, :].expand(B, N, C)
                    logits_m = logits.masked_fill(~valid_full, -1e9)
                    loss = F.cross_entropy(
                        logits_m.reshape(-1, C), y_in_val_t.reshape(-1))

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), grad_clip)
                optimizer.step()

            # 4. Predict on the actual test set using the fine-tuned weights
            #    with the FULL user-provided train as context.
            self._model.eval()
            out = self._predict_internal(X_test, return_probs=return_probs)
        finally:
            # 5. Restore original model weights AND the cached context state
            self._model.load_state_dict(orig_state)
            (self._X_ctx, self._y_ctx, self._task_type, self._n_classes,
             self._class_label_map, self._class_label_inv,
             self._X_mean, self._X_std) = saved

        if return_probs and tt == "classification":
            return out.probabilities
        return out.predictions

    # ──────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────

    def _predict_internal(self, X_test: np.ndarray, return_probs: bool) -> PredictLMOutput:
        if self._X_ctx is None:
            raise RuntimeError("Call fit() before predict().")

        X_test = np.ascontiguousarray(np.asarray(X_test, dtype=np.float32))
        # Apply same standardization as fit-time (no leak)
        X_test_z = np.clip((X_test - self._X_mean) / self._X_std, -10.0, 10.0)
        n_test = X_test_z.shape[0]
        n_features = X_test_z.shape[1]

        # Truncate features beyond max_features (silent — can't avoid)
        if n_features > self._cfg.max_features:
            X_ctx_t = self._X_ctx[:, : self._cfg.max_features]
            X_test_t = X_test_z[:, : self._cfg.max_features]
            n_features = self._cfg.max_features
        else:
            X_ctx_t = self._X_ctx
            X_test_t = X_test_z

        # Cap context size (use the most recent rows if too many)
        if X_ctx_t.shape[0] > self.max_context:
            ctx_idx = np.random.RandomState(getattr(self, "_context_seed", 42)).choice(
                X_ctx_t.shape[0], self.max_context, replace=False,
            )
            X_ctx_use = X_ctx_t[ctx_idx]
            y_ctx_use = self._y_ctx[ctx_idx]
        else:
            X_ctx_use = X_ctx_t
            y_ctx_use = self._y_ctx

        # Batch the queries to stay within VRAM
        all_preds = []
        all_probs = [] if return_probs else None
        for q_start in range(0, n_test, self.MAX_QUERY_ROWS_PER_BATCH):
            q_end = min(q_start + self.MAX_QUERY_ROWS_PER_BATCH, n_test)
            X_q = X_test_t[q_start:q_end]
            preds, probs = self._predict_batch(X_ctx_use, y_ctx_use, X_q, return_probs)
            all_preds.append(preds)
            if return_probs:
                all_probs.append(probs)

        preds_arr = np.concatenate(all_preds, axis=0)
        probs_arr = np.concatenate(all_probs, axis=0) if return_probs else None

        # Map cls predictions back to original labels
        if self._task_type == "classification" and self._class_label_inv is not None:
            preds_arr = np.array(
                [self._class_label_inv[int(p)] for p in preds_arr],
                dtype=object if not all(
                    isinstance(v, (int, np.integer)) for v in self._class_label_inv.values()
                ) else None,
            )

        return PredictLMOutput(
            predictions=preds_arr,
            probabilities=probs_arr,
            task_type=self._task_type or "regression",
            n_classes=self._n_classes,
        )

    @torch.no_grad()
    def _predict_batch(
        self,
        X_ctx: np.ndarray,
        y_ctx: np.ndarray,
        X_q: np.ndarray,
        return_probs: bool,
    ):
        device = self._device
        X_ctx_t = torch.from_numpy(X_ctx).float().unsqueeze(0).to(device)
        X_q_t = torch.from_numpy(X_q).float().unsqueeze(0).to(device)
        if self._task_type == "regression":
            y_ctx_t = torch.from_numpy(y_ctx).float().unsqueeze(0).to(device)
        else:
            y_ctx_t = torch.from_numpy(y_ctx.astype(np.int64)).long().unsqueeze(0).to(device)

        feat_mask = torch.zeros(1, X_ctx_t.shape[-1], dtype=torch.bool, device=device)

        if self._task_type == "regression":
            y_ctx_s, _, mu, sigma = standardize_y_per_task(y_ctx_t.float())
            logits = self._model(X_ctx_t, y_ctx_s, X_q_t, feat_mask, task_type="regression")
            preds = decode_bar_distribution(
                logits, self._model.reg_head, mode="mean", y_mean=mu, y_std=sigma,
            ).squeeze(0).cpu().numpy()
            return preds, None
        else:
            logits = self._model(X_ctx_t, y_ctx_t, X_q_t, feat_mask, task_type="classification")
            n_classes_t = torch.tensor([self._n_classes], dtype=torch.int64, device=device)
            if return_probs:
                probs = cls_probs(logits, n_classes_t).squeeze(0)[:, : self._n_classes].cpu().numpy()
                preds = probs.argmax(axis=-1)
                return preds, probs
            else:
                preds = cls_predict(logits, n_classes_t).squeeze(0).cpu().numpy()
                return preds, None

    # ──────────────────────────────────────────────────────────────
    # Diagnostics
    # ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        ctx = "no context" if self._X_ctx is None else (
            f"{self._X_ctx.shape[0]} ctx rows × {self._X_ctx.shape[1]} features, "
            f"task={self._task_type}, n_classes={self._n_classes}"
        )
        return (
            f"PredictLM(d_model={self._cfg.d_model}, n_layers={self._cfg.n_layers}, "
            f"max_features={self._cfg.max_features}, max_classes={self._cfg.max_classes}, "
            f"step={self._step}, device={self._device}, {ctx})"
        )


# ─── Duo + TTT recipe (Mini + Base ensemble) ────────────────────────────────


def duo_ttt_predict(
    mini: "PredictLM",
    base: "PredictLM",
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    w: Optional[float] = None,
    n_inner: int = 15,
    lr: float = 1e-4,
    task_type: str = "auto",
    return_probs: bool = False,
) -> np.ndarray:
    """The released PredictLM v1 configuration: Duo (Mini + Base) + TTT.

    For each task:
      1. TTT-finetune Mini on (X_train, y_train) → softmax probs on X_test.
      2. TTT-finetune Base on (X_train, y_train) → softmax probs on X_test.
      3. Ensemble:  p = w * p_mini + (1 - w) * p_base.

    Defaults: w = 0.40 for classification, 0.25 for regression (these were
    the optima on our locked 25-dataset OpenML eval; pass `w` explicitly
    to override). On that benchmark this recipe hits **0.751 mean cls
    accuracy / 0.609 mean reg R²** — a +7.8 / +7.3 percentage-point lift
    over zero-tuning Mini-v1 alone.

    Args:
        mini: A `PredictLM` instance loaded from `predictlm-mini-13m`.
        base: A `PredictLM` instance loaded from `predictlm-base-26m`.
        X_train, y_train, X_test: standard sklearn-style table inputs.
        w: Mini logit weight. None → 0.40 (cls) or 0.25 (reg). Pass a
           float to override.
        n_inner, lr: passed to TTT inner loop (defaults 15, 1e-4).
        task_type: "auto" (default), "regression", or "classification".
        return_probs: classification only — return softmax probs.

    Returns:
        Predictions (or probs) in the same shape as `mini.predict(X_test)`.
        Both models' internal weights are restored to their pre-call state.
    """
    # Determine task type from y_train if "auto" (use mini's detector;
    # both models share the same _detect_task_type implementation).
    if task_type == "auto":
        task_type = mini._detect_task_type(np.asarray(y_train))

    if w is None:
        w = 0.40 if task_type == "classification" else 0.25
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"w must be in [0, 1]; got {w}")

    # Get probs from each TTT-finetuned model. We re-use the public
    # `fit_and_predict_with_ttt(... return_probs=True)` API to keep state
    # save/restore in one place. For regression, `return_probs=True`
    # returns the predicted point estimates (the ensemble is over those —
    # a softmax-over-bins ensemble of two different bar-dist heads is
    # less clean than averaging the decoded means).
    if task_type == "classification":
        p_mini = mini.fit_and_predict_with_ttt(
            X_train, y_train, X_test, n_inner=n_inner, lr=lr,
            task_type=task_type, return_probs=True)
        p_base = base.fit_and_predict_with_ttt(
            X_train, y_train, X_test, n_inner=n_inner, lr=lr,
            task_type=task_type, return_probs=True)
        p_ens = w * p_mini + (1.0 - w) * p_base
        if return_probs:
            return p_ens
        preds_int = p_ens.argmax(axis=-1)
        # Decode back to original cls labels via Mini's label map
        # (both models' fit() encoded the SAME y_train → same map).
        if mini._class_label_inv is not None:
            return np.array([mini._class_label_inv[int(i)] for i in preds_int])
        return preds_int
    else:
        # Regression: average decoded point predictions (in original y scale)
        y_mini = mini.fit_and_predict_with_ttt(
            X_train, y_train, X_test, n_inner=n_inner, lr=lr,
            task_type=task_type)
        y_base = base.fit_and_predict_with_ttt(
            X_train, y_train, X_test, n_inner=n_inner, lr=lr,
            task_type=task_type)
        return w * y_mini + (1.0 - w) * y_base


# ─── helpers ─────────────────────────────────────────────────────────────────


def _pd_isnull_mask(y_arr: np.ndarray) -> np.ndarray:
    """NaN-mask for object/non-numeric arrays."""
    if y_arr.dtype.kind in ("i", "u", "b"):
        return np.zeros(y_arr.shape, dtype=bool)
    if y_arr.dtype.kind == "O":
        return np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in y_arr])
    return np.isnan(y_arr.astype(float))


# ─── self-test ───────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import tempfile, os, sys as _sys

    # Build a fresh untrained model for the smoke test (real users load_pretrained)
    cfg = V11Config(d_model=64, n_layers=4, n_heads=4, n_bins=256, max_features=32)
    model = PredictLMv11(cfg)
    # Save as v11-format ckpt
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        torch.save({
            "step": 0, "cfg": vars(cfg),
            "model": model.state_dict(),
            "ema": model.state_dict(),
        }, f.name)
        ckpt_path = f.name

    print(f"Loading {ckpt_path}...")
    pl = PredictLM.from_pretrained(ckpt_path, device="cpu")
    print(pl)

    rng = np.random.default_rng(0)

    # ─── reg ─────────────────────────────────────────────────────────────
    n_train, n_test, n_feat = 100, 20, 8
    X_tr = rng.normal(size=(n_train, n_feat)).astype(np.float32)
    y_tr = (X_tr[:, 0] - 0.5 * X_tr[:, 1] + 0.1 * rng.normal(size=n_train)).astype(np.float32)
    X_te = rng.normal(size=(n_test, n_feat)).astype(np.float32)

    pl.fit(X_tr, y_tr)            # auto-detects regression
    print(f"\nReg fit: {pl}")
    preds = pl.predict(X_te)
    print(f"  reg preds shape: {preds.shape}, dtype: {preds.dtype}")
    print(f"  first 3: {preds[:3]}")

    # ─── cls ─────────────────────────────────────────────────────────────
    y_tr_cls = (rng.normal(size=n_train) > 0).astype(np.int64)
    pl.fit(X_tr, y_tr_cls)        # auto-detects classification
    print(f"\nCls fit: {pl}")
    preds_cls = pl.predict(X_te)
    probs = pl.predict_proba(X_te)
    print(f"  cls preds: {preds_cls[:5]}, probs shape: {probs.shape}")
    print(f"  classes_: {pl.classes_}")

    # ─── multi-class with string labels ─────────────────────────────────
    labels = np.array(["red", "green", "blue"])[
        rng.integers(0, 3, size=n_train)
    ]
    pl.fit(X_tr, labels)
    print(f"\nMulti-cls (string labels) fit: {pl}")
    preds_str = pl.predict(X_te)
    print(f"  preds: {preds_str[:5]}, classes_: {pl.classes_}")

    # ─── one-shot form ──────────────────────────────────────────────────
    one_shot = pl.predict_with_context(X_tr, y_tr, X_te)
    print(f"\nOne-shot reg preds: {one_shot[:3]}")

    # cleanup
    os.unlink(ckpt_path)
    print("\n[OK] inference API self-test passed")
