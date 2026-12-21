# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""scikit-learn interface of FirePFN.

    from firepfn import FirePFNClassifier
    clf = FirePFNClassifier().fit(X_train, y_train)   # released weights from Hugging Face
    proba = clf.predict_proba(X_test)

``fit`` preprocesses the training rows and encodes them once per ensemble member (encoder, label
embedding, backbone); ``predict_proba`` only encodes the query rows and cross-attends to that
cache.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import sklearn.base
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

# Loaded models, keyed by (model_path, device): fitting many classifiers (e.g. the base problems of
# a class decomposition) loads the weights once.
_model_cache: dict = {}


def _disjoint_parts(y: np.ndarray, k: int, seed: int) -> list:
    """Split range(len(y)) into k disjoint class-stratified parts (sorted index arrays): every
    class's rows are shuffled and dealt round-robin from a random offset, so all parts have the
    same class proportions. Rows of a class with fewer than k rows go into every part, so that
    every part holds every class."""
    rng = np.random.RandomState(seed)
    parts = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        if len(idx) < k:
            for p in parts:
                p.append(idx)
            continue
        off = rng.randint(k)
        for j in range(k):
            parts[j].append(idx[(j - off) % k::k])
    return [np.sort(np.concatenate(p)) for p in parts]


def _full_windows(y: np.ndarray, n_members: int, rows: int, seed: int) -> list:
    """n_members class-stratified subsets of ``rows`` rows each that overlap as little as
    possible: the rows are put in a cyclic class-interleaved order (every class's rows shuffled
    and spread evenly over the cycle, so any window holds the class proportions), and member j
    takes the window of ``rows`` rows starting at j * N / n_members. Windows are disjoint when
    n_members * rows <= N; otherwise the overlap is spread evenly. Rows of a class with fewer
    than ceil(N / rows) rows go into every subset, so that every subset holds every class."""
    rng = np.random.RandomState(seed)
    k = -(-len(y) // rows)
    keys, order, rare = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        if len(idx) < k:
            rare.append(idx)
            continue
        order.append(idx)
        keys.append((np.arange(len(idx)) + rng.rand()) / len(idx))
    order = np.concatenate(order)
    keys = np.concatenate(keys)
    order = order[np.lexsort((rng.rand(len(keys)), keys))]
    rare = np.concatenate(rare) if rare else np.zeros(0, dtype=np.int64)
    n = len(order)
    w = min(rows - len(rare), n)
    out = []
    for j in range(n_members):
        start = (j * n) // n_members
        sel = order[(start + np.arange(w)) % n]
        out.append(np.sort(np.concatenate([sel, rare])))
    return out


def _member_batch_rows() -> int:
    """Context rows (members x rows) one batched context-cache build may use."""
    v = os.environ.get("FIREPFN_MEMBER_BATCH_ROWS")
    if v:
        return int(v)
    from .model.stream_infer import stream_ctx_rows
    return stream_ctx_rows() or 262144


class FirePFNClassifier(ClassifierMixin, BaseEstimator):
    """FirePFN classifier.

    Parameters
    ----------
    model_path : str or None, default=None
        Checkpoint file (release or training format, see firepfn.loading). None downloads the
        released weights from the Hugging Face Hub (``LUHAI/FirePFN``, cached after the first
        call; the environment variable ``FIREPFN_MODEL_PATH`` points to a local file instead).
    n_estimators : int, default=2
        Ensemble members; each sees its own circular class shift, feature shift and context-row
        shift of the data (see firepfn.ensemble). Logits are averaged.
    max_features : int, default=200
        Feature budget: wider tables are reduced to this many columns by ``feature_selection``;
        also the reference of the feature-count scaling.
    feature_selection : str, default="f_classif_sub"
        See firepfn.preprocessing.make_preprocessing_pipeline.
    softmax_temperature : float, default=1.0
        Logits are divided by this before the softmax.
    average_logits : bool, default=True
        Average member logits (True) or probabilities (False).
    feature_shift, row_shift : bool, default=True
        Use feature / context-row shifts across ensemble members.
    many_class_strategy : {"tree", "ecoc", "ovr", "error"}, default="tree"
        More classes than the model's 10 outputs. "tree": a balanced class tree with at most 10
        classes per node (firepfn.class_tree); every node is fitted on the rows of its own classes
        and branch probabilities multiply along the path (fast: no full-table pass per base
        problem). "ecoc" (error-correcting output codes: more accurate, slower) and "ovr"
        (one-vs-rest) decompose into base problems that are each fitted by a copy of this
        classifier on all rows (firepfn.many_class). "error" raises instead.
    many_class_kwargs : dict or None
        Options for ClassDecomposition ("ecoc", "ovr"), e.g. {"n_columns": 12} for "ecoc".
    max_context_rows : int or None, default=100_000
        Context rows per ensemble member. Larger training sets are subsampled as
        ``context_sampling`` says. FirePFN was trained on contexts of up to 32,768 rows; beyond
        ~100k rows more context no longer pays for its cost. None uses every training row (linear
        cost, runs to millions of rows on one GPU).
    context_sampling : {"disjoint", "shared"}, default="disjoint"
        How a training set of more than ``max_context_rows`` rows is subsampled. "disjoint": it is
        split into ceil(n_rows / max_context_rows) disjoint class-stratified parts (seeded by
        ``random_state``) and member j is fitted on part j (parts are reused, with new shifts, when
        there are more members than parts); every member has its own preprocessing. "shared": one
        stratified random subset of ``max_context_rows`` rows for all members.
    precision : {"bf16", "fp16", "fp32"}, default="bf16"
        Autocast precision on GPU.
    device : str or None
        None picks CUDA when available.
    random_state : int, default=42
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_estimators: int = 2,
        max_features: int = 200,
        feature_selection: str = "f_classif_sub",
        softmax_temperature: float = 1.0,
        average_logits: bool = True,
        feature_shift: bool = True,
        row_shift: bool = True,
        many_class_strategy: str = "tree",
        many_class_kwargs: Optional[dict] = None,
        max_context_rows: Optional[int] = 100_000,
        context_sampling: str = "disjoint",
        precision: str = "bf16",
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.feature_selection = feature_selection
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits
        self.feature_shift = feature_shift
        self.row_shift = row_shift
        self.many_class_strategy = many_class_strategy
        self.many_class_kwargs = many_class_kwargs
        self.max_context_rows = max_context_rows
        self.context_sampling = context_sampling
        self.precision = precision
        self.device = device
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self, device: str):
        from .loading import default_model_path, load_model
        path = self.model_path if self.model_path is not None else default_model_path()
        key = (path, device)
        if key not in _model_cache:
            # fla kernels otherwise re-autotune at every new context-size class.
            # TabTune: only on CUDA with triton (the patch imports triton; CPU uses torch kernels).
            from .model.kernels import triton_available
            if str(device).startswith("cuda") and triton_available():
                from .model.fla_autotune import patch as _patch_fla
                _patch_fla()
            _model_cache[key] = load_model(path, device=device)
        if _model_cache[key][0].regression:
            raise ValueError(f"{path} is a regression checkpoint; use FirePFNRegressor")
        return _model_cache[key]

    def _autocast(self):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision)
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"precision must be 'bf16', 'fp16' or 'fp32', got {self.precision!r}")
        return torch.amp.autocast("cuda", enabled=dtype is not None and self.device_ != "cpu",
                                  dtype=dtype or torch.float16)

    # ------------------------------------------------------------------ #
    #  warm-up
    # ------------------------------------------------------------------ #

    def warmup(self, *, force: bool = False) -> dict:
        """Prepare this process for fits with these settings, without seeing any data: load the
        network (kept per process) and, on a GPU without shipped kernel configurations, autotune
        every Triton kernel key a fit can reach (firepfn.model.kernel_sweep). The first fit does
        the same on its own; calling this first keeps the cost out of it. ``force`` sweeps even
        when the GPU has a shipped table or the machine's table is already covered.

        Returns a report: ``device``, ``sweep`` (None when nothing had to be tuned) and
        ``seconds``."""
        import time

        from .model import kernel_sweep

        t0 = time.perf_counter()
        device = self._resolve_device()
        self._load_model(device)
        rep = None
        if str(device).startswith("cuda"):
            rep = (kernel_sweep.sweep(self, device) if force
                   else kernel_sweep.ensure(self, device))
        return {"device": device, "sweep": rep, "seconds": time.perf_counter() - t0}

    # ------------------------------------------------------------------ #
    #  fit
    # ------------------------------------------------------------------ #

    def fit(self, X, y):
        if self.context_sampling not in ("disjoint", "shared"):
            raise ValueError(f"context_sampling must be 'disjoint' or 'shared', got {self.context_sampling!r}")
        self.members_ = None
        if self.max_context_rows is not None and len(y) > self.max_context_rows:
            if self.context_sampling == "disjoint":
                if os.environ.get("FIREPFN_DISJOINT_MODE", "sequential") == "batched":
                    return self._fit_disjoint_batched(X, y)
                return self._fit_disjoint(X, y)
            from sklearn.model_selection import train_test_split
            y_arr = np.asarray(y)
            idx = np.arange(len(y_arr))
            _, counts = np.unique(y_arr, return_counts=True)
            strat = y_arr if counts.min() >= 2 and len(counts) <= self.max_context_rows else None
            idx, _ = train_test_split(idx, train_size=int(self.max_context_rows),
                                      random_state=self.random_state, stratify=strat)
            idx = np.sort(idx)
            X = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
            y = y.iloc[idx] if hasattr(y, "iloc") else y_arr[idx]

        self.device_ = self._resolve_device()
        self.model_, self.config_ = self._load_model(self.device_)
        if str(self.device_).startswith("cuda"):
            # GPU without shipped kernel configurations: autotune every reachable key now, once
            # (firepfn.model.kernel_sweep), not shape by shape in later fits.
            from .model import kernel_sweep
            kernel_sweep.ensure(self, self.device_)
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        n_out = self.model_.decoder[-1].out_features
        X_num = np.asarray(X, dtype=np.float32)

        self.decomposition_ = None
        self.tree_ = None
        self.state_ = None
        if self.n_classes_ > n_out:
            if self.many_class_strategy == "tree":
                return self._fit_class_tree(X_num, y_enc, n_out)
            if self.many_class_strategy == "error":
                raise ValueError(f"{self.n_classes_} classes but the model predicts at most {n_out}; "
                                 f"set many_class_strategy to 'tree', 'ecoc' or 'ovr'.")
            from .many_class import ClassDecomposition
            base = sklearn.base.clone(self).set_params(many_class_strategy="error")
            self.decomposition_ = ClassDecomposition(
                base, strategy=self.many_class_strategy, max_classes=n_out,
                random_state=self.random_state, **(self.many_class_kwargs or {})).fit(X_num, y_enc)
            return self

        X_train = self._fit_pipeline(X_num, y_enc)
        self.state_ = self._make_state(X_train, torch.tensor(y_enc, dtype=torch.float32))
        return self

    def _fit_disjoint(self, X, y):
        """One single-member classifier per ensemble member, each on its own disjoint
        class-stratified part of the training rows (context_sampling="disjoint")."""
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        X_num = np.asarray(X, dtype=np.float32)
        k = -(-len(y_enc) // int(self.max_context_rows))
        if os.environ.get("FIREPFN_DISJOINT_PARTS", "split") == "full":
            parts = _full_windows(y_enc, self.n_estimators, int(self.max_context_rows),
                                  self.random_state)
            k = len(parts)
        else:
            parts = _disjoint_parts(y_enc, k, self.random_state)
        self.members_ = []
        for j in range(self.n_estimators):
            idx = parts[j % k]
            member = sklearn.base.clone(self).set_params(
                n_estimators=1, max_context_rows=None, random_state=self.random_state + j)
            self.members_.append(member.fit(X_num[idx], y_enc[idx]))
        self.device_ = self.members_[0].device_
        self.decomposition_ = self.tree_ = self.state_ = None
        return self

    def _fit_disjoint_batched(self, X, y):
        """context_sampling="disjoint" with ONE preprocessing pipeline (fitted on part 0) and the
        members' context caches built as batches of tables, as for shared members: the parts are
        trimmed to a common length (they differ by at most a few rows)."""
        self.device_ = self._resolve_device()
        self.model_, self.config_ = self._load_model(self.device_)
        if str(self.device_).startswith("cuda"):
            from .model import kernel_sweep
            kernel_sweep.ensure(self, self.device_)
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ > self.model_.decoder[-1].out_features:
            return self._fit_disjoint(X, y)                       # many classes: per-member fits
        X_num = np.asarray(X, dtype=np.float32)
        k = -(-len(y_enc) // int(self.max_context_rows))
        parts = _disjoint_parts(y_enc, k, self.random_state)
        L = min(len(p) for p in parts)
        rng = np.random.RandomState(self.random_state)
        parts = [np.sort(rng.choice(p, L, replace=False)) if len(p) > L else p for p in parts]
        self.decomposition_ = self.tree_ = None
        self._fit_pipeline(X_num[parts[0]], y_enc[parts[0]])
        # transform only the rows of the parts the members use (E parts of ~max_context_rows rows)
        used = sorted({j % k for j in range(self.n_estimators)})
        sel = np.concatenate([parts[u] for u in used])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_train = torch.tensor(self.pipeline_.transform(X_num[sel]), dtype=torch.float32)
        pos = {u: torch.arange(i * L, (i + 1) * L) for i, u in enumerate(used)}
        rows = [pos[j % k] for j in range(self.n_estimators)]
        self.state_ = self._make_state(X_train, torch.tensor(y_enc[sel], dtype=torch.float32), member_rows=rows)
        return self

    def _members_proba(self, X_num: np.ndarray) -> np.ndarray:
        probas = []
        for m in self.members_:
            p = np.zeros((len(X_num), self.n_classes_), dtype=np.float64)
            p[:, m.classes_] = m.predict_proba(X_num)
            probas.append(p)
        if not self.average_logits:
            return np.mean(probas, axis=0)
        # mean of the members' log-probabilities = mean of their softmax-centred logits
        logp = np.mean([np.log(np.clip(p, 1e-30, None)) for p in probas], axis=0)
        logp -= logp.max(axis=1, keepdims=True)
        out = np.exp(logp)
        return out / out.sum(axis=1, keepdims=True)

    def _fit_pipeline(self, X_num: np.ndarray, y_enc: np.ndarray) -> torch.Tensor:
        from .preprocessing import make_preprocessing_pipeline
        self.pipeline_ = make_preprocessing_pipeline(max_features=self.max_features,
                                                     feature_selection=self.feature_selection,
                                                     random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_train = self.pipeline_.fit_transform(X_num, y_enc)
        return torch.tensor(X_train, dtype=torch.float32)

    def _fit_class_tree(self, X_num: np.ndarray, y_enc: np.ndarray, n_out: int):
        """Preprocess once (feature selection on all classes), then fit one model state per node of
        the balanced class tree on the rows of the node's classes."""
        from .class_tree import build_tree, node_data
        X_train = self._fit_pipeline(X_num, y_enc)
        self.tree_ = build_tree(list(range(self.n_classes_)), n_out)
        for node, idx, labels in node_data(self.tree_, y_enc):
            node.state = self._make_state(X_train[torch.as_tensor(idx)],
                                          torch.tensor(labels, dtype=torch.float32))
        return self

    def _make_state(self, X_train: torch.Tensor, y_train: torch.Tensor, member_rows=None) -> dict:
        """Encode the labelled rows once per ensemble member; returns what predicting needs.
        member_rows: per member, the (equally many) rows of X_train that are its context."""
        from .ensemble import apply_ensemble_member, make_ensemble_configurations
        from .model.stream_infer import stream_ctx_rows
        dev = self.device_
        n_train = X_train.shape[0] if member_rows is None else len(member_rows[0])
        # Long contexts: build each member's input on the host and move only that to the GPU.
        thr = stream_ctx_rows()
        member_dev = "cpu" if thr > 0 and n_train > thr else dev
        xs = X_train.unsqueeze(1).to(member_dev)                           # (N, 1, H)
        ys = y_train.unsqueeze(1).to(member_dev)                           # (N, 1)
        n_cls = len(torch.unique(ys))
        configs = make_ensemble_configurations(
            xs.shape[2], n_cls, n_train, self.n_estimators if member_rows is None else len(member_rows),
            self.feature_shift, self.row_shift, self.random_state)
        self.model_.to(dev).eval()
        # Members share every shape, so several of them run as one batch of tables; a group's
        # context rows stay within FIREPFN_MEMBER_BATCH_ROWS (FIREPFN_MEMBER_BATCH caps the group size).
        E = len(configs)
        g = 1 if member_dev == "cpu" else max(1, min(E, _member_batch_rows() // max(n_train, 1)))
        cap = int(os.environ.get("FIREPFN_MEMBER_BATCH", 0))
        if cap > 0:
            g = min(g, cap)
        groups = [list(range(i, min(E, i + g))) for i in range(0, E, g)]
        caches = []
        with torch.inference_mode(), self._autocast():
            for grp in groups:
                if member_rows is None:
                    members = [apply_ensemble_member(xs, ys, configs[j], n_train, n_cls) for j in grp]
                else:
                    members = [apply_ensemble_member(xs[member_rows[j].to(member_dev)], ys[member_rows[j].to(member_dev)],
                                                     configs[j], n_train, n_cls) for j in grp]
                x_ = torch.cat([m[0] for m in members], dim=1).to(dev)       # (N, g, H)
                y_ = torch.cat([m[1] for m in members], dim=1).to(dev)       # (N, g)
                del members
                caches.append(self.model_.build_context_cache(x_, y_))
                del x_, y_
        return {"n_cls": n_cls, "configs": configs, "groups": groups, "caches": caches}

    # ------------------------------------------------------------------ #
    #  predict
    # ------------------------------------------------------------------ #

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self)
        X_num = np.asarray(X, dtype=np.float32)
        if getattr(self, "members_", None):
            return self._members_proba(X_num)
        if self.decomposition_ is not None:
            return self.decomposition_.predict_proba(X_num)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_test = self.pipeline_.transform(X_num)
        if self.tree_ is not None:
            return self._tree_proba(self.tree_, X_test)
        return self._predict_state(self.state_, X_test)

    def _tree_proba(self, node, X_test: np.ndarray) -> np.ndarray:
        """(M, len(node.classes)) probabilities in node.classes order: a leaf's probabilities, or
        for an internal node its group probabilities times each child's class probabilities."""
        p = self._predict_state(node.state, X_test)
        if node.is_leaf:
            return p
        return np.concatenate([p[:, i:i + 1] * self._tree_proba(child, X_test)
                               for i, child in enumerate(node.children)], axis=1)

    def _predict_state(self, state: dict, X_test: np.ndarray) -> np.ndarray:
        dev = self.device_
        xq = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(dev)   # (M, 1, H)
        n_cls, configs = state["n_cls"], state["configs"]
        cls_idx = torch.arange(n_cls, device=dev)
        total = None
        with torch.inference_mode(), self._autocast():
            for grp, cache in zip(state["groups"], state["caches"]):
                xs_, shifts = [], []
                for j in grp:
                    class_shift, feature_shift, _ = configs[j]
                    fs = int(feature_shift)
                    xs_.append(torch.cat([xq[..., fs:], xq[..., :fs]], dim=-1))
                    shifts.append(int(class_shift))
                x_ = torch.cat(xs_, dim=1)                                   # (M, g, H)
                del xs_
                out = self.model_.predict_from_cache(cache, x_)             # (M, g, n_out)
                out = out[:, :, :n_cls].float() / self.softmax_temperature
                # undo each member's class rotation: new[c] = out[(c + cs) % n_cls]
                idx = (cls_idx[None, :] + torch.tensor(shifts, device=dev)[:, None]) % n_cls
                out = out.gather(2, idx.unsqueeze(0).expand(out.shape[0], -1, -1))
                if not self.average_logits:
                    out = torch.nn.functional.softmax(out, dim=-1)
                out = out.sum(dim=1, keepdim=True)                           # (M, 1, n_cls)
                total = out if total is None else total + out
        out = total / len(configs)
        if self.average_logits:
            out = torch.nn.functional.softmax(out, dim=-1)
        return out.squeeze(1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
