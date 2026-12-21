# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Many-class classification by decomposition into problems the base model handles natively.

FirePFN's decoder has a fixed number of logits (10). ``ClassDecomposition`` turns a K-class
problem into a set of base problems with at most ``max_classes`` classes each and recombines
their probabilities. Strategies:

ovr
    One binary problem per class (class k vs. rest); P(k|x) proportional to p_k(1|x).

ecoc
    Error-correcting output codes, as in TabPFN Extensions and Seldon: every code column gives
    ``max_classes - 1`` classes their own label and merges all other classes into one "rest" label,
    so each base problem is one native multiclass fit on all rows. The number of columns is
    ``max(ceil(K / (max_classes - 1)), 4 * ceil(log_max_classes K))``; columns pick the
    least-covered classes first, so every class has its own label in at least one column, and of 50
    random codebooks (1 above 200 classes) the one with the largest minimum pairwise code distance
    is kept. The score of a class is the mean log-probability of its label over the columns where
    it has its own label; a softmax over the classes normalises the scores.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

STRATEGIES = ("ecoc", "ovr")
_EPS = 1e-7


def _proba_columns(est, X, n):
    """predict_proba with columns aligned to labels 0..n-1 (absent labels -> 0)."""
    p = est.predict_proba(X)
    out = np.zeros((p.shape[0], n))
    for j, c in enumerate(np.asarray(est.classes_).astype(int)):
        out[:, c] = p[:, j]
    return out


class ClassDecomposition(ClassifierMixin, BaseEstimator):
    """K-class classifier from base problems with <= ``max_classes`` classes each.

    Parameters
    ----------
    base_estimator : classifier with predict_proba, cloned per base problem. Labels it sees
        are always 0..g-1.
    strategy : {"ecoc", "ovr"}
    max_classes : int -- the base model's native class budget.
    n_columns : int or None -- ecoc only, number of code columns (base fits), default
        max(ceil(K / (max_classes - 1)), 4 * ceil(log_max_classes K)).
    n_code_draws : int or None -- ecoc only, random codebooks drawn, the one with the largest
        minimum pairwise code distance is kept; default 50 (1 above 200 classes).
    random_state : int
    """

    def __init__(self, base_estimator, strategy="ecoc", max_classes=10, n_columns=None,
                 n_code_draws=None, random_state=0):
        self.base_estimator = base_estimator
        self.strategy = strategy
        self.max_classes = max_classes
        self.n_columns = n_columns
        self.n_code_draws = n_code_draws
        self.random_state = random_state

    # ------------------------------------------------------------------ helpers

    def _fit_base(self, X, labels):
        est = clone(self.base_estimator)
        est.fit(X, labels)
        self.n_base_fits_ += 1
        return est

    # ------------------------------------------------------------------ OvR

    def _fit_ovr(self, X, y):
        self.ovr_ = [self._fit_base(X, (y == k).astype(np.int64)) for k in range(self.n_classes_)]

    def _proba_ovr(self, X):
        p = np.stack([_proba_columns(e, X, 2)[:, 1] for e in self.ovr_], axis=1)
        return p

    # ------------------------------------------------------------------ ECOC

    def _make_code(self, K, rng):
        """Codebook (T, K) of labels 0..max_classes-1: in every column ``max_classes - 1``
        classes keep their own label and all others share the last label ("rest"). Columns pick
        the least-covered classes first, so every class gets its own label in at least one column;
        of several random draws the codebook with the largest minimum pairwise distance is kept."""
        m = self.max_classes
        rest = m - 1
        n_own = min(rest, K)
        T = self.n_columns or max(math.ceil(K / rest), 4 * math.ceil(math.log(K, m)) if K > 1 else 1)
        D = self.n_code_draws or (50 if K <= 200 else 1)
        codes = np.full((D, T, K), rest, dtype=np.int64)
        coverage = np.zeros((D, K))
        ar = np.arange(D)[:, None]
        for t in range(T):
            chosen = np.argsort(coverage + 0.1 * rng.random((D, K)), axis=1)[:, :n_own]
            codes[ar, t, chosen] = np.argsort(rng.random((D, n_own)), axis=1)
            coverage[ar, chosen] += 1.0
        if D == 1:
            return codes[0]
        dist = np.zeros((D, K, K), dtype=np.int64)
        for t in range(T):
            dist += codes[:, t, :, None] != codes[:, t, None, :]
        i, j = np.triu_indices(K, k=1)
        pair = dist[:, i, j]
        score = pair.min(axis=1) * (pair.shape[1] * T + 1) + pair.sum(axis=1)
        return codes[int(score.argmax())]

    def _fit_ecoc(self, X, y, rng):
        self.code_ = self._make_code(self.n_classes_, rng)         # (T, K)
        self.ecoc_ = [self._fit_base(X, self.code_[t][y]) for t in range(self.code_.shape[0])]

    def _proba_ecoc(self, X):
        """Per class: mean log-probability of its label over the columns where it has its own
        label (not "rest"); a softmax over classes normalises the scores."""
        rest = self.max_classes - 1
        score = np.zeros((X.shape[0], self.n_classes_))
        n_active = np.zeros(self.n_classes_)
        for t, est in enumerate(self.ecoc_):
            code = self.code_[t]
            own = code != rest
            logp = np.log(np.clip(_proba_columns(est, X, self.max_classes), _EPS, 1.0)[:, code])
            score += np.where(own, logp, 0.0)
            n_active += own
        score /= np.maximum(n_active, 1)
        score -= score.max(axis=1, keepdims=True)
        return np.exp(score)

    # ------------------------------------------------------------------ public API

    def fit(self, X, y):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r} (choose from {STRATEGIES})")
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_base_fits_ = 0
        rng = np.random.default_rng(self.random_state)
        {"ovr": lambda: self._fit_ovr(X, y),
         "ecoc": lambda: self._fit_ecoc(X, y, rng)}[self.strategy]()
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "n_base_fits_")
        X = np.asarray(X, dtype=np.float32)
        p = {"ovr": self._proba_ovr, "ecoc": self._proba_ecoc}[self.strategy](X)
        p = np.clip(p, 0, None)
        return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
