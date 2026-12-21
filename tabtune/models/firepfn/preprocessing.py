# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Input preprocessing (scikit-learn transformers), fit on the training rows:

  1. feature selection        -- cap the table at max_features columns (FirePFN: 200, f_classif_sub)
  2. DataNormalizer           -- standardize with training mean/std, clip to +-100
  3. ConstantFeatureRemover   -- drop columns constant in the training rows
  4. OutlierClipper           -- two-pass 4-sigma bounds, log-soft clipping beyond them
  5. FeatureCountScaler       -- divide by n_features / max_features

Steps 2, 4 and 5 follow TabPFN v1's input preprocessing. NaNs are passed through; the model
imputes them itself (column means of the context rows).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.pipeline import Pipeline

FEATURE_SELECTION = ("f_classif", "f_classif_sub", "random", "mutual_info", "extra_trees",
                     "extra_trees_fast", "none")


# ---------------------------------------------------------------------------------------------- #
#  Faster, bit-identical numpy
#  Steps 2-4 touch every cell of the table several times (0.3 s for 50k rows x 170 columns). Two
#  changes keep every output bit for bit while cutting that by about a quarter
#  (checked bit for bit against the original research code before release):
#    * the elementwise transforms of steps 2 and 4 run on blocks of about 1 MB, so the chain of
#      temporaries stays in cache (elementwise results do not depend on the blocking; threads were
#      tried and made the whole pipeline slower and noisier);
#    * ConstantFeatureRemover tests min == max per column instead of sorting every column.
#  The fits stay single-pass numpy: their column sums depend on summation order and on the memory
#  layout, so they are not blocked.
# ---------------------------------------------------------------------------------------------- #

_BLOCK_ELEMS = 2 ** 18


def _blockwise(X, fn):
    """float32 array of fn(block, columns) over blocks of X of about _BLOCK_ELEMS cells: row blocks
    of a C-ordered table, column slabs of a Fortran-ordered one (X[:, mask] returns one), so every
    block is a contiguous stretch of memory. ``columns`` is the block's column slice, for per-column
    parameters. fn must be elementwise: the result then does not depend on the blocking."""
    n, f = X.shape
    k = -(-X.size // _BLOCK_ELEMS)
    if k <= 1 or f < 32 or not (X.flags.c_contiguous or X.flags.f_contiguous):   # narrow: no gain
        return np.asarray(fn(X, slice(None)), dtype=np.float32)
    out = np.empty(X.shape, dtype=np.float32)
    if X.flags.f_contiguous and not X.flags.c_contiguous:
        w = max(1, f // k)
        for a in range(0, f, w):
            cols = slice(a, min(f, a + w))
            out[:, cols] = fn(X[:, cols], cols)
    else:
        h = max(1, n // k)
        for a in range(0, n, h):
            rows = slice(a, min(n, a + h))
            out[rows] = fn(X[rows], slice(None))
    return out


def _stratified_rows(n_samples, y, max_rows, random_state):
    from sklearn.model_selection import train_test_split
    try:
        idx, _ = train_test_split(np.arange(n_samples), train_size=max_rows, stratify=y,
                                  random_state=random_state)
    except ValueError:
        idx = np.random.RandomState(random_state).choice(n_samples, max_rows, replace=False)
    return idx


class RandomFeatureSampler(TransformerMixin, BaseEstimator):
    """Random subset of at most max_features columns."""

    def __init__(self, max_features: int = 200, random_state: int = 0):
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y=None):
        n_features = np.asarray(X).shape[1]
        if n_features > self.max_features:
            rng = np.random.RandomState(self.random_state)
            self.selected_cols_ = np.sort(rng.choice(n_features, self.max_features, replace=False))
        else:
            self.selected_cols_ = np.arange(n_features)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_cols_]


class UnivariateFeatureSelector(TransformerMixin, BaseEstimator):
    """The max_features columns with the highest ANOVA F-score w.r.t. y (as SelectKBest(f_classif)).

    max_rows: score on at most this many stratified-random rows (None = all rows). NaNs are
    mean-imputed for scoring only; the selected columns are returned unchanged.
    """

    def __init__(self, max_features: int = 200, max_rows: int | None = None, random_state: int = 0):
        self.max_features = max_features
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X, y=None):
        n_samples, n_features = np.shape(X)
        if n_features <= self.max_features:
            self.selected_cols_ = np.arange(n_features)
            return self
        if y is None:
            raise ValueError("UnivariateFeatureSelector requires y.")
        if self.max_rows is not None and n_samples > self.max_rows:
            y_arr = np.asarray(y)
            idx = np.sort(_stratified_rows(n_samples, y_arr, self.max_rows, self.random_state))
            X, y = np.asarray(X)[idx], y_arr[idx]
        X = np.asarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            col_mean = np.nan_to_num(np.nanmean(X, axis=0))
            X = np.where(np.isnan(X), col_mean, X)
            scores, _ = f_classif(X, np.asarray(y))
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(np.float64).max)
        self.selected_cols_ = np.sort(np.argsort(-scores, kind="stable")[:self.max_features])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_cols_]


class ScoreFeatureSelector(TransformerMixin, BaseEstimator):
    """The max_features columns with the highest 'mutual_info' (mutual_info_classif) or
    'extra_trees' (ExtraTreesClassifier impurity importance) score, computed on at most max_rows
    stratified-random rows. NaNs are mean-imputed for scoring only."""

    def __init__(self, max_features: int = 200, score_func: str = "extra_trees", max_rows: int = 10000,
                 random_state: int = 0, n_estimators: int = 200):
        self.max_features = max_features
        self.score_func = score_func
        self.max_rows = max_rows
        self.random_state = random_state
        self.n_estimators = n_estimators

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        if n_features <= self.max_features:
            self.selected_cols_ = np.arange(n_features)
            return self
        if y is None:
            raise ValueError("ScoreFeatureSelector requires y.")
        y = np.asarray(y)
        if n_samples > self.max_rows:
            idx = _stratified_rows(n_samples, y, self.max_rows, self.random_state)
            X, y = X[idx], y[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            col_mean = np.nan_to_num(np.nanmean(X, axis=0))
            X = np.where(np.isnan(X), col_mean, X)
            if self.score_func == "mutual_info":
                from sklearn.feature_selection import mutual_info_classif
                scores = mutual_info_classif(X, y, random_state=self.random_state)
            elif self.score_func == "extra_trees":
                from sklearn.ensemble import ExtraTreesClassifier
                et = ExtraTreesClassifier(n_estimators=self.n_estimators, max_features="sqrt", min_samples_leaf=2,
                                          class_weight="balanced", n_jobs=-1, random_state=self.random_state)
                scores = et.fit(X, y).feature_importances_
            else:
                raise ValueError(f"Unknown score_func: {self.score_func!r}")
        scores = np.nan_to_num(scores, nan=-np.inf)
        self.selected_cols_ = np.sort(np.argsort(-scores, kind="stable")[:self.max_features])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_cols_]


class DataNormalizer(TransformerMixin, BaseEstimator):
    """Standardize with the training mean/std, then clip to [-100, 100]."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.nanstd(X, axis=0) + 1e-6
        return self

    def transform(self, X):
        return _blockwise(np.asarray(X, dtype=np.float32), lambda Xb, c: np.clip(
            (Xb - self.mean_[c]) / self.std_[c], -100.0, 100.0))


class ConstantFeatureRemover(TransformerMixin, BaseEstimator):
    """Drop columns that are constant (<= 1 unique value) in the training rows."""

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.dtype.kind != "f":
            self.mask_ = np.array([len(np.unique(X[:, col])) > 1 for col in range(X.shape[1])])
            return self
        # Same as len(np.unique(column)) > 1 per column (NaNs count as one value), without sorting
        # every column: constant <=> all non-NaN values equal and no NaN next to them.
        nan = np.isnan(X)
        has_nan, all_nan = nan.any(axis=0), nan.all(axis=0)
        distinct = np.where(all_nan, 0, np.where(np.fmax.reduce(X, axis=0) != np.fmin.reduce(X, axis=0), 2, 1))
        self.mask_ = distinct + has_nan > 1
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask_]


class OutlierClipper(TransformerMixin, BaseEstimator):
    """Soft outlier clipping: bounds mean +- n_sigma * std from a first pass, recomputed on the
    inliers in a second pass; values beyond them are pulled back logarithmically."""

    def __init__(self, n_sigma: int = 4):
        self.n_sigma = n_sigma

    def _bounds(self, X):
        mean1 = np.nanmean(X, axis=0)
        std1 = np.nanstd(X, axis=0)
        cut1 = std1 * self.n_sigma
        inlier = (X >= mean1 - cut1) & (X <= mean1 + cut1) & ~np.isnan(X)
        count = inlier.sum(axis=0)
        masked_sum = np.where(inlier, X, 0.0).sum(axis=0)
        mean2 = np.where(count > 0, masked_sum / np.maximum(count, 1), mean1)
        masked_sq = np.where(inlier, (X - mean2) ** 2, 0.0).sum(axis=0)
        std2 = np.sqrt(np.where(count > 0, masked_sq / np.maximum(count, 1), std1 ** 2))
        cut2 = std2 * self.n_sigma
        return mean2 - cut2, mean2 + cut2

    def fit(self, X, y=None):
        self.lower_, self.upper_ = self._bounds(np.asarray(X, dtype=np.float32))
        return self

    def transform(self, X):
        # The bounds are float64 (a float32 sum divided by an integer count), so the clipping is
        # computed in float64; the result is rounded to float32 here, exactly as the next step
        # (FeatureCountScaler) did to the float64 output before.
        def clip(Xb, c):
            Z = Xb.copy()
            Z = np.maximum(-np.log1p(np.abs(Z)) + self.lower_[c], Z)
            return np.minimum(np.log1p(np.abs(Z)) + self.upper_[c], Z)

        return _blockwise(np.asarray(X, dtype=np.float32), clip)


class FeatureCountScaler(TransformerMixin, BaseEstimator):
    """Divide by n_features / max_features (the feature-count normalisation of training)."""

    def __init__(self, max_features: int = 200):
        self.max_features = max_features

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float32) / (self.n_features_in_ / self.max_features)


def make_preprocessing_pipeline(max_features: int = 200, feature_selection: str = "f_classif_sub",
                                random_state: int = 0) -> Pipeline:
    """Unfitted preprocessing pipeline.

    feature_selection: how to cap the table at max_features columns --
      'f_classif'        top ANOVA F-scores on all rows
      'f_classif_sub'    the same, scored on <= 20k stratified rows (FirePFN default; faster
                         on large tables)
      'random'           random subset
      'mutual_info' / 'extra_trees'   top supervised scores on <= 10k rows
      'extra_trees_fast' extra_trees with 50 trees on <= 5k rows
      'none'             keep every column (max_features then only sets the scaling reference)
    """
    if feature_selection == "random":
        sampler = RandomFeatureSampler(max_features=max_features, random_state=random_state)
    elif feature_selection == "f_classif":
        sampler = UnivariateFeatureSelector(max_features=max_features)
    elif feature_selection == "f_classif_sub":
        sampler = UnivariateFeatureSelector(max_features=max_features, max_rows=20000, random_state=random_state)
    elif feature_selection in ("mutual_info", "extra_trees"):
        sampler = ScoreFeatureSelector(max_features=max_features, score_func=feature_selection,
                                       random_state=random_state)
    elif feature_selection == "extra_trees_fast":
        sampler = ScoreFeatureSelector(max_features=max_features, score_func="extra_trees",
                                       max_rows=5000, n_estimators=50, random_state=random_state)
    elif feature_selection == "none":
        sampler = None
    else:
        raise ValueError(f"Unknown feature_selection {feature_selection!r}; valid: {FEATURE_SELECTION}")

    steps = [("feature_sampler", sampler)] if sampler is not None else []
    steps += [
        ("normalizer", DataNormalizer()),
        ("constant_remover", ConstantFeatureRemover()),
        ("outlier_clipper", OutlierClipper()),
        ("feature_scaler", FeatureCountScaler(max_features=max_features)),
    ]
    return Pipeline(steps)
