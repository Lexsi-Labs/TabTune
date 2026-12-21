# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""DataFrame input for FirePFN: encoding of non-numeric columns.

FirePFNClassifier takes numeric arrays. Real tables come as pandas DataFrames with categorical,
string, boolean or nullable columns. Two wrappers turn them into numbers:

- ``OrdinalEncodedClassifier`` ordinal-encodes every non-numeric column (categories in sorted
  order, unseen categories -> -1, missing stays NaN; FirePFN handles missing values itself) and
  maps predictions back to the original labels.
- ``TargetEncodedClassifier`` first replaces high-cardinality categorical columns (more than
  ``min_levels`` distinct training values, default 500) by their target encoding, on binary
  tasks only by default. Ordinal codes of such columns carry almost no signal; their target
  encoding does. Date/time-like and entity-ID-like columns are not target-encoded (see the class
  docstring).

Both encoders are vectorised re-implementations of sklearn's ``OrdinalEncoder`` and
``TargetEncoder`` (binary targets) that give identical outputs, several times faster on large
categorical columns.

``make_dataframe_classifier`` stacks both, as used in the evaluation::

    from firepfn import FirePFNClassifier
    from firepfn.encoding import make_dataframe_classifier
    clf = make_dataframe_classifier(FirePFNClassifier())
    clf.fit(X_train_df, y_train).predict_proba(X_test_df)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, TargetEncoder
from sklearn.utils._encode import _unique
from sklearn.utils.validation import check_is_fitted

_NA = "__NA__"


def _is_nan(v) -> bool:
    return isinstance(v, float) and v != v


def _as_str(df: pd.DataFrame) -> pd.DataFrame:
    """String frame for TargetEncoder; missing is its own level."""
    df = df.astype(object)
    return df.where(df.notna(), _NA).astype(str)


def _looks_datetime(s: pd.Series, n: int = 200) -> bool:
    """At least 95% of (up to n sampled) non-numeric-looking values parse as date/time."""
    v = s.dropna().astype(str)
    v = v.sample(min(n, len(v)), random_state=0) if len(v) else v
    v = v[~v.str.fullmatch(r"[+-]?\d+(\.\d+)?")]  # plain numbers are not dates
    if len(v) < 10:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = pd.to_datetime(v, errors="coerce", format="mixed").notna().mean()
    return ok >= 0.95


def _id_lift(s: pd.Series, y, min_rows: float | None = None) -> tuple[float, float]:
    """(rows per level, lift of within-level label purity over the majority rate).

    Purity is the share of rows (in levels seen at least twice) carrying their level's majority
    label; lift = (purity - majority rate) / (1 - majority rate). Missing values form their own
    level. With min_rows, the lift is not computed (returned as 0.0) when there are fewer rows per
    level, since such a column cannot be flagged anyway.
    """
    codes, uniq = pd.factorize(pd.Series(s, copy=False), use_na_sentinel=False)
    n, n_lev = len(codes), max(len(uniq), 1)
    rows_per_level = n / n_lev
    if n == 0 or (min_rows is not None and rows_per_level < min_rows):
        return rows_per_level, 0.0
    yc, ylev = pd.factorize(pd.Series(np.asarray(y)).astype(str), use_na_sentinel=False)
    k = max(len(ylev), 1)
    rep = np.bincount(codes, minlength=n_lev)[codes] >= 2       # rows of levels seen >= 2 times
    n_rep = int(rep.sum())
    if not n_rep:
        return rows_per_level, 0.0
    joint = codes[rep].astype(np.int64) * k + yc[rep]
    u, c = np.unique(joint, return_counts=True)                  # sorted by level, then label
    lev = u // k
    starts = np.flatnonzero(np.r_[True, lev[1:] != lev[:-1]])
    purity = np.maximum.reduceat(c, starts).sum() / n_rep        # majority label count per level
    maj = np.bincount(yc).max() / n
    return rows_per_level, (purity - maj) / max(1.0 - maj, 1e-12)


class _OrdinalEncoder:
    """Vectorised ``OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
    encoded_missing_value=np.nan)`` on object columns (every NA treated as np.nan), with
    identical output. sklearn maps object values with a per-value Python dict lookup; here:

    * ``categories_[j]`` = sklearn's own ``_unique`` over the column's distinct values (sorted,
      NaN last if missing values occur), the same as fitting on every row;
    * transform: hash lookup in ``pd.Index(categories without NaN)`` (Python equality, like
      sklearn's dict); category-dtype columns are mapped once per category level;
    * missing -> NaN if NaN is a training category, else -1 (unknown), like sklearn.
    """

    @staticmethod
    def _column(s: pd.Series):
        """(object values or None, categorical codes or None, levels, missing mask)."""
        miss = s.isna().to_numpy()
        if isinstance(s.dtype, pd.CategoricalDtype):
            levels = np.asarray(s.cat.categories.astype(object), dtype=object)
            return None, s.cat.codes.to_numpy(), levels, miss
        vals = s.astype(object).to_numpy(dtype=object, copy=True)
        vals[miss] = np.nan
        return vals, None, None, miss

    def fit(self, X: pd.DataFrame):
        self.categories_ = []
        for c in X.columns:
            vals, codes, levels, miss = self._column(X[c])
            if codes is not None:
                present = levels[np.unique(codes[codes >= 0])]
                distinct = np.concatenate([present, [np.nan]]) if miss.any() else present
            else:
                distinct = pd.unique(vals)
            self.categories_.append(_unique(np.asarray(distinct, dtype=object)))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty(X.shape, dtype=np.float64)
        for j, c in enumerate(X.columns):
            cats = self.categories_[j]
            has_nan = len(cats) > 0 and _is_nan(cats[-1])
            index = pd.Index(cats[:-1] if has_nan else cats, dtype=object)
            vals, codes, levels, miss = self._column(X[c])
            if codes is not None:
                level_code = index.get_indexer(levels)
                enc = np.full(codes.shape, -1, dtype=np.intp)
                seen = codes >= 0                        # a column without categories has no seen code
                enc[seen] = level_code[codes[seen]]
            else:
                enc = index.get_indexer(vals)
            enc = enc.astype(np.float64)                         # -1 = unknown level
            enc[miss] = np.nan if has_nan else -1
            out[:, j] = enc
        return out

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


def _level_keys(col: pd.Series):
    """(codes, keys): integer codes grouping the values exactly like ``_as_str`` (str() of the
    value, missing = its own level), keys[code] that string. Only distinct values go through str()."""
    codes, uniq = pd.factorize(pd.Series(col, copy=False), use_na_sentinel=False)
    keys = _as_str(pd.DataFrame({0: pd.Series(uniq, dtype=object)}))[0].to_numpy()
    merged, keys = pd.factorize(keys)        # distinct raw values with equal str() -> one level
    return merged[codes], np.asarray(keys)


def _auto_smooth_encoding(codes: np.ndarray, y: np.ndarray, n_lev: int) -> np.ndarray:
    """sklearn's smooth="auto" encoding (Micci-Barreca 2001, eq. 5/6) of one feature's levels."""
    y_mean, y_var = np.mean(y), np.var(y)
    cnt = np.bincount(codes, minlength=n_lev).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(codes, weights=y, minlength=n_lev) / cnt
        ssd = np.bincount(codes, weights=(y - mean[codes]) ** 2, minlength=n_lev)
        lam = y_var * cnt / (y_var * cnt + ssd / cnt)
        enc = lam * mean + (1 - lam) * y_mean
    return np.where(np.isnan(lam), y_mean, enc)   # level absent / zero variance -> prior


class _BinaryTargetEncoder:
    """``TargetEncoder(target_type="auto", smooth="auto", cv, shuffle=True, random_state)`` for
    binary targets with identical output: same StratifiedKFold cross-fitting, same per-level sums
    (np.bincount accumulates in row order like sklearn), levels found with pd.factorize instead
    of sklearn's str-based category search. Input: the raw columns (not ``_as_str``)."""

    def __init__(self, cv: int = 5, random_state: int = 0):
        self.cv = cv
        self.random_state = random_state

    def fit_transform(self, X: pd.DataFrame, y) -> np.ndarray:
        y = np.asarray(y)
        classes = np.unique(y)
        assert len(classes) == 2, "binary targets only"
        y01 = (y == classes[1]).astype(np.float64)
        self.target_mean_ = np.mean(y01)
        folds = list(StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
                     .split(np.zeros((len(y), 1)), y))
        self.keys_, self.encodings_ = [], []
        out = np.empty((len(y), X.shape[1]), dtype=np.float64)
        for j, c in enumerate(X.columns):
            codes, keys = _level_keys(X[c])
            self.keys_.append(pd.Index(keys))
            self.encodings_.append(_auto_smooth_encoding(codes, y01, len(keys)))
            for tr, te in folds:
                out[te, j] = _auto_smooth_encoding(codes[tr], y01[tr], len(keys))[codes[te]]
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), X.shape[1]), dtype=np.float64)
        for j, c in enumerate(X.columns):
            codes, keys = _level_keys(X[c])
            idx = self.keys_[j].get_indexer(keys)               # -1: level unseen in training
            enc = np.where(idx >= 0, self.encodings_[j][np.maximum(idx, 0)], self.target_mean_)
            out[:, j] = enc[codes]
        return out


class OrdinalEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Ordinal-encode the non-numeric columns of a DataFrame, then fit / predict `estimator`.

    `classes_` holds the original labels in `predict_proba` column order.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        self.cat_cols_ = X.select_dtypes(exclude="number").columns.tolist()
        if self.cat_cols_:
            self.encoder_ = _OrdinalEncoder()
            X[self.cat_cols_] = self.encoder_.fit_transform(X[self.cat_cols_])
        else:
            self.encoder_ = None
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.estimator_ = clone(self.estimator).fit(X.values, y_enc)
        self.classes_ = self.label_encoder_.classes_
        return self

    def _transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        if self.encoder_ is not None:
            X[self.cat_cols_] = self.encoder_.transform(X[self.cat_cols_])
        return X.values

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        pred = np.asarray(self.estimator_.predict(self._transform(X))).astype(int)
        return self.label_encoder_.inverse_transform(pred)

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._transform(X))


class TargetEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Target-encode high-cardinality categorical columns, then fit / predict `estimator`.

    Non-numeric columns with more than `min_levels` distinct training values are dropped and
    their target encodings are appended at the end (binary: one column, multiclass: one column
    per class, sklearn ``TargetEncoder``). binary_only (default): multiclass tasks pass through
    unchanged, since one column per class and level-wise class rates add many weak features. Training rows get cross-fitted (out-of-fold, `cv` folds) encodings,
    so a context row's label does not leak into its own features; test rows use the encoder fit
    on all training rows. Missing is its own level; unseen levels map to the smoothed prior.
    Other columns pass through unchanged (wrap an ``OrdinalEncodedClassifier`` to encode them).

    skip_datetime: never target-encode date/time-like string columns. Under temporal splits their
    test values are all unseen, while their sorted ordinal codes keep the time order.

    skip_id_like (ID guard): never target-encode entity-ID-like columns, judged on the training
    data only: levels repeat (at least `id_min_rows` rows per level on average) and the label is
    (nearly) constant within each repeated level (purity lift >= `id_lift`, see ``_id_lift``).
    Under grouped splits such IDs are never seen at test time, but their out-of-fold encoding in
    the context is almost the label. They stay ordinal-encoded.
    """

    def __init__(self, estimator, min_levels: int = 500, skip_datetime: bool = True,
                 skip_id_like: bool = True, id_lift: float = 0.8, id_min_rows: float = 2.0,
                 cv: int = 5, random_state: int = 0, binary_only: bool = True):
        self.estimator = estimator
        self.binary_only = binary_only
        self.min_levels = min_levels
        self.skip_datetime = skip_datetime
        self.skip_id_like = skip_id_like
        self.id_lift = id_lift
        self.id_min_rows = id_min_rows
        self.cv = cv
        self.random_state = random_state

    def _is_id_like(self, s, y) -> bool:
        rows_per_level, lift = _id_lift(s, y, min_rows=self.id_min_rows)
        return rows_per_level >= self.id_min_rows and lift >= self.id_lift

    def fit(self, X, y):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        binary = pd.Series(np.asarray(y)).nunique() == 2
        cat = [] if self.binary_only and not binary else X.select_dtypes(exclude="number").columns
        cols = [c for c in cat if X[c].nunique(dropna=True) > self.min_levels]
        if self.skip_datetime:
            cols = [c for c in cols if not _looks_datetime(X[c])]
        if self.skip_id_like:
            cols = [c for c in cols if not self._is_id_like(X[c], y)]
        self.te_cols_ = cols
        if cols:
            if binary:
                self.encoder_ = _BinaryTargetEncoder(cv=self.cv, random_state=self.random_state)
                Z = self.encoder_.fit_transform(X[cols], y)
            else:
                self.encoder_ = TargetEncoder(target_type="auto", smooth="auto", cv=self.cv,
                                              shuffle=True, random_state=self.random_state)
                Z = self.encoder_.fit_transform(_as_str(X[cols]), np.asarray(y))
            Xt = self._replace(X, Z)
        else:
            self.encoder_ = None
            Xt = X
        self.estimator_ = clone(self.estimator).fit(Xt, y)
        self.classes_ = self.estimator_.classes_
        return self

    def _replace(self, X, Z):
        names = [f"__te{i}" for i in range(Z.shape[1])]
        te = pd.DataFrame(np.asarray(Z, dtype=np.float64), columns=names, index=X.index)
        return pd.concat([X.drop(columns=self.te_cols_), te], axis=1)

    def _transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        if self.encoder_ is None:
            return X
        cols = X[self.te_cols_]
        if not isinstance(self.encoder_, _BinaryTargetEncoder):
            cols = _as_str(cols)
        return self._replace(X, self.encoder_.transform(cols))

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(self._transform(X))

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._transform(X))


def make_dataframe_classifier(estimator, target_encode_min_levels: int | None = 500,
                              skip_datetime: bool = True, skip_id_like: bool = True,
                              target_encode_binary_only: bool = True):
    """DataFrame classifier around a numeric `estimator`: target encoding of categoricals with
    more than `target_encode_min_levels` levels (None: off; date/time-like and, with
    `skip_id_like`, entity-ID-like columns excepted; binary tasks only unless
    `target_encode_binary_only=False`), ordinal encoding of the rest."""
    m = OrdinalEncodedClassifier(estimator)
    if target_encode_min_levels is not None:
        m = TargetEncodedClassifier(m, min_levels=target_encode_min_levels,
                                    skip_datetime=skip_datetime, skip_id_like=skip_id_like,
                                    binary_only=target_encode_binary_only)
    return m
