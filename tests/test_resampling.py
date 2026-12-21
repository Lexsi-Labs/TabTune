"""Tests for :mod:`tabtune.resampling` (context sampling; no model weights)."""

from __future__ import annotations

import hashlib
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from tabtune.resampling import (
    EXPERIMENTAL_STRATEGIES,
    KNOWN_STRATEGIES,
    ContextSamplingConfig,
    balanced_decision,
    class_prior,
    normalize_sampling_strategy_name,
    prior_correct,
    sample_context,
)


def _frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.exponential(size=n),
                      "c": rng.choice(["x", "y", "z"], n), "d": rng.integers(0, 5, n).astype(float)})
    X.loc[rng.choice(n, 20, replace=False), "a"] = np.nan
    y = pd.Series(rng.choice(3, size=n, p=[0.7, 0.22, 0.08]))
    yr = pd.Series(2.0 * X["b"].to_numpy() + rng.normal(size=n))
    return X, y, yr


def _digest(Xs, ys):
    h = hashlib.sha1(pd.util.hash_pandas_object(Xs, index=True).to_numpy().tobytes())
    h.update(pd.util.hash_pandas_object(ys, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


# Digests of the sampled (X, y) produced by the module as shipped in 0.2.4, before the
# 0.2.5 changes ("task|strategy|context_size|seed|allow_replacement"). Excluded: the
# cells whose output changes by a recorded bug fix (balanced with allow_replacement=False
# and a class too small for its share, the stratified branch for context_size > n that
# raised).
FROZEN = {
    "classification|balanced|100|0|0": "028600aaacf74e10",
    "classification|balanced|100|0|1": "028600aaacf74e10",
    "classification|balanced|100|3|0": "670180a62b755833",
    "classification|balanced|100|3|1": "670180a62b755833",
    "classification|balanced|250|0|1": "2ade9898f861aa8f",
    "classification|balanced|250|3|1": "8c9e50c217632026",
    "classification|balanced|900|0|1": "334a224a8201a25a",
    "classification|balanced|900|3|1": "5b2a3b3b287e064b",
    "classification|diversity_kmeans|100|0|0": "56c4f96326e4ca9a",
    "classification|diversity_kmeans|100|0|1": "56c4f96326e4ca9a",
    "classification|diversity_kmeans|100|3|0": "f41cb6353fedd10c",
    "classification|diversity_kmeans|100|3|1": "f41cb6353fedd10c",
    "classification|diversity_kmeans|250|0|0": "2dbfe5c337235a76",
    "classification|diversity_kmeans|250|0|1": "061da13a4f522c06",
    "classification|diversity_kmeans|250|3|0": "f76f6058f991c6f9",
    "classification|diversity_kmeans|250|3|1": "b730c674420a8556",
    "classification|diversity_kmeans|900|0|0": "0ed605b9fa8abb87",
    "classification|diversity_kmeans|900|0|1": "8d621b106ca6f43c",
    "classification|diversity_kmeans|900|3|0": "0ed605b9fa8abb87",
    "classification|diversity_kmeans|900|3|1": "d80c3bd924b5df76",
    "classification|hybrid_balanced_diverse|100|0|0": "b5e56c587e995dd8",
    "classification|hybrid_balanced_diverse|100|0|1": "423004e0f4b11f97",
    "classification|hybrid_balanced_diverse|100|3|0": "32f9db3f07f4786b",
    "classification|hybrid_balanced_diverse|100|3|1": "ca0f1a5eaf1b9a31",
    "classification|hybrid_balanced_diverse|250|0|1": "c060f4e2060bdaa5",
    "classification|hybrid_balanced_diverse|250|3|1": "573949e038b6d4d7",
    "classification|hybrid_balanced_diverse|900|0|1": "f6e982fbdbe8263b",
    "classification|hybrid_balanced_diverse|900|3|1": "c667246a98272a47",
    "classification|oversample_minority|100|0|0": "7e4befb4bea75c4c",
    "classification|oversample_minority|100|0|1": "7e4befb4bea75c4c",
    "classification|oversample_minority|100|3|0": "a537cfff0c9e47ae",
    "classification|oversample_minority|100|3|1": "a537cfff0c9e47ae",
    "classification|oversample_minority|250|0|0": "b6e5cf520a5c0d8d",
    "classification|oversample_minority|250|0|1": "b6e5cf520a5c0d8d",
    "classification|oversample_minority|250|3|0": "2e634200f4dd488f",
    "classification|oversample_minority|250|3|1": "2e634200f4dd488f",
    "classification|oversample_minority|900|0|0": "bcd681291e2bf247",
    "classification|oversample_minority|900|0|1": "bcd681291e2bf247",
    "classification|oversample_minority|900|3|0": "579e48d4774e103e",
    "classification|oversample_minority|900|3|1": "579e48d4774e103e",
    "classification|smote|100|0|0": "d88cfc2c9857c19d",
    "classification|smote|100|0|1": "d88cfc2c9857c19d",
    "classification|smote|100|3|0": "305b24337eea7671",
    "classification|smote|100|3|1": "305b24337eea7671",
    "classification|smote|250|0|0": "6aac1fdfb800aaa9",
    "classification|smote|250|0|1": "6aac1fdfb800aaa9",
    "classification|smote|250|3|0": "c054137a32b1d202",
    "classification|smote|250|3|1": "c054137a32b1d202",
    "classification|smote|900|0|0": "ec5f2cd8232de0b8",
    "classification|smote|900|0|1": "ec5f2cd8232de0b8",
    "classification|smote|900|3|0": "ea05351649e61a4b",
    "classification|smote|900|3|1": "ea05351649e61a4b",
    "classification|stratified|100|0|0": "3c99e137e19a4176",
    "classification|stratified|100|0|1": "3c99e137e19a4176",
    "classification|stratified|100|3|0": "9edb8c2348549946",
    "classification|stratified|100|3|1": "9edb8c2348549946",
    "classification|stratified|250|0|0": "5b863629a8842602",
    "classification|stratified|250|0|1": "5b863629a8842602",
    "classification|stratified|250|3|0": "cee36eabc694c4c0",
    "classification|stratified|250|3|1": "cee36eabc694c4c0",
    "classification|stratified|900|0|0": "0ed605b9fa8abb87",
    "classification|stratified|900|3|0": "0ed605b9fa8abb87",
    "classification|uniform|100|0|0": "87b66253145d176c",
    "classification|uniform|100|0|1": "87b66253145d176c",
    "classification|uniform|100|3|0": "7fae8abdf88acf5c",
    "classification|uniform|100|3|1": "7fae8abdf88acf5c",
    "classification|uniform|250|0|0": "527432e81a8ff8e9",
    "classification|uniform|250|0|1": "527432e81a8ff8e9",
    "classification|uniform|250|3|0": "f1b898a2b54eac2f",
    "classification|uniform|250|3|1": "f1b898a2b54eac2f",
    "classification|uniform|900|0|0": "0ed605b9fa8abb87",
    "classification|uniform|900|0|1": "8d621b106ca6f43c",
    "classification|uniform|900|3|0": "0ed605b9fa8abb87",
    "classification|uniform|900|3|1": "d80c3bd924b5df76",
    "regression|balanced|100|0|0": "8858e665e7a16566",
    "regression|balanced|100|0|1": "8858e665e7a16566",
    "regression|balanced|100|3|0": "37de799efedd686a",
    "regression|balanced|100|3|1": "37de799efedd686a",
    "regression|balanced|250|0|1": "23191246b54a88c3",
    "regression|balanced|250|3|1": "79a7cf0048317b4a",
    "regression|balanced|900|0|1": "2ebdb52953378f5a",
    "regression|balanced|900|3|1": "b16eea7c6965f14f",
    "regression|diversity_kmeans|100|0|0": "66596cdc39d59e8f",
    "regression|diversity_kmeans|100|0|1": "66596cdc39d59e8f",
    "regression|diversity_kmeans|100|3|0": "63c202f6d1f673c0",
    "regression|diversity_kmeans|100|3|1": "63c202f6d1f673c0",
    "regression|diversity_kmeans|250|0|0": "de02fc121a79605e",
    "regression|diversity_kmeans|250|0|1": "05fc9e2246aa0215",
    "regression|diversity_kmeans|250|3|0": "07b5ea26b1be8d23",
    "regression|diversity_kmeans|250|3|1": "769ea0c6896c51e3",
    "regression|diversity_kmeans|900|0|0": "4c8f3ab1551582f4",
    "regression|diversity_kmeans|900|0|1": "13b355919bebac51",
    "regression|diversity_kmeans|900|3|0": "4c8f3ab1551582f4",
    "regression|diversity_kmeans|900|3|1": "939db68854244705",
    "regression|hybrid_stratified_diverse|100|0|0": "d94d6adbff4de7af",
    "regression|hybrid_stratified_diverse|100|0|1": "92b0e889454a4910",
    "regression|hybrid_stratified_diverse|100|3|0": "6e47e444a50dc5d2",
    "regression|hybrid_stratified_diverse|100|3|1": "b9f94f226948ac0b",
    "regression|hybrid_stratified_diverse|250|0|0": "871031517b9f66e8",
    "regression|hybrid_stratified_diverse|250|0|1": "254c4c1873ab1a78",
    "regression|hybrid_stratified_diverse|250|3|0": "447aa6af64f2630d",
    "regression|hybrid_stratified_diverse|250|3|1": "cdfd1e9a5a81a0a2",
    "regression|hybrid_stratified_diverse|900|0|0": "0c683249386354d8",
    "regression|hybrid_stratified_diverse|900|3|0": "fa55a769754edf5a",
    "regression|oversample_minority|100|0|0": "df8edda501a9284b",
    "regression|oversample_minority|100|0|1": "df8edda501a9284b",
    "regression|oversample_minority|100|3|0": "565e3445cbd65a37",
    "regression|oversample_minority|100|3|1": "565e3445cbd65a37",
    "regression|oversample_minority|250|0|0": "78fef197e4444f33",
    "regression|oversample_minority|250|0|1": "78fef197e4444f33",
    "regression|oversample_minority|250|3|0": "16ff0278c9057ee9",
    "regression|oversample_minority|250|3|1": "16ff0278c9057ee9",
    "regression|oversample_minority|900|0|0": "4c8f3ab1551582f4",
    "regression|oversample_minority|900|0|1": "13b355919bebac51",
    "regression|oversample_minority|900|3|0": "4c8f3ab1551582f4",
    "regression|oversample_minority|900|3|1": "939db68854244705",
    "regression|smote|100|0|0": "df8edda501a9284b",
    "regression|smote|100|0|1": "df8edda501a9284b",
    "regression|smote|100|3|0": "565e3445cbd65a37",
    "regression|smote|100|3|1": "565e3445cbd65a37",
    "regression|smote|250|0|0": "78fef197e4444f33",
    "regression|smote|250|0|1": "78fef197e4444f33",
    "regression|smote|250|3|0": "16ff0278c9057ee9",
    "regression|smote|250|3|1": "16ff0278c9057ee9",
    "regression|smote|900|0|0": "4c8f3ab1551582f4",
    "regression|smote|900|0|1": "13b355919bebac51",
    "regression|smote|900|3|0": "4c8f3ab1551582f4",
    "regression|smote|900|3|1": "939db68854244705",
    "regression|stratified|100|0|0": "8858e665e7a16566",
    "regression|stratified|100|0|1": "8858e665e7a16566",
    "regression|stratified|100|3|0": "37de799efedd686a",
    "regression|stratified|100|3|1": "37de799efedd686a",
    "regression|stratified|250|0|0": "23191246b54a88c3",
    "regression|stratified|250|0|1": "23191246b54a88c3",
    "regression|stratified|250|3|0": "79a7cf0048317b4a",
    "regression|stratified|250|3|1": "79a7cf0048317b4a",
    "regression|stratified|900|0|0": "4c8f3ab1551582f4",
    "regression|stratified|900|3|0": "4c8f3ab1551582f4",
    "regression|uniform|100|0|0": "df8edda501a9284b",
    "regression|uniform|100|0|1": "df8edda501a9284b",
    "regression|uniform|100|3|0": "565e3445cbd65a37",
    "regression|uniform|100|3|1": "565e3445cbd65a37",
    "regression|uniform|250|0|0": "78fef197e4444f33",
    "regression|uniform|250|0|1": "78fef197e4444f33",
    "regression|uniform|250|3|0": "16ff0278c9057ee9",
    "regression|uniform|250|3|1": "16ff0278c9057ee9",
    "regression|uniform|900|0|0": "4c8f3ab1551582f4",
    "regression|uniform|900|0|1": "13b355919bebac51",
    "regression|uniform|900|3|0": "4c8f3ab1551582f4",
    "regression|uniform|900|3|1": "939db68854244705",
}


# Strategies built on k-means: KMeans output depends on the scikit-learn release and the
# BLAS build, so their digests only hold on the environment that recorded them. They are
# checked for size and same-seed determinism instead.
KMEANS_STRATEGIES = {"diversity_kmeans", "hybrid_balanced_diverse", "hybrid_stratified_diverse"}


def _sample(key):
    task, st, k, seed, rep = key.split("|")
    X, y, yr = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sample_context(X, y if task == "classification" else yr, task, st, int(k),
                              seed=int(seed), allow_replacement=bool(int(rep)))


@pytest.mark.parametrize(
    "key", sorted(k for k in FROZEN if k.split("|")[1] not in KMEANS_STRATEGIES)
)
def test_shipped_strategies_are_bit_identical(key):
    assert _digest(*_sample(key)) == FROZEN[key]


@pytest.mark.parametrize(
    "key", sorted(k for k in FROZEN if k.split("|")[1] in KMEANS_STRATEGIES)
)
def test_kmeans_strategies_are_deterministic(key):
    Xs, ys = _sample(key)
    k = int(key.split("|")[2])
    assert len(Xs) == len(ys) and 0 < len(Xs) <= k  # k-means may return a few rows fewer
    assert Xs.index.equals(ys.index)
    assert _digest(Xs, ys) == _digest(*_sample(key))


def test_aliases_and_unknown_name():
    assert normalize_sampling_strategy_name(None) == "uniform"
    assert normalize_sampling_strategy_name("Hybrid_10k") == "hybrid_balanced_diverse"
    assert normalize_sampling_strategy_name("kmeans") == "diversity_kmeans"
    X, y, _ = _frame()
    with pytest.raises(ValueError, match="Unknown context sampling strategy"):
        sample_context(X, y, "classification", "no_such_strategy", 50)
    assert set(EXPERIMENTAL_STRATEGIES) <= set(KNOWN_STRATEGIES)


@pytest.mark.parametrize("st", ["uniform", "stratified", "balanced", "oversample_minority",
                                "smote", "diversity_kmeans", "hybrid_balanced_diverse"])
def test_every_shipped_strategy_returns_context_size_rows(st):
    X, y, _ = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xs, ys = sample_context(X, y, "classification", st, 120, seed=1)
    assert len(Xs) == len(ys) == 120
    assert list(Xs.columns) == list(X.columns)
    assert set(np.unique(ys)) <= {0, 1, 2}


def test_context_size_none_and_zero():
    X, y, _ = _frame(n=50)
    Xs, ys = sample_context(X, y, "classification", "uniform", None)
    assert len(Xs) == 50
    Xs, ys = sample_context(X, y, "classification", "uniform", 0)
    assert len(Xs) == 0 and len(ys) == 0


def test_stratified_keeps_rare_classes():
    y = pd.Series(np.r_[np.zeros(990, int), np.ones(8, int), np.full(2, 2)])
    X = pd.DataFrame({"a": np.arange(len(y), dtype=float)})
    _, ys = sample_context(X, y, "classification", "stratified", 100, seed=0)
    counts = np.bincount(ys, minlength=3)
    assert counts.sum() == 100 and (counts >= 1).all()  # class 2's share is 0.2 rows


def test_stratified_context_larger_than_table():
    X, y, yr = _frame(n=80)
    Xs, ys = sample_context(X, y, "classification", "stratified", 200, seed=0)
    assert len(ys) == 200 and set(Xs.index) == set(range(80))  # every row, then padding
    Xs, _ = sample_context(X, y, "classification", "stratified", 200, seed=0,
                           allow_replacement=False)
    assert len(Xs) == 80
    Xs, _ = sample_context(X, yr, "regression", "stratified", 200, seed=0)
    assert len(Xs) == 200


def test_balanced_without_replacement_has_no_duplicates():
    X, y, _ = _frame()
    Xs, ys = sample_context(X, y, "classification", "balanced", 250, seed=0,
                            allow_replacement=False)
    assert len(Xs) == 250 and Xs.index.is_unique
    counts = np.bincount(ys, minlength=3)
    assert counts[2] == (y == 2).sum()  # the small class gives all its rows
    # with replacement the shipped behaviour (equal shares, duplicates) is kept
    Xs, ys = sample_context(X, y, "classification", "balanced", 250, seed=0)
    assert not Xs.index.is_unique and np.ptp(np.bincount(ys)) <= 1


def test_smote_small_classes():
    pytest.importorskip("imblearn")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = pd.Series(np.r_[np.zeros(197, int), np.ones(3, int)])
    Xs, ys = sample_context(X, y, "classification", "smote", 100, seed=0)  # raised before 0.2.5
    assert len(Xs) == 100 and (ys == 1).sum() > 10
    y1 = pd.Series(np.r_[np.zeros(199, int), np.ones(1, int)])
    with pytest.warns(UserWarning, match="single row"):
        Xs, ys = sample_context(X, y1, "classification", "smote", 100, seed=0)
    assert len(Xs) == 100


def test_smote_mixed_types_decodes_categoricals():
    pytest.importorskip("imblearn")
    X, y, _ = _frame()
    Xs, ys = sample_context(X, y, "classification", "smote", 150, seed=0)
    assert set(Xs["c"].unique()) <= {"x", "y", "z"}
    assert not Xs.isna().any().any()


def test_regression_strategies():
    X, _, yr = _frame()
    for st in ("uniform", "stratified", "balanced", "diversity_kmeans",
               "hybrid_stratified_diverse", "oversample_minority", "smote"):
        Xs, ys = sample_context(X, yr, "regression", st, 100, seed=0)
        assert len(ys) == 100


# ----------------------------------------------------------- experimental strategies
@pytest.mark.parametrize("balance, expect", [(0.0, "stratified"), (1.0, "balanced")])
def test_soft_balanced_endpoints(balance, expect):
    X, y, _ = _frame()
    _, ys = sample_context(X, y, "classification", "soft_balanced", 120, seed=0,
                           class_balance=balance)
    _, ref = sample_context(X, y, "classification", expect, 120, seed=0)
    assert np.array_equal(np.bincount(ys, minlength=3), np.bincount(ref, minlength=3))


def test_soft_balanced_sqrt_quota_and_unique_rows():
    X, y, _ = _frame()
    counts = np.bincount(y)
    Xs, ys = sample_context(X, y, "classification", "soft_balanced", 120, seed=0)
    got = np.bincount(ys, minlength=3)
    share = np.sqrt(counts) / np.sqrt(counts).sum() * 120
    assert got.sum() == 120 and np.all(np.abs(got - share) < 1.0 + 1e-9)
    assert Xs.index.is_unique
    # balanced end without duplicate rows when a class is too small
    Xs, ys = sample_context(X, y, "classification", "soft_balanced", 300, seed=0,
                            class_balance=1)
    assert Xs.index.is_unique and np.bincount(ys)[2] == counts[2]
    with pytest.raises(ValueError):
        sample_context(X, y, "classification", "soft_balanced", 100, class_balance=2.0)
    with pytest.raises(ValueError):
        sample_context(X, y, "regression", "soft_balanced", 100)


def test_soft_balanced_logs_one_experimental_notice(caplog):
    X, y, _ = _frame()
    with caplog.at_level(logging.INFO):
        sample_context(X, y, "classification", "soft_balanced", 120, seed=0)
    lines = [r.getMessage() for r in caplog.records
             if "[resampling] experimental:" in r.getMessage()]
    assert len(lines) == 1 and "soft_balanced" in lines[0]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        sample_context(X, y, "classification", "stratified", 120, seed=0)
    assert not [r for r in caplog.records if "experimental" in r.getMessage()]


def test_dropped_strategies_are_unknown():
    X, y, _ = _frame()
    for name in ("stratified_kmeans", "clean_stratified", "importance", "inverse_density"):
        with pytest.raises(ValueError, match="Unknown context sampling strategy"):
            sample_context(X, y, "classification", name, 50)


# ----------------------------------------------------------------- prior correction
def test_prior_helpers():
    y = pd.Series(["b", "a", "a", "c", "a", "b"])
    np.testing.assert_allclose(class_prior(y, ["a", "b", "c"]), [0.5, 1 / 3, 1 / 6])
    p = np.array([[0.5, 0.5], [0.2, 0.8]])
    np.testing.assert_allclose(prior_correct(p, source=[0.5, 0.5], target=[0.5, 0.5]), p)
    q = prior_correct(p, source=np.array([0.5, 0.5]), target=np.array([0.9, 0.1]))
    np.testing.assert_allclose(q[0], [0.9, 0.1])
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    # a class absent from the context keeps ratio 1
    r = prior_correct(np.array([[0.7, 0.3, 0.0]]), source=[0.5, 0.5, 0.0], target=[0.6, 0.3, 0.1])
    np.testing.assert_allclose(r.sum(), 1.0)
    with pytest.raises(TypeError):  # keyword-only: no silent argument-order mix-up
        prior_correct(p, [0.5, 0.5], [0.9, 0.1])
    # binary balanced decision is the threshold p1 > prior1
    pr = np.array([[0.85, 0.15], [0.95, 0.05]])
    assert balanced_decision(pr, [0.9, 0.1]).tolist() == [1, 0]


def test_config_defaults_are_off():
    cfg = ContextSamplingConfig()
    assert cfg.strategy == "uniform" and cfg.class_balance == 0.5
    from tabtune.config import ContextSamplingConfig as Schema

    s = Schema(context_sampling_strategy="stratified", context_size=10)
    assert not s.context_prior_correction and s.context_decision == "argmax"
    assert "context_prior_correction" not in s.to_legacy_dict()
    s2 = Schema(context_sampling_strategy="soft_balanced", context_size=10, class_balance=0.25,
                context_prior_correction=True, context_decision="balanced")
    legacy = s2.to_legacy_dict()
    assert legacy["class_balance"] == 0.25 and legacy["context_prior_correction"] is True
    assert legacy["context_decision"] == "balanced"


class _PriorModel:
    """Stand-in classifier: predicts the context class frequencies for every row."""

    def fit(self, X, y):
        self.classes_ = np.unique(np.asarray(y))
        self.p_ = np.array([(np.asarray(y) == c).mean() for c in self.classes_])
        return self

    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1))


def test_pipeline_prior_correction_and_decision(monkeypatch):
    from tabtune import TabularPipeline

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400)})
    y = pd.Series(np.r_[np.zeros(360, int), np.ones(40, int)])
    pp = {"context_sampling_strategy": "balanced", "context_size": 80,
          "context_prior_correction": True, "context_decision": "balanced"}
    pipe = TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                           processor_params=pp)
    model = _PriorModel()
    # the prior bookkeeping that fit() does after sampling a 40/40 context
    pipe._record_context_prior(y, y.iloc[np.r_[0:40, 360:400]])
    monkeypatch.setattr(pipe, "_predict_proba_uncached", lambda Xq: model.predict_proba(Xq))
    model.fit(None, y.iloc[np.r_[0:40, 360:400]])
    pipe._is_fitted = True
    proba = pipe.predict_proba(X.iloc[:5])
    np.testing.assert_allclose(proba[0], [0.9, 0.1])  # 50/50 context corrected to the pool
    assert pipe.predict(X.iloc[:5]).tolist() == [0] * 5  # p1 = 0.1 is not > 0.1
    pipe.context_prior_correction = False
    np.testing.assert_allclose(pipe.predict_proba(X.iloc[:5])[0], [0.5, 0.5])
    # a context swapped after fit (ContextView bumps _fit_counter) disables the correction
    pipe.context_prior_correction = True
    pipe._fit_counter += 1
    with pytest.warns(UserWarning, match="context changed"):
        np.testing.assert_allclose(pipe.predict_proba(X.iloc[:5])[0], [0.5, 0.5])


def test_pipeline_options_default_off():
    from tabtune import TabularPipeline

    pipe = TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                           processor_params={"context_sampling_strategy": "stratified",
                                             "context_size": 50})
    assert pipe.context_prior_correction is False and pipe.context_decision == "argmax"
    assert "class_balance" not in pipe.context_sampling_params
    with pytest.raises(ValueError):
        TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                        processor_params={"context_decision": "max"})


def test_pipeline_warns_on_risky_combinations():
    from tabtune import TabularPipeline
    from tabtune._internal import reset_warning_cache

    reset_warning_cache()
    with pytest.warns(UserWarning, match="context_prior_correction is meant for"):
        TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                        processor_params={"context_sampling_strategy": "smote",
                                          "context_size": 50,
                                          "context_prior_correction": True})
    with pytest.warns(UserWarning, match="soft_balanced shifts"):
        TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                        processor_params={"context_sampling_strategy": "soft_balanced",
                                          "context_size": 50})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                        processor_params={"context_sampling_strategy": "soft_balanced",
                                          "context_size": 50, "class_balance": 0.3,
                                          "context_prior_correction": True})


def test_pipeline_prior_state_logs_experimental(caplog):
    from tabtune import TabularPipeline

    pipe = TabularPipeline("XRFM", task_type="classification", tuning_strategy="inference",
                           processor_params={"context_sampling_strategy": "balanced",
                                             "context_size": 50,
                                             "context_prior_correction": True})
    y = pd.Series(np.r_[np.zeros(90, int), np.ones(10, int)])
    with caplog.at_level(logging.INFO):
        pipe._record_context_prior(y, y.iloc[np.r_[0:10, 90:100]])
    lines = [r.getMessage() for r in caplog.records
             if "[Pipeline] experimental:" in r.getMessage()]
    assert len(lines) == 1


# ------------------------------------------------------- shared code with tabtune.scale
def test_shared_scale_helpers_are_pinned():
    """Resampling reuses private tabtune.scale helpers; pin their contracts here so a
    refactor of scale cannot change context sampling silently."""
    from tabtune.scale._aggregate import prior_correct as scale_prior_correct
    from tabtune.scale._base import ClassPrior
    from tabtune.scale.coreset import _allocate, _balanced_alloc

    counts = np.array([653, 178, 69, 100])
    assert _balanced_alloc(counts, 100, 0.0).tolist() == [65, 18, 7, 10]
    assert _balanced_alloc(counts, 100, 1.0).tolist() == [25, 25, 25, 25]
    assert _balanced_alloc(np.array([3, 300]), 100, 1.0).tolist() == [3, 97]
    strata = np.repeat(np.arange(4), counts)
    assert _allocate(strata, 100) == {0: 65, 1: 18, 2: 7, 3: 10}
    assert ClassPrior(np.array([0, 0, 1]), [0, 1], pseudocount=0.0).prior.tolist() == [2 / 3, 1 / 3]
    p = np.array([[0.6, 0.4], [0.1, 0.9]])
    np.testing.assert_array_equal(
        prior_correct(p, source=[0.5, 0.5], target=[0.8, 0.2]),
        scale_prior_correct(p, source=[0.5, 0.5], target=[0.8, 0.2]),
    )
