"""Tests for the multilabel, multi-output and ordinal task reductions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, make_clf, make_reg
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression

pytestmark = pytest.mark.tasks


def _multilabel_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"f{i}" for i in range(4)])
    Y = pd.DataFrame({"a": (X.f0 > 0).astype(int), "b": (X.f1 > 0).astype(int)})
    Y["both"] = Y.a & Y.b
    return X, Y


# ----------------------------------------------------------------- multilabel
def test_binary_relevance_shapes_and_quality():
    from tabtune.tasks import BinaryRelevance, multilabel_metrics

    X, Y = _multilabel_data()
    br = BinaryRelevance(LogisticRegression()).fit(X, Y)
    P = br.predict_proba(X)
    assert P.shape == (len(X), 3) and np.all((P >= 0) & (P <= 1))
    pred = br.predict(X)
    assert set(np.unique(pred)) <= {0, 1}
    assert br.labels_ == ["a", "b", "both"]
    m = multilabel_metrics(Y, pred, P)
    assert m["hamming_loss"] < 0.15 and m["lrap"] > 0.85
    assert set(m) == {"hamming_loss", "subset_accuracy", "f1_micro", "f1_macro", "lrap"}


def test_binary_relevance_constant_label_and_clone():
    from tabtune.tasks import BinaryRelevance

    X, Y = _multilabel_data()
    Y = Y.assign(never=0)
    br = BinaryRelevance(LogisticRegression(), threshold=0.4)
    c = clone(br)
    assert c.get_params()["threshold"] == 0.4
    c.fit(X, Y.to_numpy())
    np.testing.assert_allclose(c.predict_proba(X)[:, -1], 0.0)
    with pytest.raises(ValueError):
        BinaryRelevance(LogisticRegression()).fit(X, Y.to_numpy() * 2)


def test_classifier_chain_exploits_label_dependency():
    from tabtune.tasks import BinaryRelevance, ClassifierChain

    X, Y = _multilabel_data(seed=1)
    Xt, Yt = _multilabel_data(seed=2)
    br = BinaryRelevance(LogisticRegression()).fit(X, Y)
    cc = ClassifierChain(LogisticRegression()).fit(X, Y)
    acc_br = np.mean(br.predict(Xt)[:, 2] == Yt["both"])
    acc_cc = np.mean(cc.predict(Xt)[:, 2] == Yt["both"])
    assert acc_cc > acc_br + 0.03
    assert cc.predict_proba(Xt).shape == (len(Xt), 3)


def test_classifier_chain_orders():
    from tabtune.tasks import ClassifierChain

    X, Y = _multilabel_data()
    a = ClassifierChain(knn_clf(), order="random", random_state=3).fit(X, Y)
    b = ClassifierChain(knn_clf(), order="random", random_state=3).fit(X, Y)
    assert a.order_ == b.order_ and sorted(a.order_) == [0, 1, 2]
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    c = ClassifierChain(knn_clf(), order=[2, 0, 1]).fit(X, Y)
    assert c.order_ == [2, 0, 1]
    with pytest.raises(ValueError):
        ClassifierChain(knn_clf(), order=[0, 0, 1]).fit(X, Y)


def test_multilabel_metrics_hand_case():
    from tabtune.tasks import multilabel_metrics

    yt = np.array([[1, 0], [0, 1]])
    yp = np.array([[1, 0], [1, 1]])
    m = multilabel_metrics(yt, yp)
    assert m["hamming_loss"] == pytest.approx(0.25)
    assert m["subset_accuracy"] == pytest.approx(0.5)
    assert m["f1_micro"] == pytest.approx(0.8)


def test_task_registry_loads_wrappers():
    from tabtune.tasks import BinaryRelevance, OrdinalClassifier, get_task

    assert get_task("multilabel").load() is BinaryRelevance
    assert get_task("ordinal").load() is OrdinalClassifier
    for name in ("multilabel_chain", "multioutput_regression", "survival"):
        assert get_task(name).load() is not None


# ----------------------------------------------------------------- multioutput
def test_multioutput_regressor_recovers_linear_targets():
    from tabtune.tasks import MultiOutputRegressor

    X, _ = make_reg(n=150)
    Y = np.column_stack([X.f0 * 2 + 1, X.f1 - X.f2, X.f3 * 0.5])
    m = MultiOutputRegressor(LinearRegression()).fit(X, Y)
    P = m.predict(X)
    assert P.shape == (150, 3)
    assert m.score(X, Y) > 0.999
    one = MultiOutputRegressor(LinearRegression()).fit(X, Y[:, 0])
    assert one.predict(X).shape == (150, 1)
    assert clone(m).get_params()["base"].__class__ is LinearRegression


# ----------------------------------------------------------------- ordinal
def _ordinal_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["f0", "f1", "f2"])
    latent = 1.5 * X.f0 + 0.5 * X.f1 + 0.3 * rng.normal(size=n)
    y = np.digitize(latent, [-1.5, -0.5, 0.5, 1.5])
    labels = np.array(["vlow", "low", "mid", "high", "vhigh"])
    return X, labels[y], list(labels)


def test_ordinal_classifier_probabilities_and_accuracy():
    from tabtune.tasks import OrdinalClassifier, ordinal_mae

    X, y, order = _ordinal_data()
    m = OrdinalClassifier(LogisticRegression(), classes=order).fit(X, y)
    assert list(m.classes_) == order
    P = m.predict_proba(X)
    assert P.shape == (len(X), 5)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert np.all(P >= 0)
    cum = m.predict_cumulative(X)
    assert np.all(np.diff(cum, axis=1) <= 1e-12)
    pred = m.predict(X)
    assert ordinal_mae(y, pred, order) < 0.4
    assert m.score(X, y) > 0.6
    with pytest.raises(ValueError):
        OrdinalClassifier(LogisticRegression(), classes=order[:3]).fit(X, y)


def test_ordinal_monotone_correction():
    from tabtune.tasks import OrdinalClassifier
    from tabtune.tasks._common import ConstantClassifier

    X, y, order = _ordinal_data()
    m = OrdinalClassifier(LogisticRegression(), classes=order[:3]).fit(
        X, np.where(np.isin(y, order[:3]), y, order[2]))
    m.estimators_ = [ConstantClassifier(0.3), ConstantClassifier(0.6)]  # non-monotone heads
    np.testing.assert_allclose(m.predict_cumulative(X[:2]), [[0.3, 0.3]] * 2)
    np.testing.assert_allclose(m.predict_proba(X[:2]), [[0.7, 0.0, 0.3]] * 2)


def test_ordinal_mae_hand_case():
    from tabtune.tasks import ordinal_mae

    assert ordinal_mae([0, 1, 2, 3], [0, 3, 2, 1]) == pytest.approx(1.0)
    assert ordinal_mae(["a", "c"], ["b", "a"], classes=["a", "b", "c"]) == pytest.approx(1.5)


# ----------------------------------------------------------------- integration
@pytest.mark.integration
def test_reductions_with_xrfm_base():
    from tabtune.tasks import BinaryRelevance, OrdinalClassifier

    X, Y = _multilabel_data(n=120)
    br = BinaryRelevance("XRFM").fit(X, Y[["a", "b"]])
    assert br.predict_proba(X).shape == (120, 2)
    assert np.mean(br.predict(X) == Y[["a", "b"]].to_numpy()) > 0.8
    Xc, yc = make_clf(n=120, k=3)
    oc = OrdinalClassifier("XRFM").fit(Xc, yc)
    np.testing.assert_allclose(oc.predict_proba(Xc).sum(axis=1), 1.0)
