"""Tests for tabtune.manyclass (ECOC / mixed-radix output codes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, make_clf

pytestmark = pytest.mark.tasks


@pytest.fixture(scope="module")
def many_classes():
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=600, n_features=8, n_informative=6, n_redundant=0,
                               n_classes=30, n_clusters_per_class=1, class_sep=2.0,
                               random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    return X.iloc[:400], y[:400], X.iloc[400:], y[400:]


@pytest.mark.parametrize("code", ["ecoc", "mixed_radix", "ovr"])
def test_ecoc_beats_chance_with_30_classes(many_classes, code):
    from tabtune.manyclass import ECOCClassifier

    Xtr, ytr, Xte, yte = many_classes
    e = ECOCClassifier(base=knn_clf(10), code=code, max_classes=10).fit(Xtr, ytr)
    assert len(e.classes_) == 30
    assert e.codebook_.max() < 10  # every sub-problem has <= max_classes groups
    assert all(g <= 10 for g in e.n_groups_)
    p = e.predict_proba(Xte)
    assert p.shape == (len(Xte), 30)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    acc = e.score(Xte, yte)
    assert acc > 5 / 30, f"{code}: accuracy {acc:.3f} not clearly above chance (1/30)"


def test_codebook_properties():
    from tabtune.manyclass import make_codebook

    cb = make_codebook(30, 10, "ecoc", random_state=1)
    assert cb.shape == (30, 8)
    assert len({tuple(r) for r in cb}) == 30  # distinct codewords
    for j in range(cb.shape[1]):
        assert set(cb[:, j]) == set(range(10))  # every group non-empty
    mr = make_codebook(30, 10, "mixed_radix")
    assert mr.shape == (30, 2) and len({tuple(r) for r in mr}) == 30
    np.testing.assert_array_equal(mr[17], [7, 1])  # 17 = 1*10 + 7
    np.testing.assert_array_equal(make_codebook(4, 10, "ovr"), np.eye(4, dtype=int))
    with pytest.raises(ValueError):
        make_codebook(5, 1)


def test_auto_code_is_direct_when_classes_fit():
    from tabtune.adapters import as_adapter
    from tabtune.manyclass import ECOCClassifier

    X, y = make_clf(n=160, k=3)
    e = ECOCClassifier(base=knn_clf()).fit(X.iloc[:120], y.iloc[:120])
    assert e.code_ == "direct" and e.max_classes_ == 10  # default when nothing declares a cap
    ref = as_adapter(knn_clf()).fit_context(X.iloc[:120], y.iloc[:120]).predict_proba(X.iloc[120:])
    np.testing.assert_allclose(e.predict_proba(X.iloc[120:]), ref, atol=1e-9)


def test_ecoc_string_labels_and_sklearn_api(many_classes):
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    from tabtune.manyclass import ECOCClassifier
    from tabtune.sklearn import TabTuneClassifier

    Xtr, ytr, Xte, yte = many_classes
    ys = np.array([f"c{v:02d}" for v in ytr])
    e = clone(ECOCClassifier(base=knn_clf(10), max_classes=6, random_state=3))
    e.fit(Xtr, ys)
    assert e.code_ == "ecoc" and e.codebook_.max() < 6
    assert set(e.predict(Xte)) <= set(ys)
    assert cross_val_score(ECOCClassifier(base=knn_clf(10), max_classes=10), Xtr, ytr,
                           cv=2).mean() > 5 / 30
    # composes as a scale strategy (applied on top of an automatic plan)
    clf = TabTuneClassifier(model=knn_clf(10),
                            scale=ECOCClassifier(max_classes=10)).fit(Xtr, ytr)
    assert type(clf.adapter_.adapter_).__name__ == "ECOCClassifier"
    assert clf.predict_proba(Xte).shape == (len(Xte), 30)
    assert clf.score(Xte, yte) > 5 / 30
