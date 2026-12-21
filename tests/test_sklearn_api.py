"""sklearn-compliance tests for TabTuneClassifier / TabTuneRegressor."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pytestmark = pytest.mark.sklearn_api


def _estimators():
    from tabtune.sklearn import TabTuneClassifier, TabTuneRegressor

    return [TabTuneClassifier(model=knn_clf()), TabTuneRegressor(model=knn_reg())]


def test_sklearn_estimator_checks():
    from sklearn.utils.estimator_checks import check_estimator

    for est in _estimators():
        # Use the public runner; collect failures instead of aborting at the first.
        results = check_estimator(est, on_fail=None)
        failed = [r for r in results if r["status"] == "failed"]
        assert not failed, [(r["check_name"], str(r["exception"])[:200]) for r in failed]


def test_clone_get_set_params_and_pickle():
    from tabtune.sklearn import TabTuneClassifier

    X, y = make_clf()
    clf = TabTuneClassifier(model=knn_clf(), tuning_params={"a": 1})
    c2 = clone(clf)
    assert c2.get_params()["tuning_params"] == {"a": 1}
    c2.set_params(model__n_neighbors=1)
    c2.fit(X, y)
    assert c2.score(X, y) > 0.99
    assert c2.n_features_in_ == 5 and list(c2.feature_names_in_) == list(X.columns)
    again = pickle.loads(pickle.dumps(c2))
    np.testing.assert_array_equal(again.predict(X), c2.predict(X))


def test_grid_search_pipeline_and_cv():
    from tabtune.sklearn import TabTuneClassifier, TabTuneRegressor

    X, y = make_clf()
    pipe = make_pipeline(StandardScaler(), TabTuneClassifier(model=knn_clf()))
    gs = GridSearchCV(pipe, {"tabtuneclassifier__model__n_neighbors": [1, 7]}, cv=3).fit(X, y)
    assert gs.best_score_ > 0.5
    Xr, yr = make_reg()
    assert cross_val_score(TabTuneRegressor(model=knn_reg()), Xr, yr, cv=3).mean() > 0


def test_numpy_input_and_string_labels():
    from tabtune.sklearn import TabTuneClassifier

    X, y = make_clf(names=False)
    labels = np.array(["a", "b", "c"])[y.to_numpy()]
    clf = TabTuneClassifier(model=knn_clf()).fit(X.to_numpy(), labels)
    assert set(clf.predict(X.to_numpy())) <= set(labels)
    assert not hasattr(clf, "feature_names_in_")


@pytest.mark.integration
def test_xrfm_backed_classifier():
    from tabtune.sklearn import TabTuneClassifier

    X, y = make_clf()
    clf = TabTuneClassifier(model="XRFM", model_params={"random_state": 0}).fit(X, y)
    assert clf.predict_proba(X).shape == (len(X), 3)
    assert clf.score(X, y) > 0.6
    assert list(clf.classes_) == [0, 1, 2]
