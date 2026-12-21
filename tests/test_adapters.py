"""Tests for the adapter layer (ContextView, EstimatorAdapter, plugins)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg, tiny_tabiclv2_pipeline, xrfm_pipeline

pytestmark = pytest.mark.adapters


# ----------------------------------------------------------------- frames / align
def test_align_proba_zero_fills_and_reorders():
    from tabtune.adapters import align_proba

    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    out = align_proba(p, ["b", "a"], ["a", "b", "c"])
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[:, 0], [0.8, 0.4])
    np.testing.assert_allclose(out[:, 2], 0.0)


def test_to_pandas_handles_numpy_arrow_and_polars():
    from tabtune.adapters import to_pandas

    arr = np.arange(6).reshape(3, 2)
    assert list(to_pandas(arr).columns) == ["x0", "x1"]
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table({"a": [1, 2], "b": [3, 4]})
    assert list(to_pandas(tbl).columns) == ["a", "b"]
    pl = pytest.importorskip("polars")
    assert to_pandas(pl.DataFrame({"a": [1.0, 2.0]})).shape == (2, 1)


# ----------------------------------------------------------------- estimator adapter
def test_estimator_adapter_context_swap_and_class_drop():
    from tabtune.adapters import as_adapter

    X, y = make_clf()
    a = as_adapter(knn_clf())
    a.fit_context(X, y)
    full = a.predict_proba(X)
    assert full.shape == (len(X), 3)
    keep = y != 2
    a.fit_context(X[keep], y[keep])
    p = a.predict_proba(X)
    assert p.shape == (len(X), 3) and np.allclose(p[:, 2], 0)
    assert set(a.predict(X)) <= {0, 1}


def test_estimator_adapter_regression_and_projection():
    from tabtune.adapters import as_adapter

    X, y = make_reg()
    a = as_adapter(knn_reg()).fit_context(X, y)
    assert a.capabilities.task_type == "regression"
    assert a.predict(X).shape == (len(X),)
    pa = a.project(["f0", "f1"]).fit_context(X, y)
    assert pa.predict(X).shape == (len(X),)


# ----------------------------------------------------------------- context view
@pytest.fixture(scope="module")
def xrfm_fitted():
    X, y = make_clf(n=160)
    pipe = xrfm_pipeline().fit(X.iloc[:120], y.iloc[:120])
    return pipe, X, y


@pytest.mark.integration
def test_context_view_roundtrip_equivalence_and_restore(xrfm_fitted):
    from tabtune.adapters import ContextView

    pipe, X, y = xrfm_fitted
    Xtr, ytr, Xte = X.iloc[:120], y.iloc[:120], X.iloc[120:]
    ref = pipe.predict_proba(Xte)
    view = ContextView(pipe)
    assert view.effective_group == "raw" and view.capabilities.cheap_context_swap
    np.testing.assert_allclose(view.fit_context(Xtr, ytr).predict_proba(Xte), ref, atol=1e-5)
    fresh = xrfm_pipeline().fit(Xtr.iloc[:60], ytr.iloc[:60])
    view.fit_context(Xtr.iloc[:60], ytr.iloc[:60])
    np.testing.assert_allclose(view.predict_proba(Xte), fresh.predict_proba(Xte), atol=1e-4)
    view.restore()
    np.testing.assert_allclose(view.predict_proba(Xte), ref, atol=1e-5)
    # the pipeline itself is never mutated for the raw group
    np.testing.assert_allclose(pipe.predict_proba(Xte), ref, atol=1e-5)


@pytest.mark.integration
def test_context_view_class_drop_and_projection(xrfm_fitted):
    from tabtune.adapters import ContextView

    pipe, X, y = xrfm_fitted
    view = ContextView(pipe)
    keep = y.iloc[:120] != 2
    view.fit_context(X.iloc[:120][keep], y.iloc[:120][keep])
    p = view.predict_proba(X.iloc[120:])
    assert p.shape[1] == 3 and np.allclose(p[:, 2], 0)
    proj = view.project(["f0", "f2"]).fit_context(X.iloc[:120], y.iloc[:120])
    assert proj.predict_proba(X.iloc[120:]).shape == (40, 3)


@pytest.mark.integration
def test_context_view_refit_mode_and_verify(xrfm_fitted):
    from tabtune.adapters import ContextView

    pipe, X, y = xrfm_fitted
    view = ContextView(pipe, mode="refit")
    assert view.effective_group == "refit"
    view.fit_context(X.iloc[:80], y.iloc[:80])
    assert view.pipeline is not pipe
    view.restore()
    assert view.pipeline is pipe
    v2 = ContextView(pipe, verify=True)
    assert v2.effective_group == "raw"


def test_context_view_finetuned_unknown_group_raises():
    from tabtune.adapters import ContextSwapError, ContextView

    class FakePipe:
        model_name = "Fake"
        task_type = "classification"
        tuning_strategy = "finetune"
        model = object()
        _is_fitted = True
        X_context_train_ = pd.DataFrame({"a": [1.0, 2.0]})
        y_context_train_ = pd.Series([0, 1])

        def _get_model_class_labels(self):
            return [0, 1]

    view = ContextView(FakePipe())
    assert view.effective_group == "refit"
    with pytest.raises(ContextSwapError):
        view.fit_context(pd.DataFrame({"a": [3.0, 4.0]}), pd.Series([1, 0]))


@pytest.mark.integration
@pytest.mark.tiny_model
def test_context_view_tiny_tabiclv2(tmp_path):
    from tabtune.adapters import ContextView

    X, y = make_clf(n=120, d=4)
    pipe = tiny_tabiclv2_pipeline(tmp_path).fit(X.iloc[:90], y.iloc[:90])
    ref = pipe.predict_proba(X.iloc[90:])
    view = ContextView(pipe)
    assert view.effective_group == "raw"
    np.testing.assert_allclose(view.fit_context(X.iloc[:90], y.iloc[:90]).predict_proba(X.iloc[90:]),
                               ref, atol=1e-5)
    view.fit_context(X.iloc[:50], y.iloc[:50])
    assert view.predict_proba(X.iloc[90:]).shape == (30, 3)
    view.restore()
    np.testing.assert_allclose(view.predict_proba(X.iloc[90:]), ref, atol=1e-5)


@pytest.mark.integration
def test_unfitted_pipeline_view_fits_on_first_context():
    from tabtune.adapters import create

    X, y = make_reg()
    view = create("XRFM", task_type="regression", model_params={"random_state": 0})
    view.fit_context(X.iloc[:100], y.iloc[:100])
    assert view.predict(X.iloc[100:]).shape == (60,)
    view.fit_context(X.iloc[:50], y.iloc[:50])
    assert view.effective_group == "raw"


# ----------------------------------------------------------------- plugins
@pytest.fixture
def isolated_plugins():
    from tabtune.adapters import plugins
    from tabtune.registry import registry as reg

    saved = dict(plugins._PLUGINS), plugins._LOADED
    saved_reg = {k: dict(v) for k, v in vars(reg).items()
                 if isinstance(v, dict) and (k.startswith("_") or k == "MODEL_REGISTRY")}
    yield plugins
    plugins._PLUGINS.clear()
    plugins._PLUGINS.update(saved[0])
    plugins._LOADED = saved[1]
    for k, v in saved_reg.items():
        d = getattr(reg, k)
        d.clear()
        d.update(v)


class _KNNPlugin:
    """A toy plugin adapter."""

    def __init__(self, task_type="classification", n_neighbors=3):
        from tabtune.adapters import EstimatorAdapter

        self._inner = EstimatorAdapter(knn_clf(n_neighbors), task_type=task_type)
        self.task_type = task_type

    def fit_context(self, X, y):
        self._inner.fit_context(X, y)
        self.classes_ = self._inner.classes_
        return self

    def predict(self, X):
        return self._inner.predict(X)

    def predict_proba(self, X):
        return self._inner.predict_proba(X)

    @property
    def capabilities(self):
        return self._inner.capabilities


def _spec(name="ToyKNN"):
    from tabtune.registry.spec import ModelSpec

    return ModelSpec(name=name, family="toy", aliases=("toy-knn",))


def test_register_plugin_and_create(isolated_plugins):
    from tabtune.adapters import PluginSpec, create, list_plugins, register_plugin

    register_plugin(PluginSpec(_spec(), adapter=_KNNPlugin))
    assert "ToyKNN" in list_plugins()
    X, y = make_clf()
    a = create("ToyKNN", model_params={"n_neighbors": 1}).fit_context(X, y)
    assert (a.predict(X) == y.to_numpy()).mean() > 0.95
    from tabtune.sklearn import TabTuneClassifier

    clf = TabTuneClassifier(model="toy-knn").fit(X, y)
    assert clf.score(X, y) > 0.8


def test_plugin_missing_module_gives_install_hint(isolated_plugins):
    from tabtune.adapters import PluginSpec, create, register_plugin

    register_plugin(PluginSpec(_spec("Ghost"), adapter="no_such_pkg.mod:Cls",
                               dependency_extra="ghost"))
    with pytest.raises(ImportError, match=r"tabtune\[ghost\]"):
        create("Ghost")


def test_entry_point_discovery(isolated_plugins, monkeypatch):
    from tabtune.adapters import PluginSpec

    class EP:
        name = "toy"

        def load(self):
            return lambda: PluginSpec(_spec("EPToy"), adapter=_KNNPlugin)

    class Broken:
        name = "broken"

        def load(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(isolated_plugins, "_entry_points", lambda: [EP(), Broken()])
    isolated_plugins._LOADED = False
    assert isolated_plugins.load_plugins() == ["EPToy"]
    assert "EPToy" in isolated_plugins.list_plugins()
