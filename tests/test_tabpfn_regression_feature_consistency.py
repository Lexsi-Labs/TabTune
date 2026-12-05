"""
TabPFN regression must see the same features at fit and predict time.

``TabularPipeline`` used to fit the TabPFN v2.6 / v3 regressors on the raw
frame but predict on ``processor.transform(X)``. TabPFNPreprocessor
ordinal-encodes string columns and numeric columns with few distinct values,
so those columns were silently remapped at predict time only (a ``rooms``
column of 1..10 at fit became 0..9 at predict). TabPFN v2's
``predict_intervals`` had the mirror-image bug: fitted on processed features,
queried on raw ones.

These tests swap the real estimator for a recorder after construction, so no
weights are downloaded.
"""
import numpy as np
import pandas as pd
import pytest

from tabtune import TabularPipeline
from tabtune.models.regression.tabpfn.regressor import TabPFNRegressorWrapper
from tabtune.models.regression.tabpfnv26.regressor import TabPFNv26RegressorWrapper
from tabtune.models.regression.tabpfnv3.regressor import TabPFNv3RegressorWrapper

pytestmark = pytest.mark.unit


def _recorder(base):
    """An instance of ``base`` that records the frames it receives."""

    class Recorder(base):
        def __init__(self):  # skip the upstream constructor: no weights needed
            self.fit_X = None
            self.predict_calls = []

        def fit(self, X, y):
            self.fit_X = pd.DataFrame(X).reset_index(drop=True)
            return self

        def predict(self, X, output_type="mean", quantiles=None):
            self.predict_calls.append((output_type, pd.DataFrame(X).reset_index(drop=True)))
            n = len(X)
            if output_type == "quantiles":
                return [np.zeros(n) for _ in quantiles]
            return np.zeros(n)

    return Recorder()


@pytest.fixture
def mixed_frame():
    # >= 100 rows so TabPFNPreprocessor's low-cardinality heuristic is active.
    rng = np.random.default_rng(0)
    n = 150
    X = pd.DataFrame({
        "rooms": rng.integers(1, 11, size=n),          # numeric, 10 distinct values
        "area": rng.normal(100.0, 25.0, size=n),        # continuous
        "city": rng.choice(["oslo", "lima", "pune"], size=n),
    })
    y = pd.Series(3.0 * X["rooms"] + 0.1 * X["area"] + rng.normal(size=n), name="price")
    return X, y


def _build(model_name, base, processor_params=None):
    pipe = TabularPipeline(
        model_name=model_name,
        task_type="regression",
        tuning_strategy="inference",
        model_params={"device": "cpu"},
        processor_params=processor_params,
    )
    pipe.model = _recorder(base)
    return pipe


@pytest.mark.parametrize(
    "model_name, base",
    [("TabPFNv26", TabPFNv26RegressorWrapper), ("TabPFNv3", TabPFNv3RegressorWrapper)],
)
class TestTabPFNv26v3Regression:
    def test_fit_and_predict_see_identical_features(self, mixed_frame, model_name, base):
        X, y = mixed_frame
        pipe = _build(model_name, base)
        pipe.fit(X, y)
        pipe.predict(X)

        fit_X = pipe.model.fit_X
        (_, predict_X), = pipe.model.predict_calls
        pd.testing.assert_frame_equal(fit_X, predict_X)

        # Concretely: the low-cardinality numeric column is encoded the same way
        # on both sides, rather than raw 1..10 at fit and codes 0..9 at predict.
        assert fit_X["rooms"].min() == predict_X["rooms"].min()

    def test_predict_quantiles_uses_fit_features(self, mixed_frame, model_name, base):
        X, y = mixed_frame
        pipe = _build(model_name, base)
        pipe.fit(X, y)
        pipe.predict_quantiles(X, quantiles=[0.1, 0.9])

        (output_type, predict_X), = pipe.model.predict_calls
        assert output_type == "quantiles"
        pd.testing.assert_frame_equal(pipe.model.fit_X, predict_X)

    def test_context_sampling_is_applied(self, mixed_frame, model_name, base):
        X, y = mixed_frame
        pipe = _build(model_name, base, processor_params={"context_size": 60})
        pipe.fit(X, y)
        assert len(pipe.model.fit_X) == 60


def test_tabpfn_v2_predict_intervals_uses_fit_features(mixed_frame):
    X, y = mixed_frame
    pipe = _build("TabPFN", TabPFNRegressorWrapper)
    pipe.fit(X, y)
    pipe.predict_intervals(X, confidence=0.9)

    quantile_calls = [frame for kind, frame in pipe.model.predict_calls if kind == "quantiles"]
    assert len(quantile_calls) == 1
    pd.testing.assert_frame_equal(pipe.model.fit_X, quantile_calls[0])
