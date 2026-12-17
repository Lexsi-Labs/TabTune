"""Regression target-scaling configuration, fit transform, and inverse-transform tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from tabtune import DataProcessor, TabularPipeline
from tabtune.config import ProcessorConfig
from tabtune.models.regression.tababax.regressor import TabAbaxRegressorWrapper
from tabtune.models.regression.tabpfn.regressor import TabPFNRegressorWrapper
from tabtune.models.regression.tabpfnv3.regressor import TabPFNv3RegressorWrapper
from tabtune.registry.errors import ConfigError

pytestmark = pytest.mark.unit


class _RecordingLinearRegressor:
    """Exact linear regressor that records the target distribution seen in fit()."""

    def __init__(self, with_quantiles: bool = False):
        self._reg = LinearRegression()
        self._with_quantiles = with_quantiles
        self.fit_y = None

    def fit(self, X, y):
        self.fit_y = np.asarray(y, dtype=float).copy()
        self._reg.fit(X, self.fit_y)
        return self

    def predict(self, X, output_type="mean", quantiles=None):
        base = self._reg.predict(X)
        if output_type == "quantiles":
            return [base - 0.1 * (1.0 - q) + 0.1 * q for q in quantiles]
        return base


def _make_regression_data(offset: float = 10000.0, scale: float = 100.0):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "f0": rng.normal(size=120),
            "f1": rng.normal(size=120),
            "f2": rng.normal(size=120),
        }
    )
    y = pd.Series(offset + scale * X["f0"] + 0.5 * scale * X["f1"], name="target")
    return X.iloc[:90], X.iloc[90:], y.iloc[:90], y.iloc[90:]


class TestProcessorConfigAndDefaults:
    def test_processor_config_accepts_target_scaling_strategy_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg = ProcessorConfig.from_dict(
                {"target_scaling_strategy": "robust"}, context="processor_params"
            )
        assert cfg.target_scaling_strategy == "robust"
        assert not any("target_scaling_strategy" in str(w.message) for w in caught)

    def test_processor_config_keeps_none_string_distinct_from_unset(self):
        cfg_none_str = ProcessorConfig.from_dict({"target_scaling_strategy": "none"})
        cfg_unset = ProcessorConfig.from_dict({})
        assert cfg_none_str.target_scaling_strategy == "none"
        assert cfg_unset.target_scaling_strategy is None

    def test_processor_config_rejects_invalid_target_scaling_strategy(self):
        with pytest.raises(ConfigError):
            ProcessorConfig.from_dict({"target_scaling_strategy": "log_magic"})

    @pytest.mark.parametrize(
        "model_name",
        [
            "TabPFN",
            "TabPFNv26",
            "TabPFNv3",
            "TabPFNv35",
            "TabPFNv35Fast",
            "ContextTab",
            "TabDPT",
            "Mitra",
            "MitraV2",
            "Limix",
            "TabICLv2",
            "TabFM",
            "XRFM",
            "ILTM",
            "EXAONETabular",
            "Causilo",
            "TabLDM",
            "LimiXv2",
            "KumoTabular",
            "TabAbax",
        ],
    )
    def test_builtin_regression_models_default_to_no_external_target_scaling(self, model_name):
        dp = DataProcessor(model_name=model_name, task_type="regression")
        assert dp._get_regression_processor().target_scaling_strategy == "none"

    def test_unknown_model_defaults_to_standard_unless_disabled(self):
        default_dp = DataProcessor(model_name=None, task_type="regression")
        disabled_dp = DataProcessor(
            model_name=None, task_type="regression", target_scaling_strategy="none"
        )
        assert default_dp._get_regression_processor().target_scaling_strategy == "standard"
        assert disabled_dp._get_regression_processor().target_scaling_strategy == "none"

    def test_data_processor_get_params_exposes_target_scaling_strategy(self):
        dp = DataProcessor(
            model_name="TabPFNv3", task_type="regression", target_scaling_strategy="minmax"
        )
        assert dp.get_params()["target_scaling_strategy"] == "minmax"

    def test_custom_preprocessor_transform_scales_regression_target(self):
        X_train, _, y_train, _ = _make_regression_data()
        dp = DataProcessor(
            model_name="LimiXv2",
            task_type="regression",
            target_scaling_strategy="standard",
        )
        dp.fit(X_train, y_train)
        _, y_scaled = dp.transform(X_train, y_train)
        assert abs(float(np.mean(y_scaled))) < 1e-9
        assert abs(float(np.std(y_scaled)) - 1.0) < 1e-6


class TestPipelineTargetScaling:
    @pytest.mark.parametrize("strategy", ["standard", "minmax", "robust", "power_transform"])
    @pytest.mark.parametrize("model_name", ["TabPFNv3", "LimiXv2", "TabAbax"])
    def test_predict_and_evaluate_return_original_target_scale(self, model_name, strategy):
        X_train, X_test, y_train, y_test = _make_regression_data()
        pipe = TabularPipeline(
            model_name=model_name,
            task_type="regression",
            tuning_strategy="inference",
            model_params={"device": "cpu"},
            processor_params={"target_scaling_strategy": strategy},
        )
        recorder = _RecordingLinearRegressor()
        pipe.model = recorder
        pipe.fit(X_train, y_train)

        # Model saw scaled targets, not raw ~10000 values.
        assert float(np.mean(np.abs(recorder.fit_y))) < 5.0

        preds = pipe.predict(X_test)
        if strategy == "power_transform":
            # Power transform is monotonic but nonlinear, so a linear regressor
            # on Yeo-Johnson(y) matches an explicit scaled-then-inverted oracle.
            from tabtune.Dataprocess.regression.base_processor import RegressionDataProcessor

            ref_proc = RegressionDataProcessor(target_scaling_strategy="power_transform").fit(y_train)
            oracle = LinearRegression().fit(
                pipe.X_train_processed_, np.asarray(ref_proc.transform(y_train), dtype=float)
            )
            expected = np.asarray(
                ref_proc.inverse_transform(oracle.predict(pipe.processor.transform(X_test)))
            )
            np.testing.assert_allclose(preds, expected, atol=1e-6)
        else:
            np.testing.assert_allclose(preds, y_test.to_numpy(), atol=1e-6)

        metrics = pipe.evaluate(X_test, y_test, output_format=None)
        assert metrics["r2_score"] > 0.99

        residuals = pipe.get_residuals(X_test, y_test)
        np.testing.assert_allclose(residuals, y_test.to_numpy() - preds, atol=1e-9)

    def test_legacy_model_params_target_scaling_does_not_crash_model_init(self):
        X_train, X_test, y_train, y_test = _make_regression_data()
        for model_name in ("TabPFN", "TabPFNv3", "LimiXv2", "TabAbax"):
            pipe = TabularPipeline(
                model_name=model_name,
                task_type="regression",
                tuning_strategy="inference",
                model_params={"device": "cpu", "target_scaling": "robust"},
            )
            assert pipe.model_params["target_scaling"] == "robust"
            pipe.model = _RecordingLinearRegressor()
            pipe.fit(X_train, y_train)
            np.testing.assert_allclose(pipe.predict(X_test), y_test.to_numpy(), atol=1e-6)

    def test_explicit_processor_target_scaling_overrides_model_params(self):
        pipe = TabularPipeline(
            model_name="TabPFNv3",
            task_type="regression",
            tuning_strategy="inference",
            model_params={"device": "cpu", "target_scaling": "standard"},
            processor_params={"target_scaling_strategy": "minmax"},
        )
        X_train, _, y_train, _ = _make_regression_data()
        pipe.model = _RecordingLinearRegressor()
        pipe.fit(X_train, y_train)
        assert pipe.processor.regression_processor_.target_scaling_strategy == "minmax"

    def test_quantiles_and_intervals_inverse_transform_to_original_scale(self):
        class QuantileStub(TabPFNRegressorWrapper):
            def __init__(self):
                self._inner = _RecordingLinearRegressor(with_quantiles=True)

            def fit(self, X, y):
                self._inner.fit(X, y)
                return self

            def predict(self, X, output_type="mean", quantiles=None):
                return self._inner.predict(X, output_type=output_type, quantiles=quantiles)

        X_train, X_test, y_train, y_test = _make_regression_data()
        for model_name, stub_cls in (
            ("TabPFN", QuantileStub),
            (
                "TabPFNv3",
                type("V3Stub", (TabPFNv3RegressorWrapper,), dict(QuantileStub.__dict__)),
            ),
        ):
            pipe = TabularPipeline(
                model_name=model_name,
                task_type="regression",
                tuning_strategy="inference",
                model_params={"device": "cpu"},
                processor_params={"target_scaling_strategy": "minmax"},
            )
            pipe.model = stub_cls()
            pipe.fit(X_train, y_train)

            mean_pred = pipe.predict(X_test)
            q_preds = pipe.predict_quantiles(X_test, quantiles=[0.1, 0.5, 0.9])
            np.testing.assert_allclose(mean_pred, y_test.to_numpy(), atol=1e-6)
            assert np.all(q_preds[0.1] < mean_pred)
            assert np.all(mean_pred < q_preds[0.9])

            if model_name == "TabPFN":
                intervals = pipe.predict_intervals(X_test, confidence=0.8)
                np.testing.assert_allclose(intervals["mean"], mean_pred, atol=1e-6)
                np.testing.assert_allclose(intervals["lower"], q_preds[0.1], atol=1e-6)
                np.testing.assert_allclose(intervals["upper"], q_preds[0.9], atol=1e-6)

    def test_fallthrough_regression_models_do_not_fit_processor_twice(self, monkeypatch):
        X_train, _, y_train, _ = _make_regression_data()
        for model_name, stub_base in (
            ("TabAbax", TabAbaxRegressorWrapper),
            ("LimiXv2", _RecordingLinearRegressor),
        ):
            pipe = TabularPipeline(
                model_name=model_name,
                task_type="regression",
                tuning_strategy="inference",
                model_params={"device": "cpu"},
            )
            fit_calls = 0
            orig_fit = pipe.processor.fit

            def counting_fit(*args, **kwargs):
                nonlocal fit_calls
                fit_calls += 1
                return orig_fit(*args, **kwargs)

            monkeypatch.setattr(pipe.processor, "fit", counting_fit)
            if stub_base is TabAbaxRegressorWrapper:
                class TabAbaxStub(TabAbaxRegressorWrapper):
                    def __init__(self):
                        self._reg = _RecordingLinearRegressor()
                    def fit(self, X, y):
                        self._reg.fit(X, y)
                        return self
                    def predict(self, X, **kwargs):
                        return self._reg.predict(X)
                pipe.model = TabAbaxStub()
            else:
                pipe.model = _RecordingLinearRegressor()

            pipe.fit(X_train, y_train)
            assert fit_calls == 1

    def test_save_and_load_preserves_regression_inverse_transform(self, tmp_path):
        X_train, X_test, y_train, y_test = _make_regression_data()
        pipe = TabularPipeline(
            model_name="LimiXv2",
            task_type="regression",
            tuning_strategy="inference",
            model_params={"device": "cpu"},
            processor_params={"target_scaling_strategy": "standard"},
        )
        pipe.model = _RecordingLinearRegressor()
        pipe.fit(X_train, y_train)

        save_path = tmp_path / "scaled_reg.joblib"
        pipe.save(str(save_path))
        loaded = TabularPipeline.load(str(save_path))
        np.testing.assert_allclose(loaded.predict(X_test), y_test.to_numpy(), atol=1e-6)
