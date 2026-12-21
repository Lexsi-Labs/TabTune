"""Causilo 1.5 integration: vendored tree, estimators, fine-tuning, LoRA, persistence and pipeline.

Every test except the upstream parity check runs on a tiny randomly
initialised Causilo 1.5 network, built from the real architecture code and
saved in upstream's checkpoint format, so nothing is downloaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.causilo15_preprocessor import Causilo15Preprocessor
from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.models.causilo import (
    CAUSILO15_LORA_EXCLUDE,
    CAUSILO15_LORA_TARGETS,
    Causilo15TabTuneClassifier,
    Causilo15TabTuneRegressor,
    CausiloTabTuneClassifier,
    finetune,
)
from tabtune.models.causilo import tabtune_support as support
from tabtune.models.causilo.v1_5.execution.runner import ModelRunner
from tabtune.models.causilo.v1_5.nn.model import Model
from tabtune.models.causilo.v1_5.nn.model_config import ModelConfig
from tabtune.models.regression.causilo.regressor import CausiloRegressorWrapper
from tabtune.models.regression.causilo15.regressor import Causilo15RegressorWrapper
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import (
    MODEL_LORA_TARGETS,
    FunctionalWeightLoRALinear,
    LoRALinear,
)

pytestmark = [pytest.mark.integration, pytest.mark.model_causilo15]

TINY = dict(width=16, column_depth=2, prediction_depth=2)
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}


def tiny_model(task: str, seed: int = 0) -> Model:
    """A Causilo 1.5 network at toy width with every parameter initialised.

    Upstream allocates its latents, Fourier frequencies and missing-value
    embedding with ``torch.empty`` and relies on the checkpoint to fill them.
    """
    torch.manual_seed(seed)
    model = Model(ModelConfig(max_classes=10 if task == "classification" else 0, **TINY))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or name.endswith("normalize.weight"):
                parameter.fill_(1.0)
            elif name.endswith("bias"):
                parameter.zero_()
            elif "frequencies" in name:
                parameter.normal_(0.0, 1.0)
            else:
                parameter.normal_(0.0, 0.15)
    return model.eval()


def save_checkpoint(model: Model, folder, task: str) -> str:
    """Write ``config.json`` + ``model.safetensors`` exactly as upstream validates them."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "architecture": "causilo-v1.5", "format_version": 1, "config_version": 1,
        "task": task, "model": model.config.to_dict(),
    }
    encoded = json.dumps(record).encode()
    (folder / "config.json").write_bytes(encoded)
    metadata = {
        "architecture": "causilo-v1.5", "format_version": "1", "task": task,
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    tensors = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(folder / "model.safetensors"), metadata=metadata)
    return str(folder)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("causilo15")
    return {task: save_checkpoint(tiny_model(task), root / task, task) for task in ("classification", "regression")}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(160, 5)), columns=[f"f{i}" for i in range(5)])
    X["cat"] = rng.choice(list("abc"), size=160)
    X.loc[X.index[:5], "f3"] = np.nan
    y_cls = np.array(["low", "mid", "high"])[(X["f0"] > 0).astype(int) + (X["f1"] > 0.8)]
    y_reg = (X["f0"] * 3 + X["f2"]).to_numpy()
    return X, y_cls, y_reg


def make(task, checkpoints, **kwargs):
    kwargs.setdefault("n_estimators", 2)
    estimator = Causilo15TabTuneClassifier if task == "classification" else Causilo15TabTuneRegressor
    return estimator(model_path=checkpoints[task], device="cpu", **kwargs)


def fitted(task, checkpoints, frame, **kwargs):
    X, y_cls, y_reg = frame
    return make(task, checkpoints, **kwargs).fit(X[:120], (y_cls if task == "classification" else y_reg)[:120])


def predict(estimator, X):
    return estimator.predict_proba(X) if hasattr(estimator, "predict_proba") else estimator.predict(X)


class TestRegistry:
    def test_spec(self) -> None:
        assert "Causilo15" in MODEL_REGISTRY
        for alias in ("Causilo1.5", "causilo-1.5", "Causilo-1.5", "causilo15"):
            assert resolve_model_name(alias) == "Causilo15"
        assert resolve_model_name("Causilo") == "Causilo"
        spec = get_model_spec("Causilo15")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning"}
        assert spec.license.commercial_use_ok is False
        assert spec.weights == "nums-ai/causilo-1.5"
        assert spec.envelope.max_classes is None  # ECOC beyond ten classes

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="Causilo15", task_type="classification")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        processor.fit(X, pd.Series(["p", "q", "p", "q"]))
        assert isinstance(processor.custom_preprocessor_, Causilo15Preprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])

    def test_regression_target_is_not_rescaled(self) -> None:
        processor = DataProcessor(model_name="Causilo15", task_type="regression")
        assert processor._get_regression_processor().target_scaling_strategy == "none"

    def test_lora_table(self) -> None:
        config = MODEL_LORA_TARGETS["Causilo15"]
        assert tuple(config.target_substrings) == CAUSILO15_LORA_TARGETS
        assert tuple(config.functional_weight_substrings) == support.CAUSILO15_FUNCTIONAL_WEIGHT_LEAVES

    def test_routing_classes(self) -> None:
        # Subclasses of the 1.0 estimators, defaulting to the 1.5 checkpoints.
        assert issubclass(Causilo15TabTuneClassifier, CausiloTabTuneClassifier)
        assert issubclass(Causilo15RegressorWrapper, CausiloRegressorWrapper)
        assert Causilo15TabTuneClassifier().model_version == "1.5"
        assert Causilo15RegressorWrapper().model_version == "1.5"
        assert CausiloTabTuneClassifier().model_version == "1.0"


class TestVendoredTree:
    def test_upstream_package_name_is_not_imported(self) -> None:
        assert "causilo" not in sys.modules

    def test_no_absolute_upstream_imports(self) -> None:
        from pathlib import Path

        import tabtune.models.causilo as package

        root = Path(package.__file__).parent
        offenders = [
            str(path.relative_to(root)) for path in root.rglob("*.py")
            if any(line.lstrip().startswith(("from causilo", "import causilo"))
                   for line in path.read_text().splitlines())
        ]
        assert offenders == []

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        import tabtune.models.causilo as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "NOTICE", "PROVENANCE.md"):
            assert (root / name).is_file(), name

    def test_revision_is_pinned(self) -> None:
        from tabtune.models.causilo.model_selection import MODEL_SOURCES

        for task in ("classification", "regression"):
            assert len(MODEL_SOURCES["1.5", task].revision) == 40
            assert MODEL_SOURCES["1.0", task].revision == "94f2bd91db0737d4da59f347910662905ecb5a09"

    def test_triton_is_not_imported_on_cpu(self, checkpoints) -> None:
        # Other TabTune models import triton themselves, so check in a clean interpreter.
        import subprocess

        script = (
            "import sys, numpy as np\n"
            "from tabtune.models.causilo import Causilo15TabTuneClassifier\n"
            "X = np.random.default_rng(0).normal(size=(40, 3)); y = (X[:, 0] > 0).astype(int)\n"
            f"clf = Causilo15TabTuneClassifier(model_path={checkpoints['classification']!r}, device='cpu', n_estimators=1)\n"
            "clf.fit(X[:30], y[:30]).predict_proba(X[30:])\n"
            "assert not any(m.startswith('triton') for m in sys.modules), 'triton imported'\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600)
        assert result.returncode == 0, result.stderr[-2000:]


class TestEstimators:
    def test_classifier(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert set(clf.predict(X[120:])) <= set(y)

    def test_regressor(self, checkpoints, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoints, frame)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        quantiles = reg.predict(X[120:], output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
        assert quantiles.shape == (40, 3) and (np.diff(quantiles, axis=1) >= -1e-6).all()

    def test_upstream_defaults(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = Causilo15TabTuneClassifier(model_path=checkpoints["classification"], device="cpu").fit(X[:120], y[:120])
        assert len(clf._engine.state.dataset.ensemble.feature_signs) == 4
        light = Causilo15TabTuneClassifier(model_path=checkpoints["classification"], device="cpu", mode="light")
        assert len(light.fit(X[:120], y[:120])._engine.state.dataset.ensemble.feature_signs) == 1

    def test_many_classes_use_ecoc(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 13) and np.allclose(proba.sum(axis=1), 1.0)
        assert clf._engine.state.dataset.codec is not None

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError, match="fit"):
            _ = Causilo15TabTuneClassifier().model

    def test_sklearn_params_round_trip(self) -> None:
        clf = Causilo15TabTuneClassifier(n_estimators=3, tuning_strategy="peft", cache_dir="/tmp/x")
        params = clone(clf).get_params()
        assert params["n_estimators"] == 3 and params["tuning_strategy"] == "peft"
        assert params["model_version"] == "1.5" and params["cache_dir"] == "/tmp/x"
        wrapper = clone(Causilo15RegressorWrapper(n_estimators=2, device="cpu"))
        assert wrapper.get_params()["n_estimators"] == 2 and wrapper.model_version == "1.5"

    def test_offline_without_cache_fails_cleanly(self, tmp_path, frame) -> None:
        X, y, _ = frame
        clf = Causilo15TabTuneClassifier(device="cpu", cache_dir=tmp_path, local_files_only=True)
        with pytest.raises(Exception, match="(?i)offline|local|cache|not found|cannot find"):
            clf.fit(X[:40], y[:40])

    def test_model_path_and_checkpoint_path_must_agree(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = Causilo15TabTuneClassifier(model_path=checkpoints["classification"], checkpoint_path="/elsewhere")
        with pytest.raises(ValueError, match="either model_path or checkpoint_path"):
            clf.fit(X[:40], y[:40])


class TestScaleHook:
    def test_context_cache_is_exact(self, checkpoints, frame) -> None:
        from tabtune.scale.cache import supports_context_cache

        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        assert supports_context_cache(clf) == ("use_kv_cache", True)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8})
        without = clf.predict_proba(X[120:])
        clf.set_params(use_kv_cache=True).fit(X[:120], y[:120])
        assert clf._engine.state.caches is not None
        np.testing.assert_allclose(clf.predict_proba(X[120:]), without, atol=1e-6)


class TestTrainingForward:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_matches_upstream_direct_path(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = estimator.model
        features, targets, classes = support.ensemble_views(estimator)[1]
        table = torch.as_tensor(features).unsqueeze(0)
        context = torch.as_tensor(targets[:90], dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            reference = ModelRunner(model, torch.device("cpu")).predict(table, context, num_classes=classes)
        with torch.no_grad():
            ours = support.forward_v15(model, table, context, classes)
        assert ours.shape == reference.shape
        torch.testing.assert_close(ours, reference, atol=1e-5, rtol=1e-5)

    def test_gradients_reach_every_stage(self, checkpoints, frame) -> None:
        estimator = fitted("classification", checkpoints, frame)
        model = estimator.model.train()
        features, targets, classes = support.ensemble_views(estimator)[0]
        try:
            loss = support.episode_loss(model, "1.5", features, targets, classes,
                                        np.arange(80), np.arange(80, 120), "classification", torch.device("cpu"))
            loss.backward()
        finally:
            model.eval()
        stages = {n.split(".")[0] for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert stages == {"feature_embedding", "columns", "row", "prediction"}
        model.zero_grad(set_to_none=True)


class TestFineTuning:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_a_fixed_episode_is_learnable(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = estimator.model
        features, targets, classes = support.ensemble_views(estimator)[0]
        support_rows, query_rows = np.arange(80), np.arange(80, 120)
        optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(
                    model, "1.5", features, targets, classes, support_rows, query_rows, task, torch.device("cpu")
                )
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                losses.append(float(loss.detach()))
        finally:
            model.eval()
        assert losses[-1] < 0.9 * losses[0]

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_lora_wraps_the_declared_layers_and_trains_adapters_only(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        support.apply_lora(estimator.model, {"r": 4, "lora_alpha": 8}, "Causilo15")
        wrapped = {n: m for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)}
        for target in CAUSILO15_LORA_TARGETS:
            assert any(target in n for n in wrapped), target
        assert not any(tok in n for n in wrapped for tok in CAUSILO15_LORA_EXCLUDE)
        for name, module in wrapped.items():
            if name.endswith("attention.projection") or ".gather.projection" in name or ".broadcast.projection" in name:
                assert isinstance(module, FunctionalWeightLoRALinear), name
        trainable = [n for n, p in estimator.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    @pytest.mark.parametrize("leaf", ["attention.projection", "feedforward.output", "row.layers.0.gather.projection"])
    def test_adapters_change_outputs(self, checkpoints, frame, leaf) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        support.apply_lora(clf.model, {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}, "Causilo15")
        before = clf.predict_proba(X[120:])
        with torch.no_grad():
            for name, module in clf.model.named_modules():
                if isinstance(module, LoRALinear) and leaf in name:
                    module.lora_B.weight.normal_(0, 0.5)
        assert not np.allclose(clf.predict_proba(X[120:]), before)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(Causilo15TabTuneClassifier(), task="classification")


class TestValidatedLoop:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_report_and_selection(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        before = {k: v.clone() for k, v in estimator.model.state_dict().items()}
        finetune(estimator, task=task, params=VAL_PARAMS)
        report = estimator.finetune_report_
        assert report.model == "Causilo15" and report.strategy == "full"
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        if report.kept == "pretrained":
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        else:
            assert report.best < report.baseline
        assert estimator._engine.state is not None and not estimator.model.training
        assert "Causilo15" in report.summary()

    def test_diverging_run_keeps_the_pretrained_weights(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        before = clf.predict_proba(X[120:])
        finetune(clf, task="classification",
                 params={**VAL_PARAMS, "learning_rate": 1e6, "grad_clip": 0.0, "patience": 5})
        assert clf.finetune_report_.kept == "pretrained"
        np.testing.assert_allclose(clf.predict_proba(X[120:]), before, atol=1e-6)

    def test_finetuned_weights_survive_a_refit(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0})
        assert clf.finetune_report_.kept == "final"
        weights = {k: v.clone() for k, v in clf.model.state_dict().items()}
        clf.fit(X[:120], y[:120])
        assert all(torch.equal(v, weights[k]) for k, v in clf.model.state_dict().items())

    def test_many_classes_fine_tune_through_ecoc(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        views = support.ensemble_views(clf)
        assert len(views) == clf._engine.state.dataset.code_rows
        assert all(targets.max() < classes == 10 for _, targets, classes in views)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0})
        assert clf.predict_proba(X[120:]).shape == (40, 13)

    def test_second_finetune_starts_from_the_checkpoint(self, checkpoints, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y, _ = frame
        clf = make("classification", checkpoints)
        manager = TuningManager()
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        first = clf.model
        assert clf._tabtune_finetuned
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        assert clf.model is not first


class TestPersistence:
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoints, frame, peft) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_allclose(restored.predict_proba(X[120:]), clf.predict_proba(X[120:]), atol=1e-6)
        assert restored._tabtune_finetuned and restored.finetune_report_.kept == "final"

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_pickle_of_an_untuned_estimator_uses_upstream_state(self, checkpoints, frame, task) -> None:
        X, _, _ = frame
        estimator = fitted(task, checkpoints, frame)
        restored = pickle.loads(pickle.dumps(estimator))
        np.testing.assert_allclose(predict(restored, X[120:]), predict(estimator, X[120:]), atol=1e-6)

    def test_regression_wrapper_pickles_its_settings(self, checkpoints, frame) -> None:
        X, _, y = frame
        reg = Causilo15RegressorWrapper(model_path=checkpoints["regression"], device="cpu", n_estimators=2)
        reg.fit(X[:120], y[:120])
        restored = pickle.loads(pickle.dumps(reg))
        assert restored.n_estimators == 2
        np.testing.assert_allclose(restored.predict(X[120:]), reg.predict(X[120:]), atol=1e-6)


class TestPipeline:
    @staticmethod
    def build(checkpoints, task, strategy):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
        return TabularPipeline(
            model_name="Causilo15", task_type=task, tuning_strategy=strategy,
            model_params={"model_path": checkpoints[task], "device": "cpu", "n_estimators": 2},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_classification(self, checkpoints, frame, strategy) -> None:
        X, _, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(checkpoints, "classification", strategy)
        pipeline.fit(X[:120], y[:120])
        assert isinstance(pipeline.model, Causilo15TabTuneClassifier)
        assert set(np.unique(pipeline.predict(X[120:]))) <= {"yes", "no"}
        proba = pipeline.predict_proba(X[120:])
        assert proba.shape == (40, 2) and np.allclose(proba.sum(axis=1), 1.0)
        if strategy != "inference":
            assert pipeline.model.finetune_report_.strategy == ("lora" if strategy == "peft" else "full")

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_regression(self, checkpoints, frame, strategy) -> None:
        X, _, y = frame
        pipeline = self.build(checkpoints, "regression", strategy)
        pipeline.fit(X[:120], pd.Series(y[:120]))
        assert isinstance(pipeline.model, Causilo15RegressorWrapper)
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()

    def test_predict_quantiles(self, checkpoints, frame) -> None:
        X, _, y = frame
        pipeline = self.build(checkpoints, "regression", "inference")
        pipeline.fit(X[:120], pd.Series(y[:120]))
        levels = [0.1, 0.5, 0.9]
        q = pipeline.predict_quantiles(X[120:], levels)
        assert list(q) == levels
        stacked = np.column_stack([q[level] for level in levels])
        assert stacked.shape == (40, 3) and np.isfinite(stacked).all()
        assert (np.diff(stacked, axis=1) >= -1e-6).all()  # monotone in the level

    def test_save_and_load(self, checkpoints, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y, _ = frame
        pipeline = self.build(checkpoints, "classification", "peft")
        pipeline.fit(X[:120], y[:120])
        path = tmp_path / "causilo15.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("estimator, task", [
        (Causilo15TabTuneClassifier, "classification"),
        (Causilo15RegressorWrapper, "regression"),
    ])
    def test_peft_reaches_the_causilo15_loop(self, monkeypatch, estimator, task) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        def wrong(*args, **kwargs):
            raise AssertionError("Causilo15 was routed to the Causilo 1.0 branch")

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_causilo15", fake)
        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_causilo", wrong)
        tuning_module.TuningManager().tune(
            estimator(), np.zeros((4, 2)), np.array([0, 1, 0, 1]),
            strategy="peft", params={"peft_config": {"r": 4}},
        )
        assert seen == {"task": task, "peft": {"r": 4}}


@pytest.mark.slow
@pytest.mark.requires_weights
class TestUpstreamParity:
    """TabTune's Causilo15 against the upstream ``causilo`` 1.5.1 package, real weights."""

    @pytest.fixture(autouse=True)
    def _upstream(self):
        self.causilo = pytest.importorskip("causilo")
        if not self.causilo.__version__.startswith("1.5"):
            pytest.skip("upstream causilo 1.5.x is not importable")

    def test_classification(self) -> None:
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split

        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        upstream = self.causilo.CausiloClassifier(device="cpu").fit(Xtr, ytr).predict_proba(Xte)
        ours = Causilo15TabTuneClassifier(device="cpu").fit(Xtr, ytr).predict_proba(Xte)
        np.testing.assert_allclose(ours, upstream, atol=1e-5)

    def test_regression(self) -> None:
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        X, y = load_diabetes(return_X_y=True, as_frame=True)
        Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0)
        upstream = self.causilo.CausiloRegressor(device="cpu").fit(Xtr, ytr).predict(Xte)
        ours = Causilo15RegressorWrapper(device="cpu").fit(Xtr, ytr).predict(Xte)
        np.testing.assert_allclose(ours, upstream, rtol=1e-5, atol=1e-4)
