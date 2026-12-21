"""PredictLM integration: vendored tree, estimators, fine-tuning, LoRA, persistence and pipeline.

Every test except the parity test runs on a tiny randomly initialised
PredictLMv11 built from the real architecture code, so nothing is downloaded.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.predictlm_preprocessor import PredictLMPreprocessor
from tabtune.models.predictlm import (
    PREDICTLM_LORA_EXCLUDE,
    PREDICTLM_LORA_TARGETS,
    PredictLMTabTuneClassifier,
    PredictLMTabTuneRegressor,
    finetune,
)
from tabtune.models.predictlm import tabtune_support as support
from tabtune.models.predictlm.predictlm_v11 import PredictLMv11, V11Config
from tabtune.models.predictlm.predictlm_v11.inference import HF_CHECKPOINTS, load_checkpoint
from tabtune.models.regression.predictlm.regressor import PredictLMRegressorWrapper
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import MODEL_LORA_TARGETS, LoRALinear

pytestmark = [pytest.mark.integration, pytest.mark.model_predictlm]

TINY = dict(d_model=32, n_layers=6, n_heads=2, d_ffn=64, max_features=16, n_bins=64)
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}


def _save(path, **overrides):
    torch.manual_seed(0)
    cfg = V11Config(**{**TINY, **overrides})
    model = PredictLMv11(cfg)
    state = {k: v for k, v in model.state_dict().items() if k not in ("y_embed.freqs",)}
    torch.save({"cfg": dataclasses.asdict(cfg), "model": state, "ema": state, "step": 7}, path)
    return str(path)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    return _save(tmp_path_factory.mktemp("predictlm") / "tiny.pt")


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(160, 5)), columns=[f"f{i}" for i in range(5)])
    X["cat"] = rng.choice(list("abc"), size=160)
    X.loc[X.index[:5], "f3"] = np.nan
    y_cls = np.array(["low", "mid", "high"])[(X["f0"] > 0).astype(int) + (X["f1"] > 0.8)]
    y_reg = (X["f0"] * 3 + X["f2"]).to_numpy()
    return X, y_cls, y_reg


def make(task, checkpoint, **kwargs):
    estimator = PredictLMTabTuneClassifier if task == "classification" else PredictLMTabTuneRegressor
    return estimator(model_path=checkpoint, allow_auto_download=False, device="cpu", **kwargs)


def fitted(task, checkpoint, frame, **kwargs):
    X, y_cls, y_reg = frame
    return make(task, checkpoint, **kwargs).fit(X[:120], (y_cls if task == "classification" else y_reg)[:120])


def predict(estimator, X):
    return estimator.predict_proba(X) if hasattr(estimator, "predict_proba") else estimator.predict(X)


class TestRegistry:
    def test_spec(self) -> None:
        assert "PredictLM" in MODEL_REGISTRY
        for alias in ("predictlm", "PredictLM-v11", "predictlm_v11", "PREDICTLM"):
            assert resolve_model_name(alias) == "PredictLM"
        spec = get_model_spec("PredictLM")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning"}
        assert spec.license.commercial_use_ok is True
        assert spec.envelope.max_classes == 10 and spec.envelope.max_features == 128
        assert spec.weights == "zerooneresearch/predictlm-base-26m"

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="PredictLM", task_type="classification")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        processor.fit(X, pd.Series(["p", "q", "p", "q"]))
        assert isinstance(processor.custom_preprocessor_, PredictLMPreprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])

    def test_regression_target_is_not_scaled(self) -> None:
        processor = DataProcessor(model_name="PredictLM", task_type="regression")
        assert processor._get_regression_processor().target_scaling_strategy == "none"

    def test_lora_table(self) -> None:
        config = MODEL_LORA_TARGETS["PredictLM"]
        assert tuple(config.target_substrings) == PREDICTLM_LORA_TARGETS
        assert tuple(config.functional_weight_substrings) == support.PREDICTLM_FUNCTIONAL_WEIGHT_LEAVES

    def test_checkpoints_are_pinned(self) -> None:
        for repo in support.SIZES.values():
            filename, revision = HF_CHECKPOINTS[repo]
            assert filename.endswith(".pt") and len(revision) == 40


class TestVendoredTree:
    def test_upstream_package_name_is_not_imported(self) -> None:
        assert "predictlm_v11" not in sys.modules
        assert support.PredictLM.__module__ == "tabtune.models.predictlm.predictlm_v11.inference"

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        import tabtune.models.predictlm as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "PROVENANCE.md", "predictlm_v11/model.py"):
            assert (root / name).is_file(), name

    def test_checkpoint_config_is_honoured(self, tmp_path) -> None:
        # Mini stores share_factor=2; upstream's loader dropped it and left blocks random.
        path = _save(tmp_path / "shared.pt", share_factor=2)
        model, cfg, step = load_checkpoint(path)
        assert cfg.share_factor == 2 and len(model.shared_layers) == 1 and step == 7

    def test_mismatched_checkpoint_is_rejected(self, tmp_path) -> None:
        path = _save(tmp_path / "bad.pt")
        payload = torch.load(path, weights_only=True)
        payload["cfg"]["share_factor"] = 2
        torch.save(payload, path)
        with pytest.raises(ValueError, match="does not match"):
            load_checkpoint(path)


class TestEstimators:
    def test_classifier(self, checkpoint, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoint, frame)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert list(clf.classes_) == ["high", "low", "mid"]
        assert set(clf.predict(X[120:])) <= set(y)

    def test_regressor(self, checkpoint, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoint, frame)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()

    def test_numpy_input_and_unseen_category(self, checkpoint, frame) -> None:
        X, y, _ = frame
        clf = make("classification", checkpoint).fit(X[:120].to_numpy(dtype=object), y[:120])
        query = X[120:].copy()
        query.loc[query.index[0], "cat"] = "zzz"
        assert np.isfinite(clf.predict_proba(query.to_numpy(dtype=object))).all()

    def test_too_many_classes(self, checkpoint, frame) -> None:
        X, _, _ = frame
        with pytest.raises(ValueError, match="at most 10 classes"):
            make("classification", checkpoint).fit(X[:120], np.arange(120) % 13)

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError, match="fit"):
            _ = PredictLMTabTuneClassifier().model

    def test_sklearn_params_round_trip(self) -> None:
        clf = PredictLMTabTuneClassifier(size="mini", tuning_strategy="peft")
        assert clone(clf).get_params()["size"] == "mini"
        assert clone(clf).get_params()["tuning_strategy"] == "peft"

    def test_unknown_size(self) -> None:
        with pytest.raises(ValueError, match="size must be one of"):
            PredictLMTabTuneClassifier(size="huge").fit(np.zeros((4, 2)), [0, 1, 0, 1])


class TestFineTuning:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_a_fixed_episode_is_learnable(self, checkpoint, frame, task) -> None:
        estimator = fitted(task, checkpoint, frame)
        model = estimator.model
        features = estimator.predictor_._X_ctx
        targets = estimator.predictor_._y_ctx
        n_classes = estimator.predictor_._n_classes
        support_rows, query_rows = np.arange(80), np.arange(80, 120)
        optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(model, features, targets, support_rows, query_rows, task,
                                            n_classes, torch.device("cpu"))
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                losses.append(float(loss.detach()))
        finally:
            model.eval()
        assert losses[-1] < 0.9 * losses[0]

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_lora_wraps_the_declared_layers_and_trains_adapters_only(self, checkpoint, frame, task) -> None:
        estimator = fitted(task, checkpoint, frame)
        support.apply_lora(estimator.model, {"r": 4, "lora_alpha": 8})
        wrapped = {n: m for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)}
        for target in PREDICTLM_LORA_TARGETS:
            assert any(target in n for n in wrapped), target
        assert not any(tok in n for n in wrapped for tok in PREDICTLM_LORA_EXCLUDE)
        trainable = [n for n, p in estimator.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    def test_adapters_change_outputs(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame)
        support.apply_lora(clf.model, {"r": 4, "lora_alpha": 8})
        before = clf.predict_proba(X[120:])
        with torch.no_grad():
            for module in clf.model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.weight.normal_(0, 0.5)
        assert not np.allclose(clf.predict_proba(X[120:]), before)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(PredictLMTabTuneClassifier(), task="classification")

    def test_unknown_recipe(self, checkpoint, frame) -> None:
        clf = fitted("classification", checkpoint, frame)
        with pytest.raises(ValueError, match="recipe"):
            finetune(clf, task="classification", params={"recipe": "magic"})


class TestValidatedLoop:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_report_and_selection(self, checkpoint, frame, task) -> None:
        estimator = fitted(task, checkpoint, frame)
        before = {k: v.clone() for k, v in estimator.model.state_dict().items()}
        finetune(estimator, task=task, params=VAL_PARAMS)
        report = estimator.finetune_report_
        assert report.model == "PredictLM" and report.strategy == "full"
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        if report.kept == "pretrained":
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        else:
            assert report.best < report.baseline
        assert estimator.n_samples_in_ == 120 and not estimator.model.training

    def test_ttt_recipe(self, checkpoint, frame) -> None:
        reg = fitted("regression", checkpoint, frame)
        finetune(reg, task="regression", params={"recipe": "ttt", "min_validation_rows": 8},
                 peft_config={"r": 4, "lora_alpha": 8})
        report = reg.finetune_report_
        assert report.config["recipe"] == "ttt" and report.strategy == "lora"
        assert report.config["learning_rate"] == 1e-4 and report.config["max_support_size"] == 384
        assert report.epochs_run >= 1

    def test_diverging_run_keeps_the_pretrained_weights(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame)
        before = clf.predict_proba(X[120:])
        finetune(clf, task="classification",
                 params={**VAL_PARAMS, "learning_rate": 1e6, "grad_clip": 0.0, "patience": 5})
        assert clf.finetune_report_.kept == "pretrained"
        np.testing.assert_allclose(clf.predict_proba(X[120:]), before, atol=1e-6)

    def test_finetuned_weights_survive_a_refit(self, checkpoint, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoint, frame)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0})
        weights = {k: v.clone() for k, v in clf.model.state_dict().items()}
        clf.fit(X[:120], y[:120])
        assert all(torch.equal(v, weights[k]) for k, v in clf.model.state_dict().items())

    def test_second_finetune_starts_from_the_checkpoint(self, checkpoint, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y, _ = frame
        clf = make("classification", checkpoint)
        manager = TuningManager()
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        first = clf.model_
        assert clf._tabtune_finetuned
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        assert clf.model_ is not first


class TestPersistence:
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoint, frame, peft) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_allclose(restored.predict_proba(X[120:]), clf.predict_proba(X[120:]), atol=1e-6)

    def test_pickle_of_an_untuned_estimator_reloads_the_checkpoint(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame)
        payload = pickle.dumps(clf)
        assert len(payload) < 200_000  # weights are not embedded
        restored = pickle.loads(payload)
        np.testing.assert_allclose(restored.predict_proba(X[120:]), clf.predict_proba(X[120:]), atol=1e-6)


class TestPipeline:
    @staticmethod
    def build(checkpoint, task, strategy, model_name="PredictLM"):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
        return TabularPipeline(
            model_name=model_name, task_type=task, tuning_strategy=strategy,
            model_params={"model_path": checkpoint, "allow_auto_download": False, "device": "cpu"},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_classification(self, checkpoint, frame, strategy) -> None:
        X, _, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(checkpoint, "classification", strategy, model_name="predictlm")
        pipeline.fit(X[:120], y[:120])
        assert isinstance(pipeline.model, PredictLMTabTuneClassifier)
        assert set(np.unique(pipeline.predict(X[120:]))) <= {"yes", "no"}
        proba = pipeline.predict_proba(X[120:])
        assert proba.shape == (40, 2) and np.allclose(proba.sum(axis=1), 1.0)
        if strategy != "inference":
            assert pipeline.model.finetune_report_.strategy == ("lora" if strategy == "peft" else "full")

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_regression(self, checkpoint, frame, strategy) -> None:
        X, _, y = frame
        pipeline = self.build(checkpoint, "regression", strategy, model_name="PredictLM-v11")
        pipeline.fit(X[:120], pd.Series(y[:120]))
        assert isinstance(pipeline.model, PredictLMRegressorWrapper)
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()

    def test_save_and_load(self, checkpoint, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y, _ = frame
        pipeline = self.build(checkpoint, "classification", "peft")
        pipeline.fit(X[:120], y[:120])
        path = tmp_path / "predictlm.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("estimator, task", [
        (PredictLMTabTuneClassifier, "classification"),
        (PredictLMRegressorWrapper, "regression"),
    ])
    def test_peft_reaches_the_predictlm_loop(self, monkeypatch, estimator, task) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_predictlm", fake)
        tuning_module.TuningManager().tune(
            estimator(), np.zeros((4, 2)), np.array([0, 1, 0, 1]),
            strategy="peft", params={"peft_config": {"r": 4}},
        )
        assert seen == {"task": task, "peft": {"r": 4}}


@pytest.mark.slow
@pytest.mark.requires_weights
@pytest.mark.skipif(importlib.util.find_spec("predictlm") is None,
                    reason="the upstream predictlm package (11.1.0) is not importable")
@pytest.mark.parametrize("size", ["base", "mini"])
def test_parity_with_upstream_package(size) -> None:
    """Vendored vs upstream ``predictlm`` 11.1.0 on real weights (Auto-Duo off).

    Upstream's loader ignores Mini's ``share_factor``, so for Mini the reference
    is upstream's network and front door built from the checkpoint's full config.
    """
    import predictlm as upstream
    from predictlm.model import PredictLMv11 as UpstreamModel
    from predictlm.model import V11Config as UpstreamConfig
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.model_selection import train_test_split

    path = support.resolve_checkpoint(size)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = UpstreamConfig(**{k: v for k, v in payload["cfg"].items() if k in UpstreamConfig.__dataclass_fields__})
    network = UpstreamModel(cfg)
    network.load_state_dict(payload.get("ema", payload["model"]), strict=False)
    reference = upstream.PredictLM(network, cfg, device="cpu", auto_duo=False)

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    ours = PredictLMTabTuneClassifier(size=size, device="cpu").fit(X_tr, y_tr).predict_proba(X_te)
    theirs = reference.fit(X_tr, y_tr, task_type="classification").predict_proba(X_te)
    assert np.abs(ours - theirs).max() < 1e-5

    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
    ours = PredictLMTabTuneRegressor(size=size, device="cpu").fit(X_tr, y_tr).predict(X_te)
    theirs = reference.fit(X_tr, y_tr, task_type="regression").predict(X_te)
    np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-4)
