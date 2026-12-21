"""Inpriora integration: vendored tree, estimators, fine-tuning, LoRA, persistence and pipeline.

Every test except the parity test runs on a tiny randomly initialised
Inpriora built from the real architecture code, so nothing is downloaded.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import save_file
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.inpriora_preprocessor import InprioraPreprocessor
from tabtune.models.inpriora import (
    INPRIORA_LORA_EXCLUDE,
    INPRIORA_LORA_TARGETS,
    InprioraTabTuneClassifier,
    InprioraTabTuneRegressor,
    finetune,
)
from tabtune.models.inpriora import tabtune_support as support
from tabtune.models.inpriora.core.config import ModelConfig
from tabtune.models.inpriora.core.model import InprioraModel
from tabtune.models.regression.inpriora.regressor import InprioraRegressorWrapper
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import (
    MODEL_LORA_TARGETS,
    FunctionalWeightLoRALinear,
    LoRALinear,
)

pytestmark = [pytest.mark.integration, pytest.mark.model_inpriora]

TINY = dict(
    embed_dim=8, column_blocks=1, column_heads=2, column_inducing_points=4, row_blocks=1,
    row_heads=2, row_cls_tokens=2, icl_blocks=1, icl_heads=2, ff_factor=2.0,
)
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("inpriora")
    paths = {}
    for task, kind, extra in (
        ("classification", "classifier", {"native_classes": 10}),
        ("regression", "regressor", {"regression_buckets": 64}),
    ):
        config = ModelConfig(model_type=kind, **TINY, **extra)
        torch.manual_seed(0)
        model = InprioraModel(config)
        # Gates and residual branches are zero-initialised; randomise them so outputs depend on the inputs.
        with torch.no_grad():
            for parameter in model.parameters():
                if not parameter.any():
                    parameter.normal_(0, 0.05)
        directory = root / kind
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config.to_dict()))
        save_file(model.state_dict(), str(directory / "model.safetensors"))
        paths[task] = str(directory)
    return paths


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
    estimator = InprioraTabTuneClassifier if task == "classification" else InprioraTabTuneRegressor
    return estimator(model_path=checkpoints[task], offline=True, device="cpu", **kwargs)


def fitted(task, checkpoints, frame, **kwargs):
    X, y_cls, y_reg = frame
    return make(task, checkpoints, **kwargs).fit(X[:120], (y_cls if task == "classification" else y_reg)[:120])


def private(estimator):
    """The estimator's network, detached from upstream's process-wide model cache."""
    return support._private_model(estimator)


class TestRegistry:
    def test_spec(self) -> None:
        assert "Inpriora" in MODEL_REGISTRY
        for alias in ("InPriora", "inpriora", "Inpriora"):
            assert resolve_model_name(alias) == "Inpriora"
        spec = get_model_spec("Inpriora")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning"}
        assert spec.license.commercial_use_ok is True
        assert spec.weights == "ai-for-data/inpriora"

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_data_processor_routes_to_passthrough(self, task) -> None:
        processor = DataProcessor(model_name="Inpriora", task_type=task)
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        y = pd.Series(["p", "q", "p", "q"]) if task == "classification" else pd.Series([1.0, 20.0, 3.0, 40.0])
        processor.fit(X, y)
        assert isinstance(processor.custom_preprocessor_, InprioraPreprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])
        if task == "regression":
            # The model standardises the target itself; the processor must not.
            assert processor.regression_processor_.target_scaling_strategy == "none"

    def test_lora_table(self) -> None:
        config = MODEL_LORA_TARGETS["Inpriora"]
        assert tuple(config.target_substrings) == INPRIORA_LORA_TARGETS
        assert tuple(config.functional_weight_substrings) == support.INPRIORA_FUNCTIONAL_WEIGHT_LEAVES

    def test_revision_is_pinned(self) -> None:
        assert len(support.INPRIORA_REVISION) == 40
        assert InprioraTabTuneClassifier().revision == support.INPRIORA_REVISION
        assert InprioraTabTuneRegressor().revision == support.INPRIORA_REVISION


class TestVendoredTree:
    def test_upstream_package_name_is_not_imported(self) -> None:
        import re
        from pathlib import Path

        import tabtune.models.inpriora as package

        for path in Path(package.__file__).parent.rglob("*.py"):
            assert not re.search(r"^\s*(from|import)\s+inpriora\b", path.read_text(), re.M), path

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        import tabtune.models.inpriora as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "PROVENANCE.md"):
            assert (root / name).is_file(), name

    def test_kernels_do_not_build_on_cpu(self, monkeypatch) -> None:
        from tabtune.models.inpriora.kernels import rmsnorm, swiglu

        def boom():
            raise AssertionError("the Triton kernel must not be built for CPU tensors")

        monkeypatch.setattr(rmsnorm, "_kernel", boom)
        monkeypatch.setattr(swiglu, "_kernel", boom)
        with torch.no_grad():
            assert rmsnorm.triton_rmsnorm(torch.ones(2, 16, dtype=torch.float16), None, 1e-6) is None
            assert swiglu.triton_swiglu(torch.ones(2, 16, dtype=torch.float16)) is None


class TestEstimators:
    def test_classifier(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert set(clf.predict(X[120:])) <= set(y)

    @pytest.mark.parametrize("cache", [False, "repr"])
    def test_cache_modes_agree(self, checkpoints, frame, cache) -> None:
        X, _, _ = frame
        reference = fitted("classification", checkpoints, frame).predict_proba(X[120:])
        other = fitted("classification", checkpoints, frame, cache=cache).predict_proba(X[120:])
        np.testing.assert_allclose(other, reference, atol=1e-5)

    def test_regressor(self, checkpoints, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoints, frame)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        quantiles = reg.predict(X[120:], output_type="quantiles", alphas=[0.1, 0.5, 0.9])
        assert quantiles.shape == (40, 3) and (np.diff(quantiles, axis=1) >= -1e-6).all()

    def test_many_classes_at_inference(self, checkpoints, frame) -> None:
        X, _, _ = frame
        with pytest.warns(UserWarning, match="hierarchical"):
            clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 13) and np.allclose(proba.sum(axis=1), 1.0)

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError, match="fit"):
            _ = InprioraTabTuneClassifier().model

    def test_sklearn_params_round_trip(self) -> None:
        clf = InprioraTabTuneClassifier(n_estimators=3, tuning_strategy="peft", cache_dir="/tmp/x")
        params = clone(clf).get_params()
        assert params["n_estimators"] == 3 and params["tuning_strategy"] == "peft"
        assert params["cache_dir"] == "/tmp/x"

    def test_random_state_alias_seeds_the_ensemble(self, checkpoints, frame) -> None:
        X, _, _ = frame
        a = fitted("classification", checkpoints, frame, random_state=7)
        b = fitted("classification", checkpoints, frame, random_seed=7)
        assert a.random_seed == 0  # the alias does not rewrite the constructor parameter
        np.testing.assert_allclose(a.predict_proba(X[120:]), b.predict_proba(X[120:]), atol=1e-6)


class TestFineTuning:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_a_fixed_episode_is_learnable(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = private(estimator)
        view = support.ensemble_views(estimator)[0]
        raw = np.asarray(estimator.ensemble_.X_, dtype=np.float64)
        support_rows, query_rows = np.arange(80), np.arange(80, 120)
        optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(
                    model, view, raw, support_rows, query_rows, task, torch.device("cpu"), estimator.__dict__.get("n_classes_")
                )
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                losses.append(float(loss.detach()))
        finally:
            model.eval()
        assert losses[-1] < 0.9 * losses[0]

    def test_bar_distribution_is_a_density(self) -> None:
        from tabtune.models.inpriora.core.distribution import BucketDistribution, spline_borders

        distribution = BucketDistribution(spline_borders(64))
        grid = torch.linspace(-1500, 1500, 300_001)
        logits = torch.randn(1, 64).expand(grid.numel(), 64)
        density = support.bar_distribution_log_density(distribution, logits, grid).exp()
        # Integrates to one, the half-normal tails included.
        assert abs(float(torch.trapezoid(density, grid)) - 1.0) < 1e-2

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_lora_wraps_the_declared_layers_and_trains_adapters_only(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = private(estimator)
        support.apply_lora(model, {"r": 4, "lora_alpha": 8})
        wrapped = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
        for target in INPRIORA_LORA_TARGETS:
            assert any(target in n for n in wrapped), target
        assert not any(tok in n for n in wrapped for tok in INPRIORA_LORA_EXCLUDE)
        for name, module in wrapped.items():
            assert isinstance(module, FunctionalWeightLoRALinear) == name.endswith("qkv"), name
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    def test_adapters_on_the_sliced_qkv_change_cached_outputs(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        support.apply_lora(private(clf), {"r": 4, "lora_alpha": 8})
        before = clf.predict_proba(X[120:])
        with torch.no_grad():
            for name, module in clf.model.named_modules():
                if isinstance(module, LoRALinear) and name.endswith("query_layer.attention.qkv"):
                    module.lora_B.weight.normal_(0, 0.5)
        # The kv cache holds keys from the context; the query side reads qkv.weight through F.linear.
        assert not np.allclose(clf.predict_proba(X[120:]), before)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(InprioraTabTuneClassifier(), task="classification")

    def test_finetuning_does_not_touch_the_shared_model_cache(self, checkpoints, frame) -> None:
        X, _, _ = frame
        first = fitted("classification", checkpoints, frame)
        shared = first.model_
        reference = {k: v.clone() for k, v in shared.state_dict().items()}
        finetune(first, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8})
        assert first.model_ is not shared
        assert all(torch.equal(v, reference[k]) for k, v in shared.state_dict().items())
        assert not any(isinstance(m, LoRALinear) for m in shared.modules())
        second = fitted("classification", checkpoints, frame)
        assert second.model_ is shared


class TestValidatedLoop:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    @pytest.mark.parametrize("peft", [False, True])
    def test_report_and_selection(self, checkpoints, frame, task, peft) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = private(estimator)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        finetune(estimator, task=task, params=VAL_PARAMS, peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        report = estimator.finetune_report_
        assert report.model == "Inpriora" and report.strategy == ("lora" if peft else "full")
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        assert np.isfinite(report.history[0]["train_loss"])
        if report.kept == "pretrained" and not peft:
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        elif report.kept == "fine-tuned":
            assert report.best < report.baseline
        assert estimator.n_samples_in_ == 120 and not estimator.model.training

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
        weights = {k: v.clone() for k, v in clf.model.state_dict().items()}
        clf.fit(X[:120], y[:120])
        assert all(torch.equal(v, weights[k]) for k, v in clf.model.state_dict().items())

    def test_too_many_classes_for_finetuning(self, checkpoints, frame) -> None:
        X, _, _ = frame
        with pytest.warns(UserWarning):
            clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        with pytest.raises(ValueError, match="up to 10 classes"):
            finetune(clf, task="classification", params=FT_PARAMS)

    def test_second_finetune_starts_from_the_checkpoint(self, checkpoints, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y, _ = frame
        clf = make("classification", checkpoints)
        manager = TuningManager()
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        first = clf.model_
        assert clf._tabtune_finetuned
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        assert clf.model_ is not first


class TestPersistence:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoints, frame, task, peft) -> None:
        X, _, _ = frame
        estimator = fitted(task, checkpoints, frame)
        finetune(estimator, task=task, params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        restored = pickle.loads(pickle.dumps(estimator))
        predict = "predict_proba" if task == "classification" else "predict"
        np.testing.assert_allclose(getattr(restored, predict)(X[120:]), getattr(estimator, predict)(X[120:]), atol=1e-6)
        assert restored._tabtune_finetuned


class TestPipeline:
    @staticmethod
    def build(checkpoints, task, strategy):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
        return TabularPipeline(
            model_name="Inpriora", task_type=task, tuning_strategy=strategy,
            model_params={"model_path": checkpoints[task], "offline": True, "device": "cpu", "n_estimators": 2},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_classification(self, checkpoints, frame, strategy) -> None:
        X, _, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(checkpoints, "classification", strategy)
        pipeline.fit(X[:120], y[:120])
        assert isinstance(pipeline.model, InprioraTabTuneClassifier)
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
        assert isinstance(pipeline.model, InprioraRegressorWrapper)
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        if strategy != "inference":
            assert pipeline.model.finetune_report_.strategy == ("lora" if strategy == "peft" else "full")

    def test_save_and_load(self, checkpoints, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y, _ = frame
        pipeline = self.build(checkpoints, "classification", "peft")
        pipeline.fit(X[:120], y[:120])
        path = tmp_path / "inpriora.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("estimator, task", [
        (InprioraTabTuneClassifier, "classification"),
        (InprioraRegressorWrapper, "regression"),
    ])
    def test_peft_reaches_the_inpriora_loop(self, monkeypatch, estimator, task) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_inpriora", fake)
        tuning_module.TuningManager().tune(
            estimator(), np.zeros((4, 2)), np.array([0, 1, 0, 1]),
            strategy="peft", params={"peft_config": {"r": 4}},
        )
        assert seen == {"task": task, "peft": {"r": 4}}


@pytest.mark.requires_weights
@pytest.mark.slow
class TestUpstreamParity:
    """The vendored estimators reproduce the upstream ``inpriora`` package on the released weights."""

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_matches_upstream(self, task) -> None:
        upstream = pytest.importorskip("inpriora")
        from sklearn.datasets import load_breast_cancer, load_diabetes
        from sklearn.model_selection import train_test_split

        loader = load_breast_cancer if task == "classification" else load_diabetes
        X, y = loader(return_X_y=True)
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=0)
        common = dict(n_estimators=4, random_seed=0, device="cpu", revision=support.INPRIORA_REVISION)
        if task == "classification":
            ours = InprioraTabTuneClassifier(**common).fit(X_train, y_train).predict_proba(X_test)
            theirs = upstream.InprioraClassifier(**common).fit(X_train, y_train).predict_proba(X_test)
            assert np.abs(ours - theirs).max() < 1e-4
        else:
            ours = InprioraTabTuneRegressor(**common).fit(X_train, y_train).predict(X_test)
            theirs = upstream.InprioraRegressor(**common).fit(X_train, y_train).predict(X_test)
            assert np.abs(ours - theirs).max() < 1e-3 * np.std(y_train)
