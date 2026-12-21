"""LightPFN 2 integration: vendored tree, estimators, fine-tuning, LoRA, persistence and pipeline.

Every test except the parity check runs on a tiny randomly initialised
LightPFN built from the real architecture code (same switches as the released
checkpoints: summary row stage, row refinement, categorical adapter,
hub-and-spoke ICL with a Hedgehog block), so nothing is downloaded.
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.lightpfn_preprocessor import LightPFNPreprocessor
from tabtune.models.lightpfn import (
    LIGHTPFN_LORA_EXCLUDE,
    LIGHTPFN_LORA_TARGETS,
    LightPFNTabTuneClassifier,
    LightPFNTabTuneRegressor,
    finetune,
)
from tabtune.models.lightpfn import tabtune_support as support
from tabtune.models.lightpfn._lightpfn.checkpoint import save_model
from tabtune.models.lightpfn._lightpfn.model import _triton_ops
from tabtune.models.lightpfn._lightpfn.model.lightpfn import Config, LightPFN
from tabtune.models.regression.lightpfn.regressor import LightPFNRegressorWrapper
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import (
    MODEL_LORA_TARGETS,
    FunctionalWeightLoRALinear,
    LoRALinear,
)

pytestmark = [pytest.mark.integration, pytest.mark.model_lightpfn]

TINY = dict(
    col_dim=16, col_blocks=1, col_heads=2, n_inducing=8, row_blocks=1, row_heads=2, n_cls=2,
    icl_blocks=3, icl_heads=2, n_thinking=4, decoder_heads=2, row_mode="summary", row_refine=True,
    row_refine_rounds=1, cat_adapter=True, icl_mode="hybrid_ha", icl_n_latents=32,
    icl_anchor_rotate=True, icl_hedgehog_dim=8, icl_hybrid_layers=(1,), grad_checkpoint="auto",
)
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("lightpfn")
    paths = {}
    for task, head in (("classification", "classification"), ("regression", "quantiles")):
        torch.manual_seed(0)
        model = LightPFN(Config(head=head, **TINY))
        # Residual branches are zero-initialised; randomise them so outputs depend on the inputs.
        with torch.no_grad():
            for parameter in model.parameters():
                if not parameter.any():
                    parameter.normal_(0, 0.05)
        paths[task] = str(save_model(model, root / task))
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
    kwargs.setdefault("device", "cpu")
    estimator = LightPFNTabTuneClassifier if task == "classification" else LightPFNTabTuneRegressor
    return estimator(model_path=checkpoints[task], allow_auto_download=False, **kwargs)


def fitted(task, checkpoints, frame, **kwargs):
    X, y_cls, y_reg = frame
    return make(task, checkpoints, **kwargs).fit(X[:120], (y_cls if task == "classification" else y_reg)[:120])


def predict(estimator, X):
    return estimator.predict_proba(X) if hasattr(estimator, "predict_proba") else estimator.predict(X)


def episode(estimator, task, rows=120, n_support=80):
    source = support.EpisodeSource(estimator, estimator._tabtune_X_, task)
    X, cat = source.view(1, np.arange(rows), np.random.default_rng(0))
    if task == "classification":
        y = np.searchsorted(estimator.classes_, estimator._tabtune_y_)
        extra = {"n_classes": len(estimator.classes_), "slots": np.arange(16)}
    else:
        y, extra = source.targets(1, np.asarray(estimator._tabtune_y_, dtype=float)), {}
    return X, y[:n_support], y[n_support:rows], cat, extra


class TestRegistry:
    def test_spec(self) -> None:
        assert "LightPFN" in MODEL_REGISTRY
        for alias in ("LightPFN2", "LightPFN-2", "lightpfn", "LightPFN-v2"):
            assert resolve_model_name(alias) == "LightPFN"
        spec = get_model_spec("LightPFN")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning"}
        assert spec.license.commercial_use_ok is True
        assert spec.weights == "ueuegio/LightPFN"

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="LightPFN", task_type="classification")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        processor.fit(X, pd.Series(["p", "q", "p", "q"]))
        assert isinstance(processor.custom_preprocessor_, LightPFNPreprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])

    def test_regression_targets_are_not_rescaled(self) -> None:
        processor = DataProcessor(model_name="LightPFN", task_type="regression")
        assert processor._get_regression_processor().target_scaling_strategy == "none"

    def test_lora_table(self) -> None:
        config = MODEL_LORA_TARGETS["LightPFN"]
        assert tuple(config.target_substrings) == LIGHTPFN_LORA_TARGETS
        assert tuple(config.functional_weight_substrings) == support.LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES


class TestVendoredTree:
    def test_upstream_package_name_is_not_imported(self) -> None:
        assert "lightpfn" not in sys.modules

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        import tabtune.models.lightpfn as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "NOTICE", "PROVENANCE.md", "_lightpfn/pretrained.json"):
            assert (root / name).is_file(), name

    def test_revision_is_pinned(self) -> None:
        assert len(support.DEFAULT_REVISION) == 40 and support.DEFAULT_REPO_ID == "ueuegio/LightPFN"

    @pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU path")
    def test_cpu_path_never_loads_triton(self, checkpoints, frame) -> None:
        X, _, _ = frame
        fitted("classification", checkpoints, frame).predict_proba(X[120:])
        assert _triton_ops.HAS_TRITON is False and _triton_ops.triton is None
        assert not hasattr(_triton_ops, "_mlp_res_rmsnorm_kernel")

    def test_vulkan_is_not_vendored(self, checkpoints, frame) -> None:
        with pytest.raises(ValueError, match="Vulkan"):
            fitted("classification", checkpoints, frame, device="vulkan")


class TestEstimators:
    def test_classifier(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert set(clf.predict(X[120:])) <= set(y)

    def test_regressor_point_and_quantiles(self, checkpoints, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoints, frame)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        q = reg.predict_quantiles(X[120:])
        assert q.shape == (40, 999) and np.all(np.diff(q, axis=1) >= -1e-9)
        levels = reg.predict_quantiles(X[120:], quantiles=[0.1, 0.5, 0.9])
        assert levels.shape == (40, 3) and np.all(levels[:, 0] <= levels[:, 2])

    def test_many_classes_at_inference(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        assert clf.predict_proba(X[120:]).shape == (40, 13)

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError, match="fit"):
            _ = LightPFNTabTuneClassifier().model

    def test_model_is_the_trainable_unfolded_network(self, checkpoints, frame) -> None:
        clf = fitted("classification", checkpoints, frame)
        assert isinstance(clf.model, LightPFN) and not getattr(clf.model, "is_folded", False)
        assert clf.net_ is not clf.model and clf.net_.is_folded
        assert not any(p.is_inference() for p in clf.model.parameters())

    def test_refit_reuses_the_loaded_network(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        network = clf.model
        clf.fit(X[:100], y[:100])
        assert clf.model is network

    def test_to_before_and_after_fit(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = make("classification", checkpoints)
        assert clf.to("cpu") is clf
        clf.fit(X[:120], y[:120])
        assert clf.to("cpu") is clf and clf.predict_proba(X[120:]).shape == (40, 3)
        assert not any(p.is_inference() for p in clf.model.parameters())

    def test_sklearn_params_round_trip(self) -> None:
        clf = LightPFNTabTuneClassifier(n_estimators=3, tuning_strategy="peft")
        assert clone(clf).get_params()["n_estimators"] == 3
        assert clone(clf).get_params()["tuning_strategy"] == "peft"
        assert "model" not in clf.get_params()

    def test_wrong_head_is_rejected(self, checkpoints, frame) -> None:
        X, y, _ = frame
        with pytest.raises(ValueError, match="regressor weights"):
            LightPFNTabTuneRegressor(model_path=checkpoints["classification"], device="cpu").fit(X[:50], y[:50] == "low")


class TestFineTuning:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_a_fixed_episode_is_learnable(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = estimator.model
        X, y_support, y_query, cat, extra = episode(estimator, task)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(model, X, y_support, y_query, task, "cpu", cat=cat, **extra)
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
        support.apply_lora(estimator.model, {"r": 4, "lora_alpha": 8})
        wrapped = {n: m for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)}
        targets = [t for t in LIGHTPFN_LORA_TARGETS if task == "regression" or t != "head.net"]
        for target in targets:
            assert any(target in n for n in wrapped), target
        assert not any(tok in n for n in wrapped for tok in LIGHTPFN_LORA_EXCLUDE)
        for name, module in wrapped.items():
            functional = any(leaf in name for leaf in support.LIGHTPFN_FUNCTIONAL_WEIGHT_LEAVES)
            assert isinstance(module, FunctionalWeightLoRALinear) == functional, name
        trainable = [n for n, p in estimator.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_gradients_reach_every_adapter(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        model = estimator.model
        support.apply_lora(model, {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0})
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.weight.normal_(0, 0.01)
        X, y_support, y_query, cat, extra = episode(estimator, task)
        model.train()
        try:
            support.episode_loss(model, X, y_support, y_query, task, "cpu", cat=cat, **extra).backward()
        finally:
            model.eval()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.any())]
        assert not missing, missing

    def test_adapters_change_predictions_after_a_refit(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        support.apply_lora(clf.model, {"r": 4, "lora_alpha": 8})
        clf.fit(X[:120], y[:120])
        before = clf.predict_proba(X[120:])
        with torch.no_grad():
            for module in clf.model.modules():
                if isinstance(module, FunctionalWeightLoRALinear):
                    module.lora_B.weight.normal_(0, 0.5)
        clf.fit(X[:120], y[:120])
        assert not np.allclose(clf.predict_proba(X[120:]), before)

    def test_merged_copy_matches_the_adapted_network(self, checkpoints, frame) -> None:
        estimator = fitted("regression", checkpoints, frame)
        model = estimator.model
        support.apply_lora(model, {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0})
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.weight.normal_(0, 0.1)
        merged = support.merged_copy(model)
        assert not any(isinstance(m, LoRALinear) for m in merged.modules())
        X, y_support, _, cat, _ = episode(estimator, "regression")
        table = torch.as_tensor(X[None])
        ys = torch.as_tensor(y_support[None])
        with torch.no_grad():
            q1 = model.forward_train_quantiles(table, ys)[0]
            q2 = merged.forward_train_quantiles(table, ys)[0]
        torch.testing.assert_close(q1, q2, atol=1e-4, rtol=1e-4)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(LightPFNTabTuneClassifier(), task="classification")


class TestValidatedLoop:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_report_and_selection(self, checkpoints, frame, task) -> None:
        estimator = fitted(task, checkpoints, frame)
        before = {k: v.clone() for k, v in estimator.model.state_dict().items()}
        finetune(estimator, task=task, params=VAL_PARAMS)
        report = estimator.finetune_report_
        assert report.model == "LightPFN" and report.strategy == "full"
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        if report.kept == "pretrained":
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        else:
            assert report.best < report.baseline
        assert estimator.n_features_in_ == 6 and not estimator.model.training

    def test_diverging_run_keeps_the_pretrained_weights(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        before = clf.predict_proba(X[120:])
        finetune(clf, task="classification",
                 params={**VAL_PARAMS, "learning_rate": 1e6, "grad_clip": 0.0, "patience": 5})
        assert clf.finetune_report_.kept == "pretrained"
        np.testing.assert_allclose(clf.predict_proba(X[120:]), before, atol=1e-6)

    def test_finetuned_weights_reach_the_predictions(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        before = clf.predict_proba(X[120:])
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0})
        assert clf.finetune_report_.kept != "pretrained"
        assert not np.allclose(clf.predict_proba(X[120:]), before)

    def test_finetuned_weights_survive_a_refit(self, checkpoints, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoints, frame)
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0})
        weights = {k: v.clone() for k, v in clf.model.state_dict().items()}
        proba = clf.predict_proba(X[120:])
        clf.fit(X[:120], y[:120])
        assert all(torch.equal(v, weights[k]) for k, v in clf.model.state_dict().items())
        np.testing.assert_allclose(clf.predict_proba(X[120:]), proba, atol=1e-6)

    def test_too_many_classes_for_finetuning(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoints).fit(X[:120], np.arange(120) % 13)
        with pytest.raises(ValueError, match="up to 10 classes"):
            finetune(clf, task="classification", params=FT_PARAMS)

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
    @pytest.mark.parametrize("task", ["classification", "regression"])
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoints, frame, task, peft) -> None:
        X, _, _ = frame
        estimator = fitted(task, checkpoints, frame)
        finetune(estimator, task=task, params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        restored = pickle.loads(pickle.dumps(estimator))
        np.testing.assert_allclose(predict(restored, X[120:]), predict(estimator, X[120:]), atol=1e-6)
        # a refit of the restored estimator keeps the fine-tuned network
        X_fit, y_fit = estimator._tabtune_X_, estimator._tabtune_y_
        restored.fit(X_fit, y_fit)
        np.testing.assert_allclose(predict(restored, X[120:]), predict(estimator, X[120:]), atol=1e-5)

    def test_pickle_of_an_untuned_estimator(self, checkpoints, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoints, frame)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_allclose(restored.predict_proba(X[120:]), clf.predict_proba(X[120:]), atol=1e-6)


class TestPipeline:
    @staticmethod
    def build(checkpoints, task, strategy):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
        return TabularPipeline(
            model_name="LightPFN", task_type=task, tuning_strategy=strategy,
            model_params={"model_path": checkpoints[task], "allow_auto_download": False,
                          "device": "cpu", "n_estimators": 2},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_classification(self, checkpoints, frame, strategy) -> None:
        X, _, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(checkpoints, "classification", strategy)
        pipeline.fit(X[:120], y[:120])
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
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        assert isinstance(pipeline.model, LightPFNRegressorWrapper)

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
        path = tmp_path / "lightpfn.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("estimator, task", [
        (LightPFNTabTuneClassifier, "classification"),
        (LightPFNRegressorWrapper, "regression"),
    ])
    def test_peft_reaches_the_lightpfn_loop(self, monkeypatch, estimator, task) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_lightpfn", fake)
        tuning_module.TuningManager().tune(
            estimator(), np.zeros((4, 2)), np.array([0, 1, 0, 1]),
            strategy="peft", params={"peft_config": {"r": 4}},
        )
        assert seen == {"task": task, "peft": {"r": 4}}


# ------------------------------------------------------------ real weights


def _upstream():
    import lightpfn

    return lightpfn


def _upstream_available() -> bool:
    import importlib.util

    # find_spec only locates the package; importing it here would defeat
    # TestVendoredTree's check that nothing imports the upstream name.
    return importlib.util.find_spec("lightpfn") is not None


@pytest.mark.slow
@pytest.mark.requires_weights
@pytest.mark.skipif(not _upstream_available(), reason="the upstream lightpfn package is not importable")
@pytest.mark.skipif(os.environ.get("HF_HUB_OFFLINE") == "1" and not os.environ.get("HF_HOME"),
                    reason="needs the cached LightPFN weights")
class TestUpstreamParity:
    """Vendored vs upstream ``lightpfn`` 2.0.2 on real data with the real weights (CPU)."""

    def test_classifier(self) -> None:
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split

        upstream = _upstream()
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_te, y_tr, _ = train_test_split(X, y, stratify=y, random_state=0)
        ours = LightPFNTabTuneClassifier(device="cpu").fit(X_tr, y_tr).predict_proba(X_te)
        ref = upstream.LightPFNClassifier(device="cpu").fit(X_tr, y_tr).predict_proba(X_te)
        assert np.abs(ours - ref).max() < 1e-4

    def test_regressor(self) -> None:
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        upstream = _upstream()
        X, y = load_diabetes(return_X_y=True)
        X_tr, X_te, y_tr, _ = train_test_split(X, y, random_state=0)
        ours = LightPFNTabTuneRegressor(device="cpu").fit(X_tr, y_tr)
        ref = upstream.LightPFNRegressor(device="cpu").fit(X_tr, y_tr)
        np.testing.assert_allclose(ours.predict(X_te), ref.predict(X_te), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(ours.predict_quantiles(X_te, quantiles=[0.1, 0.9]),
                                   ref.predict_quantiles(X_te, quantiles=[0.1, 0.9]), rtol=1e-5, atol=1e-4)
