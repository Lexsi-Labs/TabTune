"""TabDPT v1.3 integration: vendored tree, estimators, fine-tuning (episodic and the 0.2.x modes), LoRA,
persistence and pipeline.

Every test except the parity check runs on a tiny randomly initialised TabDPT
built from the real v1.3 architecture code and saved as a safetensors
checkpoint with upstream's metadata layout, so nothing is downloaded.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.tabdpt_preprocessor import TabDPTPreprocessor
from tabtune.models.regression.tabdpt.regressor import TabDPTRegressorWrapper
from tabtune.models.tabdpt import (
    DEFAULT_REVISION,
    TABDPT_LORA_EXCLUDE,
    TABDPT_LORA_TARGETS,
    TabDPTClassifier,
    TabDPTTabTuneClassifier,
    TabDPTTabTuneModel,
    TabDPTTabTuneRegressor,
    finetune,
)
from tabtune.models.tabdpt import tabtune_support as support
from tabtune.models.tabdpt.model import TabDPTModel
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import MODEL_LORA_TARGETS, LoRALinear

pytestmark = [pytest.mark.integration, pytest.mark.model_tabdpt]

TINY = dict(
    emsize=16, max_num_classes=10, regression_bin_count=64, regression_bin_min=-10, regression_bin_max=10,
    max_num_features=8, max_eval_context=1024, min_eval_context=64, nhead=2, ff_dim=32, nlayers=2,
    y_encoder_dim=8, enc_cell_dim=-1, num_col_attn_layers=2, n_thinking_rows=4,
)
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}
LEGACY_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 40, "query_size": 20, "batch_size": 16,
                 "learning_rate": 1e-3, "show_progress": False, "device": "cpu"}


def tiny_network(seed: int = 0) -> TabDPTModel:
    m = TINY
    torch.manual_seed(seed)
    network = TabDPTModel(
        dropout=0.0, enc_cell_dim=-1, n_out=m["max_num_classes"], regression_bin_count=m["regression_bin_count"],
        regression_bin_min=m["regression_bin_min"], regression_bin_max=m["regression_bin_max"], nhead=m["nhead"],
        nhid=m["ff_dim"], ninp=m["emsize"], nlayers=m["nlayers"], num_features=m["max_num_features"],
        base_len=m["min_eval_context"], max_len=m["max_eval_context"], y_encoder_dim=m["y_encoder_dim"],
        n_thinking_rows=m["n_thinking_rows"],
    )
    # out_proj / q_gate / ff.down are zero-initialised; randomise them so outputs depend on the inputs.
    with torch.no_grad():
        for parameter in network.parameters():
            if not parameter.any():
                parameter.normal_(0, 0.05)
    return network


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    from safetensors.torch import save_file

    path = tmp_path_factory.mktemp("tabdpt") / "tabdpt1_3_tiny.safetensors"
    cfg = {"training": {"dropout": 0.0}, "env": {"device": "cpu"}, "model": TINY}
    state = {k: v.contiguous() for k, v in tiny_network().state_dict().items()}
    save_file(state, str(path), metadata={"cfg": json.dumps(cfg)})
    return str(path)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(160, 10)), columns=[f"f{i}" for i in range(10)])  # > 8 inputs: PCA
    X["cat"] = rng.choice(list("abc"), size=160)
    X.loc[X.index[:5], "f3"] = np.nan
    y_cls = np.array(["low", "mid", "high"])[(X["f0"] > 0).astype(int) + (X["f1"] > 0.8)]
    y_reg = (X["f0"] * 3 + X["f2"]).to_numpy()
    return X, y_cls, y_reg


def make(task, checkpoint, **kwargs):
    kwargs.setdefault("n_ensembles", 2)
    kwargs.setdefault("context_size", 64)
    estimator = TabDPTTabTuneClassifier if task == "classification" else TabDPTTabTuneRegressor
    return estimator(model_path=checkpoint, allow_auto_download=False, device="cpu", **kwargs)


def fitted(task, checkpoint, frame, **kwargs):
    X, y_cls, y_reg = frame
    return make(task, checkpoint, **kwargs).fit(X[:120], (y_cls if task == "classification" else y_reg)[:120])


def predict(estimator, X):
    return estimator.predict_proba(X) if hasattr(estimator, "predict_proba") else estimator.predict(X)


class TestRegistry:
    def test_spec(self) -> None:
        assert "TabDPT" in MODEL_REGISTRY
        for alias in ("Tab-DPT", "tabdpt", "TabDPT-1.3", "TabDPT-v1.3", "TabDPT-Turbo", "tabdpt_turbo"):
            assert resolve_model_name(alias) == "TabDPT"
        spec = get_model_spec("TabDPT")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning", "sft", "turn_by_turn", "episodic"}
        assert spec.license.commercial_use_ok is True
        assert spec.weights == "Layer6/TabDPT"

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="TabDPT", task_type="classification")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        processor.fit(X, pd.Series(["p", "q", "p", "q"]))
        assert isinstance(processor.custom_preprocessor_, TabDPTPreprocessor)
        out = np.asarray(processor.transform(X))
        assert out.shape == (4, 2) and np.isfinite(out).all()
        assert np.isclose(out[1], 8.0 / 3.0).sum() == 1  # missing value -> training column mean

    def test_regression_targets_are_not_scaled(self) -> None:
        processor = DataProcessor(model_name="TabDPT", task_type="regression")
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        processor.fit(X, pd.Series([10.0, 20.0, 30.0, 40.0]))
        _, y = processor.transform(X, pd.Series([10.0, 20.0, 30.0, 40.0]))
        np.testing.assert_allclose(np.asarray(y, dtype=float), [10.0, 20.0, 30.0, 40.0])

    def test_lora_table(self) -> None:
        assert tuple(MODEL_LORA_TARGETS["TabDPT"].target_substrings) == TABDPT_LORA_TARGETS

    def test_pinned_revision(self) -> None:
        clf = TabDPTTabTuneClassifier()
        assert clf.checkpoint_revision == DEFAULT_REVISION and len(DEFAULT_REVISION) == 40
        assert clf.checkpoint_file == "tabdpt1_3.safetensors" and clf.repo_id == "Layer6/TabDPT"


class TestVendoredTree:
    def test_vendored_modules_only(self) -> None:
        for cls in TabDPTTabTuneClassifier.__mro__ + TabDPTTabTuneRegressor.__mro__:
            module = cls.__module__
            assert not module.startswith("tabdpt"), module

    def test_licence_files_ship_with_the_tree(self) -> None:
        import tabtune.models.tabdpt as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "NOTICE", "PROVENANCE.md"):
            assert (root / name).is_file(), name
        for source in root.glob("*.py"):
            assert "from tabdpt" not in source.read_text() and "import tabdpt" not in source.read_text()

    def test_faiss_is_not_imported_with_the_tree(self) -> None:
        import subprocess
        import sys

        code = "import sys, tabtune.models.tabdpt; print('faiss' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "False"


class TestEstimators:
    def test_construction_does_not_read_the_checkpoint(self, tmp_path) -> None:
        clf = TabDPTTabTuneClassifier(model_path=str(tmp_path / "missing.safetensors"))
        assert clf.__dict__.get("_tabtune_model") is None
        with pytest.raises((FileNotFoundError, OSError)):
            clf.model  # noqa: B018 - first access loads

    def test_classifier(self, checkpoint, frame) -> None:
        X, y, _ = frame
        clf = fitted("classification", checkpoint, frame)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert list(clf.classes_) == ["high", "low", "mid"]
        np.testing.assert_array_equal(clf.predict(X[120:]), clf.classes_[proba.argmax(1)])
        np.testing.assert_allclose(clf.ensemble_predict_proba(X[120:]), proba)
        single = clf.predict_proba(X[120:], n_ensembles=1)
        assert single.shape == (40, 3) and not np.allclose(single, proba)

    def test_classifier_is_deterministic_and_seeded(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame)
        np.testing.assert_allclose(clf.predict_proba(X[120:]), clf.predict_proba(X[120:]))
        assert not np.allclose(clf.predict_proba(X[120:], seed=5), clf.predict_proba(X[120:]))

    @pytest.mark.parametrize("reduction", ["subsample", "subsample-balanced", "retrieval"])
    def test_context_reductions(self, checkpoint, frame, reduction) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame, context_reduction=reduction, context_size=32)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)

    def test_regressor(self, checkpoint, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoint, frame)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        low, mid, high = reg.predict(X[120:], output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
        assert (low <= mid + 1e-6).all() and (mid <= high + 1e-6).all()
        full = reg.predict_distribution(X[120:])
        assert full["logits"].shape == (40, TINY["regression_bin_count"])

    def test_many_classes_at_inference(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoint).fit(X[:120], np.arange(120) % 13)
        proba = clf.predict_proba(X[120:])
        assert proba.shape == (40, 13) and np.allclose(proba.sum(axis=1), 1.0)

    def test_sklearn_params_round_trip(self) -> None:
        clf = TabDPTTabTuneClassifier(n_ensembles=3, tuning_strategy="peft", context_size=None)
        params = clone(clf).get_params()
        assert params["n_ensembles"] == 3 and params["tuning_strategy"] == "peft" and params["context_size"] is None

    def test_deprecated_inf_batch_size(self) -> None:
        with pytest.warns(DeprecationWarning, match="inf_batch_size"):
            TabDPTTabTuneClassifier(inf_batch_size=16)

    def test_older_checkpoints_are_refused(self, tmp_path) -> None:
        from safetensors.torch import save_file

        path = tmp_path / "tabdpt1_1.safetensors"
        save_file({"y_encoder.weight": torch.zeros(4, 1)}, str(path),
                  metadata={"cfg": json.dumps({"model": TINY, "training": {"dropout": 0.0}, "env": {}})})
        with pytest.raises(ValueError, match="v1.3"):
            TabDPTTabTuneClassifier(model_path=str(path)).model  # noqa: B018

    def test_network_accepts_the_legacy_call_convention(self, checkpoint, frame) -> None:
        clf = fitted("classification", checkpoint, frame)
        network = clf.model
        assert isinstance(network, TabDPTTabTuneModel)
        x = torch.randn(1, 30, 8)
        y = torch.randint(0, 3, (1, 20)).float()
        native = network(x_src=x, y_src=y, is_cls=True)
        assert native.shape == (10, 1, TINY["max_num_classes"] + TINY["regression_bin_count"])
        legacy = network(x_src=x, y_src=y.unsqueeze(-1), task="cls")
        torch.testing.assert_close(legacy, native[..., : TINY["max_num_classes"]])
        reg = network(x, (y * 100 + 5).unsqueeze(-1), task="reg")
        assert reg.shape == (10, 1) and reg.min() > -2000 and reg.max() < 2000


class TestFineTuning:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_a_fixed_episode_is_learnable(self, checkpoint, frame, task) -> None:
        estimator = fitted(task, checkpoint, frame)
        model = estimator.model
        data = support.EpisodeData.from_estimator(estimator)
        support_rows, query_rows = np.arange(80), np.arange(80, 120)
        x, ys, yq = support.episode_inputs(data, support_rows, query_rows, np.random.default_rng(0),
                                           torch.device("cpu"))
        assert x.shape == (1, 120, TINY["max_num_features"])
        optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(model, x, ys, yq, task, n_classes=3)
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
        wrapped = {n for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)}
        for leaf in ("q_proj", "k_proj", "v_proj", "out_proj", "ff.up", "ff.down", "head.0", "reg_y_encoders"):
            assert any(leaf in n for n in wrapped), leaf
        assert "encoder" in wrapped
        assert not any(tok in n for n in wrapped for tok in TABDPT_LORA_EXCLUDE)
        trainable = [n for n, p in estimator.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(TabDPTTabTuneClassifier(), task="classification")


class TestValidatedLoop:
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_report_and_selection(self, checkpoint, frame, task) -> None:
        estimator = fitted(task, checkpoint, frame)
        before = {k: v.clone() for k, v in estimator.model.state_dict().items()}
        finetune(estimator, task=task, params=VAL_PARAMS)
        report = estimator.finetune_report_
        assert report.model == "TabDPT" and report.strategy == "full"
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        if report.kept == "pretrained":
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        else:
            assert report.best < report.baseline
        assert estimator.n_instances == 120 and not estimator.model.training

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

    def test_too_many_classes_for_finetuning(self, checkpoint, frame) -> None:
        X, _, _ = frame
        clf = make("classification", checkpoint).fit(X[:120], np.arange(120) % 13)
        with pytest.raises(ValueError, match="up to 10 classes"):
            finetune(clf, task="classification", params=FT_PARAMS)

    def test_second_episodic_finetune_starts_from_the_checkpoint(self, checkpoint, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y, _ = frame
        clf = make("classification", checkpoint)
        manager = TuningManager()
        params = {**FT_PARAMS, "finetune_mode": "episodic", "validation_fraction": 0.0}
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(params))
        first = clf.model
        assert clf._tabtune_finetuned
        manager.tune(clf, X[:120], y[:120], strategy="finetune", params=dict(params))
        assert clf.model is not first


class TestLegacyModes:
    """The 0.2.x fine-tuners (meta-learning, sft, turn_by_turn) run on the v1.3 network unchanged."""

    @pytest.mark.parametrize("mode", ["meta-learning", "sft"])
    @pytest.mark.parametrize("peft", [False, True])
    def test_classification(self, checkpoint, frame, mode, peft) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y, _ = frame
        clf = make("classification", checkpoint)
        X_proc, codes = TabDPTPreprocessor(task_type="classification").fit(X[:120], y[:120]).transform(
            X[:120], y[:120])
        before = {k: v.clone() for k, v in clf.model.state_dict().items()}
        params = {**LEGACY_PARAMS, "finetune_mode": mode}
        if peft:
            params["peft_config"] = {"r": 4, "lora_alpha": 8}
        TuningManager().tune(clf, X_proc, codes, strategy="peft" if peft else "finetune", params=params)
        if peft:
            assert any(isinstance(m, LoRALinear) for m in clf.model.modules())
        else:
            after = clf.model.state_dict()
            assert any(not torch.equal(after[k], v) for k, v in before.items())
        clf.fit(X_proc, codes)
        proba = clf.predict_proba(X_proc[:10])
        assert proba.shape == (10, 3) and np.allclose(proba.sum(axis=1), 1.0)

    def test_regression_turn_by_turn(self, checkpoint, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, _, y = frame
        reg = TabDPTRegressorWrapper(model_path=checkpoint, device="cpu", n_ensembles=2, context_size=64,
                                     tuning_strategy="finetune")
        X_proc, _ = TabDPTPreprocessor(task_type="regression").fit(X[:120], y[:120]).transform(X[:120], y[:120])
        before = {k: v.clone() for k, v in reg.model.state_dict().items()}
        TuningManager().tune(reg, X_proc, y[:120], strategy="finetune",
                             params={**LEGACY_PARAMS, "finetune_mode": "turn_by_turn"})
        after = reg.model.state_dict()
        assert any(not torch.equal(after[k], v) for k, v in before.items())
        assert np.isfinite(reg.predict(X_proc[:10])).all()


class TestPersistence:
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoint, frame, peft) -> None:
        X, _, _ = frame
        clf = fitted("classification", checkpoint, frame, context_reduction="retrieval", context_size=32)
        clf.predict_proba(X[120:])  # builds the faiss index, which must not be pickled
        finetune(clf, task="classification", params={**FT_PARAMS, "validation_fraction": 0.0},
                 peft_config={"r": 4, "lora_alpha": 8} if peft else None)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_allclose(restored.predict_proba(X[120:]), clf.predict_proba(X[120:]), atol=1e-6)

    def test_regressor_round_trip(self, checkpoint, frame) -> None:
        X, _, _ = frame
        reg = fitted("regression", checkpoint, frame)
        restored = pickle.loads(pickle.dumps(reg))
        np.testing.assert_allclose(restored.predict(X[120:]), reg.predict(X[120:]), atol=1e-6)


class TestPipeline:
    @staticmethod
    def build(checkpoint, task, strategy, mode=None):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(LEGACY_PARAMS)
        params.update(FT_PARAMS)
        if mode:
            params["finetune_mode"] = mode
        if strategy == "peft":
            params["peft_config"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
        return TabularPipeline(
            model_name="TabDPT", task_type=task, tuning_strategy=strategy,
            model_params={"model_path": checkpoint, "allow_auto_download": False, "device": "cpu",
                          "n_ensembles": 2, "context_size": 64},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy, mode", [
        ("inference", None), ("finetune", None), ("peft", None), ("finetune", "sft"),
        ("finetune", "episodic"), ("peft", "episodic"),
    ])
    def test_classification(self, checkpoint, frame, strategy, mode) -> None:
        X, _, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(checkpoint, "classification", strategy, mode)
        pipeline.fit(X[:120], y[:120])
        assert isinstance(pipeline.model, TabDPTTabTuneClassifier) and isinstance(pipeline.model, TabDPTClassifier)
        assert set(np.unique(pipeline.predict(X[120:]))) <= {"yes", "no"}
        proba = pipeline.predict_proba(X[120:])
        assert proba.shape == (40, 2) and np.allclose(proba.sum(axis=1), 1.0)
        if mode == "episodic":
            assert pipeline.model.finetune_report_.model == "TabDPT"

    @pytest.mark.parametrize("strategy, mode", [
        ("inference", None), ("finetune", None), ("peft", None), ("finetune", "episodic"),
    ])
    def test_regression(self, checkpoint, frame, strategy, mode) -> None:
        X, _, y = frame
        pipeline = self.build(checkpoint, "regression", strategy, mode)
        pipeline.fit(X[:120], pd.Series(y[:120]))
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        if strategy == "peft" or mode == "episodic":
            assert pipeline.model.finetune_report_.metric_name == "rmse/std"

    def test_quantiles(self, checkpoint, frame) -> None:
        X, _, y = frame
        pipeline = self.build(checkpoint, "regression", "inference")
        pipeline.fit(X[:120], pd.Series(y[:120]))
        quantiles = pipeline.predict_quantiles(X[120:], quantiles=[0.1, 0.5, 0.9])
        assert set(quantiles) == {0.1, 0.5, 0.9}
        assert (quantiles[0.1] <= quantiles[0.9] + 1e-6).all()
        intervals = pipeline.predict_intervals(X[120:], confidence=0.8)
        assert (intervals["lower"] <= intervals["upper"] + 1e-6).all() and intervals["mean"].shape == (40,)

    def test_save_and_load(self, checkpoint, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y, _ = frame
        pipeline = self.build(checkpoint, "classification", "peft", "episodic")
        pipeline.fit(X[:120], y[:120])
        path = tmp_path / "tabdpt.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("estimator, task, strategy, mode", [
        (TabDPTTabTuneClassifier, "classification", "peft", "episodic"),
        (TabDPTTabTuneClassifier, "classification", "finetune", "episodic"),
        (TabDPTRegressorWrapper, "regression", "peft", None),
        (TabDPTRegressorWrapper, "regression", "finetune", "episodic"),
        # Without finetune_mode the validated episodic driver is the default.
        (TabDPTTabTuneClassifier, "classification", "finetune", None),
        (TabDPTTabTuneClassifier, "classification", "peft", None),
        (TabDPTRegressorWrapper, "regression", "finetune", None),
    ])
    def test_episodic_dispatch(self, monkeypatch, estimator, task, strategy, mode) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_tabdpt_episodic", fake)
        params = {"peft_config": {"r": 4}} if strategy == "peft" else {}
        if mode:
            params["finetune_mode"] = mode
        tuning_module.TuningManager().tune(
            estimator(), np.zeros((4, 2)), np.array([0, 1, 0, 1]), strategy=strategy, params=params,
        )
        assert seen == {"task": task, "peft": {"r": 4} if strategy == "peft" else None}


    def test_pipeline_defaults_to_episodic(self) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        for task in ("classification", "regression"):
            pipeline = TabularPipeline(model_name="TabDPT", task_type=task, tuning_strategy="finetune")
            assert pipeline.finetune_mode == "episodic"
            assert pipeline.tuning_params["finetune_mode"] == "episodic"


@pytest.mark.requires_weights
@pytest.mark.slow
class TestUpstreamParity:
    """Vendored v1.3 against the published ``tabdpt==1.3.2`` package, real weights, CPU."""

    def test_matches_upstream(self) -> None:
        upstream = pytest.importorskip("tabdpt")
        from sklearn.datasets import load_breast_cancer, load_diabetes
        from sklearn.model_selection import train_test_split

        try:
            path = TabDPTTabTuneClassifier().checkpoint_path()
        except Exception as exc:  # noqa: BLE001 - offline / no cache
            pytest.skip(f"TabDPT weights unavailable: {exc}")
        X, y = load_breast_cancer(return_X_y=True)
        Xtr, Xte, ytr, _ = train_test_split(X.astype(np.float32), y, test_size=0.25, random_state=0, stratify=y)
        ref = upstream.TabDPTClassifier(device="cpu", compile=False, verbose=False, model_weight_path=path)
        expected = ref.fit(Xtr, ytr).ensemble_predict_proba(Xte, n_ensembles=2, context_size=None, seed=0)
        ours = TabDPTTabTuneClassifier(device="cpu", model_path=path).fit(Xtr, ytr)
        np.testing.assert_allclose(ours.predict_proba(Xte, n_ensembles=2, context_size=None, seed=0), expected,
                                   atol=1e-5)

        X, y = load_diabetes(return_X_y=True)
        Xtr, Xte, ytr, _ = train_test_split(X.astype(np.float32), y, test_size=0.25, random_state=0)
        ref = upstream.TabDPTRegressor(device="cpu", compile=False, verbose=False, model_weight_path=path)
        expected = ref.fit(Xtr, ytr).predict(Xte, n_ensembles=2, context_size=None, seed=0)
        ours = TabDPTTabTuneRegressor(device="cpu", model_path=path).fit(Xtr, ytr)
        np.testing.assert_allclose(ours.predict(Xte, n_ensembles=2, context_size=None, seed=0), expected,
                                   rtol=1e-4, atol=1e-3)
