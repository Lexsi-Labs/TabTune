"""Nori integration: vendored tree, estimator, quantiles, fine-tuning, LoRA, persistence and pipeline.

Every test except the parity test runs on tiny randomly initialised Nori networks
built from the real architecture code (one Nori 1.0 dense model and one Model v3
two-phase model), so nothing is downloaded.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.nori_preprocessor import NoriPreprocessor
from tabtune.models.nori import (
    CHECKPOINTS,
    DEFAULT_CHECKPOINT,
    NORI_LORA_EXCLUDE,
    NORI_LORA_TARGETS,
    NoriTabTuneRegressor,
    finetune,
)
from tabtune.models.nori import tabtune_support as support
from tabtune.models.nori.configs import config_path
from tabtune.models.nori.utils.loading import build_model
from tabtune.models.regression.nori.regressor import NoriRegressorWrapper
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name, validate_request
from tabtune.registry.errors import UnsupportedTaskError
from tabtune.TuningManager.peft_utils import MODEL_LORA_TARGETS, LoRALinear

pytestmark = [pytest.mark.integration, pytest.mark.model_nori]

LEVELS = [round((i + 1) / 1000, 3) for i in range(999)]
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}
PEFT = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}
ARCHS = ["dense", "two_phase"]


def tiny_config(two_phase: bool) -> dict:
    """A scaled-down Nori 1.0 (dense) or Nori 1.5 (Model v3 two-phase) architecture."""
    width = 1 if two_phase else 2
    rbf = {"token_embed_dim": 4, "n_kernels": 8, "sigma": 0.5, "use_learn_sigma": False,
           "use_learn_embeddings": False, "use_original_features": False}
    config = {
        "preprocess_config_x": {"num_features": width, "nan_handling_enabled": True, "normalize_on_train_only": True,
                                "normalize_x": True, "remove_outliers": False, "normalize_by_used_features": True},
        "encoder_config_x": {"num_features": width, "embedding_size": 16, "mask_embedding_size": 16,
                             "encoder_use_bias": True, "numeric_embed_type": "RBF", "RBF_config": rbf},
        "encoder_config_y": {"num_inputs": 1, "embedding_size": 16, "nan_handling_y_encoder": True},
        "decoder_config": {"num_reg_quantiles": 999, "regression_loss": "pinball", "regression_quantiles": LEVELS},
        "feature_positional_embedding_type": "none", "nlayers": 2, "nhead": 2, "embed_dim": 16, "hid_dim": 32,
        "features_per_group": width, "dropout": 0, "pre_norm": True, "activation": "swiglu",
        "recompute_attn": False, "layer_arch": "smf", "self_share_all_kv_heads": False,
        "cross_share_all_kv_heads": False, "seq_attn_isolated": True, "seq_attn_serial": False,
        "mask_prediction": False, "use_qassmax": True, "use_target_aware_embedding": True,
        "use_column_specific_y_aware": True, "omit_feature_decoder": True, "norm_type": "rmsnorm",
        "deepnorm_alpha": 0.5,
    }
    if two_phase:
        rbf.update(compute_dtype="float64", input_transform="scientific", use_raw_input_residual=False)
        config["preprocess_config_x"]["prompt_quantile_ple_bins"] = 8
        config["encoder_config_x"].update(prompt_quantile_ple_bins=8, prompt_quantile_ple_tie_code="ramp")
        config.update(
            use_prompt_quantile_ple=True, prompt_quantile_ple_bins=8, nlayers=1,
            two_phase_config={"target_tokens": 2, "row_layers": 1, "row_heads": 2, "row_hidden_dim": 32,
                              "attention_policy": {"qk_normalization": "affine", "context_label_scale": "fixed",
                                                   "reference_keys": 16}},
        )
    else:
        # Nori 1.0 checkpoints also carry (unused) classification heads.
        config["encoder_config_y"]["max_num_classes"] = 2
        config["decoder_config"]["num_classes"] = 2
    return config


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("nori")
    paths = {}
    for arch in ARCHS:
        two_phase = arch == "two_phase"
        config = tiny_config(two_phase)
        torch.manual_seed(0)
        model = build_model(copy.deepcopy(config))
        # Some output projections are zero-initialised; randomise them so outputs depend on inputs.
        with torch.no_grad():
            for parameter in model.parameters():
                if not parameter.any():
                    parameter.normal_(0, 0.05)
        bundled = "model_v3_inference.json" if two_phase else "default_inference.json"
        with open(config_path(bundled)) as handle:
            members = json.load(handle)[:2]
        path = root / f"{arch}.pt"
        torch.save({"model_config": config, "model_state_dict": model.state_dict(),
                    "inference_config": {"name": "tiny", "members": members}}, path)
        paths[arch] = str(path)
    return paths


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(160, 5)), columns=[f"f{i}" for i in range(5)])
    X["cat"] = rng.choice(list("abc"), size=160)
    X.loc[X.index[:5], "f3"] = np.nan
    y = (X["f0"] * 3 + X["f2"] + 0.1 * rng.normal(size=160)).to_numpy()
    return X, y


def make(checkpoints, arch="two_phase", **kwargs):
    return NoriTabTuneRegressor(checkpoint=None, model_path=checkpoints[arch], device="cpu", **kwargs)


def fitted(checkpoints, frame, arch="two_phase", **kwargs):
    X, y = frame
    return make(checkpoints, arch, **kwargs).fit(X[:120], y[:120])


def state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class TestRegistry:
    def test_spec(self) -> None:
        assert "Nori" in MODEL_REGISTRY
        for alias in ("Nori1.5", "Nori-1-5", "nori", "NORI"):
            assert resolve_model_name(alias) == "Nori"
        spec = get_model_spec("Nori")
        assert spec.tasks == ("regression",)
        assert spec.classification_strategies == frozenset()
        assert spec.regression_strategies == {"inference", "finetune", "peft"}
        assert spec.finetune_modes == {"meta-learning"}
        assert spec.license.commercial_use_ok is True
        assert spec.weights == "Synthefy/Nori-1-5"

    def test_classification_is_rejected(self) -> None:
        with pytest.raises(UnsupportedTaskError):
            validate_request("Nori", "classification", "inference")

    def test_checkpoints_are_pinned(self) -> None:
        assert DEFAULT_CHECKPOINT == "nori-1-5"
        assert set(CHECKPOINTS) == {"nori-1-5", "nori-6m", "nori-30m", "nori-100m"}
        for repo, filename, revision in CHECKPOINTS.values():
            assert repo.startswith("Synthefy/") and filename == "nori.pt"
            assert len(revision) == 40 and int(revision, 16) >= 0
        assert support.resolve_checkpoint_name("Nori-1.5") == "nori-1-5"
        with pytest.raises(ValueError, match="Unknown Nori checkpoint"):
            support.resolve_checkpoint_name("nori-7b")

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="Nori", task_type="regression")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        y = pd.Series([0.5, 1.5, 2.5, 3.5])
        processor.fit(X, y)
        assert isinstance(processor.custom_preprocessor_, NoriPreprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])

    def test_lora_table(self) -> None:
        config = MODEL_LORA_TARGETS["Nori"]
        assert tuple(config.target_substrings) == NORI_LORA_TARGETS
        assert not tuple(getattr(config, "functional_weight_substrings", ()) or ())


class TestVendoredTree:
    def test_upstream_and_optional_packages_are_not_imported(self) -> None:
        # In a fresh interpreter: other tests in the same session legitimately import some of
        # these (ContextTab loads sentence_transformers), so sys.modules here proves nothing.
        import subprocess

        script = (
            "import sys, tabtune; before = set(sys.modules);"
            "import tabtune.models.nori, tabtune.Dataprocess.nori_preprocessor;"
            "new = set(sys.modules) - before;"
            "bad = [m for m in ('synthefy', 'synthefy_nori', 'kditransform', 'pyvinecopulib',"
            " 'sentence_transformers') if m in new];"
            "print(bad)"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.strip().endswith("[]"), result.stdout

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        import tabtune.models.nori as package

        root = Path(package.__file__).parent
        for name in ("LICENSE", "NOTICE", "PROVENANCE.md", "licenses/Apache-2.0.txt"):
            assert (root / name).is_file(), name

    def test_download_fetches_only_the_pinned_checkpoint(self, monkeypatch, tmp_path) -> None:
        import huggingface_hub

        from tabtune.models.nori import hf

        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs)
            return str(tmp_path / kwargs["filename"])

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        hf.download_checkpoint("Synthefy/Nori-1-5", "nori.pt")
        assert [c["filename"] for c in calls] == ["nori.pt"]  # no config.json download counter
        assert calls[0]["revision"] == CHECKPOINTS["nori-1-5"][2]

    def test_full_pickles_are_refused(self, tmp_path) -> None:
        from argparse import Namespace

        from tabtune.models.nori.utils.loading import _safe_torch_load

        path = tmp_path / "bad.pt"
        torch.save({"model_config": {}, "model_state_dict": {}, "config": Namespace(lr=1.0)}, path)
        with pytest.raises(pickle.UnpicklingError, match="slim"):
            _safe_torch_load(path)


class TestEstimator:
    @pytest.mark.parametrize("arch", ARCHS)
    def test_predict_quantiles_and_interval(self, checkpoints, frame, arch) -> None:
        X, _ = frame
        reg = fitted(checkpoints, frame, arch)
        prediction = reg.predict(X[120:])
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        bands = reg.predict_quantiles(X[120:], quantiles=(0.05, 0.5, 0.95))
        assert bands.shape == (40, 3) and np.isfinite(bands).all()
        assert (np.diff(bands, axis=1) >= -1e-6).all()
        lower, upper = reg.predict_interval(X[120:], alpha=0.1)
        np.testing.assert_allclose(lower, bands[:, 0], atol=1e-6)
        np.testing.assert_allclose(upper, bands[:, 2], atol=1e-6)
        assert reg.model.num_reg_quantiles == 999

    def test_matches_the_vendored_upstream_estimator(self, checkpoints, frame) -> None:
        from tabtune.models.nori import NoriRegressor

        X, y = frame
        ours = fitted(checkpoints, frame)
        theirs = NoriRegressor(model_path=checkpoints["two_phase"], device="cpu").fit(X[:120], y[:120])
        np.testing.assert_allclose(ours.predict(X[120:]), theirs.predict(X[120:]), atol=1e-6)

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError, match="fit"):
            _ = NoriTabTuneRegressor().model

    def test_sklearn_params_round_trip(self) -> None:
        reg = NoriRegressorWrapper(checkpoint="nori-6m", tuning_strategy="peft")
        params = clone(reg).get_params()
        assert params["checkpoint"] == "nori-6m" and params["tuning_strategy"] == "peft"
        with pytest.raises(ValueError):
            NoriRegressorWrapper(tuning_strategy="bogus")


class TestFineTuning:
    @pytest.mark.parametrize("arch", ARCHS)
    def test_a_fixed_episode_is_learnable(self, checkpoints, frame, arch) -> None:
        estimator = fitted(checkpoints, frame, arch)
        model = estimator.model
        trainable = support.apply_lora(model, None)
        features = support.ensemble_views(estimator)[0]
        levels = support.quantile_levels(model)
        assert len(levels) == 999
        optimiser = torch.optim.Adam(trainable, lr=1e-3)
        model.train()
        losses = []
        try:
            for _ in range(25):
                loss = support.episode_loss(model, features, estimator.y_train_, np.arange(80), np.arange(80, 120),
                                            torch.device("cpu"), levels)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                losses.append(float(loss.detach()))
        finally:
            model.eval()
            support.reset_attention_scratch(model)
        assert losses[-1] < 0.9 * losses[0]

    @pytest.mark.parametrize("arch", ARCHS)
    def test_every_trainable_parameter_receives_a_gradient(self, checkpoints, frame, arch) -> None:
        estimator = fitted(checkpoints, frame, arch)
        model = estimator.model
        support.apply_lora(model, None)
        features = support.ensemble_views(estimator)[0]
        model.train()
        support.episode_loss(model, features, estimator.y_train_, np.arange(80), np.arange(80, 120),
                             torch.device("cpu"), support.quantile_levels(model)).backward()
        model.eval()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert missing == []

    @pytest.mark.parametrize("arch", ARCHS)
    def test_lora_wraps_the_declared_layers_and_trains_adapters_only(self, checkpoints, frame, arch) -> None:
        estimator = fitted(checkpoints, frame, arch)
        support.apply_lora(estimator.model, PEFT)
        wrapped = {n: m for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)}
        for target in ("w_up", "w_gate", "w_down", "reg_y_decoder"):
            assert any(target in n for n in wrapped), target
        assert not any(tok in n for n in wrapped for tok in NORI_LORA_EXCLUDE)
        attention = [m for m in estimator.model.modules() if isinstance(m, support.NoriLoRAAttention)]
        assert attention
        trainable = [n for n, p in estimator.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n.lower() for n in trainable)

    def test_attention_adapters_change_outputs(self, checkpoints, frame) -> None:
        X, _ = frame
        reg = fitted(checkpoints, frame)
        support.apply_lora(reg.model, {**PEFT, "attention_lora": True})
        before = reg.predict(X[120:])
        with torch.no_grad():
            for module in reg.model.modules():
                if isinstance(module, support.NoriLoRAAttention):
                    module.lora_B_qkv_proj_weight.normal_(0, 0.5)
        reg.invalidate_context_cache()
        assert not np.allclose(reg.predict(X[120:]), before)

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="Fit"):
            finetune(NoriTabTuneRegressor())

    def test_classification_is_rejected(self, checkpoints, frame) -> None:
        with pytest.raises(ValueError, match="regression"):
            finetune(fitted(checkpoints, frame), task="classification")


class TestValidatedLoop:
    @pytest.mark.parametrize("arch", ARCHS)
    def test_report_and_selection(self, checkpoints, frame, arch) -> None:
        estimator = fitted(checkpoints, frame, arch)
        before = state(estimator.model)
        finetune(estimator, params=VAL_PARAMS)
        report = estimator.finetune_report_
        assert report.model == "Nori" and report.strategy == "full"
        assert report.n_val > 0 and report.baseline is not None and np.isfinite(report.baseline)
        assert report.kept in ("fine-tuned", "pretrained")
        assert len(report.history) == report.epochs_run >= 1
        if report.kept == "pretrained":
            assert all(torch.equal(v, before[k]) for k, v in estimator.model.state_dict().items())
        else:
            assert report.best < report.baseline
        assert len(estimator.y_train_) == 120 and not estimator.model.training

    def test_diverging_run_keeps_the_pretrained_weights(self, checkpoints, frame) -> None:
        X, _ = frame
        reg = fitted(checkpoints, frame)
        before = reg.predict(X[120:])
        finetune(reg, params={**VAL_PARAMS, "learning_rate": 1e6, "grad_clip": 0.0, "patience": 5})
        assert reg.finetune_report_.kept == "pretrained"
        np.testing.assert_allclose(reg.predict(X[120:]), before, atol=1e-6)

    def test_finetuned_weights_survive_a_refit(self, checkpoints, frame) -> None:
        X, y = frame
        reg = fitted(checkpoints, frame)
        finetune(reg, params={**FT_PARAMS, "validation_fraction": 0.0})
        weights = state(reg.model)
        reg.fit(X[:100], y[:100])
        assert all(torch.equal(v, weights[k]) for k, v in reg.model.state_dict().items())

    def test_second_finetune_starts_from_the_checkpoint(self, checkpoints, frame) -> None:
        from tabtune.TuningManager.tuning import TuningManager

        X, y = frame
        reg = NoriRegressorWrapper(checkpoint=None, model_path=checkpoints["two_phase"], device="cpu",
                                   tuning_strategy="finetune")
        manager = TuningManager()
        manager.tune(reg, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        first = reg.model
        assert reg._tabtune_finetuned
        manager.tune(reg, X[:120], y[:120], strategy="finetune", params=dict(FT_PARAMS))
        assert reg.model is not first


class TestPersistence:
    @pytest.mark.parametrize("peft", [False, True])
    def test_pickle_keeps_finetuned_weights(self, checkpoints, frame, peft) -> None:
        X, _ = frame
        reg = fitted(checkpoints, frame)
        finetune(reg, params={**FT_PARAMS, "validation_fraction": 0.0}, peft_config=PEFT if peft else None)
        if peft:
            with torch.no_grad():  # make sure the adapters are not a no-op
                for module in reg.model.modules():
                    if isinstance(module, support.NoriLoRAAttention):
                        module.lora_B_out_proj_weight.normal_(0, 0.1)
            reg.invalidate_context_cache()
        restored = pickle.loads(pickle.dumps(reg))
        np.testing.assert_allclose(restored.predict(X[120:]), reg.predict(X[120:]), atol=1e-6)
        np.testing.assert_allclose(restored.predict_quantiles(X[120:]), reg.predict_quantiles(X[120:]), atol=1e-6)

    def test_pickle_of_an_untuned_estimator_reloads_the_checkpoint(self, checkpoints, frame) -> None:
        X, _ = frame
        reg = fitted(checkpoints, frame, "dense")
        restored = pickle.loads(pickle.dumps(reg))
        np.testing.assert_allclose(restored.predict(X[120:]), reg.predict(X[120:]), atol=1e-6)


class TestPipeline:
    @staticmethod
    def build(checkpoints, strategy, task="regression"):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = dict(PEFT)
        return TabularPipeline(
            model_name="Nori", task_type=task, tuning_strategy=strategy,
            model_params={"checkpoint": None, "model_path": checkpoints["two_phase"], "device": "cpu"},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_regression(self, checkpoints, frame, strategy) -> None:
        X, y = frame
        pipeline = self.build(checkpoints, strategy)
        pipeline.fit(X[:120], pd.Series(y[:120]))
        assert isinstance(pipeline.model, NoriRegressorWrapper)
        prediction = np.asarray(pipeline.predict(X[120:]), dtype=float)
        assert prediction.shape == (40,) and np.isfinite(prediction).all()
        quantiles = pipeline.predict_quantiles(X[120:], quantiles=[0.1, 0.9])
        assert set(quantiles) == {0.1, 0.9} and (quantiles[0.9] >= quantiles[0.1] - 1e-6).all()
        if strategy != "inference":
            assert pipeline.model.finetune_report_.model == "Nori"

    def test_alias_routes_to_nori(self, checkpoints) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        pipeline = TabularPipeline(model_name="Nori1.5", task_type="regression",
                                   model_params={"checkpoint": None, "model_path": checkpoints["two_phase"]})
        assert pipeline.model_name == "Nori" and isinstance(pipeline.model, NoriRegressorWrapper)

    def test_classification_is_rejected(self, checkpoints) -> None:
        with pytest.raises(ValueError, match="regression"):
            self.build(checkpoints, "inference", task="classification")

    def test_classification_chain_rejects_without_registry_validation(self, checkpoints) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        with pytest.raises(ValueError, match="regression-only"):
            TabularPipeline(model_name="Nori", task_type="classification", validate=False,
                            model_params={"checkpoint": None, "model_path": checkpoints["two_phase"]})

    def test_save_and_load(self, checkpoints, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y = frame
        pipeline = self.build(checkpoints, "peft")
        pipeline.fit(X[:120], pd.Series(y[:120]))
        path = tmp_path / "nori.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(np.asarray(loaded.predict(X[120:]), dtype=float),
                                   np.asarray(pipeline.predict(X[120:]), dtype=float), atol=1e-6)


class TestTuningManagerDispatch:
    @pytest.mark.parametrize("strategy", ["finetune", "peft"])
    def test_strategies_reach_the_nori_loop(self, monkeypatch, strategy) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="regression"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_nori", fake)
        params = {"peft_config": {"r": 4}} if strategy == "peft" else {}
        tuning_module.TuningManager().tune(
            NoriRegressorWrapper(), np.zeros((4, 2)), np.array([0.0, 1.0, 2.0, 3.0]),
            strategy=strategy, params=params,
        )
        assert seen == {"task": "regression", "peft": {"r": 4} if strategy == "peft" else None}


@pytest.mark.requires_weights
@pytest.mark.slow
class TestUpstreamParity:
    """Vendored vs upstream synthefy-nori on the released Nori 1.5 weights (diabetes)."""

    def test_diabetes(self) -> None:
        upstream = pytest.importorskip("synthefy_nori")
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        from tabtune.models.nori.hf import download_checkpoint

        repo, filename, revision = CHECKPOINTS["nori-1-5"]
        try:
            path = download_checkpoint(repo, filename, revision=revision)
        except Exception as exc:  # offline / no cache
            pytest.skip(f"Nori 1.5 weights unavailable: {exc}")
        X, y = load_diabetes(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
        theirs = upstream.NoriRegressor(model="nori-1-5", model_path=path, device="cpu").fit(X_train, y_train)
        ours = NoriTabTuneRegressor(checkpoint="nori-1-5", device="cpu", allow_download=False).fit(X_train, y_train)
        np.testing.assert_allclose(ours.predict(X_test), theirs.predict(X_test), atol=1e-5)
        levels = [0.05, 0.5, 0.95]
        np.testing.assert_allclose(
            ours.predict_quantiles(X_test, quantiles=levels),
            np.asarray(theirs.predict(X_test, output_type="quantiles", quantiles=levels)).T,
            atol=1e-5,
        )
