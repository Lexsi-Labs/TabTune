"""FirePFN integration: vendored tree, torch kernel fallbacks, estimator, fine-tuning, LoRA,
persistence and pipeline.

CPU tests build tiny randomly initialised FirePFN models from the real architecture code
(``layer_pattern=["attn"]``; one hybrid config adds small SSM / DeltaNet layers that run through
the pure-torch reference kernels), so nothing is downloaded. The real-weight parity test needs a
CUDA GPU and the upstream ``firepfn`` package.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabtune.Dataprocess.data_processor import DataProcessor
from tabtune.Dataprocess.firepfn_preprocessor import FirePFNPreprocessor
from tabtune.models.firepfn import tabtune_support as support
from tabtune.models.firepfn.model import torch_ref
from tabtune.models.firepfn.tabtune_support import (
    FIREPFN_LORA_EXCLUDE,
    FIREPFN_LORA_TARGETS,
    FirePFNTabTuneClassifier,
    finetune,
)
from tabtune.registry import MODEL_REGISTRY, get_model_spec, resolve_model_name
from tabtune.TuningManager.peft_utils import MODEL_LORA_TARGETS, LoRALinear

pytestmark = [pytest.mark.integration, pytest.mark.model_firepfn]

TINY = {
    "max_num_classes": 10, "emsize": 32, "layer_pattern": ["attn"], "nhid_factor": 2, "num_heads": 2,
    "hybrid_attn_n_heads": 2, "col_num_cls": 4, "kumo_num_blocks": 1, "kumo_num_heads": 2,
    "kumo_num_inds": 8, "kumo_num_frequencies": 4, "kumo_categorical": True, "kumo_row_gate_hidden": 8,
    "kumo_frozen": True, "kumo_input_norm": True, "cross_attn_len_temp": True, "center_logits": True,
}
HYBRID = {**TINY, "layer_pattern": ["ssm", "attn", "deltanet", "attn"],
          "ssm_config": {"d_state": 16, "headdim": 16}, "deltanet_head_dim": 16, "deltanet_num_heads": 2}
FT_PARAMS = {"epochs": 1, "steps_per_epoch": 2, "support_size": 60, "query_size": 30, "learning_rate": 1e-3}
VAL_PARAMS = {**FT_PARAMS, "epochs": 2, "min_validation_rows": 8, "patience": 1}
PEFT = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(160, 5)), columns=[f"f{i}" for i in range(5)])
    X["cat"] = pd.Series(rng.choice(list("abc"), size=160), dtype="category")
    X.loc[X.index[:5], "f3"] = np.nan
    y = np.array(["low", "mid", "high"])[(X["f0"] > 0).astype(int) + (X["f1"] > 0.8)]
    return X, y


def make(config=TINY, **kwargs):
    kwargs.setdefault("n_estimators", 2)
    return FirePFNTabTuneClassifier(model_config=config, device="cpu", **kwargs)


def fitted(frame, config=TINY, **kwargs):
    X, y = frame
    return make(config, **kwargs).fit(X[:120], y[:120])


class TestRegistry:
    def test_spec(self) -> None:
        assert "FirePFN" in MODEL_REGISTRY
        for alias in ("Fire-PFN", "firepfn", "FirePFN"):
            assert resolve_model_name(alias) == "FirePFN"
        spec = get_model_spec("FirePFN")
        assert spec.classification_strategies == {"inference", "finetune", "peft"}
        assert not spec.regression_strategies
        assert spec.envelope.requires_cuda is True
        assert spec.license.commercial_use_ok is True
        assert spec.weights == "LUHAI/FirePFN"
        assert FirePFNTabTuneClassifier.tabtune_context_cache is None

    def test_data_processor_routes_to_passthrough(self) -> None:
        processor = DataProcessor(model_name="FirePFN", task_type="classification")
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": list("xyxy")})
        processor.fit(X, pd.Series(["p", "q", "p", "q"]))
        assert isinstance(processor.custom_preprocessor_, FirePFNPreprocessor)
        out = processor.transform(X)
        assert list(out.columns) == ["a", "b"] and np.isnan(out["a"].iloc[1])

    def test_lora_table(self) -> None:
        assert tuple(MODEL_LORA_TARGETS["FirePFN"].target_substrings) == FIREPFN_LORA_TARGETS


class TestVendoredTree:
    def test_import_is_lazy_and_scoped(self) -> None:
        # A fresh interpreter: importing and fitting a tiny model must not import triton or the
        # upstream package, nor patch torch.nn.LayerNorm process-wide.
        code = (
            "import sys, numpy as np, torch\n"
            "orig = torch.nn.LayerNorm.forward\n"
            "from tabtune.models.firepfn.tabtune_support import FirePFNTabTuneClassifier\n"
            "from tabtune.models.firepfn.model import hydra2, deltanet\n"
            f"cfg = {HYBRID!r}\n"
            "X = np.random.default_rng(0).normal(size=(40, 3)); y = (X[:, 0] > 0).astype(int)\n"
            "FirePFNTabTuneClassifier(model_config=cfg, device='cpu', allow_cpu=True, n_estimators=1).fit(X, y).predict_proba(X)\n"
            "assert torch.nn.LayerNorm.forward is orig\n"
            "assert 'triton' not in sys.modules, 'triton imported'\n"
            "assert 'firepfn' not in sys.modules\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
        assert result.returncode == 0, result.stderr[-2000:]

    def test_licence_files_ship_with_the_tree(self) -> None:
        from pathlib import Path

        root = Path(support.__file__).parent
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", "PROVENANCE.md", "AUTHORS",
                     "LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt", "LICENSES/Apache-2.0.txt",
                     "LICENSES/MIT-Hydra.txt", "LICENSES/BSD-3-Clause-TabICL.txt",
                     "_vendor/fla/LICENSE", "_vendor/mamba_ssm/LICENSE"):
            assert (root / name).is_file(), name

    def test_release_checkpoint_loads_weights_only(self, tmp_path) -> None:
        model, config = support.build_model(config=TINY, seed=0)
        path = tmp_path / "tiny.ckpt"
        torch.save({"format": "firepfn-v1", "config": config, "meta": {}, "state_dict": model.state_dict()}, path)
        loaded, _ = support.build_model(str(path))
        for key, value in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], value), key
        # optimiser tags survive loading (the state is copied, not assigned)
        assert any(getattr(p, "_qk_weight_decay", False) for p in loaded.parameters())

    def test_loader_refuses_pickled_objects(self, tmp_path) -> None:
        from tabtune.models.firepfn.loading import _read

        path = tmp_path / "bad.ckpt"
        torch.save({"format": "firepfn-v1", "config": {"fn": print}, "state_dict": {}}, path)
        with pytest.raises(RuntimeError, match="weights_only=True"):
            _read(str(path))


class TestTorchKernels:
    """The pure-torch references against token-by-token recurrences (the comparison against the
    vendored Triton kernels is recorded in PROVENANCE.md)."""

    def test_mamba3_matches_recurrence_and_state_passing(self) -> None:
        torch.manual_seed(0)
        B, L, H, N, P = 1, 70, 2, 8, 4
        x = dict(Q=torch.randn(B, L, 1, N) * 0.3, K=torch.randn(B, L, 1, N) * 0.3, V=torch.randn(B, L, H, P),
                 Trap=torch.randn(B, H, L), Q_bias=torch.randn(H, N) * 0.1, K_bias=torch.randn(H, N) * 0.1)
        x["DT"] = torch.nn.functional.softplus(torch.randn(B, H, L) - 2).clamp(0, 1)
        x["ADT"] = -torch.rand(B, H, L) * x["DT"]
        y = torch_ref.mamba3_siso_ref(**x, Angles=None, chunk_size=16).float()
        q = x["Q"].to(torch.bfloat16).float().expand(-1, -1, H, -1) + x["Q_bias"]
        k = x["K"].to(torch.bfloat16).float().expand(-1, -1, H, -1) + x["K_bias"]
        v = x["V"].to(torch.bfloat16).float()
        s = torch.sigmoid(x["Trap"].to(torch.bfloat16).float())
        S, ref = torch.zeros(B, H, P, N), torch.zeros(B, L, H, P)
        for t in range(L):
            gamma = x["DT"][..., t] * s[..., t]
            shifted = x["DT"][..., t + 1] * (1 - s[..., t + 1]) if t + 1 < L else torch.zeros_like(gamma)
            S = S * torch.exp(x["ADT"][..., t])[..., None, None]
            ref[:, t] = torch.einsum("bhn,bhpn->bhp", q[:, t], S) + ((q[:, t] * k[:, t]).sum(-1) * gamma)[..., None] * v[:, t]
            S = S + v[:, t][..., None] * (k[:, t] * (gamma + shifted)[..., None])[..., None, :]
        torch.testing.assert_close(y, ref, atol=3e-2, rtol=3e-2)
        cut = 30
        first = {k_: (v_[:, :cut] if k_ in "QKV" else v_[..., :cut] if k_ in ("ADT", "DT", "Trap") else v_) for k_, v_ in x.items()}
        rest = {k_: (v_[:, cut:] if k_ in "QKV" else v_[..., cut:] if k_ in ("ADT", "DT", "Trap") else v_) for k_, v_ in x.items()}
        y1, *states = torch_ref.mamba3_siso_ref(**first, Angles=None, chunk_size=16, return_final_states=True)
        y2 = torch_ref.mamba3_siso_ref(**rest, Angles=None, chunk_size=16, Input_States=tuple(states))
        torch.testing.assert_close(torch.cat([y1, y2], 1).float(), y, atol=2e-2, rtol=2e-2)

    def test_gated_delta_rule_matches_recurrence(self) -> None:
        torch.manual_seed(0)
        B, T, H, K, V = 1, 40, 2, 8, 16
        q, k, v = torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)
        g, beta, A_log, dt_bias = torch.randn(B, T, H), torch.randn(B, T, H), torch.randn(H), torch.randn(H)
        o, state = torch_ref.gated_delta_rule_ref(
            q=q, k=k, v=v, g=g, beta=beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True,
            state_v_first=True, chunk_size=16)
        qn = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
        kn = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        decay = -torch.exp(A_log) * torch.nn.functional.softplus(g + dt_bias)
        S, ref = torch.zeros(B, H, K, V), torch.zeros(B, T, H, V)
        for t in range(T):
            S = S * torch.exp(decay[:, t])[..., None, None]
            u = torch.sigmoid(beta[:, t])[..., None] * (v[:, t] - torch.einsum("bhk,bhkv->bhv", kn[:, t], S))
            S = S + kn[:, t][..., None] * u[..., None, :]
            ref[:, t] = torch.einsum("bhk,bhkv->bhv", qn[:, t], S)
        torch.testing.assert_close(o, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(state, S.transpose(-1, -2), atol=1e-4, rtol=1e-4)

    def test_short_conv_cache_continues_the_sequence(self) -> None:
        x, w = torch.randn(2, 20, 6), torch.randn(6, 4)
        full, _ = torch_ref.causal_conv1d_ref(x, w, activation="silu")
        a, cache = torch_ref.causal_conv1d_ref(x[:, :7], w, activation="silu", output_final_state=True)
        b, _ = torch_ref.causal_conv1d_ref(x[:, 7:], w, activation="silu", initial_state=cache)
        torch.testing.assert_close(torch.cat([a, b], 1), full)


class TestEstimator:
    def test_classifier(self, frame) -> None:
        X, y = frame
        estimator = fitted(frame)
        proba = estimator.predict_proba(X[120:])
        assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert set(estimator.predict(X[120:])) <= set(y)

    def test_many_classes_at_inference(self, frame) -> None:
        X, _ = frame
        y = np.arange(len(X)) % 12
        proba = make().fit(X[:120], y[:120]).predict_proba(X[120:])
        assert proba.shape == (40, 12) and np.allclose(proba.sum(axis=1), 1.0)

    def test_model_property_before_fit(self) -> None:
        with pytest.raises(AttributeError):
            _ = make().model

    def test_sklearn_params_round_trip(self) -> None:
        estimator = make(allow_cpu=True, tuning_strategy="finetune")
        assert clone(estimator).get_params() == estimator.get_params()

    def test_ssm_and_deltanet_need_cuda_unless_allowed(self, frame) -> None:
        X, y = frame
        with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
            make(HYBRID).fit(X[:60], y[:60])
        proba = make(HYBRID, allow_cpu=True).fit(X[:60], y[:60]).predict_proba(X[60:80])
        assert np.isfinite(proba).all() and np.allclose(proba.sum(axis=1), 1.0)


class TestFinetune:
    def test_a_fixed_episode_is_learnable(self, frame) -> None:
        estimator = fitted(frame, HYBRID, allow_cpu=True)
        model = estimator.model
        features = estimator.pipeline_.transform(estimator._encode(frame[0][:120], fit=False)).astype(np.float32)
        codes = estimator.label_encoder_.transform(frame[1][:120])
        trainable = support.apply_lora(model, None)
        optimiser = torch.optim.Adam(trainable, lr=3e-3)
        support_idx, query_idx = np.arange(80), np.arange(80, 120)
        model.train()
        losses = []
        for _ in range(25):
            optimiser.zero_grad()
            loss = support.episode_loss(model, features, codes, (0, 0, 0), 3, support_idx, query_idx, "cpu")
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        assert losses[-1] < 0.7 * losses[0]

    def test_lora_wraps_the_declared_layers_and_trains_adapters_only(self, frame) -> None:
        estimator = fitted(frame, HYBRID, allow_cpu=True)
        trainable = support.apply_lora(estimator.model, PEFT)
        wrapped = [n for n, m in estimator.model.named_modules() if isinstance(m, LoRALinear)]
        assert wrapped and all(any(t in n.lower() for t in FIREPFN_LORA_TARGETS) for n in wrapped)
        assert not any(any(e in n.lower() for e in FIREPFN_LORA_EXCLUDE) for n in wrapped)
        assert {"ssm", "attn", "deltanet"} <= {k for n in wrapped for k in ("ssm", "attn", "deltanet") if f".{k}." in n}
        lora_ids = {id(p) for n, p in estimator.model.named_parameters() if "lora" in n.lower()}
        assert trainable and all(id(p) in lora_ids for p in trainable)

    @pytest.mark.parametrize("peft", [None, PEFT])
    def test_report_selection_refit_and_pickle(self, frame, peft) -> None:
        X, y = frame
        estimator = fitted(frame)
        finetune(estimator, params=VAL_PARAMS, peft_config=peft)
        report = estimator.finetune_report_
        assert report.strategy == ("lora" if peft else "full") and report.baseline is not None
        assert "FirePFN" in report.summary()
        proba = estimator.predict_proba(X[120:])
        weights = {k: v.clone() for k, v in estimator.model.state_dict().items()}
        estimator.fit(X[:120], y[:120])  # refit keeps the fine-tuned weights
        assert all(torch.equal(estimator.model.state_dict()[k], v) for k, v in weights.items())
        np.testing.assert_allclose(estimator.predict_proba(X[120:]), proba, atol=1e-6)
        restored = pickle.loads(pickle.dumps(estimator))
        np.testing.assert_allclose(restored.predict_proba(X[120:]), proba, atol=1e-6)

    def test_diverging_run_keeps_the_pretrained_weights(self, frame) -> None:
        X, _ = frame
        estimator = fitted(frame)
        before = estimator.predict_proba(X[120:])
        finetune(estimator, params={**VAL_PARAMS, "learning_rate": 1e6})
        if estimator.finetune_report_.best_epoch in (None, 0):
            np.testing.assert_allclose(estimator.predict_proba(X[120:]), before, atol=1e-6)

    def test_too_many_classes_for_finetuning(self, frame) -> None:
        X, _ = frame
        estimator = make().fit(X[:120], np.arange(120) % 12)
        with pytest.raises(ValueError, match="up to 10 classes"):
            finetune(estimator, params=FT_PARAMS)


class TestPipeline:
    @staticmethod
    def build(strategy):
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        params = dict(FT_PARAMS)
        if strategy == "peft":
            params["peft_config"] = dict(PEFT)
        return TabularPipeline(
            model_name="FirePFN", task_type="classification", tuning_strategy=strategy,
            model_params={"model_config": TINY, "device": "cpu", "n_estimators": 2},
            tuning_params=params,
        )

    @pytest.mark.parametrize("strategy", ["inference", "finetune", "peft"])
    def test_classification(self, frame, strategy) -> None:
        X, _ = frame
        y = pd.Series(np.where(X["f0"] + X["f1"] > 0, "yes", "no"))
        pipeline = self.build(strategy)
        pipeline.fit(X[:120], y[:120])
        assert set(np.unique(pipeline.predict(X[120:]))) <= {"yes", "no"}
        proba = pipeline.predict_proba(X[120:])
        assert proba.shape == (40, 2) and np.allclose(proba.sum(axis=1), 1.0)

    def test_tuning_manager_dispatch(self, monkeypatch) -> None:
        from tabtune.TuningManager import tuning as tuning_module

        seen = {}

        def fake(self, model, X, y, params=None, peft_config=None, task="classification"):
            seen.update(task=task, peft=peft_config)
            return model

        monkeypatch.setattr(tuning_module.TuningManager, "_finetune_firepfn", fake)
        tuning_module.TuningManager().tune(
            make(), np.zeros((4, 2)), np.array([0, 1, 0, 1]), strategy="peft", params={"peft_config": {"r": 4}},
        )
        assert seen == {"task": "classification", "peft": {"r": 4}}

    def test_save_and_load(self, frame, tmp_path) -> None:
        from tabtune.TabularPipeline.pipeline import TabularPipeline

        X, y = frame
        pipeline = self.build("peft")
        pipeline.fit(X[:120], y[:120])
        path = tmp_path / "firepfn.joblib"
        pipeline.save(str(path))
        loaded = TabularPipeline.load(str(path))
        np.testing.assert_allclose(loaded.predict_proba(X[120:]), pipeline.predict_proba(X[120:]), atol=1e-6)


@pytest.mark.slow
@pytest.mark.requires_weights
@pytest.mark.requires_gpu
def test_real_weight_parity_with_upstream() -> None:
    """Vendored vs upstream FirePFN on the released checkpoint (CUDA + `pip install firepfn`)."""
    upstream = pytest.importorskip("firepfn")
    if not torch.cuda.is_available():
        pytest.skip("FirePFN's released checkpoint needs CUDA")
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    ours = FirePFNTabTuneClassifier(device="cuda", random_state=0).fit(Xtr, ytr).predict_proba(Xte)
    theirs = upstream.FirePFNClassifier(device="cuda", random_state=0).fit(Xtr, ytr).predict_proba(Xte)
    assert np.abs(ours - theirs).max() < 2e-2
    assert (ours.argmax(1) == theirs.argmax(1)).mean() > 0.98
