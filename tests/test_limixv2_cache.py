"""Verify LimiX-2 does not create or touch a /mnt data cache when use_data_cache is False."""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tabtune.models.limixv2 import LimiXV2Classifier, LimiXV2Regressor
from tabtune.models.limixv2._upstream.convert_v20_ckpt import build_inference_config
from tabtune.models.limixv2._upstream.inference.predictor import LimiXPredictor
from tabtune.models.limixv2._upstream.model.loading import build_model
from tabtune.models.limixv2.tabtune_support import DEFAULT_CONFIGS


def _tiny_v2_config() -> dict:
    config = build_inference_config(
        {"config": {"emsize": 32, "nlayers": 2, "nhead": 2, "features_per_group": 2, "rmsnorm_impl": "torch"}}
    )
    for key in ("encoder_config_x", "encoder_config_y"):
        config[key]["mask_token_emb_type"] = "uniform_mask_emb_type"
    config["encoder_config_y"].update(
        y_encoder_type="none_embedding", reg_y_numeric_embed_type="MLP_GELU"
    )
    config.update(
        feature_mse_decoder_type="MLP_GELU",
        feature_attention_pipeline="decoupled",
        dsti_use_qk_norm=True,
        dsti_use_softmax_scaling_mlp=True,
        dsti_y_token_aggregation="concat_linear",
        dsti_relation_dim=32,
        dsti_value_dim=32,
        dsti_num_heads=2,
        induce_use_qk_norm=True,
        induce_use_softmax_scaling_mlp=True,
        cls_y_decoder_type="Free_MLP",
        cls_y_decoder_mlp_pattern="linear-64_GELU_linear-10",
        reg_y_decoder_type="Free_MLP",
        reg_y_decoder_mlp_pattern="linear-64_GELU_linear-5000",
        num_buckets=5000,
        tf_attention_layer_type="bert",
        arch_version="2.0",
    )
    return config


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    torch.manual_seed(0)
    config = _tiny_v2_config()
    state = build_model(config).state_dict()
    state["_reg_borders"] = torch.linspace(-5, 5, 5001)
    state["reg_log_widths"] = torch.log(state["_reg_borders"].diff())
    path = tmp_path_factory.mktemp("limixv2_cache") / "tiny_v2.ckpt"
    torch.save({"config": config, "state_dict": state, "arch_version": "2.0"}, path)
    return str(path)


def test_default_estimators_skip_mnt_and_cache_manager(tiny_checkpoint) -> None:
    orig_exists = os.path.exists
    orig_makedirs = os.makedirs
    makedirs_calls: list[str] = []

    def fake_exists(path):
        if "/mnt/" in str(path).replace("\\", "/"):
            return False
        return orig_exists(path)

    def guard_makedirs(path, exist_ok=False):
        norm = str(path).replace("\\", "/")
        makedirs_calls.append(norm)
        if "/mnt/" in norm:
            raise OSError(30, "Read-only file system", str(path))
        return orig_makedirs(path, exist_ok=exist_ok)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(48, 4)).astype(np.float32)
    y_cls = (X[:, 0] > 0).astype(int)
    y_reg = (X[:, 0] * 2.0 + X[:, 1]).astype(np.float32)

    with patch("os.path.exists", side_effect=fake_exists), patch("os.makedirs", side_effect=guard_makedirs):
        clf = LimiXV2Classifier(
            model_path=tiny_checkpoint, device="cpu", enable_preprocess_parallel=False
        ).fit(X[:36], y_cls[:36])
        proba = clf.predict_proba(X[36:])
        assert clf.predictor_.cache_manager is None
        assert proba.shape == (12, 2)

        reg = LimiXV2Regressor(
            model_path=tiny_checkpoint, device="cpu", enable_preprocess_parallel=False
        ).fit(X[:36], y_reg[:36])
        preds = reg.predict(X[36:])
        assert reg.predictor_.cache_manager is None
        assert preds.shape == (12,)

    assert not any("/mnt/" in p for p in makedirs_calls)


def test_predictor_cache_manager_respects_flag_and_portable_dir(tiny_checkpoint, tmp_path) -> None:
    custom_dir = tmp_path / "custom_data_cache"
    predictor = LimiXPredictor(
        device=torch.device("cpu"),
        model_path=tiny_checkpoint,
        inference_config=str(DEFAULT_CONFIGS["classification"]),
        use_data_cache=True,
        data_cache_dir=str(custom_dir),
        enable_preprocess_parallel=False,
    )
    assert predictor.cache_manager is not None
    assert predictor.cache_manager.cache_dir == str(custom_dir)
    assert custom_dir.is_dir()
    assert predictor._pipeline_worker_init_kwargs["data_cache_dir"] == str(custom_dir)

    with patch("os.makedirs") as mock_makedirs:
        default_cache_dir = LimiXPredictor.CacheManager().cache_dir
    expected_default = os.path.join(tempfile.gettempdir(), "limix_cache")
    assert default_cache_dir == expected_default
    assert "/mnt/" not in default_cache_dir.replace("\\", "/")
    mock_makedirs.assert_called_once()


def test_lazy_cache_toggle_does_not_fail_in_get_xy(tiny_checkpoint, tmp_path) -> None:
    lazy_dir = tmp_path / "lazy_cache"
    predictor = LimiXPredictor(
        device=torch.device("cpu"),
        model_path=tiny_checkpoint,
        inference_config=str(DEFAULT_CONFIGS["classification"]),
        use_data_cache=False,
        data_cache_dir=str(lazy_dir),
        enable_preprocess_parallel=False,
    )
    assert predictor.cache_manager is None
    predictor.use_data_cache = True
    cm = predictor._get_cache_manager()
    assert cm is predictor.cache_manager
    assert cm.cache_dir == str(lazy_dir)
    assert lazy_dir.is_dir()
