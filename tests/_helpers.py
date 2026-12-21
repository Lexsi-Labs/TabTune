"""Shared helpers for the model-agnostic test suites.

Three backends exercise every model-agnostic module:

* ``knn_*``  - plain sklearn estimators (milliseconds; an ICL stand-in);
* ``xrfm``   - a real ``TabularPipeline`` with no weight download;
* ``tiny TabICLv2`` - a real in-context transformer with random tiny weights.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def make_clf(n=160, d=5, k=3, seed=0, names=True):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=n, n_features=d, n_informative=min(d, 3),
                               n_redundant=0, n_classes=k, n_clusters_per_class=1,
                               random_state=seed)
    cols = [f"f{i}" for i in range(d)] if names else None
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="y")


def make_reg(n=160, d=5, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] ** 2 + noise * rng.normal(size=n)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(d)]), pd.Series(y, name="y")


def knn_clf(k=5):
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(n_neighbors=k)


def knn_reg(k=5):
    from sklearn.neighbors import KNeighborsRegressor

    return KNeighborsRegressor(n_neighbors=k)


def xrfm_pipeline(task="classification", seed=0):
    from tabtune import TabularPipeline

    warnings.filterwarnings("ignore")
    # CPU: the tests refit xRFM and compare fits, which CUDA kernel training does not
    # reproduce bit for bit.
    return TabularPipeline("XRFM", task_type=task, tuning_strategy="inference",
                           model_params={"random_state": seed, "device": "cpu"})


TINY_TABICLV2_CFG = dict(embed_dim=16, col_num_blocks=1, col_nhead=2, col_num_inds=4,
                         row_num_blocks=1, row_nhead=2, row_num_cls=2, icl_num_blocks=1,
                         icl_nhead=2, ff_factor=1)


def tiny_tabiclv2_checkpoint(directory: Path, task="classification", seed=0) -> str:
    """Write a tiny random TabICLv2 checkpoint and return its path."""
    import torch

    from tabtune.models.tabiclv2.model.tabicl import TabICL

    cfg = dict(TINY_TABICLV2_CFG)
    if task == "classification":
        cfg.update(max_classes=10)
    else:
        cfg.update(max_classes=0, num_quantiles=17)
    torch.manual_seed(seed)
    path = Path(directory) / f"tiny-tabiclv2-{task}.ckpt"
    torch.save({"config": cfg, "state_dict": TabICL(**cfg).state_dict()}, path)
    return str(path)


def tiny_tabiclv2_pipeline(directory: Path, task="classification", seed=0):
    from tabtune import TabularPipeline

    warnings.filterwarnings("ignore")
    path = tiny_tabiclv2_checkpoint(directory, task, seed)
    return TabularPipeline(
        "TabICLv2", task_type=task, tuning_strategy="inference",
        model_params={"model_path": path, "allow_auto_download": False, "n_estimators": 1,
                      "device": "cpu", "random_state": seed},
    )
