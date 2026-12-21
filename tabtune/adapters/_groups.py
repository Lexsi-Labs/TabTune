"""Resolve how a fitted :class:`TabularPipeline` can swap its context cheaply.

The groups mirror the dispatch inside ``TabularPipeline.fit`` /
``_predict_uncached`` (``tabtune/TabularPipeline/pipeline.py``):

``raw``
    In-context estimators that receive *raw* frames at fit and predict time
    (TabICL family, Orion*, Limix, TabFM, XRFM, iLTM, EXAONE under
    ``tuning_strategy='inference'``, and the raw-input regressors). A swap is
    ``model.fit(X, y)`` without reloading the checkpoint.
``mitra``
    Mitra / Mitra v2 classification: the support set *is*
    ``pipe.X_train_processed_`` / ``y_train_processed_``.
``processed``
    Estimators fed ``processor.transform(X)`` (TabPFN family, TabDPT,
    Causilo, TabLDM, LimiX-2, Kumo, TabAbax, Inpriora, PredictLM, Nori, Causilo 1.5, LightPFN, FirePFN). Opt-in (``mode='cheap'``)
    because it needs real weights to verify.
``refit``
    Everything else: rebuild a fresh pipeline from the captured config.

Classes are looked up on the already-imported pipeline module, so resolving a
group never imports anything new.
"""

from __future__ import annotations

import sys

__all__ = ["resolve_swap_group", "VERIFIED_GROUPS", "RAW_CLF", "RAW_REG", "PROCESSED", "TABPFN"]

RAW_CLF = (
    "TabICLClassifier", "OrionMSPClassifier", "OrionBixClassifier", "LimixClassifier",
    "OrionMSPv15Classifier", "TabICLv2Classifier", "TabFMClassifier", "XRFMClassifier",
    "ILTMClassifier", "EXAONETabularClassifier",
)
RAW_REG = (
    "ConTextTabRegressorWrapper", "LimixRegressorWrapper", "TabICLv2Regressor",
    "TabFMRegressorWrapper", "XRFMRegressorWrapper", "ILTMRegressorWrapper",
    "EXAONETabularRegressorWrapper",
)
TABPFN = (
    "TabPFNClassifier", "TabPFNv26Classifier", "TabPFNv3Classifier",
    "TabPFNv35Classifier", "TabPFNv35FastClassifier",
)
PROCESSED = TABPFN + (
    "TabDPTClassifier", "CausiloTabTuneClassifier", "TabLDMTabTuneClassifier",
    "LimiXV2Classifier", "KumoTabularClassifier", "TabAbaxTabTuneClassifier",
    "LightPFNTabTuneClassifier",
    "InprioraTabTuneClassifier",
    "PredictLMTabTuneClassifier",
    "FirePFNTabTuneClassifier",
    "Causilo15TabTuneClassifier",
    "NoriRegressorWrapper",
)

#: Groups whose swap has been proven by the round-trip invariant tests and
#: are therefore used under ``mode='auto'``.
VERIFIED_GROUPS = frozenset({"raw", "mitra"})


def _classes(names):
    mod = sys.modules.get("tabtune.TabularPipeline.pipeline")
    if mod is None:
        return ()
    return tuple(c for c in (getattr(mod, n, None) for n in names) if isinstance(c, type))


def resolve_swap_group(pipe) -> str:
    """Return the swap group of a (fitted or unfitted) ``TabularPipeline``."""
    model = getattr(pipe, "model", None)
    task = getattr(pipe, "task_type", "classification")
    strategy = getattr(pipe, "tuning_strategy", "inference")
    if task == "classification" and getattr(pipe, "model_name", None) in ("Mitra", "MitraV2"):
        return "mitra"
    if model is None:
        return "refit"
    if task == "regression":
        if strategy == "inference" and isinstance(model, _classes(RAW_REG)):
            return "raw"
        return "refit"
    if strategy == "inference" and isinstance(model, _classes(RAW_CLF)):
        return "raw"
    if strategy == "inference" and isinstance(model, _classes(PROCESSED)):
        return "processed"
    return "refit"
