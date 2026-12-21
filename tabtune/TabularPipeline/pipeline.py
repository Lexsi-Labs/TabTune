import pandas as pd
import numpy as np
import joblib
import torch
import logging
import json
import os
from typing import Any, Dict, Optional

from scipy import stats

from ..Dataprocess.data_processor import DataProcessor
from ..TuningManager.tuning import TuningManager

from ..models.tabpfn.classifier import TabPFNClassifier
from ..models.tabpfnv26 import TabPFNv26Classifier
from ..models.tabpfnv3 import TabPFNv3Classifier
from ..models.tabpfnv35 import TabPFNv35Classifier, TabPFNv35FastClassifier
from ..models.causilo import CausiloTabTuneClassifier
from ..models.causilo import Causilo15TabTuneClassifier
from ..models.tabldm import TabLDMTabTuneClassifier
from ..models.limixv2 import LimiXV2Classifier
from ..models.kumo import KumoTabularClassifier
from ..models.tababax import TabAbaxTabTuneClassifier
from ..models.firepfn.tabtune_support import FirePFNTabTuneClassifier
from ..models.lightpfn import LightPFNTabTuneClassifier
from ..models.predictlm import PredictLMTabTuneClassifier
from ..models.inpriora import InprioraTabTuneClassifier
from ..models.tabicl.sklearn.classifier import TabICLClassifier
from ..models.contexttab.contexttab import ConTextTabClassifier
from ..models.mitra.tab2d import Tab2D
from ..models.mitra.model_loading import MITRA_CLASSIFIER_REPO, resolve_mitra_repo
from ..models.orion_bix.sklearn.classifier import OrionBixClassifier
from ..models.tabdpt.classifier import TabDPTClassifier
from ..models.tabdpt.tabtune_support import TabDPTTabTuneClassifier
from ..models.orion_msp.sklearn.classifier import OrionMSPClassifier
from ..models.orionmsp_v15.sklearn.classifier import OrionMSPv15Classifier
from ..models.limix.classifier import LimixClassifier
from ..models.tabfm.classifier import TabFMClassifier
from ..models.xrfm.classifier import XRFMClassifier
from ..models.iltm.classifier import ILTMClassifier
from ..models.exaone.classifier import EXAONETabularClassifier

from ..models.tabiclv2.sklearn.classifier import TabICLClassifier as TabICLv2Classifier
from ..models.tabiclv2.sklearn.regressor import TabICLRegressor as TabICLv2Regressor

from ..models.regression.tabpfn.regressor import TabPFNRegressorWrapper
from ..models.regression.tabpfnv26.regressor import TabPFNv26RegressorWrapper
from ..models.regression.tabpfnv3.regressor import TabPFNv3RegressorWrapper
from ..models.regression.tabpfnv35.regressor import (
    TabPFNv35FastRegressorWrapper,
    TabPFNv35RegressorWrapper,
)
from ..models.regression.causilo.regressor import CausiloRegressorWrapper
from ..models.regression.causilo15.regressor import Causilo15RegressorWrapper
from ..models.regression.tabldm.regressor import TabLDMRegressorWrapper
from ..models.regression.limixv2.regressor import LimiXV2RegressorWrapper
from ..models.regression.kumo.regressor import KumoTabularRegressorWrapper
from ..models.regression.tababax.regressor import TabAbaxRegressorWrapper
from ..models.regression.lightpfn.regressor import LightPFNRegressorWrapper
from ..models.regression.predictlm.regressor import PredictLMRegressorWrapper
from ..models.regression.inpriora.regressor import InprioraRegressorWrapper
from ..models.regression.nori.regressor import NoriRegressorWrapper
from ..models.regression.contexttab.regressor import ConTextTabRegressorWrapper
from ..models.regression.tabdpt.regressor import TabDPTRegressorWrapper
from ..models.regression.mitra.regressor import MitraRegressorWrapper
from ..models.regression.limix.regressor_wrapper import LimixRegressorWrapper
from ..models.regression.tabfm.regressor import TabFMRegressorWrapper
from ..models.regression.xrfm.regressor import XRFMRegressorWrapper
from ..models.regression.iltm.regressor import ILTMRegressorWrapper
from ..models.regression.exaone.regressor import EXAONETabularRegressorWrapper
from ..Dataprocess.regression.base_processor import RegressionDataProcessor

from ..resampling.context_sampling import (
    balanced_decision,
    class_prior,
    normalize_sampling_strategy_name,
    prior_correct,
    sample_context,
)

#: Experimental ``processor_params`` keys forwarded to :func:`sample_context`.
_EXPERIMENTAL_SAMPLING_KEYS = ("class_balance",)

from .._internal.device import resolve_device, torch_device
from .._internal.deprecation import warn_once
from .._internal.experimental import experimental_notice
from ..logger import log_banner, log_event, log_metrics, log_table, logged_operation
from ..caching import make_cache, fingerprint_data
from ..config.schemas import ProcessorConfig, TuningConfig
from ..evaluation.metrics import compute_metrics
from ..registry import (
    check_envelope,
    check_license,
    get_model_spec,
    infer_data_shape,
    resolve_model_name,
    validate_request,
)
from ..registry.errors import ModelNotFoundError

try:
    from ..models.contexttab.scripts.start_embedding_server import stop_embedding_server
except ImportError:
    stop_embedding_server = None

from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
import time 


# fairlearn is imported lazily inside evaluate_fairness (faster import).

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    log_loss,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score, 
    recall_score,
    recall_score,
    brier_score_loss,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    median_absolute_error,
    explained_variance_score,
    max_error,
    mean_squared_log_error
)

from sklearn.preprocessing import LabelEncoder


logger = logging.getLogger(__name__)

def _log_banner() -> None:
    log_banner(logger, domain="tabular")


def _native_tabpfn_regressor_types() -> tuple[type, ...]:
    """Classes a native TabPFN v2.6 / v3 / v3.5 regression fine-tune can return.
    """
    from ..models.tabpfnv26.regressor import TabPFNRegressor as V26Base
    from ..models.tabpfnv3.regressor import TabPFNRegressor as V3Base

    types: list[type] = [V26Base, V3Base]
    try:
        from ..models.tabpfnv35.finetuning.finetuned_regressor import FinetunedTabPFNRegressor
        types.append(FinetunedTabPFNRegressor)
    except ImportError:  
        pass
    return tuple(types)


def _native_tabpfn_classifier_types() -> tuple[type, ...]:
    """Classes a native TabPFN v3 / v3.5 classification fine-tune can return."""
    from ..models.tabpfnv3.classifier import TabPFNClassifier as V3Base
    from ..models.tabpfnv35.classifier import TabPFNClassifier as V35Base

    types: list[type] = [V3Base, V35Base]
    try:
        from ..models.tabpfnv35.finetuning.finetuned_classifier import FinetunedTabPFNClassifier
        types.append(FinetunedTabPFNClassifier)
    except ImportError:  
        pass
    return tuple(types)


class TabularPipeline:
    def __init__(self, model_name: str,
                 task_type: str = 'classification',
                 tuning_strategy: str = 'inference',
                 tuning_params: dict | None = None,
                 processor_params: dict | None = None,
                 model_params: dict | None = None,
                 model_checkpoint_path: str | None = None,
                 finetune_mode: str | None = None,
                 *,
                 cache: "str | bool | None" = None,
                 envelope_mode: str = 'warn',
                 license_mode: str = 'research',
                 validate: bool = True):
        """Build a unified pipeline around a tabular foundation model.

        Args:
            model_name: Model name or alias. Resolution ignores case and
                punctuation, so ``"TabPFN-v2.6"`` and ``"tabpfnv26"`` are
                equivalent. See :func:`tabtune.registry.list_models`.
            task_type: ``'classification'`` or ``'regression'``.
            tuning_strategy: ``'inference'``, ``'finetune'`` or ``'peft'``.
            tuning_params: Adaptation parameters, validated against
                :class:`~tabtune.config.TuningConfig`. Unknown keys are still
                forwarded to the model, but now warn instead of vanishing.
            processor_params: Preprocessing parameters for
                :class:`~tabtune.Dataprocess.data_processor.DataProcessor`.
            model_params: Model constructor parameters.
            model_checkpoint_path: Path to fine-tuned weights to load.
            finetune_mode: Fine-tuning algorithm. ``None`` picks a per-task
                default (``turn_by_turn`` for regression, ``meta-learning``
                otherwise), or ``episodic`` for models that register the
                validated episodic driver (TabDPT).
            cache: Prediction cache - ``'memory'``, ``'disk'``, ``None``, or a
                :class:`~tabtune.caching.PredictionCache`. Enabling it removes
                the redundant forward passes ``evaluate()`` used to make.
            envelope_mode: How to treat data outside the model's documented
                limits: ``'error'``, ``'warn'`` (default) or ``'ignore'``.
                Architectural limits such as the class-count ceiling always
                raise unless this is ``'ignore'``.
            license_mode: ``'research'`` (default), ``'commercial'`` to fail
                fast on weights that forbid commercial use, or ``'ignore'``.
            validate: Check model/task/strategy against the registry before
                loading weights. Disable to use a model TabTune does not know.

        Raises:
            UnsupportedTaskError: Model has no head for ``task_type``.
            UnsupportedStrategyError: Model does not implement ``tuning_strategy``.
            LicenseError: ``license_mode='commercial'`` and the weights forbid it.

        """
        _log_banner()

        self.envelope_mode = envelope_mode
        self.license_mode = license_mode
        self.validate = validate
        self.spec = None
        self._fit_counter = 0
        self.cache = make_cache(cache)

        if validate:
            try:
                model_name = resolve_model_name(model_name)
            except ModelNotFoundError:
                warn_once(
                    f"Model {model_name!r} is not in the TabTune registry; capability "
                    f"and license checks are disabled for it. Register it with "
                    f"tabtune.registry.register_model() to enable them.",
                    UserWarning,
                    key=f"unregistered-model:{model_name}",
                )

        self.model_name = model_name
        self.task_type = task_type
        self.tuning_strategy = tuning_strategy
        self.tuning_params = tuning_params or {}
        self.model_params = model_params or {}
        self.processor_params = processor_params or {}
        
        self.model = None 
        self.model_checkpoint_path = model_checkpoint_path
        if finetune_mode is None:
            finetune_mode = self.tuning_params.get('finetune_mode')
        if finetune_mode is None:
            if task_type == 'regression':
                self.finetune_mode = 'turn_by_turn'
            else:
                self.finetune_mode = 'meta-learning'
            # Models that train regression episodically only (Kumo, LimiX-2,
            # TabAbax, Causilo, TabLDM) register no turn_by_turn mode.
            try:
                registered = get_model_spec(model_name).finetune_modes
            except Exception:
                registered = frozenset()
            if registered and self.finetune_mode not in registered and 'meta-learning' in registered:
                self.finetune_mode = 'meta-learning'
            # Models with a validated episodic driver (TabDPT) default to it, so
            # fine-tuning keeps the pretrained weights when it does not help.
            if 'episodic' in registered:
                self.finetune_mode = 'episodic'
        else:
            self.finetune_mode = finetune_mode
        if validate:
            try:
                self.spec = validate_request(
                    self.model_name, self.task_type, self.tuning_strategy, self.finetune_mode
                )
                check_license(self.spec, self.license_mode)
            except ModelNotFoundError:
                pass  

        proc_params = dict(self.processor_params)

        self.context_sampling_params = {
            "context_sampling_strategy": normalize_sampling_strategy_name(
                proc_params.pop("context_sampling_strategy", None)
                or proc_params.pop("context_resampling_strategy", None)
            ),
            "context_size": (
                proc_params.pop("context_size", None)
                or proc_params.pop("sampling_context_size", None)
            ),
            "strat_set": proc_params.pop("strat_set", 10),
            "hybrid_ratio": proc_params.pop("hybrid_ratio", 0.7),
            "sampling_seed": proc_params.pop("sampling_seed", 42),
            "allow_replacement": proc_params.pop("allow_replacement", True),
            "kmeans_centers": proc_params.pop("kmeans_centers", 2000),
            "min_pos": proc_params.pop("min_pos", 50),
            "oversample_weight": proc_params.pop("oversample_weight", 5.0),
        }
        # Experimental (0.2.5) context-sampling knobs; passed on only when given
        # so the shipped strategies see exactly the arguments they saw before.
        for key in _EXPERIMENTAL_SAMPLING_KEYS:
            if key in proc_params:
                self.context_sampling_params[key] = proc_params.pop(key)
        self.context_prior_correction = bool(proc_params.pop("context_prior_correction", False))
        self.context_decision = str(proc_params.pop("context_decision", "argmax"))
        if self.context_decision not in ("argmax", "balanced"):
            raise ValueError("context_decision must be 'argmax' or 'balanced'")
        _strategy = self.context_sampling_params["context_sampling_strategy"]
        if self.context_prior_correction and _strategy in (
                "oversample_minority", "oversample_minority_then", "smote"):
            warn_once(
                f"context_prior_correction is meant for 'balanced' / 'soft_balanced' "
                f"contexts; with {_strategy!r} it raised log-loss in testing.",
                UserWarning,
                key=f"pipeline-prior-correction:{_strategy}",
            )
        if _strategy == "soft_balanced" and not self.context_prior_correction:
            warn_once(
                "soft_balanced shifts the context class mix; without "
                "processor_params['context_prior_correction']=True it raised log-loss "
                "in testing.",
                UserWarning,
                key="pipeline-soft-balanced-no-correction",
            )

        ProcessorConfig.from_dict(
            {k: v for k, v in proc_params.items() if k != 'model_params'},
            context='processor_params',
        )

        # Pass task_type to DataProcessor
        proc_params['task_type'] = self.task_type
        self.processor = DataProcessor(model_name=self.model_name, **proc_params)

        self.tuner = TuningManager()

        self.tuning_config = TuningConfig.from_dict(
            self.tuning_params, context='tuning_params'
        )

        if self.tuning_strategy in ('finetune', 'peft'):
            self.tuning_params['finetune_mode'] = self.finetune_mode
            self.tuning_params.setdefault(
                'device', resolve_device(self.model_params.get('device')))

        if self.task_type == 'regression':
            if self.model_name == 'TabPFN':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True, 'tuning_strategy': 'inference'}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Config: {config}")
                self.model = TabPFNRegressorWrapper(**config)
            elif self.model_name == 'TabPFNv26':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv26 Config: {config}")
                self.model = TabPFNv26RegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'TabPFNv3':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv3 Config: {config}")
                self.model = TabPFNv3RegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'TabPFNv35':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv35 Config: {config}")
                self.model = TabPFNv35RegressorWrapper(**config)

            elif self.model_name == 'TabPFNv35Fast':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv35Fast Config: {config}")
                self.model = TabPFNv35FastRegressorWrapper(**config)

            elif self.model_name == 'Causilo':
                device = self.tuning_params.get('device', self.model_params.get('device', 'auto'))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Causilo Config: {config}")
                self.model = CausiloRegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'Causilo15':
                device = self.tuning_params.get('device', self.model_params.get('device', 'auto'))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Causilo15 Config: {config}")
                self.model = Causilo15RegressorWrapper(**config)

            elif self.model_name == 'TabLDM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] TabLDM Config: {config}")
                self.model = TabLDMRegressorWrapper(**config)

            elif self.model_name == 'LimiXv2':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] LimiXv2 Config: {config}")
                self.model = LimiXV2RegressorWrapper(**config)

            elif self.model_name == 'KumoTabular':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] KumoTabular Config: {config}")
                self.model = KumoTabularRegressorWrapper(**config)

            elif self.model_name == 'TabAbax':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] TabAbax Config: {config}")
                self.model = TabAbaxRegressorWrapper(**config)

            elif self.model_name == 'LightPFN':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] LightPFN Config: {config}")
                self.model = LightPFNRegressorWrapper(**config)

            elif self.model_name == 'PredictLM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] PredictLM Config: {config}")
                self.model = PredictLMRegressorWrapper(**config)

            elif self.model_name == 'Inpriora':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] Inpriora Config: {config}")
                self.model = InprioraRegressorWrapper(**config)

            elif self.model_name == 'Nori':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] Nori Config: {config}")
                self.model = NoriRegressorWrapper(**config)

            elif self.model_name == 'ContextTab':
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                self.model = ConTextTabRegressorWrapper(**config)
            elif self.model_name == 'TabDPT':
                # TabDPT v1.3: inference defaults live on the estimator
                # (tabtune.models.tabdpt.tabtune_support); model_params override them.
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                self.model = TabDPTRegressorWrapper(**config)
            elif self.model_name == 'Limix':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {
                    'device': device,
                    'repo_id': 'stableai-org/LimiX-16M',
                    'filename': 'LimiX-16M.ckpt',
                    'tuning_strategy': self.tuning_strategy
                }
                config.update(self.model_params)
                self.model = LimixRegressorWrapper(**config)
            elif self.model_name in ('Mitra', 'MitraV2'):
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {
                    'dim': 512, 
                    'n_layers': 12,  
                    'n_heads': 4, 
                    'use_pretrained_weights': 'auto',  
                    'path_to_weights': '',
                    'device': device,
                    'tuning_strategy': 'inference',
                    'cache_dir': self.model_params.get('cache_dir', None),
                    'pretrained_repo_id': resolve_mitra_repo(
                        self.model_name, 'regression',
                        variant=self.model_params.get('mitra_variant'),
                    ),
                }
                config.update(self.model_params)
                self.model = MitraRegressorWrapper(**config)
            elif self.model_name == 'TabICLv2':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'n_jobs': None}
                config.update(self.model_params)
                self.model = TabICLv2Regressor(**config)
            elif self.model_name == 'TabFM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabFM (regression) Config: {config}")
                self.model = TabFMRegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()
            elif self.model_name == 'XRFM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] XRFM (regression) Config: {config}")
                self.model = XRFMRegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()
            elif self.model_name == 'ILTM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] ILTM (regression) Config: {config}")
                self.model = ILTMRegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()
            elif self.model_name == 'EXAONETabular':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] EXAONETabular (regression) Config: {config}")
                self.model = EXAONETabularRegressorWrapper(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()
            else:
                raise ValueError(f"Model '{self.model_name}' does not support regression. Supported models: TabPFN, TabPFNv26, TabPFNv3, TabPFNv35, TabPFNv35Fast, Causilo, Causilo15, TabLDM, LimiXv2, KumoTabular, TabAbax, LightPFN, Inpriora, Nori, ContextTab, TabDPT, Mitra, Limix, TabICLv2, TabFM, XRFM, ILTM, EXAONETabular, PredictLM")
        else:
            
            if self.model_name in ['TabPFN']:
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Config: {config}")
                self.model = TabPFNClassifier(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'TabPFNv26': 
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv26 Config: {config}")
                self.model = TabPFNv26Classifier(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'TabPFNv3':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv3 Config: {config}")
                self.model = TabPFNv3Classifier(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'TabPFNv35':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv35 Config: {config}")
                self.model = TabPFNv35Classifier(**config)

            elif self.model_name == 'TabPFNv35Fast':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'ignore_pretraining_limits': True}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabPFNv35Fast Config: {config}")
                self.model = TabPFNv35FastClassifier(**config)

            elif self.model_name == 'Causilo':
                device = self.tuning_params.get('device', self.model_params.get('device', 'auto'))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Causilo Config: {config}")
                self.model = CausiloTabTuneClassifier(**config)
                if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.model, '_initialize_model_variables'):
                    self.model._initialize_model_variables()

            elif self.model_name == 'Causilo15':
                device = self.tuning_params.get('device', self.model_params.get('device', 'auto'))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] Causilo15 Config: {config}")
                self.model = Causilo15TabTuneClassifier(**config)

            elif self.model_name == 'TabLDM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] TabLDM Config: {config}")
                self.model = TabLDMTabTuneClassifier(**config)

            elif self.model_name == 'LimiXv2':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] LimiXv2 Config: {config}")
                self.model = LimiXV2Classifier(**config)

            elif self.model_name == 'KumoTabular':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] KumoTabular Config: {config}")
                self.model = KumoTabularClassifier(**config)

            elif self.model_name == 'TabAbax':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] TabAbax Config: {config}")
                self.model = TabAbaxTabTuneClassifier(**config)

            elif self.model_name == 'FirePFN':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] FirePFN Config: {config}")
                self.model = FirePFNTabTuneClassifier(**config)

            elif self.model_name == 'LightPFN':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] LightPFN Config: {config}")
                self.model = LightPFNTabTuneClassifier(**config)

            elif self.model_name == 'PredictLM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] PredictLM Config: {config}")
                self.model = PredictLMTabTuneClassifier(**config)

            elif self.model_name == 'Inpriora':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', None)))
                config = {'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                logger.debug(f"[Pipeline] Inpriora Config: {config}")
                self.model = InprioraTabTuneClassifier(**config)

            elif self.model_name == 'ContextTab':
                self.model = ConTextTabClassifier(**self.model_params)
    
            elif self.model_name in ['TabICL', 'OrionBix','OrionMSP', 'OrionMSPv1.5']:
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'n_jobs': None, 'device': device}
                config.update(self.model_params)
                if self.model_name == 'TabICL':
                    self.model = TabICLClassifier(**config)
                    if self.tuning_strategy == 'finetune':
                        self.model._load_model()
                elif self.model_name == 'OrionMSP':
                    self.model = OrionMSPClassifier(**config)
                    if self.tuning_strategy == 'finetune':
                        self.model._load_model()
                elif self.model_name == 'OrionMSPv1.5':
                    self.model = OrionMSPv15Classifier(**config)
                    if self.tuning_strategy == 'finetune':
                        self.model._load_model()
                else:
                    self.model = OrionBixClassifier(**config)
                    if self.tuning_strategy == 'finetune':
                        self.model._load_model()

            elif self.model_name == 'TabDPT':
                # TabDPT v1.3: inference defaults live on the estimator
                # (tabtune.models.tabdpt.tabtune_support); model_params override them.
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                config['device'] = device
                self.model = TabDPTTabTuneClassifier(**config)

            elif self.model_name == 'Limix':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device}
                config.update(self.model_params)
                self.model = LimixClassifier(**config)

            elif self.model_name == 'TabICLv2':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'n_jobs': None, 'device': device}
                config.update(self.model_params)
                self.model = TabICLv2Classifier(**config)
                if self.tuning_strategy in ('finetune', 'peft'):
                    self.model._load_model()

            elif self.model_name == 'TabFM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] TabFM Config: {config}")
                self.model = TabFMClassifier(**config)
                if self.tuning_strategy in ('finetune', 'peft'):
                    self.model._load_model()

            elif self.model_name == 'XRFM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] XRFM Config: {config}")
                self.model = XRFMClassifier(**config)

            elif self.model_name == 'ILTM':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] ILTM Config: {config}")
                self.model = ILTMClassifier(**config)
                if self.tuning_strategy in ('finetune', 'peft'):
                    self.model._load_model()

            elif self.model_name == 'EXAONETabular':
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                config = {'device': device, 'tuning_strategy': self.tuning_strategy}
                config.update(self.model_params)
                logger.debug(f"[Pipeline] EXAONETabular Config: {config}")
                self.model = EXAONETabularClassifier(**config)
                if self.tuning_strategy in ('finetune', 'peft'):
                    self.model._load_model()

            elif self.model_name in ('Mitra', 'MitraV2'):
                pass
            elif self.model_name == 'Nori':
                raise ValueError(
                    "Nori is a regression-only model (its head predicts 999 quantiles of a "
                    "continuous target); use task_type='regression'."
                )
            else:
                raise ValueError(f"Model '{self.model_name}' not supported for classification.")


        if self.model is not None and self.model_checkpoint_path:
            logger.info(f"[Pipeline] Attempting to load model state from checkpoint: {self.model_checkpoint_path}")
            try:
                torch_model = None
                if hasattr(self.model, 'model_'): # For TabPFN, TabICL, OrionMSP, OrionBix
                    torch_model = self.model.model_
                elif hasattr(self.model, 'model'): # For ContextTab, TabDPT
                    torch_model = self.model.model
                elif isinstance(self.model, torch.nn.Module): # For Mitra (Tab2D)
                    torch_model = self.model

                if torch_model:
                    checkpoint = torch.load(self.model_checkpoint_path, map_location=torch.device('cpu'), weights_only=True)
                    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        checkpoint = checkpoint["model_state_dict"]
                    torch_model.load_state_dict(checkpoint)
                    logger.info(f"[Pipeline] Successfully loaded checkpoint for {type(self.model).__name__}.")
                else:
                    logger.warning(f"[Pipeline] Could not determine the underlying torch model for {type(self.model).__name__} to load checkpoint.")
            except Exception as e:
                logger.error(f"[Pipeline] Failed to load checkpoint: {e}")
            
        self._is_fitted = False
        self.X_train_processed_ = None
        self.y_train_processed_ = None

        self.X_context_train_ = None
        self.y_context_train_ = None
        
        logger.info(
            "[Pipeline] TabularPipeline initialized for model '%s', task '%s', "
            "strategy '%s', device '%s'",
            self.model_name,
            self.task_type,
            self.tuning_strategy,
            resolve_device(self.tuning_params.get('device') or self.model_params.get('device')),
        )

    def __del__(self):
        """Release the ConTextTab embedding subprocess, if one was started.

        ConTextTab spawns a ZMQ embedding server via ``Popen``. Previously this
        method was an empty ``pass`` and ``stop_embedding_server`` - imported at
        the top of this module - was never called, so the subprocess survived
        until interpreter exit.
        """
        try:
            if stop_embedding_server is not None and self.model_name == 'ContextTab':
                stop_embedding_server()
        except Exception: 
            pass


    def _cache_scope(self) -> str:
        """Return a key identifying this fitted model for cache lookups.

        Includes a fit counter so that refitting invalidates prior entries
        without the caller having to remember to clear the cache.
        """
        return (
            f"{self.model_name}|{self.task_type}|{self.tuning_strategy}|"
            f"{self.finetune_mode}|fit{self._fit_counter}|{id(self)}"
        )

    def clear_cache(self) -> int:
        """Drop this pipeline's cached predictions.

        Returns:
            The number of entries removed.
        """
        return self.cache.invalidate(self._cache_scope())

    def _check_envelope(self, X, y=None) -> None:
        """Check the training data against the model's capability envelope."""
        if self.spec is None or self.envelope_mode == 'ignore':
            return
        shape = infer_data_shape(X, y, self.task_type)
        check_envelope(self.spec, mode=self.envelope_mode, **shape)

    def _apply_context_sampling_if_configured(self, X: pd.DataFrame, y: pd.Series):
        cfg = self.context_sampling_params or {}
        context_size = cfg.get("context_size", None)

        if context_size is None:
            return X, y

        try:
            context_size_int = int(context_size)
        except Exception:
            logger.warning(f"[Pipeline] Invalid context_size={context_size}; skipping context sampling.")
            return X, y

        if context_size_int <= 0:
            return X, y

        strategy = normalize_sampling_strategy_name(cfg.get("context_sampling_strategy", "uniform"))
        logger.info(
            f"[Pipeline] Applying context sampling: strategy='{strategy}', context_size={context_size_int}, task_type={self.task_type}"
        )

        Xs, ys = sample_context(
            X=X,
            y=y,
            task_type=self.task_type,
            strategy=strategy,
            context_size=context_size_int,
            strat_set=int(cfg.get("strat_set", 10)),
            hybrid_ratio=float(cfg.get("hybrid_ratio", 0.7)),
            seed=int(cfg.get("sampling_seed", 42)),
            allow_replacement=bool(cfg.get("allow_replacement", True)),
            kmeans_centers=int(cfg.get("kmeans_centers", 2000)),
            min_pos=int(cfg.get("min_pos", 50)),
            oversample_weight=float(cfg.get("oversample_weight", 5.0)),
            **{k: cfg[k] for k in _EXPERIMENTAL_SAMPLING_KEYS if k in cfg},
        )

        logger.info(f"[Pipeline] Context sampling complete: {len(X)} -> {len(Xs)} rows")
        return Xs, ys


    def _apply_resampling_if_configured(self, X: pd.DataFrame, y: pd.Series):
        """Apply ``processor_params['resampling_strategy']`` to the raw training data.

        Resampling runs on the *raw* frame, before model-aware preprocessing,
        so that SMOTE and friends see the original feature semantics.

        .. versionadded:: 0.2.0
           ``resampling_strategy`` was documented but unreachable: it was only
           applied inside ``DataProcessor.fit_transform``, which the pipeline
           never called (it used ``fit()`` then ``transform()`` separately).
        """
        strategy = getattr(self.processor, 'resampling_strategy', None)
        if not strategy:
            return X, y
        if self.task_type != 'classification':
            warn_once(
                f"resampling_strategy={strategy!r} applies to classification only; "
                f"ignoring it for task_type={self.task_type!r}.",
                UserWarning,
                key=f"pipeline-resample-task:{strategy}",
            )
            return X, y
        return self.processor.fit_resample(X, y)


    def _record_context_prior(self, y_pool, y_context) -> None:
        """Remember the pool and context class priors for the experimental
        ``context_prior_correction`` / ``context_decision`` options."""
        self._context_prior_state_ = None
        if self.task_type != 'classification':
            return
        if not (getattr(self, 'context_prior_correction', False)
                or getattr(self, 'context_decision', 'argmax') == 'balanced'):
            return
        experimental_notice(
            "Pipeline",
            f"context_prior_correction={self.context_prior_correction}, "
            f"context_decision={self.context_decision!r}",
            logger=logger,
        )
        classes = np.unique(np.asarray(y_context))
        self._context_prior_state_ = {
            'classes': classes,
            'pool': class_prior(y_pool, classes),
            'context': class_prior(y_context, classes),
            'fit_counter': self._fit_counter,
        }

    def _active_context_prior(self, width: int):
        """The recorded priors while they still describe the active context."""
        state = getattr(self, '_context_prior_state_', None)
        if state is None:
            return None
        if state['fit_counter'] != self._fit_counter or len(state['classes']) != width:
            warn_once(
                "context_prior_correction / context_decision skipped: the model's "
                "context changed after fit (or its class set differs).",
                UserWarning,
                key="pipeline-context-prior-stale",
            )
            return None
        return state

    @logged_operation()
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TabularPipeline":
        """Fit the preprocessing pipeline and adapt the model.

        Args:
            X: Training features.
            y: Training target.

        Returns:
            ``self``.

        Raises:
            EnvelopeError: If the data exceeds a hard architectural limit of
                the model (for example TabFM's ten-class ceiling) and
                ``envelope_mode`` is not ``'ignore'``.

        """
        self.X_raw_train = X.copy()
        self.y_raw_train = y.copy()
        self._check_envelope(X, y)
        self._fit_counter += 1

        X_fit, y_fit = self._apply_context_sampling_if_configured(X, y)
        X_fit, y_fit = self._apply_resampling_if_configured(X_fit, y_fit)
        self.X_context_train_ = X_fit.copy()
        self.y_context_train_ = y_fit.copy()
        self._record_context_prior(y, y_fit)

        log_event(logger, "data_received", "Tabular data received",
                  rows=len(X), features=X.shape[1])


        if self.task_type == 'regression':
            logger.info("[Pipeline] Fitting regression model (inference-only mode)")
            
            if isinstance(self.model, ConTextTabRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy=self.tuning_strategy,
                        params=self.tuning_params,
                        processor=None,   
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for ContextTab regression: {self.tuning_strategy}")

            
            if isinstance(self.model, LimixRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data, no preprocessing)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,  
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for Limix regression: {self.tuning_strategy}")

            if isinstance(self.model, TabICLv2Regressor):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for TabICLv2 regression: {self.tuning_strategy}")

            if isinstance(self.model, TabFMRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for TabFM regression: {self.tuning_strategy}")

            if isinstance(self.model, XRFMRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for XRFM regression: {self.tuning_strategy}")

            if isinstance(self.model, ILTMRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for ILTM regression: {self.tuning_strategy}")
            if isinstance(self.model, EXAONETabularRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (raw data)")
                    self.model.fit(X_fit, y_fit)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (raw data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_fit,
                        y_fit,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self

                raise ValueError(f"Unsupported tuning_strategy for EXAONETabular regression: {self.tuning_strategy}")

            logger.info("[Pipeline] Fitting regression processor...")
            self.processor.fit(X_fit, y_fit)

            processed = self.processor.transform(X_fit, y_fit)
            if isinstance(processed, tuple):
                X_to_tune, y_to_tune = processed
            else:
                X_to_tune = processed
                y_to_tune = y_fit
 
            self.X_train_processed_, self.y_train_processed_ = X_to_tune, y_to_tune

            if isinstance(self.model, TabDPTRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (processed data)")
                    self.model.fit(X_to_tune, y_to_tune)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
 
                if self.tuning_strategy in ("finetune", "peft"):
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (processed data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_to_tune,
                        y_to_tune,
                        strategy=self.tuning_strategy,
                        params=self.tuning_params,
                        processor=self.processor,
                     )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
                raise ValueError(f"Unsupported tuning_strategy for TabDPT regression: {self.tuning_strategy}")

            if isinstance(self.model, MitraRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (processed data)")
              
                    self.model.fit(X_to_tune, y_to_tune)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
            
                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (processed data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_to_tune,
                        y_to_tune,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=self.processor,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
            
                raise ValueError(f"Unsupported tuning_strategy for Mitra regression: {self.tuning_strategy}")

            

            # TabPFN v2.6 / v3 regressors are fitted on the processed frame,
            # because predict() and predict_quantiles() send them
            # ``processor.transform(X)``. Fitting on the raw ``X`` meant
            # TabPFNPreprocessor's ordinal encoding (string columns, and numeric
            # columns with <= 30 distinct values) was applied at predict time
            # only, and it also skipped context sampling.
            if isinstance(self.model, TabPFNv26RegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (processed data)")
                    self.model.fit(X_to_tune, y_to_tune)
                elif self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (processed data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_to_tune, y_to_tune,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                else:
                    raise ValueError(f"Unsupported tuning_strategy for TabPFNv26 regression: {self.tuning_strategy}")
                self._is_fitted = True
                logger.debug("[Pipeline] Fit process complete")
                return self

            if isinstance(self.model, TabPFNv3RegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (processed data)")
                    self.model.fit(X_to_tune, y_to_tune)
                elif self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (processed data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_to_tune, y_to_tune,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=None,
                    )
                else:
                    raise ValueError(f"Unsupported tuning_strategy for TabPFNv3 regression: {self.tuning_strategy}")
                self._is_fitted = True
                logger.debug("[Pipeline] Fit process complete")
                return self


            if isinstance(self.model, TabPFNRegressorWrapper):
                if self.tuning_strategy == "inference":
                    logger.info(f"[Pipeline] Fitting {self.model_name} regressor in inference mode (processed data)")
                    self.model.fit(X_to_tune, y_to_tune)
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
            
                if self.tuning_strategy == "finetune":
                    logger.info(f"[Pipeline] Fine-tuning {self.model_name} regressor (processed data -> TuningManager)")
                    self.model = self.tuner.tune(
                        self.model,
                        X_to_tune,
                        y_to_tune,
                        strategy="finetune",
                        params=self.tuning_params,
                        processor=self.processor,
                    )
                    self._is_fitted = True
                    logger.debug("[Pipeline] Fit process complete")
                    return self
            
                raise ValueError(f"Unsupported tuning_strategy for TabPFN regression: {self.tuning_strategy}")


        
        if self.tuning_strategy == 'inference' and isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, LimixClassifier, OrionMSPv15Classifier, TabICLv2Classifier, TabFMClassifier, XRFMClassifier, ILTMClassifier, EXAONETabularClassifier)):
            logger.info("[Pipeline] Handing off to TuningManager for inference setup.")
            self.processor.fit(X_fit, y_fit)
            self.model = self.tuner.tune(self.model, X_fit, y_fit, strategy=self.tuning_strategy)
            self._is_fitted = True
            logger.debug("[Pipeline] Fit process complete")
            return self

       
        logger.info("[Pipeline] Fitting data processor...")
        self.processor.fit(X_fit, y_fit) 

       
        if self.tuning_strategy == 'inference' and isinstance(self.model, ConTextTabClassifier):
            logger.info(f"[Pipeline] Handing off to TuningManager for inference setup for {self.model_name}")
            self.model = self.tuner.tune(self.model, X_fit, y_fit, strategy=self.tuning_strategy)
            self._is_fitted = True
            logger.debug("[Pipeline] Fit process complete")
            return self

        # Late initialization for models that need info from the fitted processor (classification only)
        if self.model is None and self.task_type == 'classification':
            logger.info("[Pipeline] Performing late initialization of the model...")
            if self.model_name in ('Mitra', 'MitraV2'):
                n_classes = len(self.processor.custom_preprocessor_.label_encoder_.classes_)
                device = resolve_device(self.tuning_params.get('device', self.model_params.get('device', resolve_device('auto'))))
                self._mitra_n_classes = n_classes

                user_params = dict(self.model_params or {})
                explicit_weights = user_params.pop('path_to_weights', None)
                use_pretrained = user_params.pop('use_pretrained_weights', 'auto')
                repo_id = user_params.pop(
                    'pretrained_repo_id',
                    resolve_mitra_repo(
                        self.model_name, 'classification',
                        variant=user_params.pop('mitra_variant', None),
                    ),
                )
                user_params.pop('device', None)

                self.model = None
                if use_pretrained is not False:
                    source = explicit_weights or repo_id
                    try:
                        if explicit_weights:
                            
                            if os.path.isdir(explicit_weights):
                                self.model = Tab2D.from_pretrained(explicit_weights, device=device)
                            else:
                                cfg = {'dim': 256, 'n_layers': 6, 'n_heads': 8,
                                       'task': 'CLASSIFICATION', 'dim_output': n_classes,
                                       'use_pretrained_weights': True,
                                       'path_to_weights': explicit_weights, 'device': device}
                                cfg.update(user_params)
                                self.model = Tab2D(**cfg)
                        else:
                            self.model = Tab2D.from_pretrained(source, device=device)
                        logger.info(
                            "[Pipeline] Loaded pretrained %s classifier from '%s' "
                            "(head width %s, task classes %s)",
                            self.model_name, source,
                            getattr(self.model, 'dim_output', '?'), n_classes,
                        )
                    except Exception as e:
                        if use_pretrained is True or explicit_weights:
                            raise RuntimeError(
                                f"[Pipeline] Could not load Mitra classifier weights from "
                                f"'{source}': {e}"
                            ) from e
                        logger.error(
                            "[Pipeline] Could not load pretrained Mitra classifier from '%s' (%s). "
                            "FALLING BACK TO RANDOM INITIALISATION - predictions will be no better "
                            "than chance. Fix network/HF access, or pass "
                            "model_params={'path_to_weights': '/local/model'}.",
                            source, e,
                        )

                if self.model is None:
                    config = {'dim': 256, 'n_layers': 6, 'n_heads': 8, 'task': 'CLASSIFICATION',
                              'dim_output': n_classes, 'use_pretrained_weights': False,
                              'path_to_weights': '', 'device': device}
                    config.update(user_params)
                    self.model = Tab2D(**config)

                if self.model_checkpoint_path:
                    logger.info(f"[Pipeline] Attempting to load model state from checkpoint for late-initialized model: {self.model_checkpoint_path}")
                    try:
                        self.model.load_state_dict(torch.load(self.model_checkpoint_path, map_location=torch_device(resolve_device('auto')), weights_only=True))
                        logger.info(f"[Pipeline] Successfully loaded checkpoint for {type(self.model).__name__}.")
                    except Exception as e:
                        logger.error(f"[Pipeline] Failed to load checkpoint: {e}")

        if hasattr(self.model, 'to'):
            requested_device = self.tuning_params.get(
                'device', self.model_params.get('device')
            )
            device_str = resolve_device(requested_device)
            device = torch.device(device_str)
            self.model.to(device)
            if self.model_name in ('Mitra', 'MitraV2'):
                try:
                    setattr(self.model, 'device_type', device_str)
                    setattr(self.model, '_tabtune_model_name', self.model_name)
                except Exception:
                    pass
            if isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, OrionMSPv15Classifier, TabICLv2Classifier)):
                self.model.device = device


        if (isinstance(self.model, ConTextTabClassifier) and self.tuning_strategy in ['finetune']) or \
           (isinstance(self.model, (TabFMClassifier, XRFMClassifier, ILTMClassifier, EXAONETabularClassifier)) and self.tuning_strategy in ['finetune', 'peft']):
            logger.info(f"[Pipeline] Preparing raw data for {self.model_name} fine-tuning")
            if not isinstance(X_fit, pd.DataFrame):
                X_to_tune = pd.DataFrame(X_fit)
            else:
                X_to_tune = X_fit.copy()
            if not isinstance(y_fit, pd.Series):
                y_to_tune = pd.Series(y_fit)
            else:
                y_to_tune = y_fit.copy()
        else:
            logger.info("[Pipeline] Transforming data for model tuning...")
            processed_data = self.processor.transform(X_fit, y_fit)
            if isinstance(processed_data, tuple):
                self.X_train_processed_, self.y_train_processed_ = processed_data
            else:
                self.X_train_processed_ = processed_data
                if hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_') and self.processor.custom_preprocessor_.label_encoder_ is not None:
                    self.y_train_processed_ = self.processor.custom_preprocessor_.label_encoder_.transform(y_fit)
                else:
                    self.y_train_processed_ = y_fit 
                    
            if self.task_type == 'regression':
                if hasattr(self.processor, 'regression_processor_') and self.processor.regression_processor_:
                    self.y_train_processed_ = self.processor.regression_processor_.transform(y_fit)
                else:
                    self.y_train_processed_ = y_fit

            X_to_tune, y_to_tune = self.X_train_processed_, self.y_train_processed_


        logger.info("[Pipeline] Handing off to Tuning Manager")

        if self.tuning_strategy == "peft":
            logger.info("[Pipeline] PEFT MODE: Attempting Parameter-Efficient Fine-Tuning")
            logger.info("[Pipeline] NOTE: PEFT may have compatibility limitations with tabular models")
            logger.info("[Pipeline] FALLBACK: Base fine-tuning will be used if PEFT fails")
            
        self.model = self.tuner.tune(
            self.model, 
            X_to_tune, 
            y_to_tune, 
            strategy=self.tuning_strategy, 
            params=self.tuning_params, 
            processor=self.processor
        )

        if isinstance(self.model, TabDPTClassifier) and self.tuning_strategy in ['finetune', 'peft']:
            logger.info("[Pipeline] Finalizing TabDPT setup after fine-tuning")
            self.model.num_classes = len(np.unique(y_to_tune))
            self.model.fit(X_to_tune, y_to_tune)

        self._is_fitted = True
        logger.debug("[Pipeline] Fit process complete")
        if self.tuning_strategy == "peft":
            logger.info("[Pipeline] PEFT STATUS SUMMARY")
            logger.info("[Pipeline] LoRA adapters were applied to the model")
            logger.warning("[Pipeline] Note: PEFT compatibility with tabular models is experimental")
            logger.info("[Pipeline] If you encounter issues, try inference strategy for full compatibility")
            logger.info("[Pipeline] See documentation for more details on PEFT limitations")
        return self

    @logged_operation()
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict labels (classification) or values (regression).

        Args:
            X: Features to predict on.

        Returns:
            Predictions of shape ``(n_samples,)``, in the original label space
            for classification.

        Raises:
            RuntimeError: If called before :meth:`fit`.

        """
        if self.task_type == 'classification' and getattr(self, '_context_prior_state_', None):
            proba = self.predict_proba(X)
            state = self._active_context_prior(proba.shape[1])
            if state is not None:
                if self.context_decision == 'balanced':
                    prior = state['pool'] if self.context_prior_correction else state['context']
                    idx = balanced_decision(proba, prior)
                else:
                    idx = np.argmax(proba, axis=1)
                return state['classes'][idx]
        return self.cache.get_or_compute(
            self._cache_scope(), X, "predict", lambda: self._predict_uncached(X)
        )

    @logged_operation()
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Features to predict on.

        Returns:
            Array of shape ``(n_samples, n_classes)`` with columns ordered to
            match :attr:`classes_`.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            NotImplementedError: For regression pipelines.

        """
        proba = self.cache.get_or_compute(
            self._cache_scope(), X, "predict_proba", lambda: self._predict_proba_uncached(X)
        )
        if getattr(self, 'context_prior_correction', False) and getattr(
                self, '_context_prior_state_', None):
            state = self._active_context_prior(np.asarray(proba).shape[1])
            if state is not None:
                proba = prior_correct(proba, source=state['context'], target=state['pool'])
        return proba

    def uncertainty_report(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        *,
        X_cal: Optional[pd.DataFrame] = None,
        y_cal: Optional[pd.Series] = None,
        alpha: float = 0.1,
        n_bins: int = 15,
        method: str = 'lac',
        extended: bool = False,
    ) -> Dict[str, float]:
        """Summarise this pipeline's uncertainty behaviour in one dict.

        The one-line entry point to :mod:`tabtune.uncertainty`. Constructing
        the wrappers by hand stays available and is what you want to keep a
        calibrated :class:`~tabtune.uncertainty.ConformalClassifier` around for
        reuse; this covers the report-once case.

        For classification the calibration block (``ece``, ``mce``, ``brier``)
        is always computed, and it agrees with :meth:`evaluate` by construction
        because both reuse :func:`tabtune.evaluation.metrics.calibration_metrics`.
        When a calibration split is also given, a conformal predictor is fitted
        on it and evaluated on the test split, adding ``coverage``,
        ``avg_set_size``, ``sscs`` (size-stratified coverage - the honest
        conditional-coverage diagnostic) and ``alpha``. For regression the
        calibration split is required and the report contains ``coverage``,
        ``avg_width`` and ``alpha`` instead.

        Args:
            X_test: Held-out test features the report is computed on.
            y_test: Test labels/targets.
            X_cal: Optional calibration features. Must be disjoint from both
                the training and test data, or the conformal guarantee is void.
            y_cal: Optional calibration labels/targets.
            alpha: Target miscoverage for the conformal block; ``alpha=0.1``
                asks for 90% coverage.
            n_bins: Confidence buckets for ECE/MCE.
            method: Conformal score for classification: ``'lac'`` (smallest
                sets) or ``'aps'`` (adaptive sets).
            extended: Also report the extra metrics of
                :func:`tabtune.uncertainty.uncertainty_report` (``log_loss``,
                calibration/refinement split, ``smooth_ece``, ``classwise_ece``,
                ``aurc``/``augrc``; for regression ``interval_score``, ``pit_ks``,
                ``quantile_score``). Off by default; the default report is
                unchanged.

        Returns:
            Metric mapping as described above.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If only one of ``X_cal``/``y_cal`` is given, or for a
                regression pipeline without a calibration split.

        Example:
            >>> pipe = TabularPipeline("TabICLv2").fit(X_train, y_train)
            >>> pipe.uncertainty_report(X_test, y_test,
            ...                         X_cal=X_cal, y_cal=y_cal)
            {'ece': 0.061, 'mce': 0.19, 'brier': 0.31,
             'coverage': 0.905, 'avg_set_size': 1.4, 'sscs': 0.77, 'alpha': 0.1}

        """
        if not self._is_fitted:
            raise RuntimeError(
                "You must call fit() on the pipeline before uncertainty_report()."
            )

        from tabtune import uncertainty as _uq

        return _uq.uncertainty_report(
            self,
            X_test,
            y_test,
            X_cal=X_cal,
            y_cal=y_cal,
            alpha=alpha,
            n_bins=n_bins,
            method=method,
            extended=extended,
        )

    def _predict_uncached(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling predict().")
        
        logger.debug("[Pipeline] Starting prediction")

        if self.task_type == 'regression':
            if isinstance(self.model, (ConTextTabRegressorWrapper, LimixRegressorWrapper, TabICLv2Regressor, TabFMRegressorWrapper, XRFMRegressorWrapper, ILTMRegressorWrapper, EXAONETabularRegressorWrapper)):
                predictions = self.model.predict(X)
                return predictions
            else:
                X_processed = self.processor.transform(X)
                return self.model.predict(X_processed)
                
            raise ValueError(f"Unsupported regression model: {self.model_name}")

        if hasattr(self.model, 'model') and isinstance(self.model.model, torch.nn.Module):
            self.model.model.eval()
        elif hasattr(self.model, 'model_') and isinstance(self.model.model_, torch.nn.Module):
            self.model.model_.eval()

        if isinstance(self.model, (TabPFNClassifier, TabPFNv26Classifier, TabPFNv3Classifier, TabPFNv35Classifier, TabPFNv35FastClassifier)):
            if self.tuning_strategy in ['finetune', 'peft']:
                logger.debug("[Pipeline] Setting TabPFN inference context (without refitting weights)...")
                saved_weights = self.model.model_.state_dict()
                self.model.model_.load_state_dict(saved_weights)
                self.model.fit(self.X_train_processed_, self.y_train_processed_)
                logger.debug("[Pipeline] Restored fine-tuned weights after context setup")
        
            X_processed = self.processor.transform(X)
            return self.model.predict(X_processed)
        

        if isinstance(self.model, TabDPTClassifier):
            X_processed = self.processor.transform(X)
            predictions_raw = self.model.predict(X_processed)
            predictions = self.processor.custom_preprocessor_.label_encoder_.inverse_transform(predictions_raw)
            return predictions
            

        if isinstance(self.model, (CausiloTabTuneClassifier, TabLDMTabTuneClassifier, LimiXV2Classifier, KumoTabularClassifier, TabAbaxTabTuneClassifier, InprioraTabTuneClassifier, PredictLMTabTuneClassifier, Causilo15TabTuneClassifier, LightPFNTabTuneClassifier, FirePFNTabTuneClassifier)):
            logger.debug(f"[Pipeline] Using model's native in-context prediction for {type(self.model).__name__}")
            X_processed = self.processor.transform(X)
            predictions = self.model.predict(X_processed)
            label_encoder = getattr(self.processor.custom_preprocessor_, 'label_encoder_', None)
            if getattr(label_encoder, 'classes_', None) is not None:
                predictions = label_encoder.inverse_transform(
                    np.asarray(predictions).ravel().astype(int)
                )
            return predictions

        if isinstance(self.model, (ConTextTabClassifier, TabFMClassifier, XRFMClassifier, ILTMClassifier, EXAONETabularClassifier)):
            logger.debug(f"[Pipeline] Using model's native in-context prediction for {type(self.model).__name__}")
            predictions = self.model.predict(X)

        elif isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, LimixClassifier, OrionMSPv15Classifier, TabICLv2Classifier)):
            logger.debug(f"[Pipeline] Using model's native in-context prediction for {type(self.model).__name__}")
            X_processed = self.processor.transform(X)

            if self.tuning_strategy == 'inference':
                predictions = self.model.predict(X)
            else:
                label_encoder = self.processor.custom_preprocessor_.label_encoder_
                known_class = label_encoder.classes_[0]
                y_dummy = pd.Series([known_class] * len(X))
                X_query, _ = self.processor.transform(X, y_dummy)
                if not isinstance(X_query, pd.DataFrame):
                    cols = None
                    if hasattr(self.processor, "feature_names_") and self.processor.feature_names_ is not None:
                        cols = list(self.processor.feature_names_)
                    elif hasattr(X, "columns"):
                        cols = list(X.columns)
                    if cols is not None and hasattr(X_query, "shape") and X_query.shape[1] != len(cols):
                        cols = None
                    X_query = pd.DataFrame(X_query, columns=cols)
                predictions = self.model.predict(X_query)
            
            if self.tuning_strategy in ['finetune', 'peft'] and hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
                predictions = self.processor.custom_preprocessor_.label_encoder_.inverse_transform(predictions)

        
        elif self.model_name in ('Mitra', 'MitraV2'):
            logger.debug("[Pipeline] Using in-context prediction for %s (Tab2D)", self.model_name)
            label_encoder = self.processor.custom_preprocessor_.label_encoder_
            known_class = label_encoder.classes_[0]
            y_dummy = pd.Series([known_class] * len(X))

            X_query, _ = self.processor.transform(X, y_dummy)
            
            X_support, y_support = self.X_train_processed_, self.y_train_processed_
 
            try:
                device = next(self.model.parameters()).device
            except (StopIteration, AttributeError):
                device = torch_device(resolve_device(
                    self.tuning_params.get('device', self.model_params.get('device'))))
            device_str = str(device)

            X_support_t = torch.tensor(X_support, dtype=torch.float32).unsqueeze(0).to(device)
            y_support_t = torch.tensor(y_support, dtype=torch.long).unsqueeze(0).to(device)
            X_query_t = torch.tensor(X_query, dtype=torch.float32).unsqueeze(0).to(device)
            
            b, f = X_support_t.shape[0], X_support_t.shape[2]
            padding_features = torch.zeros(b, f, dtype=torch.bool, device=device)
            padding_obs_support = torch.zeros_like(y_support_t, dtype=torch.bool, device=device)
            padding_obs_query = torch.zeros(b, X_query_t.shape[1], dtype=torch.bool, device=device)
            
            self.model.eval()
            with torch.no_grad():
                logits = self.model(
                    x_support=X_support_t, y_support=y_support_t, x_query=X_query_t,
                    padding_features=padding_features, padding_obs_support=padding_obs_support,
                    padding_obs_query__=padding_obs_query
                )

            logits = self._trim_mitra_logits(logits)
            predictions_raw = logits.squeeze(0).cpu().numpy().argmax(axis=-1)
            predictions = self.processor.custom_preprocessor_.label_encoder_.inverse_transform(predictions_raw)
            
        else: 
            logger.debug("[Pipeline] Applying learned transformations to new data")
            X_processed = self.processor.transform(X)
            logger.debug("[Pipeline] Getting predictions from the model")
            predictions = self.model.predict(X_processed)
        return predictions


    def _trim_mitra_logits(self, logits):
        """Trim Mitra's fixed-width classification head to this task's classes.

        The released ``autogluon/mitra-classifier`` checkpoint ships a classification
        head whose width comes from the checkpoint config, not from your dataset. A
        binary task therefore gets a logit vector wider than 2. Everything downstream
        (argmax, softmax, ``label_encoder_.inverse_transform``) assumes exactly one
        column per known class, so the extra columns have to go before, not after,
        those operations.

        Returns the logits unchanged when the head already matches, when the class
        count is unknown, or when the head is somehow narrower than the task needs
        (which would be a checkpoint/task mismatch worth surfacing elsewhere).
        """
        n_classes = getattr(self, '_mitra_n_classes', None)
        if n_classes is None:
            try:
                n_classes = len(self.processor.custom_preprocessor_.label_encoder_.classes_)
            except Exception:
                return logits
        try:
            head_width = logits.shape[-1]
        except Exception:
            return logits
        if head_width <= n_classes:
            return logits
        logger.debug(
            "[Pipeline] Trimming Mitra head from %s to %s classes", head_width, n_classes
        )
        return logits[..., :n_classes]

    def predict_quantiles(self, X: pd.DataFrame, quantiles: list[float] = None) -> dict:
        """Predict quantiles for regression tasks.

        Supported by the models whose regression head outputs a predictive
        distribution: the TabPFN family (v2, v2.6, v3, v3.5, v3.5-fast; the
        quantiles of TabPFN's bar distribution), TabICLv2 (its quantile
        head), TabDPT (its bar distribution), and Nori, LightPFN, Causilo and
        Causilo15 (their 999-level quantile heads). Other models raise ``NotImplementedError``; wrap them in
        :class:`~tabtune.uncertainty.ConformalRegressor` for intervals.

        Args:
            X: Input data for prediction.
            quantiles: Quantile levels in ``[0, 1]``
                (default ``[0.1, 0.2, ..., 0.9]``).

        Returns:
            dict: quantile level -> prediction array of shape ``(n_samples,)``,
            e.g. ``{0.1: array([...]), 0.5: array([...]), ...}``.

        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling predict_quantiles().")

        if self.task_type != 'regression':
            raise ValueError("predict_quantiles() is only available for regression tasks.")

        if quantiles is None:
            quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        quantiles = [float(q) for q in quantiles]

        # Validate quantiles
        if not all(0 <= q <= 1 for q in quantiles):
            raise ValueError("All quantiles must be between 0 and 1.")

        logger.info(f"[Pipeline] Starting quantile prediction for quantiles: {quantiles}")

        tabpfn_family = (
            TabPFNRegressorWrapper,
            TabPFNv26RegressorWrapper,
            TabPFNv3RegressorWrapper,
            TabPFNv35RegressorWrapper, 
        ) + _native_tabpfn_regressor_types()  
        if isinstance(self.model, tabpfn_family):
            X_processed = self.processor.transform(X)
            predictions = self.model.predict(X_processed, output_type="quantiles", quantiles=quantiles)
            result = {q: np.asarray(pred) for q, pred in zip(quantiles, predictions)}
        elif isinstance(self.model, TabDPTRegressorWrapper):
            # TabDPT v1.3 predicts a bar distribution; quantiles are read off its CDF.
            predictions = self.model.predict(self.processor.transform(X), output_type="quantiles", quantiles=quantiles)
            result = {q: np.asarray(pred) for q, pred in zip(quantiles, predictions)}
        elif isinstance(self.model, TabICLv2Regressor):
            predictions = np.asarray(self.model.predict(X, output_type="quantiles", alphas=quantiles))
            predictions = predictions.reshape(len(X), len(quantiles))
            result = {q: predictions[:, j] for j, q in enumerate(quantiles)}
        elif isinstance(self.model, NoriRegressorWrapper):
            # Interpolated from Nori's native 999-level quantile bank; levels must lie in (0, 1).
            predictions = self.model.predict_quantiles(self.processor.transform(X), quantiles=quantiles)
            result = {q: predictions[:, j] for j, q in enumerate(quantiles)}
        elif isinstance(self.model, LightPFNRegressorWrapper):
            # Interpolated from LightPFN's native 999-level quantile head.
            predictions = np.asarray(self.model.predict_quantiles(self.processor.transform(X), quantiles=quantiles))
            result = {q: predictions[:, j] for j, q in enumerate(quantiles)}
        elif isinstance(self.model, (CausiloRegressorWrapper, Causilo15RegressorWrapper)):
            # Causilo 1.0 / 1.5 regressors predict 999 native quantiles; levels must lie in (0, 1).
            predictions = np.asarray(self.model.predict(self.processor.transform(X), output_type="quantiles",
                                                        quantiles=quantiles))
            result = {q: predictions[:, j] for j, q in enumerate(quantiles)}
        else:
            raise NotImplementedError(
                f"Quantile prediction is not yet supported for {self.model_name}. "
                "Supported: TabPFN (v2, v2.6, v3, v3.5, v3.5-fast), TabICLv2, TabDPT, Nori, LightPFN, "
                "Causilo and Causilo15; use "
                "tabtune.uncertainty.ConformalRegressor for intervals with other models."
            )
        logger.info("[Pipeline] Quantile prediction complete")
        return result

    def predict_intervals(self, X: pd.DataFrame, confidence: float = 0.95) -> dict:
        """
        Predict confidence intervals for regression tasks.

        Currently only supported for TabPFN regression models, whose intervals
        are model-native quantiles and carry no finite-sample coverage
        guarantee. For any other regressor - or for guaranteed marginal
        coverage on TabPFN itself - wrap the fitted pipeline in
        :class:`tabtune.uncertainty.ConformalRegressor`, which needs only
        ``predict`` and a held-out calibration split.
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling predict_intervals().")
        
        if self.task_type != 'regression':
            raise ValueError("predict_intervals() is only available for regression tasks.")
        
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1.")
        
        logger.info(f"[Pipeline] Starting interval prediction with {confidence*100:.1f}% confidence")
        
        alpha = 1 - confidence
        lower_quantile = alpha / 2
        upper_quantile = 1 - alpha / 2
        
        if isinstance(self.model, (TabPFNRegressorWrapper, TabDPTRegressorWrapper)):
            mean_pred = self.predict(X)
            quantiles = [lower_quantile, upper_quantile]
            # Same features the model was fitted on (and that predict() uses).
            X_processed = self.processor.transform(X)
            quantile_preds = self.model.predict(X_processed, output_type="quantiles", quantiles=quantiles)
            lower = quantile_preds[0]
            upper = quantile_preds[1]
            
            result = {
                'mean': mean_pred,
                'lower': lower,
                'upper': upper,
                'confidence': confidence
            }
            
            logger.info("[Pipeline] Interval prediction complete")
            return result
        else:
            raise NotImplementedError(
                f"Prediction intervals are not yet supported for {self.model_name}. "
                "Currently only TabPFN supports prediction intervals."
            )

    def _predict_proba_uncached(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts class probabilities for the input data.
        Required for calculating AUC score.
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling predict_proba().")
        
        logger.info("[Pipeline] Starting probability prediction")

        if hasattr(self.model, 'model') and isinstance(self.model.model, torch.nn.Module):
            self.model.model.eval()
        elif hasattr(self.model, 'model_') and isinstance(self.model.model_, torch.nn.Module):
            self.model.model_.eval()

        if isinstance(self.model, TabDPTClassifier):
            logger.debug("[Pipeline] Using TabDPT's internal predict_proba")
            X_processed = self.processor.transform(X)
            return self.model.ensemble_predict_proba(X_processed)

        elif isinstance(self.model, (TabPFNClassifier, TabPFNv26Classifier, TabPFNv3Classifier, TabPFNv35Classifier, TabPFNv35FastClassifier)):
            if self.tuning_strategy in ['finetune', 'peft']:
                logger.debug("[Pipeline] Setting TabPFN inference context for proba...")
                self.model.fit(self.X_train_processed_, self.y_train_processed_)
            
            X_processed = self.processor.transform(X)
            return self.model.predict_proba(X_processed)

        elif isinstance(self.model, _native_tabpfn_classifier_types()):
            logger.debug(f"[Pipeline] Using {type(self.model).__name__}.predict_proba after native fine-tuning")
            return self.model.predict_proba(self.processor.transform(X))
            
        
        if isinstance(self.model, (CausiloTabTuneClassifier, TabLDMTabTuneClassifier, LimiXV2Classifier, KumoTabularClassifier, TabAbaxTabTuneClassifier, InprioraTabTuneClassifier, PredictLMTabTuneClassifier, Causilo15TabTuneClassifier, LightPFNTabTuneClassifier, FirePFNTabTuneClassifier)):
            logger.debug(f"[Pipeline] Using model's native predict_proba for {type(self.model).__name__}")
            return self.model.predict_proba(self.processor.transform(X))

        if isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, ConTextTabClassifier, LimixClassifier, OrionMSPv15Classifier, TabICLv2Classifier, TabFMClassifier, XRFMClassifier, ILTMClassifier, EXAONETabularClassifier)):
            logger.debug("[Pipeline] Using model's native predict_proba method")

            X_processed = self.processor.transform(X)
            if isinstance(self.model, (ConTextTabClassifier, TabFMClassifier, XRFMClassifier, ILTMClassifier, EXAONETabularClassifier)):
                 
                 return self.model.predict_proba(X)

            if isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, LimixClassifier, OrionMSPv15Classifier, TabICLv2Classifier)):
                if self.tuning_strategy == 'inference':
                    return self.model.predict_proba(X)
                else:
                    label_encoder = self.processor.custom_preprocessor_.label_encoder_
                    known_class = label_encoder.classes_[0]
                    y_dummy = pd.Series([known_class] * len(X))
                    
                    X_query, _ = self.processor.transform(X, y_dummy)
                    if not isinstance(X_query, pd.DataFrame):
                        cols = None
                        if hasattr(self.processor, "feature_names_") and self.processor.feature_names_ is not None:
                            cols = list(self.processor.feature_names_)
                        elif hasattr(X, "columns"):
                            cols = list(X.columns)
                        if cols is not None and hasattr(X_query, "shape") and X_query.shape[1] != len(cols):
                            cols = None
                        X_query = pd.DataFrame(X_query, columns=cols)
                    return self.model.predict_proba(X_query)
           
            return self.model.predict_proba(X_processed)

        label_encoder = self.processor.custom_preprocessor_.label_encoder_
        known_class = label_encoder.classes_[0]
        y_dummy = pd.Series([known_class] * len(X))
        X_query, _ = self.processor.transform(X, y_dummy)
        X_support = self.X_train_processed_
        y_support = self.y_train_processed_
        
        device = next(self.model.parameters()).device

        X_support_t = torch.tensor(X_support, dtype=torch.float32).unsqueeze(0).to(device)
        y_support_t = torch.tensor(y_support, dtype=torch.long).unsqueeze(0).to(device)
        X_query_t = torch.tensor(X_query, dtype=torch.float32).unsqueeze(0).to(device)

        self.model.eval()
        with torch.no_grad():
            if isinstance(self.model, Tab2D):
                logger.debug("[Pipeline] Generating probabilities for Mitra (Tab2D)")
                b, f = X_support_t.shape[0], X_support_t.shape[2]
                padding_features = torch.zeros(b, f, dtype=torch.bool, device=device)
                padding_obs_support = torch.zeros_like(y_support_t, dtype=torch.bool, device=device)
                padding_obs_query = torch.zeros(b, X_query_t.shape[1], dtype=torch.bool, device=device)
                logits = self.model(
                    x_support=X_support_t, y_support=y_support_t, x_query=X_query_t,
                    padding_features=padding_features, padding_obs_support=padding_obs_support,
                    padding_obs_query__=padding_obs_query
                )
                logits = self._trim_mitra_logits(logits)
                probabilities = torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy()
            else:
                 if self.model_name in ('Mitra', 'MitraV2'):
                    raise NotImplementedError(
                        f"predict_proba is not implemented for {self.model_name} (Tab2D)"
                    )
        
        logger.info("[Pipeline] Probability prediction complete")
        return probabilities

    
    def _get_model_class_labels(self):
        """Recover the class order that ``predict_proba`` columns follow.

        Returns:
            The class labels in column order, or ``None`` when they cannot be
            determined.
        """
        if hasattr(self.model, "classes_"):
            return list(self.model.classes_)
        if hasattr(self.model, "y_encoder_") and hasattr(self.model.y_encoder_, "classes_"):
            return list(self.model.y_encoder_.classes_)
        custom = getattr(self.processor, "custom_preprocessor_", None)
        encoder = getattr(custom, "label_encoder_", None) if custom is not None else None
        if encoder is not None and hasattr(encoder, "classes_"):
            return list(encoder.classes_)
        return None

    def _align_proba_to_encoder(self, probabilities, label_encoder):
        """
        Ensure the columns of `probabilities` line up with label_encoder.classes_.
        Returns a 2D array with shape (n_samples, K) where K==len(label_encoder.classes_).
        If the model returns only the positive-class column for binary, we upcast it
        to two columns [P(class0), P(class1)] assuming classes_ are [0,1] after encoding.
        """
        import numpy as np

        if probabilities is None:
            logger.warning("[Pipeline] Probabilities are None in _align_proba_to_encoder")
            return None
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(-1, 1)
        
        if probabilities.size == 0:
            logger.warning("[Pipeline] Empty probabilities array in _align_proba_to_encoder")
            return None

        encoder_classes = list(label_encoder.classes_)
        K = len(encoder_classes)

        if K == 2:
            if probabilities.shape[1] == 1:
                p_pos = probabilities[:, 0]
                if np.any(p_pos < 0) or np.any(p_pos > 1):
                    logger.warning(f"[Pipeline] Single-column probabilities outside [0,1] range (min: {p_pos.min():.6f}, max: {p_pos.max():.6f})")
                p_neg = 1.0 - p_pos
                return np.column_stack([p_neg, p_pos])
            elif probabilities.shape[1] == 2:
                if np.any(probabilities < 0) or np.any(probabilities > 1):
                    logger.warning(f"[Pipeline] Two-column probabilities outside [0,1] range (min: {probabilities.min():.6f}, max: {probabilities.max():.6f})")
                return probabilities
            else:
                logger.warning(f"[Pipeline] Unexpected number of probability columns ({probabilities.shape[1]}) for binary classification")
                return None

        model_labels = self._get_model_class_labels()
        if not model_labels or probabilities.shape[1] == K and set(model_labels) == set(encoder_classes):
            if probabilities.shape[1] == K:
                if np.any(probabilities < 0) or np.any(probabilities > 1):
                    logger.warning(f"[Pipeline] Multiclass probabilities outside [0,1] range (min: {probabilities.min():.6f}, max: {probabilities.max():.6f})")
                return probabilities
            else:
                logger.warning(f"[Pipeline] Shape mismatch: expected {K} columns, got {probabilities.shape[1]}")
                return None

        aligned = np.zeros((probabilities.shape[0], K), dtype=float)

        try:
            model_to_encoder_idx = {
                lbl: int(label_encoder.transform([lbl])[0]) for lbl in model_labels
            }
        except Exception:
            model_to_encoder_idx = {}
            for j, lbl in enumerate(model_labels):
                try:
                    enc_idx = int(lbl)
                except Exception:
                    enc_idx = j
                model_to_encoder_idx[lbl] = enc_idx

        for j_model, lbl in enumerate(model_labels):
            if j_model >= probabilities.shape[1]:
                break
            enc_j = model_to_encoder_idx.get(lbl, None)
            if enc_j is not None and 0 <= enc_j < K:
                aligned[:, enc_j] = probabilities[:, j_model]

        if np.any(aligned < 0) or np.any(aligned > 1):
            logger.warning(f"[Pipeline] Aligned probabilities outside [0,1] range (min: {aligned.min():.6f}, max: {aligned.max():.6f})")
        
        zero_rows = np.all(aligned == 0, axis=1)
        if np.any(zero_rows):
            logger.warning(f"[Pipeline] {np.sum(zero_rows)} samples have all-zero probabilities (missing class predictions)")

        return aligned


    @logged_operation()
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series, output_format: str = 'rich'):
        """
        Makes predictions on the test set and prints a report with
        Accuracy, F1 Score, and ROC AUC Score.
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before evaluating.")
        
        if output_format not in ("rich", "json", None):
            raise ValueError("output_format must be 'rich', 'json', or None")
        
        predictions = self.predict(X_test)
        
        if self.task_type == 'classification':
            probabilities = self.predict_proba(X_test)
            
            y_test_encoded = None
            if hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
                y_test_encoded = self.processor.custom_preprocessor_.label_encoder_.transform(y_test)
            elif isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, OrionMSPv15Classifier, TabICLv2Classifier)):
                y_test_encoded = self.model.y_encoder_.transform(y_test)
            elif isinstance(self.model, (TabPFNClassifier, TabPFNv26Classifier, TabPFNv3Classifier, TabPFNv35Classifier, TabPFNv35FastClassifier)):
                le = LabelEncoder()
                le.classes_ = self.model.classes_
                y_test_encoded = le.transform(y_test)
            elif isinstance(self.model, ConTextTabClassifier):
                if hasattr(self.processor, 'label_encoder_'):
                    if y_test.dtype == object or y_test.dtype.kind in {'U','S'}:
                        y_test = self.processor.label_encoder_.transform(y_test)
            elif hasattr(self.processor, 'label_encoder_') and self.processor.label_encoder_ is not None:
                y_test_encoded = self.processor.label_encoder_.transform(y_test)

            if y_test_encoded is None:
                 raise RuntimeError("Could not find a fitted label encoder to evaluate metrics.")

            accuracy = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average='weighted')
            mcc = matthews_corrcoef(y_test, predictions)
            precision = precision_score(y_test, predictions, average='weighted')
            recall = recall_score(y_test, predictions, average='weighted')
            
            unique_test = np.unique(y_test_encoded)
            if len(unique_test) < 2:
                auc = float("nan")
            else:
                if hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
                    le = self.processor.custom_preprocessor_.label_encoder_
                elif isinstance(self.model, (TabICLClassifier, OrionBixClassifier, OrionMSPClassifier, OrionMSPv15Classifier)):
                    le = self.model.y_encoder_
                elif isinstance(self.model, (TabPFNClassifier, TabPFNv26Classifier, TabPFNv3Classifier, TabPFNv35Classifier, TabPFNv35FastClassifier)):
                    le = LabelEncoder(); le.classes_ = self.model.classes_
                elif hasattr(self.processor, 'label_encoder_') and self.processor.label_encoder_ is not None:
                    le = self.processor.label_encoder_
                else:
                    raise RuntimeError("Could not find a fitted label encoder to align probabilities.")

                probs_aligned = self._align_proba_to_encoder(probabilities, le)

                K = len(le.classes_)
                if K == 2:
                    auc = roc_auc_score(y_test_encoded, probs_aligned[:, 1])
                else:
                    auc = roc_auc_score(
                        y_test_encoded,
                        probs_aligned,
                        labels=list(range(K)),
                        multi_class="ovr",
                        average="weighted",
                    )

            results = {
                "accuracy": accuracy,
                "roc_auc_score": auc,
                "f1_score": f1,
                "precision": precision,
                "recall": recall,
                "mcc": mcc
            }

        elif self.task_type == 'regression':
             y_true = y_test
             y_pred = predictions
             results = self._calculate_regression_metrics(y_true, y_pred)

        if output_format == 'json':
            print(json.dumps(results, indent=4))
        elif output_format == 'rich':
            log_metrics(logger, results, title=f"{self.task_type.capitalize()} evaluation")
            if self.task_type == 'classification':
                report = classification_report(y_test, predictions, zero_division=0, output_dict=True)
                rows = [(label, values.get('precision'), values.get('recall'),
                         values.get('f1-score'), values.get('support'))
                        for label, values in report.items() if isinstance(values, dict)]
                log_table(logger, "Classification report", ["Class", "Precision", "Recall", "F1", "Support"], rows)

        return results

    def get_residuals(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """
        Calculate residuals (y_true - y_pred) for regression tasks.
        
        Args:
            X: Input features
            y: True target values
        
        Returns:
            numpy.ndarray: Array of residuals
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling get_residuals().")
        
        if self.task_type != 'regression':
            raise ValueError("get_residuals() is only available for regression tasks.")
        
        predictions = self.predict(X)
        residuals = np.array(y).flatten() - np.array(predictions).flatten()
        
        return residuals

    def analyze_residuals(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Analyze residuals for regression diagnostics.
        
        Args:
            X: Input features
            y: True target values
        
        Returns:
            dict: Dictionary containing residual statistics:
                 - 'mean': Mean of residuals
                 - 'median': Median of residuals
                 - 'std': Standard deviation of residuals
                 - 'min': Minimum residual
                 - 'max': Maximum residual
                 - 'skewness': Skewness of residual distribution
                 - 'kurtosis': Kurtosis of residual distribution
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling analyze_residuals().")
        
        if self.task_type != 'regression':
            raise ValueError("analyze_residuals() is only available for regression tasks.")
        
        residuals = self.get_residuals(X, y)
        
        
        results = {
            'mean': np.mean(residuals),
            'median': np.median(residuals),
            'std': np.std(residuals),
            'min': np.min(residuals),
            'max': np.max(residuals),
            'skewness': stats.skew(residuals),
            'kurtosis': stats.kurtosis(residuals)
        }

        if len(residuals) <= 5000:
            try:
                shapiro_stat, shapiro_p = stats.shapiro(residuals)
                results['normality_test'] = {
                    'test': 'shapiro-wilk',
                    'statistic': shapiro_stat,
                    'p_value': shapiro_p,
                    'is_normal': shapiro_p > 0.05
                }
            except Exception as e:
                logger.warning(f"[Pipeline] Could not perform Shapiro-Wilk test: {e}")
        else:
            try:
                k2_stat, k2_p = stats.normaltest(residuals)
                results['normality_test'] = {
                    'test': 'd_agostino',
                    'statistic': k2_stat,
                    'p_value': k2_p,
                    'is_normal': k2_p > 0.05
                }
            except Exception as e:
                logger.warning(f"[Pipeline] Could not perform D'Agostino test: {e}")
        
        return results

    def plot_residuals(
        self, X: pd.DataFrame, y: pd.Series, save_path: str | None = None
    ) -> object | None:
        """
        Create diagnostic plots for residuals.
        
        Args:
            X: Input features
            y: True target values
            save_path: Optional path to save the plot. If None, plot is displayed.
        
        Returns:
            The matplotlib figure, or ``None`` when matplotlib is unavailable.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plot_residuals(). "
                "Install it with: pip install matplotlib"
            )
        
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before calling plot_residuals().")
        
        if self.task_type != 'regression':
            raise ValueError("plot_residuals() is only available for regression tasks.")
        
        predictions = self.predict(X)
        residuals = np.array(y).flatten() - np.array(predictions).flatten()
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Residual Analysis Plots', fontsize=14)

        axes[0, 0].scatter(predictions, residuals, alpha=0.5)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Predicted')
        axes[0, 0].grid(True, alpha=0.3)

        stats.probplot(residuals, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot (Normality Check)')
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Residuals Distribution')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(residuals, alpha=0.5)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('Sample Index')
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title('Residuals vs Index')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"[Pipeline] Residual plots saved to {save_path}")
        else:
            plt.show()
        
        return fig

    def _calculate_regression_metrics(self, y_true, y_pred):
        """
        Helper method to calculate comprehensive regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted target values
            
        Returns:
            dict: Dictionary containing all regression metrics
        """

        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        results = {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2
        }
        

        medae = median_absolute_error(y_true, y_pred)
        results["medae"] = medae

        explained_variance = explained_variance_score(y_true, y_pred)
        results["explained_variance"] = explained_variance

        max_err = max_error(y_true, y_pred)
        results["max_error"] = max_err

        if np.any(y_true == 0):
            mape = None
            logger.debug("[Pipeline] MAPE not calculated: some true values are zero")
        else:
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        results["mape"] = mape
        

        if np.all(y_true > 0) and np.all(y_pred > 0):
            msle = mean_squared_log_error(y_true, y_pred)
            results["msle"] = msle
        else:
            msle = None
            logger.debug("[Pipeline] MSLE not calculated: some values are non-positive")
            results["msle"] = msle
        
        return results

    def save(self, file_path: str):
        if not self._is_fitted:
            raise RuntimeError("You can only save a pipeline after it has been fitted.")
        logger.info(f"[Pipeline] Saving pipeline to {file_path}")
        joblib.dump(self, file_path)
        logger.info("[Pipeline] Pipeline saved successfully")

    @classmethod
    def load(cls, file_path: str):
        logger.info(f"[Pipeline] Loading pipeline from {file_path}")
        pipeline = joblib.load(file_path)
        logger.info("[Pipeline] Pipeline loaded successfully")
        return pipeline

    def distill(self, X_train: pd.DataFrame, y_train: pd.Series, 
                student: str = "mlp", temperature: float = 3.0, alpha: float = 0.7,
                n_folds: int = 5, adaptive_temperature: bool = True,
                confidence_weighting: bool = True, student_params: dict = None,
                device: str = "cpu", **kwargs):
        """Distill this pipeline's knowledge into a lightweight student model."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before distillation. Call fit() first.")
        if self.task_type not in ("classification", "regression"):
            raise ValueError(f"Distillation supports classification and regression, got: {self.task_type}")

        from ..distillation import TabDistiller

        distiller = TabDistiller(
            teachers=[self],
            student=student,
            task_type=self.task_type,
            temperature=temperature,
            alpha=alpha,
            n_folds=n_folds,
            adaptive_temperature=adaptive_temperature,
            confidence_weighting=confidence_weighting,
            student_params=student_params or {},
            device=device,
            **kwargs,
        )
        distiller.fit(X_train, y_train)
        logger.info("[Pipeline] Distillation complete. Use the returned distiller for predictions.")
        return distiller

    def show_processing_summary(self):
        """
        Retrieves and logs the data processing summary from the DataProcessor.
        """
        logger.info("\n" + "="*60)
        summary = self.processor.get_processing_summary()
       
        summary_lines = summary.split('\n')
        
        for line in summary_lines:
            logger.info(line)



    def _calculate_calibration_errors(self, y_true, y_prob, n_bins=10):
        """Helper to calculate ECE and MCE."""
        confidences = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
        accuracies = (predictions == y_true)

        ece = 0.0
        mce = 0.0
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        for i in range(n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
            prop_in_bin = np.mean(in_bin)
            
            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(accuracies[in_bin])
                avg_confidence_in_bin = np.mean(confidences[in_bin])
                bin_abs_err = np.abs(accuracy_in_bin - avg_confidence_in_bin)
                
                ece += prop_in_bin * bin_abs_err
                mce = max(mce, bin_abs_err)
                
        return ece, mce

    @logged_operation()
    def evaluate_calibration(self, X_test: pd.DataFrame, y_test: pd.Series, n_bins: int = 15, output_format: str = 'rich'):
        """
        Calculates and provides a detailed report on model calibration metrics.
        This version supports both binary and multiclass classification.
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before evaluating calibration.")

        probabilities = self.predict_proba(X_test)

        le = None
        if hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
            le = self.processor.custom_preprocessor_.label_encoder_
        elif isinstance(self.model, (TabICLClassifier, OrionBixClassifier, OrionMSPClassifier, OrionMSPv15Classifier)):
           
            if hasattr(self.model, 'y_encoder_'):
                le = self.model.y_encoder_
            
            elif hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
                 le = self.processor.custom_preprocessor_.label_encoder_
        elif isinstance(self.model, (TabPFNClassifier, TabPFNv26Classifier, TabPFNv3Classifier, TabPFNv35Classifier, TabPFNv35FastClassifier)):
            if hasattr(self.model, 'classes_'):
                le = LabelEncoder()
                le.classes_ = self.model.classes_
        elif hasattr(self.processor, 'label_encoder_') and self.processor.label_encoder_ is not None:
            le = self.processor.label_encoder_
        
        if le is None:
             raise RuntimeError("Could not find a fitted label encoder to evaluate calibration.")

        
        y_test_encoded = le.transform(y_test)

        probs_aligned = self._align_proba_to_encoder(probabilities, le)
        if probs_aligned is None:
            logger.warning("[Pipeline] Probabilities are None, skipping Brier score calculation")
            brier_score = float('nan')
        else:

            if np.any(np.isnan(probs_aligned)) or np.any(np.isinf(probs_aligned)):
                logger.warning("[Pipeline] Probabilities contain NaN or infinite values, skipping Brier score calculation")
                brier_score = float('nan')
            else:
                prob_sums = np.sum(probs_aligned, axis=1)
                if not np.allclose(prob_sums, 1.0, rtol=1e-6):
                    logger.warning(f"[Pipeline] Probabilities don't sum to 1.0 (range: {prob_sums.min():.6f} to {prob_sums.max():.6f})")
                    logger.warning("[Pipeline] This may indicate model calibration issues")

                max_class_idx = len(le.classes_) - 1
                if np.any(y_test_encoded < 0) or np.any(y_test_encoded > max_class_idx):
                    logger.warning(f"[Pipeline] Invalid class indices in y_test_encoded (range: {y_test_encoded.min()} to {y_test_encoded.max()})")
                    logger.warning(f"[Pipeline] Expected range: 0 to {max_class_idx}")
                    brier_score = float('nan')
                else:
                    try:
                        brier_score = brier_score_loss(y_test_encoded, probs_aligned)
                    except Exception as e:
                        logger.error(f"[Pipeline] Error calculating Brier score: {e}")
                        brier_score = float('nan')

        if probs_aligned is None:
            logger.warning("[Pipeline] Probabilities are None, skipping ECE and MCE calculation")
            ece, mce = float('nan'), float('nan')
        else:
            ece, mce = self._calculate_calibration_errors(y_test_encoded, probs_aligned, n_bins=n_bins)

        results = {
            "brier_score_loss": brier_score,
            "expected_calibration_error": ece,
            "maximum_calibration_error": mce
        }

        if output_format == 'rich':
            logger.info("\n" + "="*80)
            logger.info("[Pipeline] Running Detailed Calibration Evaluation")
            logger.info("="*80)
            logger.info("[Pipeline] Calibration measures how well a model's predicted probabilities match the true likelihood of outcomes.")
            logger.info("[Pipeline] A well-calibrated model is trustworthy: if it predicts a 70% probability, it should be correct 70% of the time.\n")
            
            logger.info("[Pipeline] Brier Score Loss")
            logger.info("[Pipeline] Measures the mean squared difference between predicted probabilities and actual outcomes.")
            if np.isnan(brier_score):
                logger.info(f"[Pipeline] Your Score: NaN (calculation skipped due to validation issues)")
                logger.info("[Pipeline] Interpretation: Check warnings above for details on why Brier score could not be calculated.")
            else:
                logger.info(f"[Pipeline] Your Score: {brier_score:.4f}")
                logger.info("[Pipeline] Interpretation: Scores range from 0.0 to 1.0, where lower is better. A score near 0.0 indicates excellent calibration.")
                logger.info("[Pipeline] Note: For multiclass problems, this is the average Brier score across all classes.")
                logger.info("[Pipeline] Note: For imbalanced datasets, consider class-specific Brier scores for better insights.")
            logger.info("")

            logger.info("[Pipeline] Expected & Maximum Calibration Error (ECE / MCE)")
            logger.info("[Pipeline] These metrics group predictions into bins by confidence (e.g., 80-90%) and measure the gap between the average confidence and the actual accuracy in each bin.")
            
            if np.isnan(ece) or np.isnan(mce):
                logger.info(f"[Pipeline] Expected Calibration Error (ECE): NaN (calculation skipped due to validation issues)")
                logger.info(f"[Pipeline] Maximum Calibration Error (MCE): NaN (calculation skipped due to validation issues)")
                logger.info("[Pipeline] Interpretation: Check warnings above for details on why ECE/MCE could not be calculated.")
            else:
                logger.info(f"[Pipeline] Expected Calibration Error (ECE): {ece:.4f}")
                logger.info(f"[Pipeline] Interpretation: ECE represents the average gap between confidence and accuracy across all bins. Your score indicates the model's confidence is off by an average of {ece*100:.2f}%. An ECE below 0.05 (5%) is generally considered good.")

                logger.info(f"[Pipeline] Maximum Calibration Error (MCE): {mce:.4f}")
                logger.info("[Pipeline] Interpretation: MCE identifies the single worst-performing bin, representing the 'worst-case scenario' for your model's calibration. A high MCE reveals specific confidence ranges where the model is particularly unreliable.")
            logger.info("")
            logger.info("="*80)
            
        elif output_format == 'json':
            print(json.dumps(results, indent=4))
            
        else:
            logger.warning(f"[Pipeline] Unknown output_format: '{output_format}'. No console output printed.")

        return results

    def evaluate_interval_calibration(self, X_test: pd.DataFrame, y_test: pd.Series, 
                                     confidence: float = 0.95, n_bins: int = 10, 
                                     output_format: str = 'rich') -> dict:
        """
        Evaluate calibration of prediction intervals for regression tasks.
        
        Measures how well the prediction intervals match their nominal coverage.
        For example, a 95% confidence interval should contain the true value 95% of the time.
        
        Currently only supported for TabPFN regression models.
        
        Args:
            X_test: Test features
            y_test: True target values
            confidence: Confidence level used for intervals (default: 0.95)
            n_bins: Number of bins for reliability diagram
            output_format: 'rich' for detailed output, 'json' for JSON output
        
        Returns:
            Calibration metrics:
                 - 'coverage_probability': Actual coverage of intervals
                 - 'nominal_coverage': Nominal coverage (confidence level)
                 - 'coverage_error': Difference between actual and nominal coverage
                 - 'average_interval_width': Mean width of prediction intervals
                 - 'reliability_data': Binned coverage data for reliability diagram
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before evaluating interval calibration.")
        
        if self.task_type != 'regression':
            raise ValueError("evaluate_interval_calibration() is only available for regression tasks.")
        
       
        if not isinstance(self.model, TabPFNRegressorWrapper):
            raise NotImplementedError(
                f"Interval calibration is not yet supported for {self.model_name}. "
                "Currently only TabPFN supports prediction intervals."
            )
        
        logger.info(f"[Pipeline] Evaluating interval calibration for {confidence*100:.1f}% confidence intervals")

        intervals = self.predict_intervals(X_test, confidence=confidence)
        y_true = np.array(y_test).flatten()
        lower = intervals['lower']
        upper = intervals['upper']

        in_interval = (y_true >= lower) & (y_true <= upper)
        coverage_probability = np.mean(in_interval)
        coverage_error = abs(coverage_probability - confidence)
        interval_widths = upper - lower
        average_interval_width = np.mean(interval_widths)

        predictions = intervals['mean']
        reliability_data = []
        pred_min, pred_max = np.min(predictions), np.max(predictions)
        bin_edges = np.linspace(pred_min, pred_max, n_bins + 1)
        
        for i in range(n_bins):
            bin_mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i+1])
            if i == n_bins - 1:  
                bin_mask = (predictions >= bin_edges[i]) & (predictions <= bin_edges[i+1])
            
            if np.sum(bin_mask) > 0:
                bin_coverage = np.mean(in_interval[bin_mask])
                bin_count = np.sum(bin_mask)
                bin_avg_pred = np.mean(predictions[bin_mask])
                reliability_data.append({
                    'bin_index': i,
                    'bin_lower': bin_edges[i],
                    'bin_upper': bin_edges[i+1],
                    'bin_center': (bin_edges[i] + bin_edges[i+1]) / 2,
                    'coverage': bin_coverage,
                    'count': bin_count,
                    'avg_prediction': bin_avg_pred
                })
        
        results = {
            "coverage_probability": coverage_probability,
            "nominal_coverage": confidence,
            "coverage_error": coverage_error,
            "average_interval_width": average_interval_width,
            "reliability_data": reliability_data
        }
        
        if output_format == 'rich':
            logger.info("\n" + "="*80)
            logger.info("[Pipeline] Running Prediction Interval Calibration Evaluation")
            logger.info("="*80)
            logger.info("[Pipeline] Interval calibration measures how well prediction intervals match their nominal coverage.")
            logger.info(f"[Pipeline] For {confidence*100:.1f}% confidence intervals, we expect {confidence*100:.1f}% of true values to fall within the intervals.\n")
            
            logger.info(f"[Pipeline] Coverage Probability: {coverage_probability:.4f} ({coverage_probability*100:.2f}%)")
            logger.info(f"[Pipeline] Nominal Coverage: {confidence:.4f} ({confidence*100:.2f}%)")
            logger.info(f"[Pipeline] Coverage Error: {coverage_error:.4f} ({coverage_error*100:.2f}%)")
            logger.info("[Pipeline] Interpretation: Coverage error measures the difference between actual and expected coverage.")
            logger.info("[Pipeline] A well-calibrated model should have coverage error close to 0.\n")
            
            logger.info(f"[Pipeline] Average Interval Width: {average_interval_width:.4f}")
            logger.info("[Pipeline] Interpretation: Narrower intervals are more informative, but must maintain good coverage.\n")
            
            logger.info(f"[Pipeline] Reliability Diagram: {len(reliability_data)} bins")
            logger.info("[Pipeline] The reliability diagram shows coverage across different prediction ranges.")
            logger.info("="*80)
            
        elif output_format == 'json':
            json_results = {
                "coverage_probability": float(coverage_probability),
                "nominal_coverage": float(confidence),
                "coverage_error": float(coverage_error),
                "average_interval_width": float(average_interval_width),
                "reliability_data": [
                    {k: float(v) if isinstance(v, (np.integer, np.floating, np.float32, np.float64)) 
                      else int(v) if isinstance(v, (np.integer, np.int32, np.int64)) else v
                     for k, v in item.items()}
                    for item in reliability_data
                ]
            }
            print(json.dumps(json_results, indent=4))
        else:
            logger.warning(f"[Pipeline] Unknown output_format: '{output_format}'. No console output printed.")
        
        return results
        
    @logged_operation()
    def evaluate_fairness(self, X_test: pd.DataFrame, y_test: pd.Series, sensitive_features: pd.Series, output_format: str = 'rich'):
        """
        Calculates and provides a detailed report on group fairness metrics.
        Supports both classification and regression tasks.
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before evaluating fairness.")

        predictions = self.predict(X_test)
        
        if self.task_type == 'regression':
            # Regression fairness metrics
            y_true = np.array(y_test).flatten()
            y_pred = np.array(predictions).flatten()
            
            # Calculate group-wise statistics
            groups = sensitive_features.unique()
            group_stats = {}
            
            for group in groups:
                group_mask = sensitive_features == group
                group_y_true = y_true[group_mask]
                group_y_pred = y_pred[group_mask]
                
                if len(group_y_true) > 0:
                    group_stats[group] = {
                        'mean_prediction': np.mean(group_y_pred),
                        'mean_true': np.mean(group_y_true),
                        'mse': mean_squared_error(group_y_true, group_y_pred),
                        'mae': mean_absolute_error(group_y_true, group_y_pred),
                        'r2': r2_score(group_y_true, group_y_pred),
                        'mean_residual': np.mean(group_y_true - group_y_pred),
                        'count': len(group_y_true)
                    }

            if len(groups) >= 2:
                group_list = list(groups)
                
                mean_pred_diff = abs(group_stats[group_list[0]]['mean_prediction'] - 
                                    group_stats[group_list[1]]['mean_prediction'])
                
                
                residual_diff = abs(group_stats[group_list[0]]['mean_residual'] - 
                                   group_stats[group_list[1]]['mean_residual'])
                
               
                mse_diff = abs(group_stats[group_list[0]]['mse'] - 
                              group_stats[group_list[1]]['mse'])
                
                
                mae_diff = abs(group_stats[group_list[0]]['mae'] - 
                              group_stats[group_list[1]]['mae'])
            else:
                mean_pred_diff = residual_diff = mse_diff = mae_diff = 0.0
            
            results = {
                "mean_prediction_difference": mean_pred_diff,
                "residual_difference": residual_diff,
                "mse_difference": mse_diff,
                "mae_difference": mae_diff,
                "group_statistics": group_stats
            }
            
            if output_format == 'rich':
                logger.info("\n" + "="*80)
                logger.info("[Pipeline] Running Detailed Fairness Evaluation (Regression)")
                logger.info("="*80)
                logger.info(f"[Pipeline] Fairness is evaluated with respect to the '{sensitive_features.name}' attribute.")
                logger.info("[Pipeline] These metrics measure disparities in model behavior between different groups.\n")
                
                logger.info("[Pipeline] Mean Prediction Difference")
                logger.info("[Pipeline] Measures the difference in average predicted values between groups.")
                logger.info(f"[Pipeline] Your Score: {mean_pred_diff:.4f}")
                logger.info("[Pipeline] Interpretation: A value of 0 indicates groups receive the same average predictions. Large differences may indicate bias.\n")
                
                logger.info("[Pipeline] Residual Difference")
                logger.info("[Pipeline] Measures the difference in average residuals (errors) between groups.")
                logger.info(f"[Pipeline] Your Score: {residual_diff:.4f}")
                logger.info("[Pipeline] Interpretation: A value of 0 indicates groups have similar prediction errors. Large differences suggest unequal model performance.\n")
                
                logger.info("[Pipeline] MSE Difference")
                logger.info(f"[Pipeline] Measures the difference in Mean Squared Error between groups: {mse_diff:.4f}")
                logger.info("[Pipeline] Interpretation: Large differences indicate one group has significantly worse predictions.\n")
                
                logger.info("[Pipeline] MAE Difference")
                logger.info(f"[Pipeline] Measures the difference in Mean Absolute Error between groups: {mae_diff:.4f}")
                logger.info("[Pipeline] Interpretation: Large differences indicate one group has significantly worse predictions.\n")
                
                logger.info("[Pipeline] Group Statistics:")
                for group, stats in group_stats.items():
                    logger.info(f"[Pipeline]   Group '{group}':")
                    logger.info(f"[Pipeline]     Count: {stats['count']}")
                    logger.info(f"[Pipeline]     Mean Prediction: {stats['mean_prediction']:.4f}")
                    logger.info(f"[Pipeline]     Mean True Value: {stats['mean_true']:.4f}")
                    logger.info(f"[Pipeline]     MSE: {stats['mse']:.4f}")
                    logger.info(f"[Pipeline]     MAE: {stats['mae']:.4f}")
                    logger.info(f"[Pipeline]     R²: {stats['r2']:.4f}")
                logger.info("="*80)
                
            elif output_format == 'json':
                # Convert group_stats to JSON-serializable format
                json_results = {
                    "mean_prediction_difference": float(mean_pred_diff),
                    "residual_difference": float(residual_diff),
                    "mse_difference": float(mse_diff),
                    "mae_difference": float(mae_diff),
                    "group_statistics": {
                        str(k): {kk: float(vv) if isinstance(vv, (np.integer, np.floating, np.float32, np.float64)) 
                                else int(vv) if isinstance(vv, (np.integer, np.int32, np.int64)) else vv
                                for kk, vv in v.items()}
                        for k, v in group_stats.items()
                    }
                }
                print(json.dumps(json_results, indent=4))
            else:
                logger.warning(f"[Pipeline] Unknown output_format: '{output_format}'. No console output printed.")
            
        else:
            # Classification fairness metrics (existing code)
            y_test_encoded, predictions_encoded = self._get_encoded_labels(y_test, predictions)
            from fairlearn.metrics import (
                demographic_parity_difference,
                equal_opportunity_difference,
                equalized_odds_difference,
            )

            spd = demographic_parity_difference(
                y_true=y_test_encoded, y_pred=predictions_encoded, sensitive_features=sensitive_features
            )
            eod = equal_opportunity_difference(
                y_true=y_test_encoded, y_pred=predictions_encoded, sensitive_features=sensitive_features
            )
            aod = equalized_odds_difference(
                y_true=y_test_encoded, y_pred=predictions_encoded, sensitive_features=sensitive_features
            )
            
            results = {
                "statistical_parity_difference": spd,
                "equal_opportunity_difference": eod,
                "equalized_odds_difference": aod
            }

            if output_format == 'rich':
                logger.info("\n" + "="*80)
                logger.info("[Pipeline] Running Detailed Fairness Evaluation")
                logger.info("="*80)
                logger.info(f"[Pipeline] Fairness is evaluated with respect to the '{sensitive_features.name}' attribute.")
                logger.info("[Pipeline] These metrics measure disparities in model behavior between different groups. For these difference-based metrics, a value of 0 indicates perfect fairness.\n")

                logger.info("[Pipeline] Statistical Parity Difference (Selection Rate)")
                logger.info("[Pipeline] Measures the difference in the rate of positive predictions (e.g., 'Churn') between groups.")
                logger.info(f"[Pipeline] Your Score: {spd:.4f}")
                logger.info(f"[Pipeline] Interpretation: Your score means there is a {abs(spd*100):.2f}% difference in the selection rate between groups. Values close to 0 are ideal. Disparities above 10-20% are often considered significant.\n")

                logger.info("[Pipeline] Equal Opportunity Difference (True Positive Rate)")
                logger.info("[Pipeline] Measures the difference in the true positive rate—the rate at which the model correctly identifies positive outcomes—between groups.")
                logger.info(f"[Pipeline] Your Score: {eod:.4f}")
                logger.info(f"[Pipeline] Interpretation: For cases that are genuinely positive, your score means the model's ability to correctly identify them differs by {abs(eod*100):.2f}% between groups. High values indicate the model's benefits are not being applied equally.\n")
                
                logger.info("[Pipeline] Equalized Odds Difference (Overall Error Rate)")
                logger.info("[Pipeline] Measures the larger of the true positive rate difference and the false positive rate difference between groups.")
                logger.info(f"[Pipeline] Your Score: {aod:.4f}")
                logger.info(f"[Pipeline] Interpretation: This score represents the 'worst-case' error rate disparity. A score of {abs(aod*100):.2f}% indicates the largest gap in performance. If this value is close to the Equal Opportunity Difference, the main issue is with true positives.\n")
                logger.info("="*80)

            elif output_format == 'json':
                print(json.dumps(results, indent=4))
                
            else:
                logger.warning(f"[Pipeline] Unknown output_format: '{output_format}'. No console output printed.")
            
        return results

    def get_feature_importance(self, X: pd.DataFrame, y: pd.Series = None, 
                               method: str = 'permutation', n_repeats: int = 10,
                               random_state: int = None) -> dict:
        """
        Calculate feature importance for regression or classification models.
        
        Args:
            X: Input features (can be training or test data)
            y: Target values (optional, used for permutation importance)
            method: Method to use ('permutation' or 'shap')
                   - 'permutation': Permutation importance (model-agnostic, default)
                   - 'shap': SHAP values (if model supports it)
            n_repeats: Number of times to permute each feature (for permutation importance)
            random_state: Random state for reproducibility
        
        Returns:
            dict: Dictionary mapping feature names to importance scores
                 Features are sorted by importance (descending)
        """
        if not self._is_fitted:
            raise RuntimeError("You must call fit() on the pipeline before getting feature importance.")
        
        if method == 'shap':
            raise NotImplementedError(
                "method='shap' is not implemented for TabularPipeline. TabTune "
                "previously fell back to permutation importance here without "
                "telling you, which is why this now raises.\n"
                "  Use method='permutation' for a model-agnostic alternative, or "
                "compute SHAP yourself against the sklearn adapter:\n"
                "      import shap\n"
                "      explainer = shap.Explainer(pipeline.predict, X_background)\n"
                "  Progress: https://github.com/Lexsi-Labs/TabTune/issues"
            )

        if method == 'permutation':
            if y is None:
                # Use predictions as baseline
                y = self.predict(X)
            
            logger.info(f"[Pipeline] Calculating feature importance using permutation method ({n_repeats} repeats)")
            return self._calculate_permutation_importance_manual(X, y, n_repeats, random_state)
        
        else:
            raise ValueError(f"Unknown method: {method}. Supported methods: 'permutation', 'shap'")
    
    def _calculate_permutation_importance_manual(self, X: pd.DataFrame, y: pd.Series, 
                                                 n_repeats: int, random_state: int) -> dict:
        """
        Manual implementation of permutation importance (fallback).
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        # Get baseline score
        if self.task_type == 'regression':
            baseline_pred = self.predict(X)
            baseline_score = r2_score(y, baseline_pred)
        else:
            baseline_pred = self.predict(X)
            baseline_score = accuracy_score(y, baseline_pred)
        
        # Get feature names
        if hasattr(X, 'columns'):
            feature_names = list(X.columns)
        else:
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        importances = {}
        X_permuted = X.copy()
        
        for feature_name in feature_names:
            feature_importances = []
            
            for _ in range(n_repeats):
                X_permuted[feature_name] = np.random.permutation(X_permuted[feature_name].values)

                if self.task_type == 'regression':
                    permuted_pred = self.predict(X_permuted)
                    permuted_score = r2_score(y, permuted_pred)
                else:
                    permuted_pred = self.predict(X_permuted)
                    permuted_score = accuracy_score(y, permuted_pred)
                importance = baseline_score - permuted_score
                feature_importances.append(importance)
                X_permuted[feature_name] = X[feature_name]
            
            importances[feature_name] = np.mean(feature_importances)

        importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        
        return importances

    def _get_encoded_labels(self, y_true, y_pred):
        """Helper to consistently encode true and predicted labels."""
        y_true_encoded = None
        y_pred_encoded = None

        
        le = None
        if hasattr(self.processor, 'custom_preprocessor_') and hasattr(self.processor.custom_preprocessor_, 'label_encoder_'):
            le = self.processor.custom_preprocessor_.label_encoder_
        elif isinstance(self.model, (TabICLClassifier, OrionMSPClassifier, OrionBixClassifier, TabPFNClassifier, OrionMSPv15Classifier, TabICLv2Classifier)):
             
            le = LabelEncoder().fit(self.y_train_processed_ if self.y_train_processed_ is not None else y_true)
        elif isinstance(self.model, LimixClassifier) and hasattr(self.model, 'le_'):
             le = self.model.le_
        else:
            raise RuntimeError("Could not find a fitted label encoder to evaluate metrics.")

        y_true_encoded = le.transform(y_true)
        
        if y_pred is not None:
            y_pred_encoded = le.transform(y_pred)
            
        return y_true_encoded, y_pred_encoded

    @logged_operation()
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5, 
                      scoring: list = None, random_state: int = None) -> dict:
        """
        Perform cross-validation for regression or classification tasks.
        
        Args:
            X: Full dataset features
            y: Full dataset target values
            cv: Number of folds (default: 5)
            scoring: List of metrics to calculate. If None, uses default metrics:
                    - Regression: ['mse', 'mae', 'r2_score']
                    - Classification: ['accuracy', 'f1_score', 'roc_auc_score']
            random_state: Random state for reproducibility
        
        Returns:
            dict: Dictionary containing:
                 - 'mean_scores': Mean score for each metric across folds
                 - 'std_scores': Standard deviation for each metric across folds
                 - 'fold_scores': Per-fold scores for each metric
                 - 'fit_times': Time to fit each fold
                 - 'score_times': Time to score each fold
        """
        from sklearn.model_selection import KFold, StratifiedKFold
        
        if scoring is None:
            if self.task_type == 'regression':
                scoring = ['mse', 'mae', 'r2_score']
            else:
                scoring = ['accuracy', 'f1_score', 'roc_auc_score']
        
        
        if self.task_type == 'classification':
            kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        else:
            kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)

        fold_scores = {metric: [] for metric in scoring}
        fit_times = []
        score_times = []
        
        logger.info(f"[Pipeline] Starting {cv}-fold cross-validation")
        logger.info(f"[Pipeline] Metrics: {', '.join(scoring)}")
        
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y)):
            logger.info(f"[Pipeline] Fold {fold_idx + 1}/{cv}")
            
            X_train_fold = X.iloc[train_idx]
            X_test_fold = X.iloc[test_idx]
            y_train_fold = y.iloc[train_idx]
            y_test_fold = y.iloc[test_idx]

            fold_pipeline = TabularPipeline(
                model_name=self.model_name,
                task_type=self.task_type,
                tuning_strategy=self.tuning_strategy,
                tuning_params=self.tuning_params.copy() if self.tuning_params else {},
                model_params=self.model_params.copy() if self.model_params else {},
                processor_params=self.processor_params.copy() if self.processor_params else {}
            )

            import time
            start_fit = time.time()
            fold_pipeline.fit(X_train_fold, y_train_fold)
            fit_time = time.time() - start_fit
            fit_times.append(fit_time)
            
            start_score = time.time()
            metrics = fold_pipeline.evaluate(X_test_fold, y_test_fold, output_format='json')
            score_time = time.time() - start_score
            score_times.append(score_time)

            for metric in scoring:
                if metric in metrics:
                    fold_scores[metric].append(metrics[metric])
                else:
                    logger.warning(f"[Pipeline] Metric '{metric}' not found in evaluation results for fold {fold_idx + 1}")
                    fold_scores[metric].append(np.nan)

        mean_scores = {}
        std_scores = {}
        
        for metric in scoring:
            scores = np.array(fold_scores[metric])
            valid_scores = scores[~np.isnan(scores)]
            if len(valid_scores) > 0:
                mean_scores[metric] = np.mean(valid_scores)
                std_scores[metric] = np.std(valid_scores)
            else:
                mean_scores[metric] = np.nan
                std_scores[metric] = np.nan
        
        results = {
            'mean_scores': mean_scores,
            'std_scores': std_scores,
            'fold_scores': fold_scores,
            'fit_times': fit_times,
            'score_times': score_times,
            'mean_fit_time': np.mean(fit_times),
            'mean_score_time': np.mean(score_times)
        }
        
        logger.info("\n[Pipeline] Cross-Validation Results:")
        logger.info("="*60)
        for metric in scoring:
            mean_val = mean_scores[metric]
            std_val = std_scores[metric]
            if not np.isnan(mean_val):
                logger.info(f"[Pipeline] {metric}: {mean_val:.4f} (+/- {std_val:.4f})")
            else:
                logger.info(f"[Pipeline] {metric}: NaN")
        logger.info(f"[Pipeline] Mean fit time: {np.mean(fit_times):.2f}s")
        logger.info(f"[Pipeline] Mean score time: {np.mean(score_times):.2f}s")
        logger.info("="*60)
        
        return results

    def baseline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        models: list | str | None = None,
        time_limit: int = 60
        ):
        """
        Trains and evaluates baseline models using AutoGluon on the provided train/test split.
        Supports both classification and regression tasks.
        """

        try:
            from autogluon.tabular import TabularPredictor
        except ImportError:
            raise ImportError("AutoGluon is not installed. Install it with: pip install autogluon")

        logger.info("Preparing data for AutoGluon...")

        X_train_with_label = X_train.copy()
        X_train_with_label['__target__'] = y_train.values if hasattr(y_train, 'values') else y_train
        X_test_with_label = X_test.copy()
        X_test_with_label['__target__'] = y_test.values if hasattr(y_test, 'values') else y_test
        hyperparameters = None
        if models is not None:
            models_to_run = [models] if isinstance(models, str) else models
            model_map = {
                'xgboost': 'XGB', 'catboost': 'CAT', 'randomforest': 'RF', 'lightgbm': 'GBM',
                'extratrees': 'XT', 'knn': 'KNN', 'linear': 'LR', 'neuralnet': 'NN_TORCH'
            }
            ag_models = [model_map.get(m.lower(), m.upper()) for m in models_to_run]
            hyperparameters = {model: {} for model in ag_models}

        if self.task_type == 'regression':
            problem_type = 'regression'
            eval_metric = 'root_mean_squared_error'
        else:
            problem_type = 'multiclass' if len(y_train.unique()) > 2 else 'binary'
            eval_metric = 'accuracy'

        logger.info(f"Training AutoGluon predictor ({problem_type}) with time_limit={time_limit}s...")
        start_time = time.time()
        predictor = TabularPredictor(
            label='__target__',
            problem_type=problem_type,
            eval_metric=eval_metric,
            verbosity=2
         ).fit(
            train_data=X_train_with_label,
            time_limit=time_limit,
            hyperparameters=hyperparameters,
            presets='medium_quality'
        )
        total_train_time = time.time() - start_time

        logger.info("Generating test predictions using best model ensemble...")
        predictions = predictor.predict(X_test)

        if self.task_type == 'regression':
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            overall_mse = mean_squared_error(y_test, predictions)
            overall_mae = mean_absolute_error(y_test, predictions)
            overall_r2 = r2_score(y_test, predictions)
            overall_rmse = np.sqrt(overall_mse)
        else:
            from sklearn.metrics import accuracy_score, f1_score
            overall_accuracy = accuracy_score(y_test, predictions)
            overall_f1 = f1_score(y_test, predictions, average='weighted')

        leaderboard = predictor.leaderboard(X_test_with_label, silent=True)
        baseline_results = []

        logger.info("Calculating per-model scores...")
        for _, row in leaderboard.iterrows():
            model_name = row['model']

            model_pred = predictor.predict(X_test, model=model_name)

            if self.task_type == 'regression':
                model_mse = mean_squared_error(y_test, model_pred)
                model_mae = mean_absolute_error(y_test, model_pred)
                model_r2 = r2_score(y_test, model_pred)

                baseline_results.append({
                    "Model": model_name,
                    "Validation Score": row['score_val'],
                    "MSE": model_mse,
                    "MAE": model_mae,
                    "R2": model_r2,
                    "Training Time": row['fit_time']
                })
            else:
                # Model-specific classification metrics
                model_f1 = f1_score(y_test, model_pred, average='weighted')
                model_accuracy = accuracy_score(y_test, model_pred)

                baseline_results.append({
                    "Model": model_name,
                    "Validation Score": row['score_val'],
                    "Accuracy": model_accuracy,
                    "F1 Score": model_f1,
                    "Training Time": row['fit_time']
                })

        # Log results
        if self.task_type == 'regression':
            logger.info("\nAutoGluon Baseline Evaluation Report (Regression)")
            logger.info(f"Overall RMSE: {overall_rmse:.4f}")
            logger.info(f"Overall MSE: {overall_mse:.4f}")
            logger.info(f"Overall MAE: {overall_mae:.4f}")
            logger.info(f"Overall R²: {overall_r2:.4f}")
            logger.info(f"Total Training Time: {total_train_time:.2f}s\n")

            header = f"{'Model':<30} {'Val Score':<15} {'MSE':<15} {'MAE':<15} {'R2':<15} {'Train Time (s)':<15}"
            logger.info(header)
            for result in baseline_results:
                logger.info(
                    f"{result['Model']:<30} {result['Validation Score']:<15.4f} "
                    f"{result['MSE']:<15.4f} {result['MAE']:<15.4f} {result['R2']:<15.4f} "
                    f"{result['Training Time']:<15.2f}"
                )
        else:
            logger.info("\nAutoGluon Baseline Evaluation Report (Classification)")
            logger.info(f"Overall Accuracy: {overall_accuracy:.4f}")
            logger.info(f"Overall Weighted F1-Score: {overall_f1:.4f}")
            logger.info(f"Total Training Time: {total_train_time:.2f}s\n")

            header = f"{'Model':<30} {'Val Score':<15} {'Accuracy':<15} {'F1 Score':<15} {'Train Time (s)':<15}"
            logger.info(header)
            for result in baseline_results:
                logger.info(
                    f"{result['Model']:<30} {result['Validation Score']:<15.4f} "
                    f"{result['Accuracy']:<15.4f} {result['F1 Score']:<15.4f} "
                    f"{result['Training Time']:<15.2f}"
                )
        logger.info("=" * 80)

        if self.task_type == 'regression':
            return {
                "overall_rmse": overall_rmse,
                "overall_mse": overall_mse,
                "overall_mae": overall_mae,
                "overall_r2": overall_r2,
                "total_training_time": total_train_time,
                "individual_models": baseline_results,
                "predictor": predictor,
                "leaderboard": leaderboard
            }
        else:
            return {
                "overall_accuracy": overall_accuracy,
                "overall_f1": overall_f1,
                "total_training_time": total_train_time,
                "individual_models": baseline_results,
                "predictor": predictor,
                "leaderboard": leaderboard
            }

    

    def evaluate_checkpoints(self, X_test, y_test, checkpoint_dir, epochs, map_location: str | None = None):
        results = {}
        for ep in epochs:
            ckpt_name = f"{type(self.model).__name__}_epoch{ep}.pt"
            ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                logger.warning(f" - Missing checkpoint for epoch {ep}, skipping")
                continue
    
            logger.info(f"\n🔁 Evaluating checkpoint at epoch {ep}")
            self.model = self.tuner.load_checkpoint(self.model, ckpt_path, map_location or 'cpu')
    
            for name, param in self.model.model.named_parameters():
                logger.info(f"   {name} mean: {torch.mean(param).item():.6f}")
                break

            metrics = self.evaluate(X_test, y_test)
            results[ep] = metrics
    
        return results



    def get_params(self, deep: bool = True) -> dict:
        """
         Get parameters for this estimator.

         Parameters
         ----------
         deep : bool, default=True
        If True, will return the parameters for this estimator and
        contained subobjects that are estimators (like the processor or the underlying model).

        Returns
        -------
        params : dict
        Parameter names mapped to their values.
        """
 
        user_tuning_params = self.tuning_params if isinstance(self.tuning_params, dict) else (self.tuning_params or {})
        model_params = self.model_params if isinstance(self.model_params, dict) else (self.model_params or {})
        processor_params = (
            self.processor_params
            if isinstance(self.processor_params, dict)
            else (self.processor_params or {})
        )

        
        finetune_mode = user_tuning_params.get("finetune_mode", getattr(self, "finetune_mode", "meta-learning"))
        strategy = getattr(self, "tuning_strategy", "inference")

       
        finetune_method = user_tuning_params.get("finetune_method", None)
        selected_strategy = strategy
        if strategy == "finetune" and finetune_method == "peft":
            selected_strategy = "peft"
        elif strategy == "finetune":
            selected_strategy = "finetune"

        def _default_tuning_config(model_name: str, finetune_mode: str) -> dict:
            device = "cuda" if torch.cuda.is_available() else "cpu"

            # TabICL / Orion defaults (meta-learning)
            if model_name in {"TabICL", "OrionMSP", "OrionBix", "OrionMSPv1.5"}:
                if finetune_mode == "meta-learning":
                    return {
                    "device": device,
                    "epochs": 5,
                    "learning_rate": 2e-6,
                    "show_progress": True,
                    "support_size": 48,
                    "query_size": 32,
                    "n_episodes": 1000,
                    }
                # TabICL simple SFT defaults
                return {
                "device": device,
                "epochs": 5,
                "learning_rate": 1e-5,
                "batch_size": 16,
                "show_progress": True,
                }

            if model_name == "TabPFN":
                if finetune_mode == "sft":
                    return {
                    "device": device,
                    "epochs": 25,
                    "learning_rate": 1e-5,
                    "show_progress": True,
                    "query_set_ratio": 0.3,
                    "weight_decay": 1e-4,
                    # max_episode_size is data-dependent; leave it out here
                    }
                return {
                "device": device,
                "epochs": 3,
                "learning_rate": 1e-5,
                "batch_size": 256,
                "show_progress": True,
                }

            if model_name == "ConTextTab":
                return {
                "device": device,
                "epochs": 5,
                "learning_rate": 1e-4,
                "batch_size": 128,
                "show_progress": True,
                }

            if model_name == "TabDPT":
                if finetune_mode == "sft":
                    return {
                    "device": device,
                    "epochs": 5,
                    "learning_rate": 2e-5,
                    "batch_size": 32,
                    "show_progress": True,
                    "weight_decay": 1e-4,
                    "warmup_epochs": 1,
                    }
                return {
                "device": device,
                "epochs": 5,
                "learning_rate": 1e-5,
                "batch_size": 8,
                "support_size": 512,
                "query_size": 256,
                "steps_per_epoch": 100,
                "show_progress": True,
                }

            if model_name in {"Mitra", "MitraV2", "Tab2D"}:
                if finetune_mode == "sft":
                    return {
                    "device": device,
                    "epochs": 5,
                    "learning_rate": 1e-5,
                    "batch_size": 128,
                    "show_progress": True,
                    "weight_decay": 1e-4,
                    "warmup_epochs": 1,
                    }
                return {
                "device": device,
                "epochs": 3,
                "learning_rate": 1e-5,
                "batch_size": 4,
                "support_size": 128,
                "query_size": 128,
                "steps_per_epoch": 50,
                "show_progress": True,
                }

            if model_name == "Limix":
                return {
                "device": device,
                "epochs": 5,
                "learning_rate": 1e-5,
                "show_progress": True,
                "support_size": 48,
                "query_size": 32,
                "n_episodes": 1000,
                }

            if model_name == "XRFM":
                # xRFM is a kernel/RFM method: 'finetune' = full RFM (re)training
                # with these hyperparameters; 'peft' = low-rank M-matrix update
                # (rank via 'lora_rank'/'rank', blend via 'peft_alpha').
                return {
                "device": device,
                "iters": 4,
                "kernel": "l2",
                "bandwidth": 10.0,
                "reg": 1e-3,
                "n_trees": 1,
                "lora_rank": 8,
                "peft_alpha": 0.5,
                }

            if model_name == "ILTM":
                # Episodic gradient fine-tuning of the iLTM hypernetwork
                # (meta-learning default; 'sft' for a fixed split; regression
                # uses turn-by-turn). PEFT = same loop with LoRA adapters on
                # the hypernetwork linears.
                return {
                "device": device,
                "epochs": 3,
                "learning_rate": 1e-4,
                "support_size": 64,
                "query_size": 32,
                "steps_per_epoch": 100,
                "show_progress": True,
                }

            if model_name == "EXAONETabular":
                # Episodic gradient fine-tuning of the vendored Cross-axis Summary
                # Transformer ('meta-learning' default; 'sft' fixes one split;
                # regression uses turn-by-turn). Episodes carry a single ensemble
                # member (E=1) and each step is a full support+query forward, so
                # the step budget is kept modest. PEFT = the same loop with LoRA
                # adapters -- see MODEL_LORA_TARGETS["EXAONETabular"].
                return {
                "device": device,
                "epochs": 3,
                "learning_rate": 1e-5,
                "support_size": 64,
                "query_size": 32,
                "steps_per_epoch": 50,
                "show_progress": True,
                }

            return {"device": device}

        defaults = _default_tuning_config(self.model_name, finetune_mode)

        # Always include finetune_mode in tuning_params (even if defaults also include it)
        effective_tuning_params = dict(defaults)
        effective_tuning_params["finetune_mode"] = finetune_mode

        
        effective_tuning_params.update(user_tuning_params or {})

        
        params = {
        "model_name": self.model_name,
        "task_type": self.task_type,
        "tuning_strategy": self.tuning_strategy,
        "tuning_params": effective_tuning_params,  
        "processor_params": processor_params,
        "model_params": model_params,
        "model_checkpoint_path": self.model_checkpoint_path,
        "finetune_mode": self.finetune_mode,
        }

        if not deep:
            return params

        
        if hasattr(self.processor, "get_params"):
            try:
                proc_params = self.processor.get_params(deep=True)
                for key, value in proc_params.items():
                    params[f"processor__{key}"] = value
            except Exception as e:
                logger.debug(f"[Pipeline] Could not get params from processor: {e}")
    
        
        if self.model is not None and hasattr(self.model, "get_params"):
            try:
                model_inner_params = self.model.get_params(deep=True)
                for key, value in model_inner_params.items():
                    params[f"model__{key}"] = value
            except Exception as e:
                logger.debug(f"[Pipeline] Could not get params from model: {e}")
        elif self.model is not None:
            if hasattr(self.model, "config"):
                params["model__config"] = self.model.config
            elif hasattr(self.model, "args"):
                params["model__args"] = self.model.args
    
        
        params["tuning__selected_strategy"] = selected_strategy

        return params
