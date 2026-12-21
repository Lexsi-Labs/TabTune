"""The catalog of tabular foundation models TabTune ships support for.

This module is the single place where model metadata lives. Adding a model to
TabTune starts here: write a :class:`~tabtune.registry.spec.ModelSpec`, and the
registry, validation, error messages, model cards, CLI listings and generated
documentation tables all pick it up automatically.

On epistemic honesty
--------------------
``LicenseSpec.commercial_use_ok`` is tri-state. Where upstream terms are
unambiguous we record ``True``/``False``. Where they are ambiguous, have
changed recently, or we simply have not verified them, we record ``None``,
which makes TabTune warn rather than block. Inventing a restriction is as
wrong as ignoring one, and a library that silently guesses about licensing is
worse than one that says "check this yourself".

Likewise, envelope fields are left as ``None`` unless the limit is documented.
An invented row cap would produce spurious warnings and train users to ignore
them.
"""

from __future__ import annotations

from .spec import CapabilityEnvelope, LicenseSpec, ModelSpec

__all__ = ["MODEL_SPECS", "PRIOR_LABS_LICENSE_NOTE"]

# Reused notes -------------------------------------------------------------

PRIOR_LABS_LICENSE_NOTE = (
    "Prior Labs revised its weight licensing during 2025-2026 and terms differ "
    "per checkpoint. TabTune does not assert commercial permissibility for this "
    "checkpoint; confirm the current terms at https://docs.priorlabs.ai/models "
    "before deploying."
)

_COMMERCIAL_FALLBACKS = ("Mitra", "TabICLv2", "OrionMSP", "OrionMSPv1.5", "OrionBix")

# Common strategy bundles --------------------------------------------------

_ICL_CLS = frozenset({"inference", "finetune", "peft"})
_INFERENCE_ONLY = frozenset({"inference"})
_REG_FT = frozenset({"inference", "finetune"})

MODEL_SPECS: tuple[ModelSpec, ...] = (
    # ------------------------------------------------------------ TabPFN v2
    ModelSpec(
        name="TabPFN",
        family="pfn",
        aliases=("TabPFNv2", "TabPFN-v2", "TabPFN2"),
        summary="Prior-data fitted network approximating Bayesian inference on synthetic priors.",
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        experimental=frozenset({"peft"}),
        preprocessor_key="tabpfn_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=10_000,
            max_classes=10,
            max_features=500,
            max_rows=10_000,
            native_nan=True,
            notes=(
                "TabTune passes ignore_pretraining_limits=True, so exceeding the "
                "row/feature limits degrades accuracy rather than raising."
            ),
        ),
        license=LicenseSpec(
            name="Prior Labs License (Apache-2.0 + attribution)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://github.com/PriorLabs/TabPFN",
            notes=(
                "TabPFN v2 weights are under the Prior Labs License: Apache-2.0 plus an "
                "attribution clause (display 'Built with PriorLabs-TabPFN'; derived models "
                "you distribute must be named starting with 'TabPFN'). Later checkpoints "
                "(v2.5, v2.6, v3, v3.5) are non-commercial. " + "Checked 2026-09-28" + " against the "
                "tabpfn 9.0.0 release and AutoGluon's model table ('Prior Labs License "
                "(commercial use permitted)')."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://doi.org/10.1038/s41586-024-08328-6",
        weights="Prior-Labs/TabPFN-v2",
    ),
    # ---------------------------------------------------------- TabPFN v2.6
    ModelSpec(
        name="TabPFNv26",
        family="pfn",
        aliases=("TabPFN-v2.6", "TabPFN2.6", "TabPFNv2.6", "TabPFN26"),
        summary="Prior Labs release adding a native fine-tuning API with bar-distribution loss.",
        # No "peft": the v2.6 meta-learning and SFT loops take no LoRA config and
        # there is no v2.6 LoRA target table, so a PEFT request would not train.
        classification_strategies=frozenset({"inference", "finetune"}),
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "native", "turn_by_turn"}),
        preprocessor_key="tabpfn_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=50_000,
            run_rows=50_000,
            notes=("Model card and the vendored v2.5/2.6 inference config: pre-training limits "
                   "50,000 rows, 2,000 features (500 sampled per estimator), 10 classes; not tested "
                   "above 50,000 rows. A later vendor table lists 100,000 rows (unverified here)."),
            max_classes=10,
            max_features=500,
            max_rows=10_000,
            native_nan=True,
        ),
        license=LicenseSpec(
            name="TabPFN-2.6 license (non-commercial)",
            commercial_use_ok=False,
            url="https://github.com/PriorLabs/TabPFN",
            notes=(
                "The v2.6 weights are non-commercial; a commercial license from Prior Labs "
                "is required. " + "Checked 2026-09-28" + " against the tabpfn 9.0.0 release and "
                "AutoGluon's model table ('Commercial license required')."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2511.08667",
        weights="Prior-Labs/tabpfn_2_5",
    ),
    # ------------------------------------------------------------ TabPFN v3
    ModelSpec(
        name="TabPFNv3",
        family="pfn",
        aliases=("TabPFN-v3", "TabPFN3", "TabPFNV3"),
        summary=(
            "Re-architected PFN: column distribution embedding, row aggregation, "
            "then in-context learning over compressed row embeddings."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "native", "turn_by_turn"}),
        preprocessor_key="tabpfn_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=1_000_000,
            max_classes=160,
            max_features=20_000,
            max_rows=1_000_000,
            max_cells=200_000_000,
            native_nan=True,
            notes=(
                "TabPFN-3 advertises a cell budget rather than a row cap: roughly "
                "1M x 200, 100k x 2,000 or 1k x 20,000. An 8-estimator ensemble "
                "needs on the order of 56 GB of KV cache at 1M rows."
            ),
        ),
        license=LicenseSpec(
            name="TABPFN-3.0 License v1.0",
            commercial_use_ok=False,
            url="https://docs.priorlabs.ai/models",
            notes=(
                "Licensed for research and internal evaluation only. Upstream "
                "treats evaluation that informs commercial decisions, and "
                "fine-tuning for commercial purposes, as commercial use."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2605.13986",
        weights="Prior-Labs/tabpfn_3",
    ),
    # ---------------------------------------------------------- TabPFN v3.5
    ModelSpec(
        name="TabPFNv35",
        family="pfn",
        aliases=("TabPFN-v3.5", "TabPFN3.5", "TabPFNV35", "TabPFN-3.5"),
        summary=(
            "Prior Labs' v3.5 PFN. A distinct architecture from v3, and the first "
            "release where one multitask checkpoint carries both the "
            "classification and the regression head."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "native", "turn_by_turn"}),
        preprocessor_key="tabpfn_special",
        # Class ceiling and cell budget are left undeclared rather than copied
        # from v3: this module's rule is that an unverified limit is not invented.
        envelope=CapabilityEnvelope(
            # rows / features: the vendor's 'recommended limits for strong performance, not
            # computational limits' (TabPFN-3.5 report Fig. 1a: 1M rows, 6,000 features); the
            # code guardrail is 20,000 features. max_rows / max_features stay undeclared until
            # measured here; the vendor row limit is the opt-in run_rows.
            run_rows=1_000_000,
            pretrained_rows=1_000_000,
            native_nan=True,
            native_text=True,
            native_categorical=True,
            notes=(
                "v3.5 preprocessing handles text and datetime columns natively "
                "through skrub. The vendor recommends up to 1M rows and 6,000 features "
                "(code guardrail 20,000 features; run_rows records the rows); the class "
                "ceiling and any cell budget are unverified for this release."
            ),
        ),
        license=LicenseSpec(
            name="tabpfn-3-5-license-v1.0 (non-commercial)",
            commercial_use_ok=False,
            url="https://github.com/PriorLabs/TabPFN",
            notes=(
                "TabPFN-3.5 weights (gated repo Prior-Labs/tabpfn_3_5) are non-commercial; "
                "the tabpfn code is Apache-2.0 since tabpfn 9.0.0 (2026-09-14). "
                + "Checked 2026-09-28" + " against the tabpfn 9.0.0 wheel and AutoGluon's model "
                "table ('Commercial license required')."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://docs.priorlabs.ai/models",
        weights="Prior-Labs/tabpfn_3_5",
    ),
    # ----------------------------------------------------- TabPFN v3.5-fast
    ModelSpec(
        name="TabPFNv35Fast",
        family="pfn",
        aliases=("TabPFN-v3.5-fast", "TabPFN3.5Fast", "TabPFN-3.5-fast"),
        summary=(
            "The v3.5-fast checkpoint: a separate, smaller-cost model trained "
            "alongside v3.5, not a re-export of it."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "native", "turn_by_turn"}),
        preprocessor_key="tabpfn_special",
        envelope=CapabilityEnvelope(
            # rows / features: the vendor's 'recommended limits for strong performance, not
            # computational limits' (TabPFN-3.5 report Fig. 1a: 1M rows, 6,000 features); the
            # code guardrail is 20,000 features. max_rows / max_features stay undeclared until
            # measured here; the vendor row limit is the opt-in run_rows.
            run_rows=1_000_000,
            pretrained_rows=1_000_000,
            native_nan=True,
            native_text=True,
            native_categorical=True,
            notes="Shares the v3.5 runtime and its vendor-recommended row / feature limits "
                  "(1M rows, 6,000 features; run_rows records the rows).",
        ),
        license=LicenseSpec(
            name="tabpfn-3-5-license-v1.0 (non-commercial)",
            commercial_use_ok=False,
            url="https://github.com/PriorLabs/TabPFN",
            notes=(
                "A separate checkpoint (tabpfn-v3.5-fast-20260909.safetensors) in the same "
                "gated repo as TabPFN-3.5, under the same non-commercial license. "
                + "Checked 2026-09-28" + "."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://docs.priorlabs.ai/models",
        weights="Prior-Labs/tabpfn_3_5",
    ),
    # -------------------------------------------------------------- Causilo
    ModelSpec(
        name="Causilo",
        family="icl",
        aliases=("Causilo-v1", "causilo"),
        summary=(
            "Nums AI in-context model: column attention, row mixing and a pooled "
            "prediction stage over a fixed pretrained context. Reports rank 1 on "
            "TabArena Full for classification, regression and overall."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        # Causilo publishes no fine-tuning recipe, so TabTune supplies the
        # episodic loop it uses for the other in-context models. There is no
        # upstream "native" mode to offer.
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="causilo_special",
        envelope=CapabilityEnvelope(
            native_nan=True,
            native_categorical=True,
            notes=(
                "Missing values, categoricals and normalisation are handled inside "
                "the model's own PreparedDataset, so TabTune passes features "
                "through untouched. The classification head has a native 10-class "
                "capacity; more classes are decomposed with error-correcting "
                "output codes, costing one ensemble pass per codebook row. "
                "max_classes is therefore deliberately left None - it is a hard "
                "constraint that would reject datasets this model handles by "
                "design."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 code / Causilo License v1.0 weights (non-commercial)",
            commercial_use_ok=False,
            url="https://github.com/nums-ai/causilo",
            notes=(
                "Code Apache-2.0; weights under the Causilo License v1.0: non-commercial "
                "research, evaluation and modification, and free research redistribution, "
                "are permitted; commercial or production use of the model, derivatives or "
                "outputs, and any hosted/API/SaaS service (paid or free), need a separate "
                "license from Nums AI. " + "Checked 2026-09-28" + " against the vendor README, "
                "AutoGluon and TabArena metadata ('non-commercial weights')."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://huggingface.co/nums-ai/causilo",
        weights="nums-ai/causilo",
    ),
    # ----------------------------------------------------------- Causilo15
    ModelSpec(
        name="Causilo15",
        family="icl",
        aliases=("Causilo1.5", "causilo-1.5", "Causilo-1.5"),
        summary=(
            "Nums AI Causilo 1.5: eight paired column/row attention layers over "
            "Fourier and context-ECDF cell embeddings, then 24 target-conditioned "
            "prediction layers; 10 native classes (ECOC beyond) and a 999-quantile "
            "regression head. Four (classification) / eight (regression) feature-view "
            "ensemble members by default."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        # Inference-only upstream; TabTune trains the same modules through a
        # differentiable replay of the direct forward under the validated
        # episodic driver.
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="causilo15_special",
        envelope=CapabilityEnvelope(
            native_nan=True,
            native_categorical=True,
            notes=(
                "No published row or feature limit: all context rows are used by "
                "default and upstream suggests max_context=200_000 to sample larger "
                "tables. Ten native class slots; more classes use error-correcting "
                "output codes (one member per code row), so max_classes is left None. "
                "String, boolean and categorical columns are encoded inside fit; "
                "datetime/duration columns must be encoded first. ~275M parameters "
                "(1.1 GB float32 per task)."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 code / Nums AI Model License weights (non-commercial)",
            commercial_use_ok=False,
            requires_attribution=True,
            url="https://huggingface.co/nums-ai/causilo-1.5/blob/669e341ffaaa1c0d2373aa952dd514ecce23516f/LICENSE",
            notes=(
                "Code Apache-2.0. Weights under the Nums AI Model License: research, "
                "testing and evaluation for non-commercial purposes only; commercial or "
                "production use of the model, derivatives (fine-tuned weights and LoRA "
                "adapters included) or outputs, and any hosted/API/SaaS service (paid or "
                "free), need a separate license from Nums AI. Redistribution of "
                "derivatives must carry the license and a description of the changes. "
                "Checked 2026-12-15 against the model card and LICENSE."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2612.08668",
        weights="nums-ai/causilo-1.5",
    ),
    # -------------------------------------------------------------- TabLDM
    ModelSpec(
        name="TabLDM",
        family="icl",
        aliases=("Xiaomi-TabLDM", "XiaomiTabLDM", "TabLDM-v1"),
        summary=(
            "Xiaomi tabular foundation model: dual-stream feature grouping, a "
            "lightweight attention residual and a sparse mixture of experts, "
            "pretrained only on structural-causal-model synthetic data. Reports "
            "rank 1 on OpenML-CTR23 and rank 2 on regression across TALENT, "
            "TabArena and BCCO."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        # TabLDM ships inference-only, so there is no upstream "native" mode.
        # Its forward() keeps the supervised branch, though, so the episodic
        # loop TabTune runs is the vendor's own training path.
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="tabldm_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=60_000,
            native_nan=True,
            native_categorical=True,
            notes=(
                "Categorical detection, missing-value handling, outlier clipping "
                "and normalisation all happen inside the model's own "
                "TransformToNumerical/EnsembleGenerator, so TabTune passes "
                "features through untouched. No envelope limit is declared: the "
                "classification head has a native 10-class capacity but more "
                "classes are handled by hierarchical grouping "
                "(support_many_classes), and the 300-feature max_num_features "
                "default triggers per-member feature subsampling rather than "
                "rejecting the dataset. Declaring either as a limit would reject "
                "datasets this model handles by design. Upstream states the "
                "pretraining distribution covers hundreds to tens of thousands of "
                "rows and up to roughly a hundred columns, and that accuracy may "
                "decline beyond it, but publishes no hard bound. KV caching is "
                "unavailable above 10 classes and cannot be combined with the "
                "candidate-enhancement path."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 code; weight license conflicting",
            commercial_use_ok=None,
            url="https://github.com/XiaomiMiMo/Xiaomi-TabLDM",
            notes=(
                "The repository LICENSE and README License section say Apache-2.0 (as does "
                "TabArena), but a README news line added 2026-09-28 says weight usage 'is "
                "subject to Xiaomi-TabLDM Non-Commercial License' while linking to the Apache "
                "LICENSE. Until Xiaomi resolves this, TabTune does not assert commercial use. "
                + "Checked 2026-09-28" + "."
            ),
        ),
        paper="https://arxiv.org/abs/2609.03880",
        weights="occams/Xiaomi-TabLDM",
    ),
    # -------------------------------------------------------------- TabICL
    ModelSpec(
        name="TabICL",
        family="icl",
        aliases=("TabICLv1", "TabICL-v1"),
        summary="Scalable tabular in-context learning with column-then-row attention.",
        classification_strategies=_ICL_CLS,
        finetune_modes=frozenset({"meta-learning", "sft"}),
        preprocessor_key="tabicl_special",
        envelope=CapabilityEnvelope(
            # 'can effectively handle datasets up to 500K samples' (TabICL paper); pretrained
            # on contexts up to 60K rows
            run_rows=500_000,
            pretrained_rows=60_000,
            native_nan=True,
        ),
        license=LicenseSpec(
            name="BSD-3-Clause",
            commercial_use_ok=True,
            url="https://github.com/soda-inria/tabicl",
        ),
        paper="https://arxiv.org/abs/2502.05564",
        weights="soda-inria/tabicl",
    ),
    # ------------------------------------------------------------ TabICL v2
    ModelSpec(
        name="TabICLv2",
        family="icl",
        aliases=("TabICL-v2", "TabICL2"),
        summary="Improved column-then-row attention with QASSMax and quantile regression.",
        classification_strategies=frozenset({"inference", "finetune"}),
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        preprocessor_key="tabiclv2_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=48_000,
            run_rows=1_000_000,
            max_features=2_000,
            max_rows=500_000,
            native_nan=True,
            notes=("Upstream supports 500k rows via CPU/disk offloading of the KV cache. Authors "
                   "ran 1M x 500 with memory-mapped disk offloading (TabICLv2 paper Sec. 4.2) "
                   "and report good results up to ~600K rows; pretrained on 300-48K rows "
                   "(README; the docs say 60K) and 2-100 columns."),
        ),
        license=LicenseSpec(
            name="BSD-3-Clause",
            commercial_use_ok=True,
            url="https://github.com/soda-inria/tabicl",
        ),
        paper="https://arxiv.org/abs/2602.11139",
        weights="soda-inria/tabicl",
    ),
    # ------------------------------------------------------------ OrionMSP
    ModelSpec(
        name="OrionMSP",
        family="icl",
        aliases=("Orion-MSP", "OrionMSPv1", "OrionMSPv1.0"),
        summary="Multi-scale sparse attention for tabular in-context learning.",
        classification_strategies=_ICL_CLS,
        finetune_modes=frozenset({"meta-learning", "sft"}),
        preprocessor_key="orion_msp_special",
        envelope=CapabilityEnvelope(native_nan=True),
        license=LicenseSpec(
            name="MIT",
            commercial_use_ok=True,
            url="https://github.com/Lexsi-Labs/OrionMSP",
        ),
        paper="https://arxiv.org/abs/2511.02818",
        weights="Lexsi-Labs/OrionMSP",
    ),
    # -------------------------------------------------------- OrionMSP v1.5
    ModelSpec(
        name="OrionMSPv1.5",
        family="icl",
        aliases=("Orion-MSP-v1.5", "OrionMSP1.5", "OrionMSPv15"),
        summary="OrionMSP with stabilized prototype refinement.",
        classification_strategies=_ICL_CLS,
        finetune_modes=frozenset({"meta-learning", "sft"}),
        preprocessor_key="orion_msp_special",
        envelope=CapabilityEnvelope(native_nan=True),
        license=LicenseSpec(
            name="MIT",
            commercial_use_ok=True,
            url="https://github.com/Lexsi-Labs/OrionMSP",
        ),
        paper="https://arxiv.org/abs/2511.02818",
        weights="Lexsi-Labs/OrionMSP",
    ),
    # ------------------------------------------------------------- OrionBix
    ModelSpec(
        name="OrionBix",
        family="icl",
        aliases=("Orion-BiX", "OrionBiX"),
        summary="Bi-axial in-context learning for tabular data.",
        classification_strategies=_ICL_CLS,
        finetune_modes=frozenset({"meta-learning", "sft"}),
        preprocessor_key="orion_bix_special",
        envelope=CapabilityEnvelope(native_nan=True),
        license=LicenseSpec(
            name="MIT",
            commercial_use_ok=True,
            url="https://github.com/Lexsi-Labs/OrionBix",
        ),
        paper="https://arxiv.org/abs/2512.00181",
        weights="Lexsi-Labs/OrionBix",
    ),
    # ---------------------------------------------------------------- Mitra
    ModelSpec(
        name="Mitra",
        family="icl",
        aliases=("Tab2D", "mitra-classifier"),
        summary="Mixed synthetic priors with 2D row-and-column attention (AWS).",
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        preprocessor_key="mitra_special",
        envelope=CapabilityEnvelope(
            max_rows=10_000,
            notes=(
                "Upstream documents a practical ceiling near 10k context rows; "
                "larger inputs typically exhaust GPU memory."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0",
            commercial_use_ok=True,
            url="https://huggingface.co/autogluon/mitra-classifier",
            notes=(
                "AutoGluon's release notes: Mitra's 'weights are fully open-sourced under the "
                "Apache-2.0 license'. (Earlier TabTune releases recorded CC-BY-4.0; that was "
                "wrong.) " + "Checked 2026-09-28" + " against autogluon@6f9ebe9 docs."
            ),
        ),
        paper="https://arxiv.org/abs/2510.21204",
        weights="autogluon/mitra-classifier",
    ),
    # -------------------------------------------------------------- Mitra 2
    ModelSpec(
        name="MitraV2",
        family="icl",
        aliases=("Mitra-2", "Mitra2", "mitra-classifier-2", "mitra-regressor-2"),
        summary=(
            "Second-generation Mitra checkpoint on the same 2D row-and-column "
            "attention architecture (AWS). Shares TabTune's vendored Tab2D with "
            "Mitra v1; only the weights differ."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        preprocessor_key="mitra_special",
        envelope=CapabilityEnvelope(
            notes=(
                "No limit is declared. v1's entry documents a practical ceiling "
                "near 10k context rows, but that was measured on v1's weights; "
                "v2's dim / n_layers / n_heads come from its own config.json and "
                "were not readable when this entry was written, so carrying v1's "
                "number across would be asserting a limit nobody measured. "
                "Classification head width is architectural, not the dataset's "
                "class count, and is sliced to the task at prediction time."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0",
            commercial_use_ok=True,
            url="https://huggingface.co/autogluon/mitra-classifier-2",
            notes=(
                "The mitra-classifier-2 / mitra-regressor-2 model cards state Apache-2.0 (read "
                "through search-result text; huggingface.co was not reachable) and TabArena's "
                "metadata agrees. AutoGluon itself still defaults to the v1 weights. "
                + "Checked 2026-09-28" + "."
            ),
        ),
        paper="https://arxiv.org/abs/2510.21204",
        weights="autogluon/mitra-classifier-2",
    ),
    # ----------------------------------------------------------- ContextTab
    ModelSpec(
        name="ContextTab",
        family="semantic-icl",
        # Upstream renamed the release to SAP-RPT-1-OSS; both names resolve here
        # so users who find the model under either name land in the right place.
        aliases=("ConTextTab", "SAP-RPT-1-OSS", "SAPRPT1OSS", "sap-rpt-1"),
        summary="Semantics-aware in-context learning with modality-specific embeddings.",
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"sft", "turn_by_turn"}),
        experimental=frozenset({"peft"}),
        preprocessor_key="contexttab_special",
        envelope=CapabilityEnvelope(
            native_text=True,
            native_categorical=True,
            notes="The only bundled model with first-class text and datetime handling.",
        ),
        license=LicenseSpec(
            name="SAP-RPT-1-OSS (research use)",
            commercial_use_ok=False,
            url="https://huggingface.co/SAP/sap-rpt-1-oss",
            notes=(
                "Code is Apache-2.0 but the released checkpoints are restricted to "
                "research use and inherit upstream dataset restrictions."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2506.10707",
        weights="SAP/sap-rpt-1-oss",
    ),
    # --------------------------------------------------------------- TabDPT
    ModelSpec(
        name="TabDPT",
        family="denoising",
        aliases=("Tab-DPT", "TabDPT-1.3", "TabDPT-v1.3", "TabDPT-Turbo", "Layer6-TabDPT"),
        summary=(
            "Layer 6 TabDPT v1.3: a 32-layer in-context transformer pre-trained on real tables "
            "with retrieval and self-supervision. Per-layer label embeddings, gated attention "
            "with length-scaled temperature and a 2048-bin bar-distribution regression head. "
            "v1.2 (TabDPT-Turbo) introduced the fast stacked-context inference that v1.3 keeps."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn", "episodic"}),
        preprocessor_key="tabdpt_special",
        envelope=CapabilityEnvelope(
            manages_context=True,
            notes=(
                "The v1.3 checkpoint has 16 native class slots and 128 feature inputs. Wider "
                "tables are reduced by PCA (or feature subsampling), more classes use mixed-radix "
                "ensembling at inference (fine-tuning is limited to 16). Training rows beyond "
                "context_size (default 2048) are subsampled per ensemble member, or retrieved "
                "per test row with context_reduction='retrieval'."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 (weights and code)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://huggingface.co/Layer6/TabDPT",
            notes=(
                "The Hugging Face model card and LICENSE of Layer6/TabDPT are Apache-2.0, as is the "
                "tabdpt inference package (layer6ai-labs/TabDPT-inference). Apache-2.0 requires "
                "keeping the licence and notices when redistributing."
            ),
        ),
        paper="https://arxiv.org/abs/2410.18164",
        weights="Layer6/TabDPT",
    ),
    # ---------------------------------------------------------------- LimiX
    ModelSpec(
        name="Limix",
        family="probabilistic-icl",
        aliases=("LimiX", "LimiX-16M"),
        summary="Likelihood-based mixture modelling with uncertainty-aware inference.",
        classification_strategies=_INFERENCE_ONLY,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"turn_by_turn"}),
        preprocessor_key="limix_special",
        envelope=CapabilityEnvelope(native_nan=True),
        license=LicenseSpec(
            name="Stable AI Technology License 1.0 (Apache-2.0 + attribution)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://github.com/limix-ldm-ai/LimiX/blob/main/LICENSE.txt",
            notes=(
                "TabTune loads LimiX-16M (stableai-org/LimiX-16M). The LimiX README lists "
                "LimiX-16M and LimiX-2M under the Stable AI Technology Co., Ltd. License 1.0 "
                "(Sept 2026): Apache-2.0 sections 1-9 plus section 10, which requires "
                "displaying 'Built with StableAI LimiX' and a name starting with 'LimiX' for "
                "derived models you distribute; internal research use triggers neither. "
                "LimiX-2 weights are non-commercial and are exposed as the separate 'LimiXv2' entry. "
                "Checked 2026-09-28 against the GitHub LICENSE.txt and README; the Hugging "
                "Face license file itself could not be fetched."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2509.03505",
        weights="limix-ldm-ai/LimiX",
    ),
    # --------------------------------------------------------- Kumo Tabular
    ModelSpec(
        name="KumoTabular",
        family="icl",
        aliases=("Kumo-Tabular", "Kumo", "NVIDIA-Kumo-Tabular", "KumoTab"),
        summary=(
            "NVIDIA Kumo Tabular (28M-215M parameters): interleaved column/row "
            "encoder with induced set attention and Fourier cell embeddings, "
            "then an in-context learning transformer with length-aware "
            "attention temperature. Pretrained on synthetic tables only."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="kumo_special",
        envelope=CapabilityEnvelope(
            # default inference subsamples each estimator to 200K rows above 200K
            run_rows=200_000,
            pretrained_rows=60_000,
            native_nan=True,
            native_categorical=True,
            notes=(
                "Ten classes per forward pass; more are handled with "
                "error-correcting output codes at inference (fine-tuning is "
                "limited to ten). The recipe keeps the first 500 columns after "
                "shuffling. Pretraining covered contexts up to 60,000 rows and "
                "100 columns; accuracy may degrade far beyond that. Regression "
                "predicts 999 quantiles; predict() returns their mean."
            ),
        ),
        license=LicenseSpec(
            name="OpenMDW-1.1 (weights) / Apache-2.0 (code)",
            commercial_use_ok=True,
            url="https://huggingface.co/nvidia/Kumo-Tabular",
            notes=(
                "The weights are released under the OpenMDW License Agreement "
                "v1.1 for commercial use; the structured-data-models code is "
                "Apache-2.0, with the TabFM-derived cell embedding under "
                "Apache-2.0 as well. Checked 2026-09-29."
            ),
        ),
        paper="https://huggingface.co/blog/nvidia/kumo-tabular",
        weights="nvidia/Kumo-Tabular",
    ),
    # -------------------------------------------------------------- LimiX-2
    ModelSpec(
        name="LimiXv2",
        family="probabilistic-icl",
        aliases=("LimiX-2", "LimiX2", "LimiXV2", "Limix-2"),
        summary=(
            "400M-parameter LimiX-2: contextual mechanism network pretrained with "
            "context-conditional masked modelling on SCM priors; one model for "
            "classification, regression and imputation."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="limixv2_special",
        envelope=CapabilityEnvelope(
            max_classes=10,
            native_nan=True,
            native_categorical=True,
            notes=(
                "The classification head has ten slots; the predictor rejects "
                "more classes. Categorical encoding, datetime expansion and "
                "per-member normalisation run inside the model's own pipeline."
            ),
        ),
        license=LicenseSpec(
            name="StableAI LimiX License v1.0 (code) / LimiX Non-Commercial License (weights)",
            commercial_use_ok=False,
            requires_attribution=True,
            url="https://github.com/limix-ldm-ai/LimiX",
            notes=(
                "Code: Apache-2.0 terms plus Section 10. Redistributors must show "
                "\"Built with StableAI LimiX\", and distributed fine-tuned or "
                "distilled models must have names starting with \"LimiX\". The "
                "LimiX-2 weights are non-commercial. LimiX-16M stays the separate "
                "'Limix' entry with its own (commercial) terms."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://arxiv.org/abs/2609.17488",
        weights="stableai-org/LimiX-2",
    ),
    # -------------------------------------------------------------- TabAbax
    ModelSpec(
        name="TabAbax",
        family="icl",
        aliases=("Tab-Abax", "TabAbax-v1", "BaiRong-TabAbax"),
        summary=(
            "BaiRong TabAbax: a TabICLv2-derived in-context model with learnable "
            "Fourier feature embeddings, a row interaction that keeps every feature "
            "token and a second column/row interaction round before the ICL head. "
            "Eight dataset-view ensemble members by default."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="tababax_special",
        envelope=CapabilityEnvelope(
            native_nan=True,
            native_categorical=True,
            notes=(
                "Ten native class slots; more classes use mixed-radix ensembling and "
                "hierarchical classification at inference (fine-tuning is limited to "
                "ten). String and categorical columns are encoded inside fit, and large "
                "tables are offloaded to CPU or disk memory automatically."
            ),
        ),
        license=LicenseSpec(
            name="CC-BY-NC-4.0 (weights) / BSD-3-Clause, MIT and Apache-2.0 (code)",
            commercial_use_ok=False,
            requires_attribution=True,
            url="https://huggingface.co/tababax-ai/TabAbax",
            notes=(
                "The checkpoints are CC-BY-NC-4.0 and not licensed for commercial use. "
                "TabICL-derived code stays BSD-3-Clause; see the vendored NOTICE and "
                "PROVENANCE.md."
            ),
        ),
        commercial_alternatives=("TabICLv2", "Mitra", "KumoTabular"),
        paper="https://arxiv.org/abs/2611.00562",
        weights="tababax-ai/TabAbax",
    ),
    # ------------------------------------------------------------- LightPFN
    ModelSpec(
        name="LightPFN",
        family="hub-and-spoke-icl",
        aliases=("LightPFN2", "LightPFN-2", "LightPFN-v2"),
        summary=(
            "LightPFN 2: 27.5M-parameter classifier and 27.7M-parameter quantile "
            "regressor pretrained only on synthetic data. Column, row and refinement "
            "stages compress each row; hub-and-spoke ICL (a rotating hub of context "
            "rows plus one linear-attention block) keeps context cost linear in rows; "
            "a retrieval decoder reads the context labels. Eight ensemble members."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="lightpfn_special",
        envelope=CapabilityEnvelope(
            manages_context=True,
            pretrained_rows=60_000,
            native_nan=True,
            native_categorical=True,
            notes=(
                "2 to 10 classes natively (with a one-vs-rest / one-vs-one decomposition "
                "by default); more classes use three balanced class hierarchies at "
                "inference (fine-tuning is limited to ten). Regression predicts 999 "
                "quantiles; predict() returns their integrated mean. Pretrained on "
                "synthetic tables of up to 60,000 rows and 500 features; by default "
                "wider tables are screened to 500 columns (max_features=None keeps all) "
                "and the context is subsampled per member above 20,000 (classifier) / "
                "50,000 (regressor) rows on CPU and 200,000-500,000 rows on GPU "
                "(max_context=None disables it; upstream reports runs up to 20M rows on "
                "a 96 GB GPU)."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 (code and weights)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://huggingface.co/ueuegio/LightPFN",
            notes=(
                "The model card and repository state Apache-2.0 for code and weights, "
                "with an attribution NOTICE (shipped in the vendored tree). Trained from "
                "scratch on synthetic data only, without distillation. Checked 2026-12-15 "
                "at HF revision 3801e7d0."
            ),
        ),
        paper="https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf",
        weights="ueuegio/LightPFN",
    ),
    # ------------------------------------------------------------ PredictLM
    ModelSpec(
        name="PredictLM",
        family="icl",
        aliases=("predictlm", "PredictLM-v11"),
        summary=(
            "ZeroOne Research PredictLM v11: one row/column alternating-attention "
            "trunk with a masked-softmax classification branch and a 1,024-bin "
            "bar-distribution regression branch, pretrained on synthetic SCM and "
            "Gaussian-copula tasks. size='base' (26.2M, default) or 'mini' (13.6M, "
            "distilled with cross-layer sharing)."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="predictlm_special",
        envelope=CapabilityEnvelope(
            max_classes=10,
            max_features=128,
            max_rows=1024,
            notes=(
                "Ten class slots; more classes raise. Columns beyond the first 128 are "
                "ignored. The context holds at most 1,024 rows: larger training sets are "
                "subsampled once (seeded) and that subset is the context for every "
                "prediction. Numeric features only upstream; the TabTune estimator "
                "ordinal-encodes non-numeric columns and fills missing cells with the "
                "training mean. Limits from the model cards and V11Config."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 (weights and code)",
            commercial_use_ok=True,
            url="https://huggingface.co/zerooneresearch/predictlm-base-26m",
            notes=(
                "Both model cards (predictlm-base-26m, predictlm-mini-13m) state "
                "Apache-2.0 for the weights, commercial use allowed; the repos ship the "
                "Apache-2.0 LICENSE (Copyright 2026 ZeroOne Research), which also covers "
                "the vendored predictlm_v11 code. Checked 2026-12-15 at the pinned commits."
            ),
        ),
        paper="https://huggingface.co/zerooneresearch/predictlm-base-26m",
        weights="zerooneresearch/predictlm-base-26m",
    ),
    # ------------------------------------------------------------- Inpriora
    ModelSpec(
        name="Inpriora",
        family="icl",
        aliases=("InPriora", "inpriora"),
        summary=(
            "Ant Group Inpriora: an in-context model trained on synthetic data that "
            "encodes cells with context-adaptive Fourier features plus a per-column "
            "rank channel, refines group tokens with induced attention, and reads "
            "out through a dual-branch ICL transformer with separate context and "
            "query projections. Eight ensemble views by default; regression "
            "predicts a 5000-bucket distribution."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="inpriora_special",
        envelope=CapabilityEnvelope(
            native_nan=True,
            native_categorical=True,
            notes=(
                "Ten native class slots; more classes use mixed-radix label views and "
                "hierarchical classification at inference (fine-tuning is limited to "
                "ten). Upstream documents no row or feature limit. String, categorical "
                "and boolean columns are ordinal-encoded inside fit."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 (weights and code)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://huggingface.co/ai-for-data/inpriora",
            notes=(
                "The model card and LICENSE of ai-for-data/inpriora release the weights "
                "under Apache-2.0 (checked at revision 8c41fb1a). Apache-2.0 requires "
                "keeping the NOTICE; TabICL-derived code keeps its BSD-3-Clause notice "
                "and the bucket distribution its TabPFN Apache-2.0 notice."
            ),
        ),
        paper="https://github.com/ai-for-data/inpriora",
        weights="ai-for-data/inpriora",
    ),
    # ----------------------------------------------------------------- Nori
    ModelSpec(
        name="Nori",
        family="icl",
        aliases=("Nori1.5", "Nori-1-5", "nori"),
        summary=(
            "Synthefy Nori: a LimiX-derived in-context regression model whose head "
            "predicts 999 quantiles of the target. Nori-1.5 (default) is a 21M-parameter "
            "two-phase cell/row transformer; Nori-6M, -30M and -100M are selectable "
            "with model_params={'checkpoint': ...}. predict() returns the mean, "
            "predict_quantiles()/predict_interval() expose the distribution."
        ),
        classification_strategies=frozenset(),
        regression_strategies=frozenset({"inference", "finetune", "peft"}),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="nori_special",
        envelope=CapabilityEnvelope(
            # benchmarked by its authors with up to 50,000 context rows; larger contexts are
            # trimmed inside the model by an element budget that depends on device memory
            run_rows=50_000,
            native_nan=True,
            native_categorical=True,
            notes=(
                "Regression only. No hard row or column cap: contexts above 50,000 "
                "rows switch to the bundled large-context policy, ensemble members "
                "subsample to at most 500 features and project wide tables with SVD, "
                "and an elements budget subsamples the context to fit memory. "
                "Categorical and missing values are handled inside the model's own "
                "per-member pipeline; text columns need the optional "
                "sentence-transformers package."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0 (code and weights)",
            commercial_use_ok=True,
            url="https://huggingface.co/Synthefy/Nori-1-5",
            notes=(
                "synthefy-nori 0.25.0 and all four model cards (Nori, Nori-1-5, "
                "Nori-30M, Nori-100M) are Apache-2.0. The model code derives from "
                "LimiX (Apache-2.0); see the vendored NOTICE and PROVENANCE.md."
            ),
        ),
        paper="https://doi.org/10.5281/zenodo.20710462",
        weights="Synthefy/Nori-1-5",
    ),
    # -------------------------------------------------------------- FirePFN
    ModelSpec(
        name="FirePFN",
        family="hybrid-ssm-icl",
        aliases=("Fire-PFN", "firepfn"),
        summary=(
            "LUH-AI FirePFN: the frozen Kumo-Tabular cell encoder feeding a row "
            "backbone of bidirectional Mamba-3 SSM (Hydra2), linear-attention and "
            "Gated DeltaNet mixers with linear cost in the context size, then "
            "cross-attention from the query rows to the context. Classification only."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=frozenset(),
        finetune_modes=frozenset({"meta-learning"}),
        preprocessor_key="firepfn_special",
        envelope=CapabilityEnvelope(
            manages_context=True,
            pretrained_rows=32_768,
            native_nan=True,
            native_categorical=True,
            requires_cuda=True,
            notes=(
                "Requires CUDA (Triton kernels for the SSM/DeltaNet layers); on CPU it "
                "runs only via the slow pure-torch reference path with allow_cpu=True. "
                "Ten native class slots; more classes use the class tree (default), "
                "ECOC or one-vs-rest at inference (fine-tuning is limited to ten). "
                "Tables wider than 200 features are reduced by feature selection; "
                "contexts above 100,000 rows are split into disjoint stratified parts "
                "per ensemble member (trained on contexts up to 32,768 rows). "
                "Categorical columns are ordinal-encoded inside fit; NaNs pass through."
            ),
        ),
        license=LicenseSpec(
            name="BSD-3-Clause (code, FirePFN weights) / OpenMDW-1.1 (Kumo-Tabular encoder weights)",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://huggingface.co/LUHAI/FirePFN",
            notes=(
                "The checkpoint combines FirePFN-trained parameters (BSD-3-Clause) with "
                "the frozen nvidia/Kumo-Tabular row encoder (OpenMDW-1.1); both permit "
                "commercial use with their notices. Vendored kernels are Apache-2.0 "
                "(mamba-ssm) and MIT (flash-linear-attention, Hydra); see the vendored "
                "NOTICE, LICENSES/ and PROVENANCE.md."
            ),
        ),
        paper="https://arxiv.org/abs/2612.05628",
        weights="LUHAI/FirePFN",
    ),
    # ---------------------------------------------------------------- TabFM
    ModelSpec(
        name="TabFM",
        family="hybrid-attention-icl",
        aliases=("Tab-FM", "google-tabfm"),
        summary=(
            "Google Research hybrid attention: alternating row/column blocks, row "
            "compression to CLS tokens, then a causal ICL transformer."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        preprocessor_key="tabfm_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=16_384,
            max_classes=10,
            max_features=500,
            notes=(
                "The ten-class limit is architectural: the pretrained output head "
                "has ten slots and cannot be widened without retraining."
            ),
        ),
        license=LicenseSpec(
            name="TabFM Non-Commercial License v1.0",
            commercial_use_ok=False,
            url="https://huggingface.co/google/tabfm-1.0.0-pytorch",
            notes="Code is Apache-2.0; the released weights are non-commercial.",
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        paper="https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/",
        weights="google/tabfm-1.0.0-pytorch",
    ),
    # ----------------------------------------------------------------- xRFM
    ModelSpec(
        name="XRFM",
        family="kernel-feature-learning",
        aliases=("xRFM", "x-RFM", "RFM", "RecursiveFeatureMachine"),
        summary=(
            "Recursive Feature Machine: a kernel method that learns features via the "
            "average gradient outer product, partitioned by a tree and solved with "
            "EigenPro so it scales to large tabular data."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        # xRFM has no gradient-descent fine-tuning. "finetune" refits or refines
        # the RFM, and "peft" is low-rank adaptation of the learned M matrix
        # rather than LoRA over linear layers, so it has no LoRA target table.
        finetune_modes=frozenset({"refit", "refine"}),
        preprocessor_key="xrfm_special",
        envelope=CapabilityEnvelope(
            native_categorical=True,
            notes=(
                "Trains from scratch on every dataset: there are no pretrained "
                "weights and no download, which also makes it the only bundled "
                "model that works air-gapped out of the box. No hard row or "
                "feature cap - the practical ceiling is GPU memory per tree leaf, "
                "and max_leaf_size (default 60,000) is auto-rescaled from the "
                "device's memory, so results can differ across hardware. Upstream "
                "reports it becomes competitive from roughly 60k rows upward."
            ),
        ),
        license=LicenseSpec(
            name="MIT",
            commercial_use_ok=True,
            url="https://github.com/dmbeaglehole/xRFM",
            notes="Copyright (c) 2025 Daniel Beaglehole. No weights to license.",
        ),
        paper="https://arxiv.org/abs/2508.10053",
        weights="(none - trained from scratch)",
    ),
    # ----------------------------------------------------------------- iLTM
    ModelSpec(
        name="ILTM",
        family="hypernetwork",
        aliases=("iLTM", "i-LTM", "IntegratedLargeTabularModel"),
        summary=(
            "Integrated Large Tabular Model: a hypernetwork generates MLP ensembles "
            "conditioned on dataset embeddings, combining GBDT tree embeddings with "
            "retrieval over the training set."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        preprocessor_key="iltm_special",
        envelope=CapabilityEnvelope(
            max_classes=100,
            native_categorical=True,
            notes=(
                "The 100-class limit is architectural: the hypernetwork's first "
                "linear layer is sized from n_classes_limit, so the released "
                "checkpoints are frozen at 100. Upstream does not guard it - a "
                "101-class target fails inside F.one_hot with a bare torch error "
                "deep in the forward pass - so TabTune enforces it here. "
                "Dimensionality-agnostic by construction (evaluated from 4 to "
                "~20,000 features); the retrieval context is capped at 8,192 rows. "
                "Pretrained on classification only; regression is reached by "
                "transfer plus light fine-tuning."
            ),
        ),
        license=LicenseSpec(
            name="Apache-2.0",
            commercial_use_ok=True,
            requires_attribution=True,
            url="https://github.com/AI-sandbox/iLTM",
            notes=(
                "Code and weights are both Apache-2.0 and the Hugging Face "
                "repository is ungated. TabTune vendors a modified copy, so the "
                "licence text and change notices are retained under Apache-2.0 "
                "sections 4(b) and 4(c)."
            ),
        ),
        paper="https://arxiv.org/abs/2511.15941",
        weights="dbonet/iLTM",
    ),
    # ------------------------------------------------------- EXAONE Tabular
    ModelSpec(
        name="EXAONETabular",
        family="cross-axis-icl",
        # normalise_name() strips '-', '_', '.' and whitespace, so "exaone-tabular",
        # "EXAONE_Tabular" and "exaone tabular" already resolve to the canonical
        # name. Only the bare "EXAONE" spelling needs an entry of its own - it is
        # what the model package and LG AI Research's own materials call it.
        aliases=("EXAONE",),
        summary=(
            "LG AI Research in-context learner built on the Cross-axis Summary "
            "Transformer (CAST): per-row feature summaries and per-column row "
            "summaries exchanged across both table axes under SSMax-normalised "
            "attention. Only the classification checkpoint is published; "
            "regression needs a locally supplied weights file."
        ),
        classification_strategies=_ICL_CLS,
        regression_strategies=_REG_FT,
        finetune_modes=frozenset({"meta-learning", "sft", "turn_by_turn"}),
        # Not a strategy caveat: the regression code path is complete and tested,
        # but LG AI Research has published no regression checkpoint, so nothing
        # downloads and the wrapper raises FileNotFoundError without a local file.
        experimental=frozenset({"regression"}),
        preprocessor_key="exaone_special",
        envelope=CapabilityEnvelope(
            pretrained_rows=50_000,
            max_features=100,
            max_rows=100_000,
            native_nan=True,
            notes=(
                "All three of this model's ceilings are soft, and none of them "
                "raises: above 100,000 support rows the vendored fit randomly "
                "subsamples down to the limit, above 100 features it runs its "
                "attention-based selector and keeps the 100 highest-scoring "
                "columns, and above the classification head's 10-class capacity "
                "it decomposes the problem with an ECOC codebook, costing one "
                "full ensemble forward per codebook row. max_classes is "
                "therefore deliberately left None: it is a hard constraint that "
                "raises even in envelope_mode='warn', so declaring it would "
                "reject datasets this model handles by design. Values mirror "
                "SUPPORT_ROW_LIMIT / FEATURE_LIMIT / CLASS_CAPACITY in "
                "tabtune/models/exaone/backbone.py."
            ),
        ),
        license=LicenseSpec(
            name="EXAONE AI Model License Agreement 1.1 - NC",
            commercial_use_ok=False,
            url="https://huggingface.co/LG-AI-Research/EXAONE-Tabular",
            notes=(
                "Code and weights are licensed separately. The code is "
                "BSD-3-Clause-LG AI Research and permits commercial use; the "
                "weights are granted 'solely for research purposes' and the "
                "agreement expressly prohibits using the model, derivatives or "
                "output for any commercial purpose. LicenseSpec describes the "
                "weights, hence commercial_use_ok=False. A fine-tuned checkpoint "
                "is a Derivative under that agreement: still research-only, and "
                "its name must begin with 'EXAONE'."
            ),
        ),
        commercial_alternatives=_COMMERCIAL_FALLBACKS,
        # No paper yet - LG AI Research says a technical report will follow, so
        # this points at the source repository rather than inventing a citation.
        paper="https://github.com/LGAI-Research/EXAONE-Tabular",
        weights="LG-AI-Research/EXAONE-Tabular",
    ),
)
