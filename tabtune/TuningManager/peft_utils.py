from __future__ import annotations

import inspect
import logging
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _find_linear_module_names(model: torch.nn.Module) -> List[str]:
    """
    Returns dotted module names for all nn.Linear submodules.
    """
    linear_names: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name:
            linear_names.append(name)
    return linear_names


def _collect_linear_items(model: torch.nn.Module) -> List[Tuple[nn.Module, str, str]]:
    """
    Returns list of (parent_module, attr_name, dotted_name) for every nn.Linear leaf.
    """
    items: List[Tuple[nn.Module, str, str]] = []

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in parent.named_children():
            dotted = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                items.append((parent, child_name, dotted))
            else:
                _walk(child, dotted)

    _walk(model)
    return items


@dataclass(frozen=True)
class LoraTargetConfig:
    target_substrings: Sequence[str]
    task_type: str = "FEATURE_EXTRACTION"
    functional_weight_substrings: Sequence[str] = ()

MODEL_LORA_TARGETS: Dict[str, LoraTargetConfig] = {
    "TabPFN": LoraTargetConfig(
        target_substrings=(
            "encoder.5.layer",
            "y_encoder.2.layer",
            "transformer_encoder.layers",
            "decoder_dict.standard.0",
            "decoder_dict.standard.2",
            "feature_positional_embedding_embeddings",
        ),
    ),

    "TabICL": LoraTargetConfig(
        target_substrings=(
            "col_embedder.tf_col",
            "col_embedder.in_linear",
            "col_embedder.out_w",
            "col_embedder.out_b",
            "row_interactor",
            "icl_predictor.tf_icl",
            "icl_predictor.decoder",
            # Exclude y_encoder as it has dynamic dimensions based on num_classes
        ),
    ),
    "OrionMSP": LoraTargetConfig(
        target_substrings=(
            "col_embedder.tf_col",
            "col_embedder.in_linear",
            "col_embedder.out_w",
            "col_embedder.out_b",
            "row_interactor",
            "icl_predictor.tf_icl",
            "icl_predictor.decoder",
            # Exclude y_encoder as it has dynamic dimensions based on num_classes
        ),
    ),
    "OrionBix": LoraTargetConfig(
        target_substrings=(
            "col_embedder.tf_col",
            "col_embedder.in_linear",
            "col_embedder.out_w",
            "col_embedder.out_b",
            "row_interactor",
            "icl_predictor.tf_icl",
            "icl_predictor.decoder",
            "biaxial",
            # Exclude y_encoder as it has dynamic dimensions based on num_classes
        ),
    ),
    "TabDPT": LoraTargetConfig(
        target_substrings=(
            "transformer_encoder",
            "encoder",
            "y_encoder",
            "head",
        ),
    ),
    "Mitra": LoraTargetConfig(
        target_substrings=(
            "x_embedding",
            "layers",
            "final_layer",
        ),
    ),

    "MitraV2": LoraTargetConfig(
        target_substrings=(
            "x_embedding",
            "layers",
            "final_layer",
        ),
    ),
    "ConTextTab": LoraTargetConfig(
        target_substrings=(
            "in_context_encoder",
            "dense",
            "output_head",
            "embeddings",
        ),
    ),


    "Causilo": LoraTargetConfig(
        target_substrings=(
            "projection",
            "output",
            "value",
            "gate",
        ),
        functional_weight_substrings=("projection",),
    ),

    "TabLDM": LoraTargetConfig(
        target_substrings=(
            "linear1",
            "linear2",
            "attn_res_projs",
            "in_linear",
            "ssmax_layer",
            "decoder",
            "out_proj",
        ),
        functional_weight_substrings=("out_proj",),
    ),

    # qkv_lin is sliced and applied with F.linear, so it needs the functional wrapper.
    "KumoTabular": LoraTargetConfig(
        target_substrings=("qkv_lin", "out_lin", "mlp"),
        functional_weight_substrings=("qkv_lin",),
    ),
    "LimiXv2": LoraTargetConfig(
        target_substrings=(
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    ),

    "TabAbax": LoraTargetConfig(
        target_substrings=("linear1", "linear2", "out_proj", "projection", "decoder"),
        functional_weight_substrings=("out_proj", "projection"),
    ),

    # FirePFN: projections of the Hydra2 / linear-attention / GatedDeltaNet mixers, the
    # query/context projections, the cross-attention and the decoder's hidden layer.
    "FirePFN": LoraTargetConfig(
        target_substrings=(
            "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "g_proj",
            "query_proj", "context_proj", "decoder.0",
        ),
    ),

    # Block projections are also read as tensors (rotary bmm weights, F.linear, fused kernels).
    "LightPFN": LoraTargetConfig(
        target_substrings=("attn.q", "attn.kv", "attn.out", "mlp.fc1", "mlp.fc2",
                           "decoder.q", "decoder.k", "head.net"),
        functional_weight_substrings=("attn.q", "attn.kv", "attn.out", "mlp.fc1", "mlp.fc2"),
    ),

    # Attention projections and feed-forward layers of every alternating attention block.
    "PredictLM": LoraTargetConfig(
        target_substrings=("q_proj", "k_proj", "v_proj", "o_proj", "ffn"),
    ),

    # qkv is sliced and applied with F.linear for cross-attention, so it needs the functional wrapper.
    # Causilo 1.5: packed Q/K/V ("projection") is sliced into F.linear.
    "Causilo15": LoraTargetConfig(
        target_substrings=("projection", "output", "value", "gate"),
        functional_weight_substrings=("projection",),
    ),

    "Inpriora": LoraTargetConfig(
        target_substrings=(
            "attention.qkv",
            "attention.out",
            "kv",
            "context_q",
            "query_q",
            "context_out",
            "query_out",
            "feed_forward.expand",
            "feed_forward.contract",
        ),
        functional_weight_substrings=("qkv",),
    ),

    # Nori: the attention projections are raw Parameters (qkv_proj_weight,
    # out_proj_weight), not nn.Linear, so tabtune.models.nori.tabtune_support
    # adds LoRA to them itself; this entry covers the nn.Linear layers.
    "Nori": LoraTargetConfig(
        target_substrings=("w_up", "w_gate", "w_down", "target_mix", "cell_to_row",
                           "reg_y_decoder"),
    ),

    "TabPFNv35Fast": LoraTargetConfig(
        target_substrings=(
            "q_projection",
            "k_projection",
            "v_projection",
            "out_projection",
            "x_embed",
            "icl_blocks",
        ),
    ),

    "TabPFNv35": LoraTargetConfig(
        target_substrings=(
            "q_projection",
            "k_projection",
            "v_projection",
            "out_projection",
            "x_embed",
            "icl_blocks",
        ),
    ),

    "TabPFNv3": LoraTargetConfig(
        target_substrings=(
            "q_projection",
            "k_projection",
            "v_projection",
            "out_projection",
            "x_embed",
            "icl_blocks",
            "feature_distribution_embedder",
            "column_aggregator",
        ),
    ),

    "TabFM": LoraTargetConfig(
        target_substrings=(
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "linear1",
            "linear1_gate",
            "linear2",
            "in_linear",
            "in_linear_cat",
            "out_w",
            "tf_col",
            "tf_row",
            "tf_icl",
            "cell_embedder",
            "col_embedder",
            "row_interactor",
            "icl_predictor.decoder",
        ),
    ),

    "ILTM": LoraTargetConfig(
        target_substrings=(
            "hypernetworks",
            "hn_emb_to_weights",
        ),
    ),
   
    "EXAONETabular": LoraTargetConfig(
        target_substrings=(
            "query_weight",
            "key_weight",
            "value_weight",
            "output_weight",
            "expansion_weight",
            "projection_weight",
        ),
    ),
}


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base_linear
        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.r = r
        self.scaling = alpha / r if r > 0 else 0.0
        self.lora_A = nn.Linear(in_features, r, bias=False) if r > 0 else None
        self.lora_B = nn.Linear(r, out_features, bias=False) if r > 0 else None
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        if self.lora_A is not None and self.lora_B is not None:
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
            device = next(base_linear.parameters()).device
            dtype = next(base_linear.parameters()).dtype
            self.lora_A.to(device=device, dtype=dtype)
            self.lora_B.to(device=device, dtype=dtype)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:  
        base_out = self.base(x)
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return base_out
        x_lora = x.to(dtype=self.lora_A.weight.dtype) if x.dtype != self.lora_A.weight.dtype else x
        lora_out = self.lora_B(self.lora_A(self.dropout(x_lora))) * self.scaling
        return base_out + lora_out

    @property
    def weight(self):  
        return self.base.weight

    @property
    def bias(self):  
        return self.base.bias


class FunctionalWeightLoRALinear(LoRALinear):
    """LoRA wrapper for leaves read as ``layer.weight`` instead of called.

    ``LoRALinear`` adds its delta in ``forward``. A caller that only takes the
    weight tensor - ``F.linear(x, self.out_proj.weight, self.out_proj.bias)``,
    or a functional attention call - never runs that, so the adapters would
    have no effect at all. Merging the delta into ``weight`` covers both
    consumption styles and stays differentiable in the adapters.

    The merge is recomputed per read, which is an ``r x out x in`` matmul: cheap
    next to the attention it feeds.
    """

    @property
    def weight(self):  
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return self.base.weight
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        return self.base.weight + delta.to(self.base.weight.dtype)


def _should_wrap(name: str, targets: Sequence[str]) -> bool:
    lowered = name.lower()
    return any(tok.lower() in lowered for tok in targets)


def inject_custom_lora_into_linear_layers(
    model: nn.Module,
    target_names: Optional[Sequence[str]] = None,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    exclude_patterns: Optional[Sequence[str]] = None,
    functional_weight_patterns: Optional[Sequence[str]] = None,
) -> nn.Module:
    """Inject LoRA adapters into linear layers, optionally excluding certain patterns.

    Leaves matching ``functional_weight_patterns`` get
    :class:`FunctionalWeightLoRALinear` instead of :class:`LoRALinear`, for
    modules whose weight is consumed as a tensor rather than by calling them.
    """
    items = _collect_linear_items(model)
    tokens = [t.lower() for t in target_names or ()]
    exclude_tokens = [e.lower() for e in exclude_patterns or ()]
    functional_tokens = [f.lower() for f in functional_weight_patterns or ()]

    wrapped_count = 0
    for parent, attr, dotted in items:
        if tokens and not _should_wrap(dotted, tokens):
            continue
        if exclude_tokens and _should_wrap(dotted, exclude_tokens):
            continue
        base_linear = getattr(parent, attr)
        wrapper = (
            FunctionalWeightLoRALinear
            if functional_tokens and _should_wrap(dotted, functional_tokens)
            else LoRALinear
        )
        setattr(parent, attr, wrapper(base_linear, r=r, alpha=alpha, dropout=dropout))
        wrapped_count += 1

    return model


def resolve_lora_targets(
    model_name: str,
    model: nn.Module,
    override: Optional[Sequence[str]] = None,
) -> Sequence[str]:
    if override:
        return override
    config = MODEL_LORA_TARGETS.get(model_name)
    if config is None:
        try:
            from ..registry import get_model_spec

            spec = get_model_spec(model_name)
            for candidate in (spec.name, *spec.aliases):
                config = MODEL_LORA_TARGETS.get(candidate)
                if config is not None:
                    logger.debug(
                        "[PEFT] Resolved LoRA targets for %r via alias %r",
                        model_name,
                        candidate,
                    )
                    break
        except Exception:  # unregistered model, or registry unavailable
            config = None

    if config is None:
        logger.info(
            "[PEFT] No LoRA target table for %r; adapting all linear layers. "
            "Add a MODEL_LORA_TARGETS entry to target specific modules.",
            model_name,
        )
        return _find_linear_module_names(model)
    # Only keep leaves that actually exist
    leaf_names = _find_linear_module_names(model)
    resolved: List[str] = []
    for token in config.target_substrings:
        for leaf in leaf_names:
            if token.lower() in leaf.lower():
                resolved.append(leaf)
    return resolved or leaf_names


def apply_tabular_lora(
    model_name: str,
    model: nn.Module,
    peft_config: Optional[Dict] = None,
) -> nn.Module:
    if peft_config is None:
        peft_config = {}
    r = peft_config.get("r", 8)
    alpha = peft_config.get("lora_alpha", 16)
    dropout = peft_config.get("lora_dropout", 0.05)
    target_modules = resolve_lora_targets(model_name, model, peft_config.get("target_modules"))
    functional_weight_patterns = peft_config.get("functional_weight_modules")
    if functional_weight_patterns is None:
        table_entry = MODEL_LORA_TARGETS.get(model_name)
        functional_weight_patterns = (
            table_entry.functional_weight_substrings if table_entry else ()
        )
    
    # Model-specific exclusions for modules with dynamic dimensions
    exclude_patterns = []
    if model_name in ["TabICL", "OrionMSP", "OrionBix"]:
        exclude_patterns = ["y_encoder"]
    elif model_name == "Causilo":
        # head rows are class slots / ECOC symbols; *target* projections embed labels.
        exclude_patterns = ["head", "target"]
    elif model_name == "Causilo15":
        # As Causilo, plus the learned query gains (QueryScale) on every attention.
        exclude_patterns = ["head", "target", "scaling"]
    elif model_name in ("TabPFNv3", "TabPFNv35", "TabPFNv35Fast"):
        exclude_patterns = ["col_y_encoder", "icl_y_encoder", "y_encoder"]
    elif model_name == "TabLDM":
        exclude_patterns = ["y_encoder", "router"]
    elif model_name == "KumoTabular":
        # cell embeddings are read as tensors; y_lin rows are class slots.
        exclude_patterns = ["cell_embedding", "y_lin", "query_scaling"]
    elif model_name == "LimiXv2":
        # scale_linear.weight is read functionally.
        exclude_patterns = ["scale_linear"]
    elif model_name == "TabAbax":
        # y_encoder rows are class slots the ensemble shifts; QASSMax gates scale attention.
        exclude_patterns = ["y_encoder", "ssmax_layer"]
    elif model_name == "FirePFN":
        # Frozen Kumo encoder; label embedding (class slots, applied to one-hot labels);
        # SSM / DeltaNet / linear-attention gate and decay projections; Hydra2's fc_D.
        exclude_patterns = ["table_encoder", "col_y_encoder", "dt_proj", "a_proj", "b_proj",
                            "trap_proj", "decay_proj", "fc_d"]
    elif model_name == "LightPFN":
        # softmax-scaling gates, regression label projections, cell/categorical embedders.
        exclude_patterns = ["scaling", "label", "cells.", "cat_stats"]
    elif model_name == "PredictLM":
        # Class-slot / target-value embeddings and the class-slot / fixed-bin output heads.
        exclude_patterns = ["class_embed", "y_embed", "cls_head", "reg_head"]
    elif model_name == "Inpriora":
        # label_embedding rows are class slots / the target embedding; query_mlp and
        # fusion_gate are gates; head rows are class slots / regression buckets.
        exclude_patterns = ["label_embedding", "query_mlp", "fusion_gate", "head"]
    elif model_name == "Nori":
        # target encoders embed y; QASSMax MLPs gate the attention temperature.
        exclude_patterns = ["y_encoder", "target_encoder", "target_aware", "qassmax"]
    elif model_name == "EXAONETabular":
        exclude_patterns = ["classification_heads"]
    elif model_name == "TabDPT":
        # v1.3: cls_y_encoders rows are class slots the ensemble permutes; q_gate is the
        # per-head sigmoid output gate of every attention block.
        exclude_patterns = ["cls_y_encoders", "q_gate"]


    return inject_custom_lora_into_linear_layers(
        model,
        target_names=target_modules,
        r=r,
        alpha=alpha,
        dropout=dropout,
        exclude_patterns=exclude_patterns,
        functional_weight_patterns=functional_weight_patterns,
    )

