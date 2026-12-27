"""Metadata-only architecture construction with PyTorch's meta device.

No weight data is allocated or downloaded. Small local Transformers configs are
instantiated inside ``torch.device("meta")`` and used only for module names and
shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

FAMILY_TO_CONFIG_CLASS = {
    "llama": LlamaConfig,
    "qwen2": Qwen2Config,
    "qwen3_moe": Qwen3MoeConfig,
    "mistral": MistralConfig,
}

FAMILY_TO_MODEL_CLASS = {
    "llama": LlamaForCausalLM,
    "qwen2": Qwen2ForCausalLM,
    "qwen3_moe": Qwen3MoeForCausalLM,
    "mistral": MistralForCausalLM,
}

FAMILIES = tuple(FAMILY_TO_MODEL_CLASS)


@dataclass(frozen=True)
class ModuleInfo:
    """A linear module discovered from a meta-device architecture."""

    name: str
    in_features: int
    out_features: int


def default_model_config(family: str) -> dict[str, Any]:
    """Return a small deterministic metadata-only model configuration."""
    if family not in FAMILY_TO_CONFIG_CLASS:
        raise ValueError(f"Unsupported architecture family: {family!r}")
    cfg: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    if family == "qwen3_moe":
        cfg.update(
            {
                "moe_intermediate_size": 32,
                "num_experts": 2,
                "num_experts_per_tok": 1,
            }
        )
    return cfg


def build_model(family: str, model_config: dict[str, Any] | None = None) -> nn.Module:
    """Instantiate a Transformers model on the meta device (no tensors/data)."""
    if family not in FAMILY_TO_CONFIG_CLASS:
        raise ValueError(f"Unsupported architecture family: {family!r}")
    config_cls = FAMILY_TO_CONFIG_CLASS[family]
    model_cls = FAMILY_TO_MODEL_CLASS[family]
    merged = default_model_config(family)
    if model_config is not None:
        merged.update(model_config)
    # Drop unknown keys early with a clear error if a fixture is malformed.
    config = config_cls(**merged)
    with torch.device("meta"):
        model = model_cls(config)
    return model


def assert_meta_only(model: nn.Module) -> bool:
    """Return True iff every parameter/buffer of the model lives on meta."""
    tensors = list(model.parameters()) + list(model.buffers())
    return bool(tensors) and all(t.device.type == "meta" for t in tensors)


def inventory(model: nn.Module) -> dict[str, ModuleInfo]:
    """Map full module paths to linear shape metadata."""
    result: dict[str, ModuleInfo] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            result[name] = ModuleInfo(
                name=name,
                in_features=int(module.in_features),
                out_features=int(module.out_features),
            )
    return result


def module_names(model: nn.Module) -> list[str]:
    """All named module paths (including the root empty path)."""
    return [name for name, _ in model.named_modules()]


def attention_projection_paths(family: str) -> list[str]:
    """Supported dense attention projection paths for a small 4-layer model."""
    layers = int(default_model_config(family)["num_hidden_layers"])
    projections = ("q_proj", "k_proj", "v_proj", "o_proj")
    return [
        f"model.layers.{layer}.self_attn.{proj}"
        for layer in range(layers)
        for proj in projections
    ]
