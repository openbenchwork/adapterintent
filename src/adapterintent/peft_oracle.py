"""Real PEFT execution and observation on metadata-only meta-device models."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

from peft import LoraConfig, get_peft_model

from .architectures import assert_meta_only, build_model
from .spec import IntentSpec


def lora_config_from_spec(spec: IntentSpec) -> LoraConfig:
    """Convert an intent spec into a real PEFT LoraConfig."""
    return LoraConfig(
        r=int(spec.r),
        lora_alpha=spec.lora_alpha,
        target_modules=copy.deepcopy(spec.target_modules),
        exclude_modules=copy.deepcopy(spec.exclude_modules),
        rank_pattern=copy.deepcopy(spec.rank_pattern),
        alpha_pattern=copy.deepcopy(spec.alpha_pattern),
        layers_to_transform=copy.deepcopy(spec.layers_to_transform),
        layers_pattern=copy.deepcopy(spec.layers_pattern),
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=False,
    )


def lora_config_from_dict(data: dict[str, Any]) -> LoraConfig:
    """Build a real LoraConfig from serialized config fields."""
    return LoraConfig(
        r=int(data["r"]),
        lora_alpha=data["lora_alpha"],
        target_modules=copy.deepcopy(data["target_modules"]),
        exclude_modules=copy.deepcopy(data.get("exclude_modules")),
        rank_pattern=copy.deepcopy(data.get("rank_pattern") or {}),
        alpha_pattern=copy.deepcopy(data.get("alpha_pattern") or {}),
        layers_to_transform=copy.deepcopy(data.get("layers_to_transform")),
        layers_pattern=copy.deepcopy(data.get("layers_pattern")),
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=False,
    )


def extract_observed_manifest(peft_model: Any, manifest_id: str | None = None) -> dict[str, Any]:
    """Read target paths, ranks, alphas, scales and params from a PEFT model."""
    entries: dict[str, dict[str, Any]] = {}
    for full_name, module in peft_model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        lora_a = getattr(module, "lora_A", None)
        if lora_a is None or "default" not in lora_a:
            continue
        if full_name.startswith("base_model.model."):
            target = full_name[len("base_model.model.") :]
        elif full_name.startswith("base_model."):
            target = full_name[len("base_model.") :]
        else:
            target = full_name
        a_weight = lora_a["default"].weight
        b_weight = module.lora_B["default"].weight
        rank = int(module.r["default"])
        alpha = float(module.lora_alpha["default"])
        scaling = float(module.scaling["default"])
        trainable_params = int(a_weight.numel() + b_weight.numel())
        entries[target] = {
            "target": target,
            "rank": rank,
            "alpha": alpha,
            "scaling": scaling,
            "trainable_params": trainable_params,
        }
    targets = [entries[key] for key in sorted(entries)]
    return {
        "id": manifest_id,
        "architecture": None,
        "targets": targets,
        "total_trainable_params": int(
            sum(entry["trainable_params"] for entry in targets)
        ),
    }


def observe_spec(spec: IntentSpec) -> dict[str, Any]:
    """Build a meta-device model, apply real PEFT, and observe the manifest."""
    model = build_model(spec.family, spec.model_config)
    meta_before = assert_meta_only(model)
    config = lora_config_from_spec(spec)
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = get_peft_model(model, config)
    for item in caught:
        captured.append(f"{item.category.__name__}: {item.message}")
    meta_after = assert_meta_only(peft_model)
    manifest = extract_observed_manifest(peft_model, manifest_id=spec.id)
    manifest["architecture"] = spec.family
    manifest["warnings"] = captured
    manifest["meta_only"] = bool(meta_before and meta_after)
    manifest["peft_targeted_module_names"] = sorted(
        getattr(peft_model.base_model, "targeted_module_names", set())
    )
    return manifest


def observe_lora_config(
    family: str,
    model_config: dict[str, Any] | None,
    config: LoraConfig,
    manifest_id: str | None = None,
) -> dict[str, Any]:
    """Apply an already-built (or reloaded) LoraConfig to a fresh meta model."""
    model = build_model(family, model_config)
    meta_before = assert_meta_only(model)
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = get_peft_model(model, copy.deepcopy(config))
    for item in caught:
        captured.append(f"{item.category.__name__}: {item.message}")
    meta_after = assert_meta_only(peft_model)
    manifest = extract_observed_manifest(peft_model, manifest_id=manifest_id)
    manifest["architecture"] = family
    manifest["warnings"] = captured
    manifest["meta_only"] = bool(meta_before and meta_after)
    return manifest


def save_and_reload_lora_config(config: LoraConfig, directory: str | Path) -> LoraConfig:
    """Use PEFT's real adapter_config.json writer/reader."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(path)
    return LoraConfig.from_pretrained(path)


def _plain_collection(value: Any) -> Any:
    if isinstance(value, (set, tuple)):
        return sorted(value)
    return value


def spec_dict_from_lora_config(
    config: LoraConfig,
    family: str,
    model_config: dict[str, Any] | None,
    spec_id: str,
) -> dict[str, Any]:
    """Convert a live/reloaded PEFT LoraConfig into an IntentSpec dict."""
    return {
        "id": spec_id,
        "family": family,
        "target_modules": _plain_collection(copy.deepcopy(config.target_modules)),
        "r": int(config.r),
        "lora_alpha": float(config.lora_alpha),
        "rank_pattern": dict(config.rank_pattern or {}),
        "alpha_pattern": dict(config.alpha_pattern or {}),
        "exclude_modules": _plain_collection(copy.deepcopy(config.exclude_modules)),
        "layers_to_transform": _plain_collection(
            copy.deepcopy(config.layers_to_transform)
        ),
        "layers_pattern": copy.deepcopy(config.layers_pattern),
        "model_config": copy.deepcopy(model_config),
    }
