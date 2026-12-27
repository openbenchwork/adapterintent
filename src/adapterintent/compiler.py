"""Compile intent specs into explicit, non-overlapping PEFT configurations."""

from __future__ import annotations

import re
from typing import Any

from .architectures import ModuleInfo, build_model, inventory
from .planner import resolve_pattern_value, select_targets
from .spec import IntentSpec

SUPPORTED_ATTENTION_RE = re.compile(
    r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
)


def compile_spec(
    spec: IntentSpec, module_inventory: dict[str, ModuleInfo] | None = None
) -> dict[str, Any]:
    """Freeze intended targets/ranks/alphas into an explicit config.

    The output uses exact full-path ``target_modules`` and escaped full-path
    rank/alpha pattern keys.  No two output pattern keys can match the same
    target and no layer/projection pattern is left to resolution order.
    """
    if module_inventory is None:
        model = build_model(spec.family, spec.model_config)
        module_inventory = inventory(model)
    selected = select_targets(spec, module_inventory)
    if not selected:
        raise ValueError(f"Spec {spec.id!r} selects no supported target modules")
    unsupported = [path for path in selected if not SUPPORTED_ATTENTION_RE.match(path)]
    if unsupported:
        raise ValueError(
            "Compiler supports dense attention projections only; unsupported: "
            f"{unsupported}"
        )
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    for path in selected:
        rank, _keys, _overlap = resolve_pattern_value(
            spec.rank_pattern, path, spec.r
        )
        alpha, _keys2, _overlap2 = resolve_pattern_value(
            spec.alpha_pattern, path, spec.lora_alpha
        )
        rank_int = int(rank)
        alpha_float = float(alpha)
        escaped = re.escape(path)
        if rank_int != int(spec.r):
            rank_pattern[escaped] = rank_int
        if alpha_float != float(spec.lora_alpha):
            alpha_pattern[escaped] = alpha_float
    return {
        "id": f"{spec.id}.compiled",
        "family": spec.family,
        "target_modules": selected,
        "r": int(spec.r),
        "lora_alpha": float(spec.lora_alpha),
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "exclude_modules": None,
        "layers_to_transform": None,
        "layers_pattern": None,
        "model_config": spec.model_config,
    }
