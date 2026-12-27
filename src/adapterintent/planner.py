"""Intent planning and issue detection.

The planner computes the manifest a user declares, independently from PEFT's
runtime state.  Issues are detected either from the specification alone
(unmatched expressions / overlapping patterns) or by comparing the intended
selection against a real PEFT observed manifest (dropped scope and manifest
drift).
"""

from __future__ import annotations

import math
import re
from typing import Any

from .architectures import ModuleInfo, default_model_config
from .spec import IntentSpec


def pattern_matches(pattern: str, module_path: str) -> bool:
    """PEFT's ``get_pattern_key`` suffix-regex semantics."""
    try:
        return re.match(rf"(.*\.)?({pattern})$", module_path) is not None
    except re.error:
        return False


def _layer_index(module_path: str, layers_pattern: str | list[str] | None = None) -> int | None:
    """Mirror PEFT's first-numbered-segment layer index extraction."""
    match = None
    if layers_pattern is None or (
        isinstance(layers_pattern, list) and len(layers_pattern) == 0
    ):
        match = re.match(r".*?\.[^.]*\.(?P<idx>\d+)\.", module_path)
    else:
        patterns = [layers_pattern] if isinstance(layers_pattern, str) else layers_pattern
        for pattern in patterns:
            match = re.match(rf"(?:^|.*?\.){pattern}\.(?P<idx>\d+)\.", module_path)
            if match is not None:
                break
    if match is None:
        return None
    return int(match.group("idx"))


def _layer_filter(spec: IntentSpec) -> set[int] | None:
    value = spec.layers_to_transform
    if value is None:
        return None
    if isinstance(value, int):
        return {value}
    if len(value) == 0:
        return None
    return {int(v) for v in value}


def _in_layer_scope(spec: IntentSpec, module_path: str) -> bool:
    allowed = _layer_filter(spec)
    if allowed is None:
        return True
    idx = _layer_index(module_path, spec.layers_pattern)
    return idx is not None and idx in allowed


def _is_excluded(path: str, exclude: str | list[str] | None) -> bool:
    if not exclude:
        return False
    if isinstance(exclude, str):
        return re.fullmatch(exclude, path) is not None
    return path in exclude or any(path.endswith(f".{item}") for item in exclude)


def target_expression_counts(spec: IntentSpec, inventory: dict[str, ModuleInfo]) -> dict[str, int]:
    """Number of linear modules matched by each target expression before filters."""
    paths = sorted(inventory)
    if isinstance(spec.target_modules, str):
        if spec.target_modules.lower() == "all-linear":
            return {"all-linear": len(paths)}
        try:
            count = sum(1 for p in paths if re.fullmatch(spec.target_modules, p) is not None)
        except re.error:
            count = 0
        return {spec.target_modules: count}
    counts: dict[str, int] = {}
    for item in spec.target_modules:
        counts[item] = sum(
            1 for p in paths if p == item or p.endswith(f".{item}")
        )
    return counts


def select_targets(spec: IntentSpec, inventory: dict[str, ModuleInfo]) -> list[str]:
    """Resolve the declared target selection with intended semantics.

    Unlike PEFT's historical regex branch, the declared intent applies
    ``layers_to_transform`` consistently to both list and regex target forms.
    """
    paths = sorted(inventory)
    if isinstance(spec.target_modules, str):
        if spec.target_modules.lower() == "all-linear":
            matched = paths
        else:
            try:
                matched = [
                    p for p in paths if re.fullmatch(spec.target_modules, p) is not None
                ]
            except re.error:
                matched = []
    else:
        matched = [
            p
            for p in paths
            if p in spec.target_modules
            or any(p.endswith(f".{item}") for item in spec.target_modules)
        ]
    selected = [
        p
        for p in matched
        if not _is_excluded(p, spec.exclude_modules) and _in_layer_scope(spec, p)
    ]
    return sorted(set(selected))


def resolve_pattern_value(
    patterns: dict[str, Any], module_path: str, default: Any
) -> tuple[Any, list[str], bool]:
    """Resolve a rank/alpha pattern entry for a module path.

    Returns ``(value, matched_keys, overlap)``.  When several keys match, the
    deterministic intended-resolution policy used by the compiler is
    longest-key-first with lexicographic tie-break (documented in
    docs/methodology.md); overlap itself is still reported as an issue.
    """
    matching = [key for key in patterns if pattern_matches(key, module_path)]
    if not matching:
        return default, [], False
    if len(matching) == 1:
        return patterns[matching[0]], matching, False
    chosen = sorted(matching, key=lambda key: (-len(key), key))[0]
    return patterns[chosen], matching, True


def build_manifest(
    spec: IntentSpec,
    inventory: dict[str, ModuleInfo],
    manifest_id: str | None = None,
) -> dict[str, Any]:
    """Build the explicit layer-by-layer intended manifest."""
    selected = select_targets(spec, inventory)
    targets: list[dict[str, Any]] = []
    for path in selected:
        rank, rank_keys, rank_overlap = resolve_pattern_value(
            spec.rank_pattern, path, spec.r
        )
        alpha, alpha_keys, alpha_overlap = resolve_pattern_value(
            spec.alpha_pattern, path, spec.lora_alpha
        )
        info = inventory[path]
        # LoRA on nn.Linear: A is (r, in_features), B is (out_features, r).
        trainable_params = int(rank) * (info.in_features + info.out_features)
        entry: dict[str, Any] = {
            "target": path,
            "rank": int(rank),
            "alpha": float(alpha),
            "scaling": float(alpha) / float(rank),
            "trainable_params": int(trainable_params),
        }
        if rank_overlap:
            entry["rank_pattern_keys_matched"] = rank_keys
        if alpha_overlap:
            entry["alpha_pattern_keys_matched"] = alpha_keys
        targets.append(entry)
    return {
        "id": manifest_id if manifest_id is not None else spec.id,
        "architecture": spec.family,
        "targets": targets,
        "total_trainable_params": int(
            sum(entry["trainable_params"] for entry in targets)
        ),
    }


def manifest_core(manifest: dict[str, Any]) -> dict[str, Any]:
    """Comparable core of a manifest (targets, ranks, alphas, scales, params)."""
    return {
        "architecture": manifest.get("architecture"),
        "targets": [
            {
                "target": target["target"],
                "rank": int(target["rank"]),
                "alpha": float(target["alpha"]),
                "scaling": float(target["scaling"]),
                "trainable_params": int(target["trainable_params"]),
            }
            for target in sorted(manifest["targets"], key=lambda t: t["target"])
        ],
        "total_trainable_params": int(manifest.get("total_trainable_params", 0)),
    }


def manifests_match(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    atol: float = 1e-12,
) -> bool:
    """Compare two manifests on target paths, ranks, alphas, scales, params."""
    left_core = manifest_core(left)
    right_core = manifest_core(right)
    if left_core["architecture"] != right_core["architecture"]:
        return False
    if left_core["total_trainable_params"] != right_core["total_trainable_params"]:
        return False
    left_targets = {t["target"]: t for t in left_core["targets"]}
    right_targets = {t["target"]: t for t in right_core["targets"]}
    if set(left_targets) != set(right_targets):
        return False
    for path, left_entry in left_targets.items():
        right_entry = right_targets[path]
        if left_entry["rank"] != right_entry["rank"]:
            return False
        if left_entry["trainable_params"] != right_entry["trainable_params"]:
            return False
        if not math.isclose(
            left_entry["alpha"], right_entry["alpha"], rel_tol=0.0, abs_tol=atol
        ):
            return False
        if not math.isclose(
            left_entry["scaling"], right_entry["scaling"], rel_tol=0.0, abs_tol=atol
        ):
            return False
    return True


def is_scoped_expression(
    spec: IntentSpec, inventory: dict[str, ModuleInfo]
) -> bool:
    """True when intended selection covers a proper non-empty subset of layers."""
    selected = select_targets(spec, inventory)
    if not selected:
        return False
    layers = {
        idx
        for idx in (_layer_index(path, spec.layers_pattern) for path in selected)
        if idx is not None
    }
    model_cfg = spec.model_config or default_model_config(spec.family)
    total_layers = int(model_cfg["num_hidden_layers"])
    return 0 < len(layers) < total_layers


def has_pattern_overlap(spec: IntentSpec, inventory: dict[str, ModuleInfo]) -> bool:
    """True when multiple rank/alpha pattern keys match one selected target."""
    for path in select_targets(spec, inventory):
        rank_matches = [k for k in spec.rank_pattern if pattern_matches(k, path)]
        alpha_matches = [k for k in spec.alpha_pattern if pattern_matches(k, path)]
        if len(rank_matches) > 1 or len(alpha_matches) > 1:
            return True
    return False


def detect_issues(
    spec: IntentSpec,
    inventory: dict[str, ModuleInfo],
    observed_manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect scope, overlap and target-resolution defects for a spec."""
    issues: list[dict[str, Any]] = []
    selected = select_targets(spec, inventory)
    selected_set = set(selected)

    counts = target_expression_counts(spec, inventory)
    for expression, count in counts.items():
        if count == 0:
            issues.append(
                {
                    "code": "unmatched_target",
                    "message": f"target expression matched no linear module: {expression!r}",
                    "details": {"expression": expression},
                }
            )
    if not selected:
        issues.append(
            {
                "code": "no_targets_selected",
                "message": "target resolution selected no modules",
                "details": {},
            }
        )

    for pattern_kind, patterns in (
        ("rank", spec.rank_pattern),
        ("alpha", spec.alpha_pattern),
    ):
        for key in patterns:
            if not any(pattern_matches(key, path) for path in selected):
                issues.append(
                    {
                        "code": "unmatched_pattern",
                        "message": (
                            f"{pattern_kind}_pattern key matched no selected target: {key!r}"
                        ),
                        "details": {"pattern_kind": pattern_kind, "key": key},
                    }
                )

    for path in selected:
        for pattern_kind, patterns, code in (
            ("rank", spec.rank_pattern, "overlapping_rank_pattern"),
            ("alpha", spec.alpha_pattern, "overlapping_alpha_pattern"),
        ):
            matching = [key for key in patterns if pattern_matches(key, path)]
            if len(matching) > 1:
                issues.append(
                    {
                        "code": code,
                        "message": (
                            f"multiple {pattern_kind}_pattern keys match {path}: {matching}"
                        ),
                        "details": {
                            "target": path,
                            "keys": matching,
                            "values": [patterns[key] for key in matching],
                        },
                    }
                )

    if observed_manifest is not None:
        observed_targets = {
            entry["target"]: entry for entry in observed_manifest.get("targets", [])
        }
        observed_set = set(observed_targets)
        extra = sorted(observed_set - selected_set)
        missing = sorted(selected_set - observed_set)
        if extra or missing:
            issues.append(
                {
                    "code": "dropped_scope",
                    "message": (
                        "PEFT resolved target paths differ from intended scope "
                        f"(extra={len(extra)}, missing={len(missing)})"
                    ),
                    "details": {"extra_targets": extra, "missing_targets": missing},
                }
            )
        for entry in build_manifest(spec, inventory)["targets"]:
            path = entry["target"]
            observed = observed_targets.get(path)
            if observed is None:
                continue
            mismatches: dict[str, Any] = {}
            if int(observed["rank"]) != int(entry["rank"]):
                mismatches["rank"] = {"intended": entry["rank"], "observed": observed["rank"]}
            if not math.isclose(
                float(observed["alpha"]),
                float(entry["alpha"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                mismatches["alpha"] = {
                    "intended": entry["alpha"],
                    "observed": observed["alpha"],
                }
            if not math.isclose(
                float(observed["scaling"]),
                float(entry["scaling"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                mismatches["scaling"] = {
                    "intended": entry["scaling"],
                    "observed": observed["scaling"],
                }
            if mismatches:
                issues.append(
                    {
                        "code": "manifest_mismatch",
                        "message": f"PEFT effective manifest differs for {path}",
                        "details": {"target": path, "mismatches": mismatches},
                    }
                )
    return issues
