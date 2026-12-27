"""Compare planner manifests with real PEFT observations on 80 controls (S3)."""

from __future__ import annotations

import json
import math

from _common import write_report

from adapterintent.architectures import build_model, inventory
from adapterintent.matrix import build_matrix
from adapterintent.peft_oracle import observe_spec
from adapterintent.planner import build_manifest


def _compare(intended: dict, observed: dict) -> dict:
    intended_map = {t["target"]: t for t in intended["targets"]}
    observed_map = {t["target"]: t for t in observed["targets"]}
    paths_match = set(intended_map) == set(observed_map)
    ranks_match = paths_match
    alphas_match = paths_match
    scales_match = paths_match
    params_match = paths_match
    if paths_match:
        for path, expected in intended_map.items():
            actual = observed_map[path]
            ranks_match = ranks_match and int(expected["rank"]) == int(actual["rank"])
            alphas_match = alphas_match and math.isclose(
                float(expected["alpha"]), float(actual["alpha"]), rel_tol=0.0, abs_tol=1e-12
            )
            scales_match = scales_match and math.isclose(
                float(expected["scaling"]),
                float(actual["scaling"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            params_match = params_match and int(expected["trainable_params"]) == int(
                actual["trainable_params"]
            )
    return {
        "paths_match": paths_match,
        "ranks_match": ranks_match,
        "alphas_match": alphas_match,
        "scales_match": scales_match,
        "params_match": params_match,
        "exact_match": bool(paths_match and ranks_match and scales_match),
        "all_fields_match": bool(
            paths_match and ranks_match and alphas_match and scales_match and params_match
        ),
    }


def main() -> dict:
    cases = [case for case in build_matrix() if case.subset == "control"]
    field_counts = {
        "target_paths": 0,
        "ranks": 0,
        "alphas": 0,
        "scales": 0,
        "trainable_params": 0,
        "all_fields": 0,
    }
    exact_matches = 0
    per_family: dict[str, dict[str, int]] = {}
    mismatches = []
    meta_only_all = True
    for case in cases:
        spec = case.spec
        model = build_model(spec.family, spec.model_config)
        inv = inventory(model)
        intended = build_manifest(spec, inv)
        observed = observe_spec(spec)
        meta_only_all = meta_only_all and bool(observed.get("meta_only"))
        result = _compare(intended, observed)
        per_family.setdefault(spec.family, {"total": 0, "exact_matches": 0})
        per_family[spec.family]["total"] += 1
        if result["exact_match"]:
            exact_matches += 1
            per_family[spec.family]["exact_matches"] += 1
        if result["paths_match"]:
            field_counts["target_paths"] += 1
        if result["ranks_match"]:
            field_counts["ranks"] += 1
        if result["alphas_match"]:
            field_counts["alphas"] += 1
        if result["scales_match"]:
            field_counts["scales"] += 1
        if result["params_match"]:
            field_counts["trainable_params"] += 1
        if result["all_fields_match"]:
            field_counts["all_fields"] += 1
        if not result["all_fields_match"]:
            mismatches.append(
                {
                    "id": spec.id,
                    "result": result,
                    "intended": intended,
                    "observed": observed,
                }
            )
    report = {
        "generated_by": "experiments/run_oracle.py",
        "total": len(cases),
        "exact_matches": exact_matches,
        "field_matches": field_counts,
        "per_family": dict(sorted(per_family.items())),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "meta_only_all": meta_only_all,
    }
    write_report("oracle.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
