"""Compile 40 configs and verify manifest stability across reloads/orders (S5)."""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from _common import write_report

from adapterintent.architectures import build_model, inventory
from adapterintent.compiler import compile_spec
from adapterintent.matrix import build_matrix
from adapterintent.peft_oracle import (
    lora_config_from_dict,
    observe_lora_config,
    observe_spec,
    save_and_reload_lora_config,
    spec_dict_from_lora_config,
)
from adapterintent.planner import build_manifest, detect_issues, manifests_match
from adapterintent.spec import IntentSpec

RELOAD_CYCLES = 3
PATTERN_PERMUTATIONS = 10


def main() -> dict:
    cases = [case for case in build_matrix() if case.subset == "compile"]
    stable_configs = 0
    manifest_mismatches = 0
    total_comparisons = 0
    mismatch_details = []
    meta_only_all = True
    per_family: dict[str, dict[str, int]] = {}

    for case_index, case in enumerate(cases):
        spec = case.spec
        model = build_model(spec.family, spec.model_config)
        inv = inventory(model)
        intended = build_manifest(spec, inv)
        compiled_dict = compile_spec(spec, inv)
        compiled_spec = IntentSpec.from_dict(compiled_dict)
        per_family.setdefault(spec.family, {"total": 0, "stable": 0})
        per_family[spec.family]["total"] += 1
        case_mismatches = 0

        spec_id = spec.id

        def check(spec_id: str, check_name: str, expected: dict, actual: dict) -> None:
            nonlocal manifest_mismatches, total_comparisons, case_mismatches
            total_comparisons += 1
            if not manifests_match(expected, actual):
                manifest_mismatches += 1
                case_mismatches += 1
                mismatch_details.append({"id": spec_id, "check": check_name})

        check(spec_id, "compiled_planned", intended, build_manifest(compiled_spec, inv))
        total_comparisons += 1
        compiled_issues = detect_issues(compiled_spec, inv)
        if compiled_issues:
            manifest_mismatches += 1
            case_mismatches += 1
            mismatch_details.append(
                {
                    "id": spec_id,
                    "check": "compiled_issues",
                    "codes": [issue["code"] for issue in compiled_issues],
                }
            )

        observed_initial = observe_spec(compiled_spec)
        meta_only_all = meta_only_all and bool(observed_initial.get("meta_only"))
        check(spec_id, "compiled_observed", intended, observed_initial)

        config = lora_config_from_dict(compiled_dict)
        with tempfile.TemporaryDirectory() as directory:
            for cycle in range(RELOAD_CYCLES):
                config = save_and_reload_lora_config(
                    config, Path(directory) / f"cycle_{cycle}"
                )
                reloaded_dict = spec_dict_from_lora_config(
                    config, spec.family, spec.model_config, f"{spec_id}.reload{cycle}"
                )
                reloaded_spec = IntentSpec.from_dict(reloaded_dict)
                check(
                    spec_id,
                    f"reload_{cycle}_planned",
                    intended,
                    build_manifest(reloaded_spec, inv),
                )
                observed_cycle = observe_lora_config(
                    spec.family, spec.model_config, config
                )
                meta_only_all = meta_only_all and bool(observed_cycle.get("meta_only"))
                check(spec_id, f"reload_{cycle}_observed", intended, observed_cycle)

        for permutation in range(PATTERN_PERMUTATIONS):
            rng = random.Random(case_index * 1000 + permutation)
            rank_items = list(compiled_dict["rank_pattern"].items())
            alpha_items = list(compiled_dict["alpha_pattern"].items())
            target_items = list(compiled_dict["target_modules"])
            rng.shuffle(rank_items)
            rng.shuffle(alpha_items)
            rng.shuffle(target_items)
            permuted_dict = dict(compiled_dict)
            permuted_dict["id"] = f"{spec_id}.perm{permutation}"
            permuted_dict["target_modules"] = target_items
            permuted_dict["rank_pattern"] = dict(rank_items)
            permuted_dict["alpha_pattern"] = dict(alpha_items)
            permuted_spec = IntentSpec.from_dict(permuted_dict)
            check(
                spec_id,
                f"perm_{permutation}_planned",
                intended,
                build_manifest(permuted_spec, inv),
            )
            permuted_config = lora_config_from_dict(permuted_dict)
            observed_perm = observe_lora_config(
                spec.family, spec.model_config, permuted_config
            )
            meta_only_all = meta_only_all and bool(observed_perm.get("meta_only"))
            check(spec_id, f"perm_{permutation}_observed", intended, observed_perm)

        if case_mismatches == 0:
            stable_configs += 1
            per_family[spec.family]["stable"] += 1

    report = {
        "generated_by": "experiments/run_roundtrip.py",
        "compiled_configs": len(cases),
        "stable_configs": stable_configs,
        "manifest_mismatches": manifest_mismatches,
        "manifest_comparisons": total_comparisons,
        "reload_cycles_per_config": RELOAD_CYCLES,
        "pattern_order_permutations_per_config": PATTERN_PERMUTATIONS,
        "reload_manifest_comparisons": len(cases) * RELOAD_CYCLES * 2,
        "permutation_manifest_comparisons": len(cases) * PATTERN_PERMUTATIONS * 2,
        "mismatch_details": mismatch_details[:50],
        "per_family": dict(sorted(per_family.items())),
        "meta_only_all": meta_only_all,
    }
    write_report("roundtrip.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
