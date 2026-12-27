"""Seeded scope/overlap defects vs clean controls (S4)."""

from __future__ import annotations

import json

from _common import write_report

from adapterintent.architectures import build_model, inventory
from adapterintent.matrix import build_matrix
from adapterintent.peft_oracle import observe_spec
from adapterintent.planner import detect_issues


def main() -> dict:
    cases = build_matrix()
    controls = [case for case in cases if case.subset == "control"]
    defects = [case for case in cases if case.subset == "defect"]
    false_positives = []
    missed = []
    detected = 0
    by_kind: dict[str, dict[str, int]] = {}
    per_family = {}
    meta_only_all = True

    for case in controls:
        spec = case.spec
        model = build_model(spec.family, spec.model_config)
        inv = inventory(model)
        observed = observe_spec(spec)
        meta_only_all = meta_only_all and bool(observed.get("meta_only"))
        issues = detect_issues(spec, inv, observed)
        if issues:
            false_positives.append(
                {
                    "id": spec.id,
                    "issue_codes": sorted({issue["code"] for issue in issues}),
                    "issues": issues,
                }
            )

    for case in defects:
        spec = case.spec
        kind = case.defect_kind or "unknown"
        by_kind.setdefault(kind, {"seeded": 0, "detected": 0})
        by_kind[kind]["seeded"] += 1
        per_family.setdefault(spec.family, {"seeded": 0, "detected": 0})
        per_family[spec.family]["seeded"] += 1
        model = build_model(spec.family, spec.model_config)
        inv = inventory(model)
        observed = observe_spec(spec)
        meta_only_all = meta_only_all and bool(observed.get("meta_only"))
        issues = detect_issues(spec, inv, observed)
        codes = sorted({issue["code"] for issue in issues})
        is_detected = bool(set(case.expected_codes) & set(codes))
        if is_detected:
            detected += 1
            by_kind[kind]["detected"] += 1
            per_family[spec.family]["detected"] += 1
        else:
            missed.append(
                {
                    "id": spec.id,
                    "expected_codes": case.expected_codes,
                    "observed_issue_codes": codes,
                }
            )

    report = {
        "generated_by": "experiments/run_mutations.py",
        "seeded_defects": len(defects),
        "detected": detected,
        "missed_count": len(missed),
        "missed": missed,
        "clean_controls": len(controls),
        "false_positives": len(false_positives),
        "false_positive_cases": false_positives,
        "by_kind": dict(sorted(by_kind.items())),
        "per_family": dict(sorted(per_family.items())),
        "meta_only_all": meta_only_all,
    }
    write_report("mutations.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
