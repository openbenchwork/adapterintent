"""Process the deterministic 160-configuration matrix (S1)."""

from __future__ import annotations

import json

from _common import write_report

from adapterintent.architectures import assert_meta_only, build_model, inventory
from adapterintent.matrix import build_matrix
from adapterintent.peft_oracle import observe_spec
from adapterintent.planner import (
    detect_issues,
    has_pattern_overlap,
    is_scoped_expression,
)


def main() -> dict:
    cases = build_matrix()
    per_family: dict[str, int] = {}
    subsets: dict[str, int] = {}
    entries = []
    errors = []
    scoped_count = 0
    overlap_count = 0
    meta_only_ok = True
    processed = 0
    unique_ids = len({case.spec.id for case in cases})

    for case in cases:
        spec = case.spec
        per_family[spec.family] = per_family.get(spec.family, 0) + 1
        subsets[case.subset] = subsets.get(case.subset, 0) + 1
        model = build_model(spec.family, spec.model_config)
        inv = inventory(model)
        model_meta = assert_meta_only(model)
        scoped = is_scoped_expression(spec, inv)
        overlap = has_pattern_overlap(spec, inv)
        if scoped:
            scoped_count += 1
        if overlap:
            overlap_count += 1
        observed = None
        error = None
        try:
            observed = observe_spec(spec)
            processed += 1
        except Exception as exc:  # pragma: no cover - surfaced in reports
            error = f"{type(exc).__name__}: {exc}"
            errors.append({"id": spec.id, "error": error})
        meta_only = bool(model_meta and observed is not None and observed.get("meta_only"))
        meta_only_ok = meta_only_ok and meta_only
        issues = detect_issues(spec, inv, observed) if observed is not None else []
        if error is not None:
            issues = issues + [{"code": "peft_error", "message": error, "details": {}}]
        entries.append(
            {
                "id": spec.id,
                "family": spec.family,
                "subset": case.subset,
                "defect_kind": case.defect_kind,
                "expected_codes": case.expected_codes,
                "scoped_expression": scoped,
                "rank_alpha_overlap_case": overlap,
                "observed_targets": len(observed["targets"]) if observed else 0,
                "issue_codes": sorted({issue["code"] for issue in issues}),
                "meta_only": meta_only,
                "error": error,
            }
        )

    coverage = {
        "generated_by": "experiments/run_matrix.py",
        "configurations": len(cases),
        "processed": processed,
        "families": len(per_family),
        "families_present": sorted(per_family),
        "per_family": dict(sorted(per_family.items())),
        "subsets": dict(sorted(subsets.items())),
        "scoped_expressions": scoped_count,
        "rank_alpha_overlap_cases": overlap_count,
        "unique_ids": unique_ids,
        "meta_only_all": bool(meta_only_ok),
        "peft_errors": len(errors),
        "errors": errors,
    }
    write_report("coverage.json", coverage)
    write_report("matrix.json", {"cases": entries})
    return coverage


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
