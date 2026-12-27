"""Automated pre-registered gate check; writes reports/gate.json.

By default this script re-runs every experiment from real execution, then
evaluates the pre-registered success and kill criteria.  All observed values
are read from the generated report artifacts; only thresholds are declared.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import peft
import torch
import transformers
from _common import REPORTS, ROOT, write_report

EXPERIMENT_SCRIPTS = (
    "run_matrix.py",
    "run_historical.py",
    "run_oracle.py",
    "run_mutations.py",
    "run_roundtrip.py",
)


def _load(name: str) -> dict:
    path = REPORTS / name
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _run(script: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{script} failed with exit {proc.returncode}: {proc.stderr[-2000:]}"
        )


def _within(observed: float, expected: float, atol: float = 1e-12) -> bool:
    return abs(float(observed) - float(expected)) <= atol


def evaluate() -> dict:
    coverage = _load("coverage.json")
    historical = _load("historical.json")
    oracle = _load("oracle.json")
    mutations = _load("mutations.json")
    roundtrip = _load("roundtrip.json")

    s1_observed = {
        "configurations": coverage.get("configurations"),
        "processed": coverage.get("processed"),
        "families": coverage.get("families"),
        "families_present": coverage.get("families_present"),
        "scoped_expressions": coverage.get("scoped_expressions"),
        "rank_alpha_overlap_cases": coverage.get("rank_alpha_overlap_cases"),
        "peft_errors": coverage.get("peft_errors"),
        "meta_only_all": coverage.get("meta_only_all"),
    }
    s1_passed = bool(
        s1_observed["configurations"] == 160
        and s1_observed["processed"] == 160
        and s1_observed["families"] == 4
        and s1_observed["scoped_expressions"] is not None
        and s1_observed["scoped_expressions"] >= 40
        and s1_observed["rank_alpha_overlap_cases"] is not None
        and s1_observed["rank_alpha_overlap_cases"] >= 40
        and s1_observed["peft_errors"] == 0
        and s1_observed["meta_only_all"] is True
    )

    s2_observed = {
        "scaling_before": historical.get("scaling_before"),
        "scaling_after": historical.get("scaling_after"),
        "requested": historical.get("requested"),
        "resolved": historical.get("resolved"),
        "peft_0210_version": historical.get("peft_0210_version"),
        "peft_main_version": historical.get("peft_main_version"),
        "transformers_main_version": historical.get("transformers_main_version"),
        "metadata_only": historical.get("metadata_only"),
        "reproduced_3818": historical.get("reproduced_3818"),
        "reproduced_4328": historical.get("reproduced_4328"),
    }
    s2_passed = bool(
        s2_observed["scaling_before"] is not None
        and _within(s2_observed["scaling_before"], 1)
        and s2_observed["scaling_after"] is not None
        and _within(s2_observed["scaling_after"], 8)
        and s2_observed["requested"] == 2
        and s2_observed["resolved"] == 6
        and s2_observed["peft_0210_version"] == "0.21.0"
        and s2_observed["peft_main_version"] == "0.21.3"
        and s2_observed["transformers_main_version"] == "5.3.0"
        and s2_observed["metadata_only"] is True
    )

    s3_observed = {
        "total": oracle.get("total"),
        "exact_matches": oracle.get("exact_matches"),
        "mismatch_count": oracle.get("mismatch_count"),
        "field_matches": oracle.get("field_matches"),
        "meta_only_all": oracle.get("meta_only_all"),
    }
    s3_passed = bool(
        s3_observed["total"] == 80
        and s3_observed["exact_matches"] == 80
        and s3_observed["mismatch_count"] == 0
        and s3_observed["meta_only_all"] is True
    )

    s4_observed = {
        "seeded_defects": mutations.get("seeded_defects"),
        "detected": mutations.get("detected"),
        "clean_controls": mutations.get("clean_controls"),
        "false_positives": mutations.get("false_positives"),
        "by_kind": mutations.get("by_kind"),
        "meta_only_all": mutations.get("meta_only_all"),
    }
    s4_passed = bool(
        s4_observed["seeded_defects"] == 40
        and s4_observed["detected"] == 40
        and s4_observed["clean_controls"] == 80
        and s4_observed["false_positives"] == 0
        and s4_observed["meta_only_all"] is True
    )

    s5_observed = {
        "compiled_configs": roundtrip.get("compiled_configs"),
        "stable_configs": roundtrip.get("stable_configs"),
        "manifest_mismatches": roundtrip.get("manifest_mismatches"),
        "reload_cycles_per_config": roundtrip.get("reload_cycles_per_config"),
        "pattern_order_permutations_per_config": roundtrip.get(
            "pattern_order_permutations_per_config"
        ),
        "manifest_comparisons": roundtrip.get("manifest_comparisons"),
        "meta_only_all": roundtrip.get("meta_only_all"),
    }
    s5_passed = bool(
        s5_observed["compiled_configs"] == 40
        and s5_observed["stable_configs"] == 40
        and s5_observed["manifest_mismatches"] == 0
        and s5_observed["reload_cycles_per_config"] == 3
        and s5_observed["pattern_order_permutations_per_config"] == 10
        and s5_observed["meta_only_all"] is True
    )

    criteria = [
        {
            "id": "S1",
            "description": (
                "exactly 160 configurations across 4 architecture families, "
                ">=40 scoped expressions and >=40 rank/alpha overlap cases"
            ),
            "threshold": (
                "configurations == 160; processed == 160; families == 4; "
                "scoped_expressions >= 40; rank_alpha_overlap_cases >= 40; "
                "peft_errors == 0; metadata-only"
            ),
            "observed": s1_observed,
            "passed": s1_passed,
        },
        {
            "id": "S2",
            "description": (
                "reproduce PEFT #3818 scaling change with PEFT 0.21.0 and "
                "#4328 2-to-6 targeting expansion with PEFT 0.21.3 + "
                "Transformers 5.3.0"
            ),
            "threshold": (
                "peft_0210_version == 0.21.0; peft_main_version == 0.21.3; "
                "transformers_main_version == 5.3.0; scaling_before == 1; "
                "scaling_after == 8; requested == 2; resolved == 6; metadata-only"
            ),
            "observed": s2_observed,
            "passed": s2_passed,
        },
        {
            "id": "S3",
            "description": (
                "match PEFT observed target paths, ranks and computed scales "
                "on all 80 unambiguous control configurations"
            ),
            "threshold": (
                "total == 80; exact_matches == 80; mismatch_count == 0; "
                "metadata-only"
            ),
            "observed": s3_observed,
            "passed": s3_passed,
        },
        {
            "id": "S4",
            "description": (
                "detect all 40 seeded scope/overlap defects with zero false "
                "positives on the 80 clean controls"
            ),
            "threshold": (
                "seeded_defects == 40; detected == 40; clean_controls == 80; "
                "false_positives == 0; metadata-only"
            ),
            "observed": s4_observed,
            "passed": s4_passed,
        },
        {
            "id": "S5",
            "description": (
                "compile 40 supported configurations whose intended manifests "
                "stay identical after 3 save/reload cycles and 10 pattern-order "
                "permutations each"
            ),
            "threshold": (
                "compiled_configs == 40; stable_configs == 40; "
                "manifest_mismatches == 0; reload cycles == 3; "
                "pattern-order permutations == 10; metadata-only"
            ),
            "observed": s5_observed,
            "passed": s5_passed,
        },
    ]

    kill_1_observed = {
        "issue_3818_reproduced": historical.get("reproduced_3818"),
        "issue_4328_reproduced": historical.get("reproduced_4328"),
        "historical_metadata_only": historical.get("metadata_only"),
        "issue_3818_metadata_only": (
            historical.get("issue_3818") or {}
        ).get("metadata_only"),
        "issue_4328_metadata_only": (
            historical.get("issue_4328") or {}
        ).get("metadata_only"),
    }
    kill_1_triggered = not bool(
        kill_1_observed["issue_3818_reproduced"]
        and kill_1_observed["issue_4328_reproduced"]
        and kill_1_observed["historical_metadata_only"]
        and kill_1_observed["issue_3818_metadata_only"]
        and kill_1_observed["issue_4328_metadata_only"]
    )

    kill_2_observed = {
        "oracle_total": oracle.get("total"),
        "oracle_exact_matches": oracle.get("exact_matches"),
        "oracle_all_fields_matches": (oracle.get("field_matches") or {}).get(
            "all_fields"
        ),
        "oracle_mismatches": (
            int(oracle.get("total", 0)) - int(oracle.get("exact_matches", 0))
        ),
        "clean_control_false_positives": mutations.get("false_positives"),
        "clean_controls": mutations.get("clean_controls"),
    }
    kill_2_triggered = bool(
        kill_2_observed["oracle_total"] != 80
        or kill_2_observed["oracle_exact_matches"] != 80
        or kill_2_observed["oracle_all_fields_matches"] != 80
        or kill_2_observed["oracle_mismatches"] != 0
        or kill_2_observed["clean_control_false_positives"] != 0
    )

    kill_3_observed = {
        "compiled_configs": roundtrip.get("compiled_configs"),
        "stable_configs": roundtrip.get("stable_configs"),
        "manifest_mismatches": roundtrip.get("manifest_mismatches"),
        "mismatch_details_sample": (roundtrip.get("mismatch_details") or [])[:5],
    }
    kill_3_triggered = bool(
        kill_3_observed["manifest_mismatches"] != 0
        or kill_3_observed["stable_configs"] != kill_3_observed["compiled_configs"]
    )

    kill_criteria = [
        {
            "id": "KILL-1",
            "description": "either historical mechanism cannot be exercised metadata-only",
            "observed": kill_1_observed,
            "triggered": kill_1_triggered,
        },
        {
            "id": "KILL-2",
            "description": "any clean control produces an incorrect manifest",
            "observed": kill_2_observed,
            "triggered": kill_2_triggered,
        },
        {
            "id": "KILL-3",
            "description": (
                "any generated config silently changes intended layer selection/scale"
            ),
            "observed": kill_3_observed,
            "triggered": kill_3_triggered,
        },
    ]

    all_success_passed = all(item["passed"] for item in criteria)
    kill_triggered = any(item["triggered"] for item in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)
    return {
        "generated_by": "experiments/check_gate.py",
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "environment": {
            "peft_version": peft.__version__,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        },
        "reports": {
            "coverage": "reports/coverage.json",
            "historical": "reports/historical.json",
            "oracle": "reports/oracle.json",
            "mutations": "reports/mutations.json",
            "roundtrip": "reports/roundtrip.json",
            "matrix": "reports/matrix.json",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Evaluate checked-in reports without re-running experiments",
    )
    args = parser.parse_args(argv)
    if not args.no_refresh:
        for script in EXPERIMENT_SCRIPTS:
            _run(script)
    gate = evaluate()
    write_report("gate.json", gate)
    findings_script = ROOT / "experiments" / "write_findings.py"
    if findings_script.exists():
        subprocess.run(
            [sys.executable, str(findings_script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    print(json.dumps(gate, indent=2, sort_keys=True))
    return 0 if gate["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
