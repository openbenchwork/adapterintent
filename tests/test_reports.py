from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_checked_in_gate_passed_with_all_criteria_and_no_kill():
    gate = load("gate.json")
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert [item["id"] for item in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert all(item["passed"] is True for item in gate["criteria"])
    assert [item["id"] for item in gate["kill_criteria"]] == [
        "KILL-1",
        "KILL-2",
        "KILL-3",
    ]
    assert all(item["triggered"] is False for item in gate["kill_criteria"])


def test_gate_observed_values_match_underlying_reports():
    gate = load("gate.json")
    coverage = load("coverage.json")
    historical = load("historical.json")
    oracle = load("oracle.json")
    mutations = load("mutations.json")
    roundtrip = load("roundtrip.json")
    criteria = {item["id"]: item for item in gate["criteria"]}

    s1 = criteria["S1"]["observed"]
    assert s1["configurations"] == coverage["configurations"] == 160
    assert s1["processed"] == coverage["processed"] == 160
    assert s1["families"] == coverage["families"] == 4
    assert s1["scoped_expressions"] == coverage["scoped_expressions"]
    assert s1["rank_alpha_overlap_cases"] == coverage["rank_alpha_overlap_cases"]
    assert s1["peft_errors"] == coverage["peft_errors"] == 0

    s2 = criteria["S2"]["observed"]
    assert s2["scaling_before"] == historical["scaling_before"]
    assert s2["scaling_after"] == historical["scaling_after"]
    assert s2["requested"] == historical["requested"]
    assert s2["resolved"] == historical["resolved"]
    assert s2["peft_0210_version"] == historical["peft_0210_version"]
    assert s2["peft_main_version"] == historical["peft_main_version"]
    assert s2["transformers_main_version"] == historical["transformers_main_version"]

    s3 = criteria["S3"]["observed"]
    assert s3["total"] == oracle["total"] == 80
    assert s3["exact_matches"] == oracle["exact_matches"] == 80
    assert s3["mismatch_count"] == oracle["mismatch_count"] == 0

    s4 = criteria["S4"]["observed"]
    assert s4["seeded_defects"] == mutations["seeded_defects"] == 40
    assert s4["detected"] == mutations["detected"] == 40
    assert s4["clean_controls"] == mutations["clean_controls"] == 80
    assert s4["false_positives"] == mutations["false_positives"] == 0

    s5 = criteria["S5"]["observed"]
    assert s5["compiled_configs"] == roundtrip["compiled_configs"] == 40
    assert s5["stable_configs"] == roundtrip["stable_configs"] == 40
    assert s5["manifest_mismatches"] == roundtrip["manifest_mismatches"] == 0
    assert s5["reload_cycles_per_config"] == roundtrip["reload_cycles_per_config"] == 3
    assert (
        s5["pattern_order_permutations_per_config"]
        == roundtrip["pattern_order_permutations_per_config"]
        == 10
    )


def test_reports_cover_matrix_subsets_and_live_evidence():
    coverage = load("coverage.json")
    matrix = load("matrix.json")
    oracle = load("oracle.json")
    mutations = load("mutations.json")
    roundtrip = load("roundtrip.json")
    historical = load("historical.json")
    assert len(matrix["cases"]) == 160
    assert coverage["subsets"] == {"compile": 40, "control": 80, "defect": 40}
    assert coverage["meta_only_all"] is True
    assert oracle["meta_only_all"] is True
    assert mutations["meta_only_all"] is True
    assert roundtrip["meta_only_all"] is True
    assert historical["metadata_only"] is True
    assert historical["reproduced_3818"] is True
    assert historical["reproduced_4328"] is True
    assert mutations["by_kind"]["pattern_overlap"]["detected"] == 16
    assert mutations["by_kind"]["scope_dropped"]["detected"] == 12
    assert mutations["by_kind"]["scope_unmatched"]["detected"] == 12


def test_findings_markdown_matches_checked_in_numbers():
    gate = load("gate.json")
    coverage = load("coverage.json")
    oracle = load("oracle.json")
    roundtrip = load("roundtrip.json")
    text = (REPORTS / "findings.md").read_text(encoding="utf-8")
    assert f"gate_passed`: **{str(gate['gate_passed']).lower()}**" in text
    assert f"Configurations: **{coverage['configurations']}**" in text
    assert f"**{oracle['exact_matches']} / {oracle['total']}**" in text
    assert (
        f"manifest mismatches: **{roundtrip['manifest_mismatches']}**" in text
    )


def test_gate_report_includes_environment_and_report_paths():
    gate = load("gate.json")
    env = gate["environment"]
    assert env["peft_version"] == "0.21.3"
    assert env["transformers_version"] == "5.3.0"
    assert "reports/gate.json" in (ROOT / "GATE.md").read_text(encoding="utf-8")
    for key in ("coverage", "historical", "oracle", "mutations", "roundtrip"):
        assert key in gate["reports"]
        assert (ROOT / gate["reports"][key]).exists()
