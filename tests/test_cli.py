from __future__ import annotations

import json

import pytest

from adapterintent.cli import main


def _write_spec(path, **overrides):
    data = {
        "id": "cli-spec",
        "family": "llama",
        "target_modules": [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.v_proj",
        ],
        "r": 4,
        "lora_alpha": 8,
        "rank_pattern": {},
        "alpha_pattern": {},
    }
    data.update(overrides)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.live
def test_cli_plan_json_verifies_clean_spec(tmp_path, capsys):
    spec_path = _write_spec(tmp_path / "spec.json")
    code = main(["plan", "--spec", str(spec_path), "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 0
    assert payload["verified"] is True
    assert payload["matches"] is True
    assert payload["issues"] == []
    assert len(payload["intended_manifest"]["targets"]) == 2
    assert payload["intended_manifest"]["targets"][0]["target"].endswith("q_proj")


@pytest.mark.live
def test_cli_plan_flags_overlapping_patterns(tmp_path, capsys):
    spec_path = _write_spec(
        tmp_path / "overlap.json",
        alpha_pattern={"q_proj": 8, "layers\\.0\\.self_attn\\.q_proj": 64},
    )
    code = main(["plan", "--spec", str(spec_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["verified"] is False
    assert "overlapping_alpha_pattern" in {issue["code"] for issue in payload["issues"]}


@pytest.mark.live
def test_cli_compile_writes_config_and_diff_detects_changes(tmp_path, capsys):
    spec_path = _write_spec(
        tmp_path / "spec.json",
        rank_pattern={"q_proj": 8, "layers\\.0\\.self_attn\\.q_proj": 16},
    )
    compiled_path = tmp_path / "compiled.json"
    code = main(
        [
            "compile",
            "--spec",
            str(spec_path),
            "--out",
            str(compiled_path),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["manifest_preserved"] is True
    assert payload["compiled_issues"] == []
    compiled = json.loads(compiled_path.read_text())
    assert compiled["target_modules"] == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    ]

    code = main(["diff", str(spec_path), str(compiled_path), "--json"])
    diff_payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert diff_payload["identical"] is True

    changed_path = _write_spec(tmp_path / "changed.json", r=8)
    code = main(["diff", str(compiled_path), str(changed_path), "--json"])
    diff_payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert diff_payload["identical"] is False
    assert diff_payload["counts"]["changed"] == 2


def test_cli_plan_text_output_and_version(capsys):
    from adapterintent.cli import build_parser

    parser = build_parser()
    try:
        parser.parse_args(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    out = capsys.readouterr().out
    assert "adapterintent 0.1.0" in out


def test_cli_missing_spec_returns_error(tmp_path, capsys):
    code = main(["plan", "--spec", str(tmp_path / "missing.json"), "--json"])
    assert code == 2
    assert "error" in capsys.readouterr().err
