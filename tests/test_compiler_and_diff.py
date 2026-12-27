from __future__ import annotations

import pytest

from adapterintent.architectures import build_model, inventory
from adapterintent.compiler import compile_spec
from adapterintent.diff import diff_manifests
from adapterintent.planner import build_manifest, detect_issues, manifests_match
from adapterintent.spec import IntentSpec


def test_compile_overlap_to_explicit_non_overlapping_config():
    spec = IntentSpec(
        id="compile-overlap",
        family="qwen2",
        target_modules=["q_proj", "v_proj"],
        r=4,
        lora_alpha=8,
        rank_pattern={"q_proj": 4, r"layers\.1\.self_attn\.q_proj": 16},
        alpha_pattern={"v_proj": 8, r"layers\.2\.self_attn\.v_proj": 32},
    )
    inv = inventory(build_model("qwen2"))
    source_manifest = build_manifest(spec, inv)
    compiled = compile_spec(spec, inv)
    compiled_spec = IntentSpec.from_dict(compiled)
    assert set(compiled["target_modules"]) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
        "model.layers.2.self_attn.q_proj",
        "model.layers.2.self_attn.v_proj",
        "model.layers.3.self_attn.q_proj",
        "model.layers.3.self_attn.v_proj",
    }
    assert all(key.startswith("model\\.") for key in compiled["rank_pattern"])
    assert manifests_match(source_manifest, build_manifest(compiled_spec, inv))
    assert detect_issues(compiled_spec, inv) == []


def test_compile_rejects_unsupported_non_attention_targets():
    spec = IntentSpec(
        id="bad-compile", family="llama", target_modules=["gate_proj"], r=4, lora_alpha=8
    )
    inv = inventory(build_model("llama"))
    with pytest.raises(ValueError, match="dense attention projections"):
        compile_spec(spec, inv)


def test_compile_rejects_empty_selection():
    spec = IntentSpec(
        id="empty-compile",
        family="llama",
        target_modules=["q_proj"],
        layers_to_transform=[9],
        r=4,
        lora_alpha=8,
    )
    inv = inventory(build_model("llama"))
    with pytest.raises(ValueError, match="selects no supported target modules"):
        compile_spec(spec, inv)


def test_manifest_diff_reports_added_removed_and_changed():
    before = {
        "architecture": "llama",
        "targets": [
            {"target": "a.q", "rank": 4, "alpha": 8.0, "scaling": 2.0, "trainable_params": 64},
            {"target": "a.v", "rank": 4, "alpha": 8.0, "scaling": 2.0, "trainable_params": 48},
        ],
        "total_trainable_params": 112,
    }
    after = {
        "architecture": "llama",
        "targets": [
            {"target": "a.q", "rank": 8, "alpha": 8.0, "scaling": 1.0, "trainable_params": 128},
            {"target": "a.k", "rank": 4, "alpha": 8.0, "scaling": 2.0, "trainable_params": 48},
        ],
        "total_trainable_params": 176,
    }
    result = diff_manifests(before, after)
    assert result["identical"] is False
    assert [entry["target"] for entry in result["added"]] == ["a.k"]
    assert [entry["target"] for entry in result["removed"]] == ["a.v"]
    assert [entry["target"] for entry in result["changed"]] == ["a.q"]
    assert set(result["changed"][0]["changes"]) == {
        "rank",
        "scaling",
        "trainable_params",
    }
    assert diff_manifests(before, before)["identical"] is True
