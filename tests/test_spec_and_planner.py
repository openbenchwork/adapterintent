from __future__ import annotations

import pytest

from adapterintent.architectures import FAMILIES, build_model, inventory
from adapterintent.planner import (
    build_manifest,
    detect_issues,
    has_pattern_overlap,
    is_scoped_expression,
    manifests_match,
    pattern_matches,
    resolve_pattern_value,
)
from adapterintent.spec import IntentSpec


def test_vector_families_are_the_four_declared_architectures():
    assert FAMILIES == ("llama", "qwen2", "qwen3_moe", "mistral")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"family": "gpt2", "target_modules": ["q_proj"]},
        {"family": "llama", "target_modules": []},
        {"family": "llama", "target_modules": ["q_proj"], "r": 0},
        {"family": "llama", "target_modules": ["q_proj"], "lora_alpha": -1},
        {"family": "llama", "target_modules": ["q_proj"], "rank_pattern": {"q_proj": 0}},
        {"family": "llama", "target_modules": ["q_proj"], "alpha_pattern": {"q_proj": 0}},
        {"family": "llama", "target_modules": ["q_proj"], "layers_to_transform": [-1]},
    ],
)
def test_invalid_specs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        IntentSpec(id="bad", **kwargs)


def test_from_dict_rejects_unknown_field():
    with pytest.raises(ValueError):
        IntentSpec.from_dict(
            {"id": "x", "family": "llama", "target_modules": ["q_proj"], "mystery": 1}
        )


def test_pattern_matching_matches_peft_suffix_regex_semantics():
    assert pattern_matches("q_proj", "model.layers.0.self_attn.q_proj")
    assert not pattern_matches("q_proj", "model.layers.0.self_attn.qq_proj")
    escaped = r"model\.layers\.0\.self_attn\.q_proj"
    assert pattern_matches(escaped, "model.layers.0.self_attn.q_proj")
    assert not pattern_matches(escaped, "model.layers.1.self_attn.q_proj")


def test_overlap_resolution_is_most_specific_and_reported():
    resolved, keys, overlap = resolve_pattern_value(
        {"q_proj": 4, r"layers\.1\.self_attn\.q_proj": 16},
        "model.layers.1.self_attn.q_proj",
        8,
    )
    assert overlap is True
    assert keys == ["q_proj", r"layers\.1\.self_attn\.q_proj"]
    assert resolved == 16
    resolved_other, _keys, overlap_other = resolve_pattern_value(
        {"q_proj": 4, r"layers\.1\.self_attn\.q_proj": 16},
        "model.layers.0.self_attn.q_proj",
        8,
    )
    assert overlap_other is False
    assert resolved_other == 4


def test_manifest_paths_ranks_scales_and_params():
    spec = IntentSpec(
        id="llama-plan",
        family="llama",
        target_modules=r"model\.layers\.[01]\.self_attn\.(q_proj|v_proj)",
        r=4,
        lora_alpha=8,
        rank_pattern={r"layers\.1\.self_attn\.q_proj": 8},
        alpha_pattern={r"layers\.0\.self_attn\.v_proj": 32},
    )
    inv = inventory(build_model("llama", spec.model_config))
    manifest = build_manifest(spec, inv)
    assert [entry["target"] for entry in manifest["targets"]] == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
    ]
    by_path = {entry["target"]: entry for entry in manifest["targets"]}
    q0 = by_path["model.layers.0.self_attn.q_proj"]
    v0 = by_path["model.layers.0.self_attn.v_proj"]
    q1 = by_path["model.layers.1.self_attn.q_proj"]
    assert (q0["rank"], q0["alpha"], q0["scaling"], q0["trainable_params"]) == (
        4,
        8.0,
        2.0,
        q0["rank"] * (32 + 32),
    )
    assert (v0["rank"], v0["alpha"], v0["scaling"]) == (4, 32.0, 8.0)
    assert v0["trainable_params"] == 4 * (32 + 16)
    assert (q1["rank"], q1["alpha"], q1["scaling"]) == (8, 8.0, 1.0)
    assert q1["trainable_params"] == 8 * (32 + 32)
    assert manifest["total_trainable_params"] == (
        q0["trainable_params"]
        + v0["trainable_params"]
        + q1["trainable_params"]
        + by_path["model.layers.1.self_attn.v_proj"]["trainable_params"]
    )


def test_detects_overlapping_rank_and_alpha_patterns():
    spec = IntentSpec(
        id="overlap",
        family="qwen2",
        target_modules=["q_proj", "v_proj"],
        r=8,
        lora_alpha=16,
        rank_pattern={"q_proj": 4, r"layers\.0\.self_attn\.q_proj": 16},
        alpha_pattern={"v_proj": 8, r"self_attn\.v_proj": 32},
    )
    inv = inventory(build_model("qwen2", spec.model_config))
    issues = detect_issues(spec, inv)
    codes = {issue["code"] for issue in issues}
    assert "overlapping_rank_pattern" in codes
    assert "overlapping_alpha_pattern" in codes
    assert has_pattern_overlap(spec, inv) is True


def test_detects_unmatched_target_expression_and_pattern_key():
    spec = IntentSpec(
        id="unmatched",
        family="mistral",
        target_modules=["q_proj", "x_proj"],
        r=8,
        lora_alpha=16,
        rank_pattern={"q_proj": 8, r"layers\.0\.self_attn\.o_proj": 16},
    )
    inv = inventory(build_model("mistral", spec.model_config))
    issues = detect_issues(spec, inv)
    codes = {issue["code"] for issue in issues}
    assert "unmatched_target" in codes
    assert "unmatched_pattern" in codes
    assert not any(issue["code"] == "overlapping_rank_pattern" for issue in issues)


def test_scoped_expression_definition_and_layer_filter():
    inv = inventory(build_model("llama"))
    scoped = IntentSpec(
        id="scoped",
        family="llama",
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=[0, 1],
    )
    broad = IntentSpec(
        id="broad", family="llama", target_modules=["q_proj", "v_proj"]
    )
    assert is_scoped_expression(scoped, inv) is True
    assert is_scoped_expression(broad, inv) is False
    manifest = build_manifest(scoped, inv)
    assert all(
        ".layers.0." in entry["target"] or ".layers.1." in entry["target"]
        for entry in manifest["targets"]
    )
    assert len(manifest["targets"]) == 4


def test_manifest_comparison_is_field_sensitive():
    inv = inventory(build_model("llama"))
    left = IntentSpec(id="a", family="llama", target_modules=["q_proj"], r=4, lora_alpha=8)
    right = IntentSpec(id="b", family="llama", target_modules=["q_proj"], r=4, lora_alpha=16)
    assert manifests_match(build_manifest(left, inv), build_manifest(left, inv))
    assert not manifests_match(build_manifest(left, inv), build_manifest(right, inv))
