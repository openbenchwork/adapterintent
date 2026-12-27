from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import peft
import pytest
import torch
import transformers

from adapterintent.architectures import assert_meta_only, build_model, inventory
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

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_main_versions():
    assert peft.__version__ == "0.21.3"
    assert transformers.__version__ == "5.3.0"
    assert torch.__version__.startswith("2.9.1")
    assert torch.__version__.endswith("+cpu")


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3_moe", "mistral"])
def test_observe_spec_meta_only_all_families(family):
    spec = IntentSpec(
        id=f"{family}-live",
        family=family,
        target_modules=["q_proj", "v_proj"],
        r=4,
        lora_alpha=8,
    )
    observed = observe_spec(spec)
    assert observed["meta_only"] is True
    assert len(observed["targets"]) == 8
    assert all(t["rank"] == 4 for t in observed["targets"])
    assert all(abs(t["scaling"] - 2.0) < 1e-12 for t in observed["targets"])
    assert observed["total_trainable_params"] == sum(
        t["trainable_params"] for t in observed["targets"]
    )


def test_all_80_controls_match_real_peft_manifest():
    controls = [case for case in build_matrix() if case.subset == "control"]
    assert len(controls) == 80
    exact = 0
    for case in controls:
        model = build_model(case.spec.family, case.spec.model_config)
        inv = inventory(model)
        intended = build_manifest(case.spec, inv)
        observed = observe_spec(case.spec)
        if manifests_match(intended, observed):
            exact += 1
    assert exact == 80


def test_peft_4328_scoped_regex_scope_drop_is_real_and_meta_only():
    model_config = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_experts": 2,
        "num_experts_per_tok": 1,
    }
    spec = IntentSpec(
        id="qwen3-moe-4328",
        family="qwen3_moe",
        target_modules=r"model\.layers\.1\.self_attn\.(q_proj|v_proj)",
        r=2,
        lora_alpha=2,
        model_config=model_config,
    )
    model = build_model("qwen3_moe", model_config)
    assert assert_meta_only(model)
    inv = inventory(model)
    intended = build_manifest(spec, inv)
    assert len(intended["targets"]) == 2
    observed = observe_spec(spec)
    assert observed["meta_only"] is True
    assert len(observed["targets"]) == 6
    assert observed["peft_targeted_module_names"] == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
        "model.layers.2.self_attn.q_proj",
        "model.layers.2.self_attn.v_proj",
    ]
    issues = detect_issues(spec, inv, observed)
    assert "dropped_scope" in {issue["code"] for issue in issues}


def test_full_path_target_modules_bypass_layers_to_transform_in_peft():
    spec = IntentSpec(
        id="fullpath-scope-drop",
        family="mistral",
        target_modules=[
            f"model.layers.{layer}.self_attn.{proj}"
            for layer in range(4)
            for proj in ("q_proj", "v_proj")
        ],
        layers_to_transform=[1],
        r=4,
        lora_alpha=8,
    )
    inv = inventory(build_model("mistral"))
    assert len(build_manifest(spec, inv)["targets"]) == 2
    observed = observe_spec(spec)
    assert observed["meta_only"] is True
    assert len(observed["targets"]) == 8
    issues = detect_issues(spec, inv, observed)
    assert any(issue["code"] == "dropped_scope" for issue in issues)


def test_isolated_peft_0210_historical_reproduction_subprocess():
    python = os.environ.get(
        "ADAPTERINTENT_PEFT0210_PYTHON",
        str(ROOT / ".runtime" / "env_peft0210" / "bin" / "python"),
    )
    if not os.path.exists(python):
        pytest.skip(
            "isolated PEFT 0.21.0 env missing; run experiments/setup_historical_env.sh"
        )
    script = ROOT / "experiments" / "historical_peft3818.py"
    proc = subprocess.run(
        [python, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["peft_version"] == "0.21.0"
    assert payload["scaling_before"] == 1
    assert payload["scaling_after"] == 8
    assert payload["rank_before_layer0"] == 4
    assert payload["rank_after_layer0"] == 16
    assert payload["files_written"] == ["adapter_config.json"]
    assert payload["metadata_only"] is True


def test_compile_reload_cycles_and_order_permutations_on_scoped_qwen3_moe():
    case = next(
        item
        for item in build_matrix()
        if item.spec.id == "qwen3_moe-compile-02"
    )
    spec = case.spec
    inv = inventory(build_model(spec.family, spec.model_config))
    intended = build_manifest(spec, inv)
    compiled = compile_spec(spec, inv)
    compiled_spec = IntentSpec.from_dict(compiled)
    assert manifests_match(intended, build_manifest(compiled_spec, inv))
    config = lora_config_from_dict(compiled)
    with tempfile.TemporaryDirectory() as directory:
        for cycle in range(3):
            config = save_and_reload_lora_config(
                config, Path(directory) / f"cycle_{cycle}"
            )
            reloaded = IntentSpec.from_dict(
                spec_dict_from_lora_config(
                    config, spec.family, spec.model_config, f"reload-{cycle}"
                )
            )
            assert manifests_match(intended, build_manifest(reloaded, inv))
            assert manifests_match(
                intended,
                observe_lora_config(spec.family, spec.model_config, config),
            )
    for seed in range(10):
        rng = random.Random(seed)
        rank_items = list(compiled["rank_pattern"].items())
        alpha_items = list(compiled["alpha_pattern"].items())
        rng.shuffle(rank_items)
        rng.shuffle(alpha_items)
        permuted = dict(compiled)
        permuted["id"] = f"perm-{seed}"
        permuted["rank_pattern"] = dict(rank_items)
        permuted["alpha_pattern"] = dict(alpha_items)
        permuted_spec = IntentSpec.from_dict(permuted)
        assert manifests_match(intended, build_manifest(permuted_spec, inv))
        assert manifests_match(
            intended,
            observe_lora_config(
                spec.family,
                spec.model_config,
                lora_config_from_dict(permuted),
            ),
        )


def test_purity_of_sys_path_for_historical_script():
    # The historical script is self-contained and must not import adapterintent.
    text = (ROOT / "experiments" / "historical_peft3818.py").read_text()
    assert "adapterintent" not in text
    assert sys.version_info.major == 3
