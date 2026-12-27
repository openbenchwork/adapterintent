"""Reproduce PEFT #3818 (0.21.0) and #4328 (0.21.3/Transformers 5.3.0) (S2)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import warnings

import peft
import torch
import transformers
from _common import ROOT, write_report
from peft import LoraConfig, get_peft_model
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from adapterintent.architectures import assert_meta_only


def run_3818() -> dict:
    python = os.environ.get(
        "ADAPTERINTENT_PEFT0210_PYTHON",
        str(ROOT / ".runtime" / "env_peft0210" / "bin" / "python"),
    )
    script = ROOT / "experiments" / "historical_peft3818.py"
    if not os.path.exists(python):
        return {
            "issue": "PEFT #3818",
            "error": f"isolated PEFT 0.21.0 interpreter not found: {python}",
            "metadata_only": False,
            "reproduced": False,
        }
    proc = subprocess.run(
        [python, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "issue": "PEFT #3818",
            "error": f"reproduction subprocess failed ({proc.returncode}): {proc.stderr[-1000:]}",
            "metadata_only": False,
            "reproduced": False,
        }
    payload = json.loads(proc.stdout)
    payload["reproduced"] = bool(
        payload.get("peft_version") == "0.21.0"
        and payload.get("scaling_before") == 1
        and payload.get("scaling_after") == 8
        and payload.get("metadata_only") is True
    )
    return payload


def run_4328() -> dict:
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
    )
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg)
    model_meta = assert_meta_only(model)
    pattern = r"model\.layers\.1\.self_attn\.(q_proj|v_proj)"
    requested_paths = sorted(
        name
        for name, _ in model.named_modules()
        if re.fullmatch(pattern, name) is not None
    )
    requested = len(requested_paths)
    lora_cfg = LoraConfig(r=2, target_modules=pattern)
    captured = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = get_peft_model(model, lora_cfg)
    for item in caught:
        captured.append(f"{item.category.__name__}: {item.message}")
    peft_meta = assert_meta_only(peft_model)
    resolved_paths = sorted(peft_model.base_model.targeted_module_names)
    resolved = len(resolved_paths)
    mutated_targets = peft_model.peft_config["default"].target_modules
    if isinstance(mutated_targets, (set, tuple)):
        mutated_targets = sorted(mutated_targets)
    payload = {
        "issue": "PEFT #4328",
        "peft_version": peft.__version__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "requested": requested,
        "resolved": resolved,
        "requested_paths": requested_paths,
        "resolved_paths": resolved_paths,
        "pattern": pattern,
        "config_target_modules_after_get_peft_model": mutated_targets,
        "warnings": captured,
        "metadata_only": bool(model_meta and peft_meta),
        "reproduced": bool(
            peft.__version__ == "0.21.3"
            and transformers.__version__ == "5.3.0"
            and requested == 2
            and resolved == 6
            and model_meta
            and peft_meta
        ),
    }
    return payload


def main() -> dict:
    result_3818 = run_3818()
    result_4328 = run_4328()
    report = {
        "generated_by": "experiments/run_historical.py",
        "scaling_before": result_3818.get("scaling_before"),
        "scaling_after": result_3818.get("scaling_after"),
        "requested": result_4328.get("requested"),
        "resolved": result_4328.get("resolved"),
        "peft_0210_version": result_3818.get("peft_version"),
        "peft_main_version": result_4328.get("peft_version"),
        "transformers_main_version": result_4328.get("transformers_version"),
        "torch_main_version": result_4328.get("torch_version"),
        "metadata_only": bool(
            result_3818.get("metadata_only") is True
            and result_4328.get("metadata_only") is True
        ),
        "issue_3818": result_3818,
        "issue_4328": result_4328,
        "reproduced_3818": bool(result_3818.get("reproduced")),
        "reproduced_4328": bool(result_4328.get("reproduced")),
        "both_reproduced": bool(
            result_3818.get("reproduced") and result_4328.get("reproduced")
        ),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
    }
    write_report("historical.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
