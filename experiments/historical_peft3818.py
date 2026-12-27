"""Self-contained metadata-only reproduction of PEFT issue #3818.

Run with the isolated PEFT 0.21.0 environment.  No weight data is allocated:
the tiny two-layer module and all PEFT adapter tensors live on the meta device.
Only adapter_config.json is serialized and reloaded, which is the exact file
writer/reader implicated in the issue.
"""

from __future__ import annotations

import json
import os
import tempfile

import peft
import torch
import torch.nn as nn
import transformers
from peft import LoraConfig, get_peft_model


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Block() for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = block(x)
        return x


def all_meta(model: nn.Module) -> bool:
    tensors = list(model.parameters()) + list(model.buffers())
    return bool(tensors) and all(tensor.device.type == "meta" for tensor in tensors)


def build_meta_model() -> TinyModel:
    with torch.device("meta"):
        return TinyModel()


def scalings(model: nn.Module) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, module in model.named_modules():
        if hasattr(module, "scaling") and "default" in module.scaling:
            # Strip the PEFT wrapper prefix to report model layer paths.
            key = name
            if key.startswith("base_model.model."):
                key = key[len("base_model.model.") :]
            out[key] = float(module.scaling["default"])
    return dict(sorted(out.items()))


def ranks(model: nn.Module) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, module in model.named_modules():
        if hasattr(module, "r") and "default" in module.r:
            key = name
            if key.startswith("base_model.model."):
                key = key[len("base_model.model.") :]
            out[key] = int(module.r["default"])
    return dict(sorted(out.items()))


def main() -> dict:
    torch.manual_seed(0)
    base = build_meta_model()
    config = LoraConfig(
        target_modules=["q"],
        init_lora_weights=False,
        alpha_pattern={"q": 8, "layers.0.q": 64},
    )
    model = get_peft_model(base, config)
    before = scalings(model)
    meta_model_before = all_meta(base) and all_meta(model)

    rank_base = build_meta_model()
    rank_config = LoraConfig(
        target_modules=["q"],
        init_lora_weights=False,
        rank_pattern={"q": 4, "layers.0.q": 16},
    )
    rank_model = get_peft_model(rank_base, rank_config)
    rank_before = ranks(rank_model)
    meta_rank_model = all_meta(rank_base) and all_meta(rank_model)

    with tempfile.TemporaryDirectory() as directory:
        config.save_pretrained(directory)
        files = sorted(os.listdir(directory))
        with open(os.path.join(directory, "adapter_config.json"), encoding="utf-8") as handle:
            saved = json.load(handle)
        reloaded_config = LoraConfig.from_pretrained(directory)
        reloaded_alpha_order = list(reloaded_config.alpha_pattern.keys())

        reloaded_base = build_meta_model()
        reloaded_model = get_peft_model(reloaded_base, reloaded_config)
        after = scalings(reloaded_model)
        meta_model_after = all_meta(reloaded_base) and all_meta(reloaded_model)

        with tempfile.TemporaryDirectory() as rank_directory:
            rank_config.save_pretrained(rank_directory)
            rank_reloaded_config = LoraConfig.from_pretrained(rank_directory)
            rank_reloaded_base = build_meta_model()
            rank_reloaded_model = get_peft_model(rank_reloaded_base, rank_reloaded_config)
            rank_after = ranks(rank_reloaded_model)
            meta_rank_after = all_meta(rank_reloaded_base) and all_meta(rank_reloaded_model)

    metadata_only = bool(
        meta_model_before
        and meta_model_after
        and meta_rank_model
        and meta_rank_after
        and files == ["adapter_config.json"]
    )
    result = {
        "issue": "PEFT #3818",
        "peft_version": peft.__version__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "scaling_before": before.get("layers.0.q"),
        "scaling_after": after.get("layers.0.q"),
        "scalings_before": before,
        "scalings_after": after,
        "rank_before_layer0": rank_before.get("layers.0.q"),
        "rank_after_layer0": rank_after.get("layers.0.q"),
        "ranks_before": rank_before,
        "ranks_after": rank_after,
        "saved_alpha_pattern_key_order": list(saved.get("alpha_pattern", {}).keys()),
        "reloaded_alpha_pattern_key_order": reloaded_alpha_order,
        "files_written": files,
        "metadata_only": metadata_only,
    }
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
