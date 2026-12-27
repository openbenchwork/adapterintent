"""Intent specification model and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .architectures import FAMILIES

SUPPORTED_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class IntentSpec:
    """Declarative LoRA training intent for supported dense attention projections."""

    id: str
    family: str
    target_modules: str | list[str]
    r: int = 8
    lora_alpha: float = 8.0
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)
    exclude_modules: str | list[str] | None = None
    layers_to_transform: int | list[int] | None = None
    layers_pattern: str | list[str] | None = None
    model_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("IntentSpec.id must be a non-empty string")
        if self.family not in FAMILIES:
            raise ValueError(f"Unsupported architecture family: {self.family!r}")
        if isinstance(self.target_modules, str):
            if not self.target_modules:
                raise ValueError("target_modules string must not be empty")
        elif isinstance(self.target_modules, list):
            if not self.target_modules or not all(
                isinstance(item, str) and item for item in self.target_modules
            ):
                raise ValueError("target_modules list must contain non-empty strings")
        else:
            raise ValueError("target_modules must be a string or list of strings")
        if isinstance(self.exclude_modules, list) and not all(
            isinstance(item, str) and item for item in self.exclude_modules
        ):
            raise ValueError("exclude_modules list must contain non-empty strings")
        if self.exclude_modules is not None and not isinstance(
            self.exclude_modules, (str, list)
        ):
            raise ValueError("exclude_modules must be a string, list, or None")
        if not isinstance(self.r, int) or isinstance(self.r, bool) or self.r <= 0:
            raise ValueError("r must be a positive integer")
        if (
            not isinstance(self.lora_alpha, (int, float))
            or isinstance(self.lora_alpha, bool)
            or self.lora_alpha <= 0
        ):
            raise ValueError("lora_alpha must be positive")
        for key, value in self.rank_pattern.items():
            if not isinstance(key, str) or not key:
                raise ValueError("rank_pattern keys must be non-empty strings")
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("rank_pattern values must be positive integers")
        for key, value in self.alpha_pattern.items():
            if not isinstance(key, str) or not key:
                raise ValueError("alpha_pattern keys must be non-empty strings")
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError("alpha_pattern values must be positive numbers")
        if self.layers_to_transform is not None:
            if isinstance(self.layers_to_transform, int) and not isinstance(
                self.layers_to_transform, bool
            ):
                pass
            elif isinstance(self.layers_to_transform, list) and all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0
                for x in self.layers_to_transform
            ):
                pass
            else:
                raise ValueError(
                    "layers_to_transform must be an int or list of non-negative ints"
                )
        if self.model_config is not None and not isinstance(self.model_config, dict):
            raise ValueError("model_config must be a dict or None")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "family": self.family,
            "target_modules": self.target_modules,
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "rank_pattern": dict(self.rank_pattern),
            "alpha_pattern": dict(self.alpha_pattern),
            "exclude_modules": self.exclude_modules,
            "layers_to_transform": self.layers_to_transform,
            "layers_pattern": self.layers_pattern,
            "model_config": self.model_config,
        }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntentSpec:
        known = {
            "id",
            "family",
            "target_modules",
            "r",
            "lora_alpha",
            "rank_pattern",
            "alpha_pattern",
            "exclude_modules",
            "layers_to_transform",
            "layers_pattern",
            "model_config",
        }
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown spec fields: {sorted(unknown)}")
        return cls(
            id=data["id"],
            family=data["family"],
            target_modules=data["target_modules"],
            r=data.get("r", 8),
            lora_alpha=data.get("lora_alpha", 8.0),
            rank_pattern=dict(data.get("rank_pattern") or {}),
            alpha_pattern=dict(data.get("alpha_pattern") or {}),
            exclude_modules=data.get("exclude_modules"),
            layers_to_transform=data.get("layers_to_transform"),
            layers_pattern=data.get("layers_pattern"),
            model_config=data.get("model_config"),
        )
