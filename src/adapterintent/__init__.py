"""AdapterIntent: verify and compile LoRA intent through real PEFT."""

from __future__ import annotations

__version__ = "0.1.0"

from .architectures import FAMILIES, build_model, inventory  # noqa: E402
from .compiler import compile_spec  # noqa: E402
from .diff import diff_manifests  # noqa: E402
from .planner import (  # noqa: E402
    build_manifest,
    detect_issues,
    manifests_match,
    select_targets,
)
from .spec import IntentSpec  # noqa: E402

__all__ = [
    "FAMILIES",
    "IntentSpec",
    "build_manifest",
    "build_model",
    "compile_spec",
    "detect_issues",
    "diff_manifests",
    "inventory",
    "manifests_match",
    "select_targets",
]
