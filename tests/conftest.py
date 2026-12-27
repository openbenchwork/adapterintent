from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adapterintent.architectures import FAMILIES, build_model, inventory  # noqa: E402


@pytest.fixture(scope="session")
def inventories():
    out = {}
    for family in FAMILIES:
        model = build_model(family)
        out[family] = inventory(model)
    return out
