"""Deterministic 160-configuration matrix for the pre-registered gate.

80 unambiguous controls, 40 seeded defects (16 pattern overlaps, 12 dropped
scope, 12 unmatched target/pattern cases), and 40 compiler-supported configs,
20 of each per architecture family (4 families x 40 = 160).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .architectures import FAMILIES
from .spec import IntentSpec


@dataclass
class MatrixCase:
    spec: IntentSpec
    subset: str  # "control", "defect", "compile"
    expected_codes: list[str] = field(default_factory=list)
    defect_kind: str | None = None


def _layers(values: list[int]) -> list[int]:
    return sorted(set(int(v) for v in values))


def _path(layer: int, projection: str) -> str:
    return f"model.layers.{layer}.self_attn.{projection}"


def _escaped_path(layer: int, projection: str) -> str:
    return re.escape(_path(layer, projection))


def _controls(family: str, fi: int) -> list[MatrixCase]:
    cases: list[MatrixCase] = []
    layer_shift = fi

    # 0..4: scoped full-path lists
    base_layers = [[0, 1], [1, 2], [2, 3], [0, 2], [1, 3]]
    projs_by_i = [
        ["q_proj", "v_proj"],
        ["q_proj", "k_proj"],
        ["q_proj", "v_proj", "o_proj"],
        ["k_proj", "v_proj"],
        ["q_proj", "k_proj", "v_proj"],
    ]
    for i in range(5):
        layers = _layers([(layer + layer_shift) % 4 for layer in base_layers[i]])
        projs = projs_by_i[i]
        target_modules = [_path(layer, proj) for layer in layers for proj in projs]
        r = [4, 8, 16, 4, 8][i]
        alpha = [8, 16, 32, 16, 8][i]
        rank_pattern: dict[str, int] = {}
        alpha_pattern: dict[str, float] = {}
        if i in (0, 2, 4):
            rank_pattern = {_escaped_path(layers[0], projs[0]): r * 2}
            alpha_pattern = {_escaped_path(layers[1], projs[-1]): float(alpha) * 2}
        cases.append(
            MatrixCase(
                spec=IntentSpec(
                    id=f"{family}-control-{i:02d}",
                    family=family,
                    target_modules=target_modules,
                    r=r,
                    lora_alpha=alpha,
                    rank_pattern=rank_pattern,
                    alpha_pattern=alpha_pattern,
                ),
                subset="control",
            )
        )

    # 5..9: scoped with layers_to_transform + leaf list
    layer_sets = [
        [fi % 4, (fi + 2) % 4],
        [(fi + 1) % 4, (fi + 3) % 4],
        [(fi) % 4, (fi + 1) % 4, (fi + 2) % 4],
        [(fi + 2) % 4],
        [(fi) % 4, (fi + 3) % 4],
    ]
    projs_sets = [
        ["q_proj", "v_proj"],
        ["q_proj", "k_proj"],
        ["q_proj", "v_proj", "o_proj"],
        ["k_proj", "v_proj"],
        ["q_proj", "k_proj", "v_proj", "o_proj"],
    ]
    for i in range(5):
        idx = 5 + i
        layers = _layers(layer_sets[i])
        projs = projs_sets[i]
        r = [8, 4, 16, 8, 4][i]
        alpha = [16, 8, 32, 16, 8][i]
        rank_key = projs[0]
        alpha_proj = projs[-1]
        cases.append(
            MatrixCase(
                spec=IntentSpec(
                    id=f"{family}-control-{idx:02d}",
                    family=family,
                    target_modules=list(projs),
                    layers_to_transform=layers,
                    r=r,
                    lora_alpha=alpha,
                    rank_pattern={rank_key: r * 2},
                    alpha_pattern={
                        _escaped_path(layers[0], alpha_proj): float(alpha) * 2
                    },
                ),
                subset="control",
            )
        )

    # 10..14: broad leaf list + exclude_modules
    broad_defs = [
        (["q_proj", "v_proj", "o_proj"], ["v_proj"]),
        (["q_proj", "k_proj", "v_proj", "o_proj"], ["o_proj"]),
        (["q_proj", "k_proj", "v_proj"], ["k_proj"]),
        (["q_proj", "v_proj"], [r".*\.layers\.3\.self_attn\.v_proj"]),
        (
            ["q_proj", "k_proj", "v_proj", "o_proj"],
            ["v_proj", "layers.3.self_attn.o_proj"],
        ),
    ]
    for i in range(5):
        idx = 10 + i
        projs, exclude = broad_defs[i]
        r = [4, 8, 16, 4, 8][i]
        alpha = [8, 16, 32, 8, 16][i]
        cases.append(
            MatrixCase(
                spec=IntentSpec(
                    id=f"{family}-control-{idx:02d}",
                    family=family,
                    target_modules=list(projs),
                    exclude_modules=exclude,
                    r=r,
                    lora_alpha=alpha,
                    rank_pattern={_escaped_path(fi % 4, "q_proj"): r * 2},
                    alpha_pattern={_escaped_path((fi + 1) % 4, "q_proj"): float(alpha) * 2},
                ),
                subset="control",
            )
        )

    # 15..19: broad all-layer regex + non-overlapping patterns
    regex_projs = [
        ["q_proj", "v_proj"],
        ["q_proj", "k_proj"],
        ["q_proj", "v_proj", "o_proj"],
        ["k_proj", "v_proj"],
        ["q_proj", "k_proj", "v_proj", "o_proj"],
    ]
    for i in range(5):
        idx = 15 + i
        projs = regex_projs[i]
        r = [8, 4, 16, 8, 4][i]
        alpha = [16, 8, 32, 16, 8][i]
        rank_proj = "q_proj" if "q_proj" in projs else projs[0]
        alpha_proj = projs[-1]
        assert alpha_proj != rank_proj
        target = rf"model\.layers\.\d+\.self_attn\.({'|'.join(projs)})"
        cases.append(
            MatrixCase(
                spec=IntentSpec(
                    id=f"{family}-control-{idx:02d}",
                    family=family,
                    target_modules=target,
                    r=r,
                    lora_alpha=alpha,
                    rank_pattern={rank_proj: r * 2},
                    alpha_pattern={
                        _escaped_path(fi % 4, alpha_proj): float(alpha) * 2
                    },
                ),
                subset="control",
            )
        )
    return cases


def _defects(family: str, fi: int) -> list[MatrixCase]:
    cases: list[MatrixCase] = []

    # D0: insertion-order overlapping rank_pattern
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-00",
                family=family,
                target_modules=["q_proj", "v_proj"],
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path((fi + 1) % 4, "q_proj"): 16,
                },
            ),
            subset="defect",
            expected_codes=["overlapping_rank_pattern"],
            defect_kind="pattern_overlap",
        )
    )
    # D1: overlapping alpha_pattern
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-01",
                family=family,
                target_modules=["q_proj", "k_proj"],
                r=4,
                lora_alpha=8,
                alpha_pattern={
                    "q_proj": 16,
                    _escaped_path((fi + 2) % 4, "q_proj"): 64,
                },
            ),
            subset="defect",
            expected_codes=["overlapping_alpha_pattern"],
            defect_kind="pattern_overlap",
        )
    )
    # D2: three overlapping rank_pattern keys
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-02",
                family=family,
                target_modules=["q_proj", "v_proj"],
                r=4,
                lora_alpha=8,
                rank_pattern={
                    _escaped_path(0, "q_proj"): 16,
                    r"self_attn\.q_proj": 8,
                    "q_proj": 4,
                },
            ),
            subset="defect",
            expected_codes=["overlapping_rank_pattern"],
            defect_kind="pattern_overlap",
        )
    )
    # D3: both rank and alpha overlaps
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-03",
                family=family,
                target_modules=["v_proj", "o_proj"],
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "v_proj": 4,
                    _escaped_path((fi + 3) % 4, "v_proj"): 16,
                },
                alpha_pattern={
                    "v_proj": 8,
                    _escaped_path((fi + 3) % 4, "v_proj"): 32,
                },
            ),
            subset="defect",
            expected_codes=["overlapping_rank_pattern", "overlapping_alpha_pattern"],
            defect_kind="pattern_overlap",
        )
    )
    # D4: dropped layer scope (Qwen3-MoE regex leaf collapse or exact paths
    # bypassing layers_to_transform)
    if family == "qwen3_moe":
        d4_target = r"model\.layers\.1\.self_attn\.(q_proj|v_proj)"
        d4_layers = None
    else:
        d4_target = [
            _path(layer, projection)
            for layer in range(4)
            for projection in ("q_proj", "v_proj")
        ]
        d4_layers = [(fi + 1) % 4]
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-04",
                family=family,
                target_modules=d4_target,
                layers_to_transform=d4_layers,
                r=8,
                lora_alpha=16,
            ),
            subset="defect",
            expected_codes=["dropped_scope"],
            defect_kind="scope_dropped",
        )
    )
    # D5: exact full-path list ignores layers_to_transform for all projections
    all_qko_paths = [
        _path(layer, projection)
        for layer in range(4)
        for projection in ("q_proj", "k_proj", "o_proj")
    ]
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-05",
                family=family,
                target_modules=all_qko_paths,
                layers_to_transform=[(fi + 2) % 4],
                r=4,
                lora_alpha=8,
            ),
            subset="defect",
            expected_codes=["dropped_scope"],
            defect_kind="scope_dropped",
        )
    )
    # D6: exact full-path list ignores layers_to_transform
    all_qv_paths = [
        _path(layer, projection)
        for layer in range(4)
        for projection in ("q_proj", "v_proj")
    ]
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-06",
                family=family,
                target_modules=all_qv_paths,
                layers_to_transform=[fi % 4],
                r=8,
                lora_alpha=16,
            ),
            subset="defect",
            expected_codes=["dropped_scope"],
            defect_kind="scope_dropped",
        )
    )
    # D7: unmatched projection in target list
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-07",
                family=family,
                target_modules=["q_proj", "v_proj", "x_proj"],
                r=8,
                lora_alpha=16,
            ),
            subset="defect",
            expected_codes=["unmatched_target"],
            defect_kind="scope_unmatched",
        )
    )
    # D8: unmatched scoped full path
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-08",
                family=family,
                target_modules=[
                    _path(1, "q_proj"),
                    _path(9, "q_proj"),
                ],
                r=4,
                lora_alpha=8,
            ),
            subset="defect",
            expected_codes=["unmatched_target"],
            defect_kind="scope_unmatched",
        )
    )
    # D9: unmatched rank/alpha pattern keys
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-defect-09",
                family=family,
                target_modules=["q_proj", "v_proj"],
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "q_proj": 8,
                    _escaped_path(0, "o_proj"): 16,
                },
                alpha_pattern={_escaped_path(3, "k_proj"): 64},
            ),
            subset="defect",
            expected_codes=["unmatched_pattern"],
            defect_kind="scope_unmatched",
        )
    )
    return cases


def _compile_cases(family: str, fi: int) -> list[MatrixCase]:
    cases: list[MatrixCase] = []

    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-00",
                family=family,
                target_modules=["q_proj", "v_proj"],
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path(1, "q_proj"): 16,
                },
                alpha_pattern={
                    "v_proj": 32,
                    _escaped_path(2, "v_proj"): 64,
                },
            ),
            subset="compile",
        )
    )
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-01",
                family=family,
                target_modules=["q_proj", "k_proj", "v_proj"],
                r=4,
                lora_alpha=8,
                alpha_pattern={
                    "q_proj": 16,
                    _escaped_path(0, "q_proj"): 64,
                },
                rank_pattern={
                    "k_proj": 8,
                    r"self_attn\.k_proj": 16,
                },
            ),
            subset="compile",
        )
    )
    layers2 = _layers([fi % 4, (fi + 1) % 4])
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-02",
                family=family,
                target_modules=(
                    rf"model\.layers\.(?:{'|'.join(str(layer) for layer in layers2)})"
                    r"\.self_attn\.(q_proj|v_proj)"
                ),
                r=8,
                lora_alpha=8,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path(layers2[0], "q_proj"): 8,
                },
                alpha_pattern={
                    "v_proj": 16,
                    _escaped_path(layers2[1], "v_proj"): 32,
                },
            ),
            subset="compile",
        )
    )
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-03",
                family=family,
                target_modules=["q_proj", "v_proj"],
                exclude_modules=["v_proj"],
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path(fi % 4, "q_proj"): 16,
                },
                alpha_pattern={
                    r"self_attn\.q_proj": 32,
                    "q_proj": 8,
                },
            ),
            subset="compile",
        )
    )
    layers3 = _layers([(fi + k) % 4 for k in (0, 1, 2)])
    target3 = [_path(layer, proj) for layer in layers3 for proj in ("q_proj", "v_proj")]
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-04",
                family=family,
                target_modules=target3,
                r=4,
                lora_alpha=8,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path(layers3[-1], "q_proj"): 8,
                },
                alpha_pattern={
                    "v_proj": 16,
                    _escaped_path(layers3[0], "v_proj"): 32,
                },
            ),
            subset="compile",
        )
    )
    layers5 = _layers([(fi + 1) % 4, (fi + 2) % 4])
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-05",
                family=family,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                layers_to_transform=layers5,
                r=8,
                lora_alpha=16,
                rank_pattern={
                    "o_proj": 4,
                    _escaped_path(layers5[0], "o_proj"): 16,
                },
                alpha_pattern={
                    "q_proj": 16,
                    r"self_attn\.q_proj": 64,
                },
            ),
            subset="compile",
        )
    )
    layers6 = _layers([(fi + 2) % 4, (fi + 3) % 4])
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-06",
                family=family,
                target_modules=(
                    rf"model\.layers\.(?:{'|'.join(str(layer) for layer in layers6)})"
                    r"\.self_attn\.(q_proj|o_proj)"
                ),
                r=8,
                lora_alpha=8,
                rank_pattern={
                    "q_proj": 4,
                    _escaped_path(layers6[-1], "q_proj"): 8,
                },
                alpha_pattern={
                    "o_proj": 8,
                    r"self_attn\.o_proj": 16,
                    _escaped_path(layers6[0], "o_proj"): 64,
                },
            ),
            subset="compile",
        )
    )
    layers7 = _layers([fi % 4, (fi + 3) % 4])
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-07",
                family=family,
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=layers7,
                r=8,
                lora_alpha=16,
                rank_pattern={"q_proj": 16},
                alpha_pattern={_escaped_path(layers7[0], "v_proj"): 32},
            ),
            subset="compile",
        )
    )
    layers8 = _layers([fi % 4, (fi + 2) % 4])
    target8 = [
        _path(layer, proj)
        for layer in layers8
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-08",
                family=family,
                target_modules=target8,
                exclude_modules=[f"layers.{layers8[1]}.self_attn.o_proj"],
                r=4,
                lora_alpha=8,
                rank_pattern={"k_proj": 8},
                alpha_pattern={_escaped_path(layers8[0], "v_proj"): 64},
            ),
            subset="compile",
        )
    )
    cases.append(
        MatrixCase(
            spec=IntentSpec(
                id=f"{family}-compile-09",
                family=family,
                target_modules=r"model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
                r=4,
                lora_alpha=8,
                rank_pattern={
                    _escaped_path(0, "q_proj"): 8,
                    _escaped_path(2, "v_proj"): 16,
                },
                alpha_pattern={"q_proj": 16},
            ),
            subset="compile",
        )
    )
    return cases


def build_matrix() -> list[MatrixCase]:
    """Return the deterministic 160-case matrix."""
    cases: list[MatrixCase] = []
    for fi, family in enumerate(FAMILIES):
        cases.extend(_controls(family, fi))
        cases.extend(_defects(family, fi))
        cases.extend(_compile_cases(family, fi))
    return cases


def matrix_summary(cases: list[MatrixCase] | None = None) -> dict[str, Any]:
    """Structural pre-check of the matrix (without running PEFT)."""
    cases = build_matrix() if cases is None else cases
    per_family: dict[str, int] = {}
    subsets: dict[str, int] = {}
    for case in cases:
        per_family[case.spec.family] = per_family.get(case.spec.family, 0) + 1
        subsets[case.subset] = subsets.get(case.subset, 0) + 1
    return {
        "configurations": len(cases),
        "families": len(per_family),
        "per_family": per_family,
        "subsets": subsets,
        "unique_ids": len({case.spec.id for case in cases}),
    }
