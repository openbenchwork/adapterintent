from __future__ import annotations

import pytest

from adapterintent.architectures import FAMILIES, assert_meta_only, build_model
from adapterintent.matrix import build_matrix, matrix_summary
from adapterintent.planner import has_pattern_overlap, is_scoped_expression


@pytest.fixture(scope="session")
def matrix():
    return build_matrix()


def test_matrix_has_exactly_160_configs_across_four_families(matrix):
    summary = matrix_summary(matrix)
    assert summary["configurations"] == 160
    assert summary["families"] == 4
    assert summary["unique_ids"] == 160
    assert summary["per_family"] == {
        "llama": 40,
        "qwen2": 40,
        "qwen3_moe": 40,
        "mistral": 40,
    }
    assert summary["subsets"] == {"control": 80, "defect": 40, "compile": 40}


def test_matrix_has_scoped_and_overlap_coverage(matrix, inventories):
    scoped = []
    overlap = []
    for case in matrix:
        inv = inventories[case.spec.family]
        if is_scoped_expression(case.spec, inv):
            scoped.append(case.spec.id)
        if has_pattern_overlap(case.spec, inv):
            overlap.append(case.spec.id)
    assert len(scoped) >= 40
    assert len(overlap) >= 40
    # Every family contributes both structural categories.
    for family in FAMILIES:
        assert any(case.spec.family == family and case.spec.id in scoped for case in matrix)
        assert any(case.spec.family == family and case.spec.id in overlap for case in matrix)


def test_defect_kind_distribution(matrix):
    defects = [case for case in matrix if case.subset == "defect"]
    assert len(defects) == 40
    kinds = {}
    for case in defects:
        kinds[case.defect_kind] = kinds.get(case.defect_kind, 0) + 1
        assert case.expected_codes
    assert kinds["pattern_overlap"] == 16
    assert kinds["scope_dropped"] == 12
    assert kinds["scope_unmatched"] == 12


def test_compile_cases_are_marked_compile_and_have_expected_kinds(matrix):
    compile_cases = [case for case in matrix if case.subset == "compile"]
    assert len(compile_cases) == 40
    assert all(case.expected_codes == [] for case in compile_cases)
    # Some compile inputs intentionally contain overlapping patterns to normalize.
    with_patterns = [
        case
        for case in compile_cases
        if case.spec.rank_pattern or case.spec.alpha_pattern
    ]
    assert len(with_patterns) == 40


@pytest.mark.parametrize("family", FAMILIES)
def test_architectures_build_metadata_only(family):
    model = build_model(family)
    assert assert_meta_only(model)
    tensors = list(model.parameters()) + list(model.buffers())
    assert all(t.device.type == "meta" and t.is_meta for t in tensors)
