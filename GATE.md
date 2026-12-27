# AdapterIntent — Pre-registered release gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-07-selected.md`
(section `adapterintent`) before building. Criteria are not weakened.

## Success criteria

- **S1:** exactly 160 configurations across 4 architecture families, >=40 scoped expressions and >=40 rank/alpha overlap cases.
- **S2:** reproduce PEFT #3818 scaling change with PEFT 0.21.0 and #4328 2-to-6 targeting expansion with PEFT 0.21.3 + Transformers 5.3.0: scaling_before==1, scaling_after==8, requested==2, resolved==6.
- **S3:** match PEFT observed target paths, ranks and computed scales on all 80 unambiguous control configurations.
- **S4:** detect all 40 seeded scope/overlap defects; 0 false positives on 80 clean controls.
- **S5:** compile 40 supported configurations whose intended manifests stay identical after 3 save/reload cycles and 10 pattern-order permutations each; manifest_mismatches==0.

## Kill criteria

- **Kill:** either historical mechanism cannot be exercised metadata-only; any clean control produces incorrect manifest; any generated config silently changes intended layer selection/scale.

## Automated verification commands

- Full gate (writes `reports/gate.json`): `uv run python experiments/check_gate.py`
- Matrix / coverage (S1): `uv run python experiments/run_matrix.py` → `reports/coverage.json`
- Historical reproduction (S2): `uv run python experiments/run_historical.py` (main env plus isolated PEFT 0.21.0 env pinned in `envs/`) → `reports/historical.json`
- Oracle match (S3): `uv run python experiments/run_oracle.py` → `reports/oracle.json`
- Seeded defects (S4): `uv run python experiments/run_mutations.py` → `reports/mutations.json`
- Compile / roundtrip (S5): `uv run python experiments/run_roundtrip.py` → `reports/roundtrip.json`
- Tests: `uv run pytest`
- Gate result path: `reports/gate.json`

## Environment / scope constraints

CPU-only, PyTorch meta-device architectures only (no weight data, no checkpoint or
model downloads), pinned PEFT/Transformers versions in isolated environments,
bounded memory and time. Distribution/adoption is post-release only and is not
part of this gate.
