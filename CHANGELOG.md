# Changelog

## v0.1.0 — 2026-12-27

Initial release, gated by the pre-registered criteria in `GATE.md`.

- Added `adapterintent` Python package (`plan`, `diff`, `compile` CLI and API)
  for Llama, Qwen2, Qwen3-MoE and Mistral metadata-only architectures.
- Added deterministic 160-configuration matrix: 80 controls, 40 seeded
  scope/overlap defects, 40 compiler-supported configs across 4 families
  (80 scoped expressions, 44 rank/alpha overlap cases).
- Reproduced PEFT #3818 scaling change (`1.0 -> 8.0`, rank `4 -> 16`) in
  isolated PEFT 0.21.0 environment using real config save/reload on meta models.
- Reproduced PEFT #4328 2-to-6 targeting expansion with PEFT 0.21.3 +
  Transformers 5.3.0 on a meta-device Qwen3-MoE model.
- Added oracle, mutation, roundtrip/permutation experiments and automated gate
  check writing `reports/gate.json` (all five success criteria passed, no kill
  criterion triggered).
- Added explicit non-overlapping compiler, issue detection, tests, docs, lockfile
  and CI workflow.
