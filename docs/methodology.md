# AdapterIntent methodology

## Pre-registration and gate mapping

`GATE.md` copies the pre-registered criteria from
`proposals/batch-07-selected.md` (section `adapterintent`) before building; no
threshold was weakened. Each success criterion maps to a deterministic
experiment script and a checked-in report:

| Criterion | Script | Report |
|---|---|---|
| S1 matrix coverage | `experiments/run_matrix.py` | `reports/coverage.json`, `reports/matrix.json` |
| S2 historical reproductions | `experiments/run_historical.py` (+ `historical_peft3818.py`) | `reports/historical.json` |
| S3 PEFT oracle | `experiments/run_oracle.py` | `reports/oracle.json` |
| S4 seeded defects | `experiments/run_mutations.py` | `reports/mutations.json` |
| S5 compile stability | `experiments/run_roundtrip.py` | `reports/roundtrip.json` |

`experiments/check_gate.py` re-runs all five scripts by default, reads the
resulting JSON reports, evaluates thresholds and kill conditions, and writes
`reports/gate.json`; `experiments/write_findings.py` renders
`reports/findings.md` from the same artifacts. No observed result is hardcoded.

## Metadata-only architectures

Models are built with local Transformers configuration classes inside
`with torch.device("meta")`; every parameter and buffer has `is_meta == True`
and no weight data or checkpoint is downloaded. Each architecture has four
decoder layers, hidden size 32, four attention heads, two KV heads, and
attention projection paths
`model.layers.{0..3}.self_attn.{q_proj,k_proj,v_proj,o_proj}` (16 dense attention
projections). Qwen3-MoE uses `Qwen3MoeConfig` / `Qwen3MoeForCausalLM` with two
experts; its dense attention projections are ordinary `nn.Linear` modules, while
expert weights are fused parameters (outside the compiler's declared dense
attention scope). PEFT is applied with `LoraConfig(init_lora_weights=False,
bias="none", task_type="CAUSAL_LM")` so no data initialization occurs.

Observed manifests are extracted from real PEFT models: target path (module
name relative to the wrapped base model), adapter rank, `lora_alpha`, PEFT's
computed `scaling`, and adapter parameter count (`numel` of `lora_A` + `lora_B`
weights, computed from meta shapes). Because meta tensors have no storage data,
these are metadata operations only.

## Intent semantics and compiler

An `IntentSpec` contains `family`, optional local `model_config`,
`target_modules` (regex string with `re.fullmatch`, or list of full paths/leaf
suffixes), optional `exclude_modules`, `r`, `lora_alpha`, `rank_pattern`,
`alpha_pattern`, and optional `layers_to_transform` / `layers_pattern`.

Planner/intended semantics:

- Target list entries match exact paths or `.{suffix}`; regex strings use
  `re.fullmatch`; `exclude_modules` is applied before target selection.
- `layers_to_transform` is treated as a real layer constraint for both list and
  regex forms (the declared intent). PEFT 0.21.3 does not apply it to regex
  strings (the config API rejects that combination) and bypasses it for exact
  full-path list entries; those produce a detected `dropped_scope` mismatch.
- Pattern keys use PEFT's `get_pattern_key` suffix-regex semantics
  (`(.*\.)?({key})$`). Multiple matching keys are reported as overlapping
  `rank_pattern` / `alpha_pattern` issues. For compilation, overlapping input
  patterns resolve deterministically by longest key (lexicographic tie-break),
  then are frozen into explicit per-target entries.
- Effective scaling is standard LoRA `alpha / rank`; per-target parameter count
  is `rank * (in_features + out_features)`.

The compiler emits exact full-path `target_modules`, clears
`exclude_modules` / `layers_to_transform` / `layers_pattern`, and writes
escaped full-path keys in `rank_pattern` / `alpha_pattern` only when a target
differs from the global `r` / `lora_alpha`. Each output pattern key can match
at most one target, so PEFT's `json.dumps(..., sort_keys=True)` serialization,
reload, and arbitrary dict/list ordering cannot change the manifest.

## Matrix construction (S1)

`src/adapterintent/matrix.py` generates exactly 160 unique configurations:
20 controls + 10 defects + 10 compile cases per family (`llama`, `qwen2`,
`qwen3_moe`, `mistral` → 40 each).

- **80 controls:** scoped full-path lists, scoped `layers_to_transform` leaf
  lists, broad leaf lists with `exclude_modules`, broad all-layer regexes with
  non-overlapping rank/alpha overrides. They are unambiguous under both intended
  and PEFT semantics.
- **40 defects:** per family, 4 overlapping-pattern defects (rank, alpha, both,
  three-way overlap), 3 dropped-scope defects (for Qwen3-MoE one is the real
  scoped-regex expansion; the others use PEFT's silent bypass of
  `layers_to_transform` for exact full-path list targets), and 3 unmatched
  target/pattern defects. Every seeded defect is a valid PEFT `LoraConfig` that
  either loads with warnings or silently mis-targets.
- **40 compile cases:** per family, 7 overlapping-pattern cases to normalize
  (including scoped regex and exclusion cases), plus scoped non-overlapping
  cases and a broad regex case.

Coverage properties are computed by code, not tags: `scoped_expressions` counts
configs whose intended selection covers a proper non-empty subset of decoder
layers (observed 80); `rank_alpha_overlap_cases` counts configs where at least
one selected target matches multiple rank or alpha pattern keys (observed 44).
Every configuration is processed through architecture construction, planned
manifest, real PEFT wrapping on meta device, and issue detection.

## Historical reproductions (S2)

- **PEFT #3818 with PEFT 0.21.0:** `experiments/historical_peft3818.py` runs in
  the isolated `.runtime/env_peft0210` environment. It builds the issue's tiny
  two-block `layers.N.q` model on meta device, configures
  `alpha_pattern={"q": 8, "layers.0.q": 64}` with default rank 8, records layer-0
  scaling `1.0`, calls real `LoraConfig.save_pretrained` / `from_pretrained`
  (which sorts nested pattern keys), wraps a fresh meta model and records layer-0
  scaling `8.0`. A rank variant (`{"q": 4, "layers.0.q": 16}`) records layer-0
  rank `4 -> 16`. Only `adapter_config.json` is written. Adapter tensor
  checkpoint save/load requires materialized weights and is not applicable on
  meta tensors; it is not needed to exercise the faulty config-order lookup.
- **PEFT #4328 with PEFT 0.21.3 + Transformers 5.3.0:** `run_historical.py`
  builds the issue's three-layer `Qwen3MoeForCausalLM` on meta device, computes
  the 2 module paths matched by `model\.layers\.1\.self_attn\.(q_proj|v_proj)`,
  applies `LoraConfig(r=2, target_modules=regex)` via `get_peft_model`, and
  observes 6 targeted modules across all three layers.

Both reports assert meta-only parameters and record pinned versions.

## Oracle, defects, compile stability (S3–S5)

- **S3:** For all 80 controls, compare intended manifest against real PEFT
  observed manifest for identical target path sets, ranks, alpha, scaling
  (`atol=1e-12`), and trainable params. Reported `exact_matches` uses target
  paths + ranks + scales; `field_matches` also checks alpha and params.
- **S4:** For the 80 controls, any detector issue counts as a false positive; for
  the 40 defects, a defect is detected when an observed issue code intersects
  its expected code list. Defect kinds are pattern overlap (16), dropped scope
  (12), and unmatched target/pattern (12).
- **S5:** For each of 40 compile cases, compute the source intended manifest,
  compile, verify the compiled config has no issues and preserves the manifest
  both in planner and real PEFT observation, then apply 3 real PEFT config
  save/reload cycles and 10 deterministic permutations of target-list/pattern-dict
  insertion order. After every reload/permutation, compare both planned and
  real PEFT observed manifests against the source intended manifest. Every
  failed comparison counts as a manifest mismatch.

## Bounded scope and honest caveats

The suite is deterministic and synthetic; it establishes correctness of the
planner, detector and compiler over the declared 160 cases and pinned PEFT
versions, not prevalence in public adapters. The compiler intentionally supports
dense attention projections only. The historical #3818 exercise validates
config serialization/reload and pattern-resolution scaling, not adapter tensor
file loading. No upstream maintainer confirmation or external adoption is
claimed or needed for the gate.
