# AdapterIntent

[![CI](https://github.com/openbenchwork/adapterintent/actions/workflows/ci.yml/badge.svg)](https://github.com/openbenchwork/adapterintent/actions/workflows/ci.yml)

Repository: [openbenchwork/adapterintent](https://github.com/openbenchwork/adapterintent)

Compile a LoRA training specification into an explicit layer-by-layer plan and
verify that real PEFT preserves its target paths, ranks, alpha/effective
scaling, and trainable parameter counts through configuration conversion and
reload.

AdapterIntent runs **before training**. It uses PyTorch meta-device
architectures (no weight data and no model downloads) and the real PEFT matching
and serialization code, so a targeting or rank/alpha mistake can be caught before
a fine-tuning run instead of after an expensive experiment.

## Pre-registered gate snapshot

The pre-registered criteria live in [`GATE.md`](GATE.md) (copied verbatim from
the Batch 07 selection before building). The checked-in gate result is
[`reports/gate.json`](reports/gate.json): **`gate_passed: true`**, no kill
criterion triggered.

| Criterion | Observed | Result |
|---|---|---|
| S1 — 160 configs, 4 families, >=40 scoped, >=40 overlap | 160 processed, 4 families (40 each), 80 scoped expressions, 44 rank/alpha overlap cases | pass |
| S2 — historical PEFT #3818 and #4328 reproduction | PEFT 0.21.0 `scaling_before=1.0` → `scaling_after=8.0`; PEFT 0.21.3 + Transformers 5.3.0 `requested=2` → `resolved=6`; metadata-only | pass |
| S3 — PEFT oracle on 80 clean controls | 80/80 exact matches on target paths, ranks and scales; all fields (alpha, params) 80/80 | pass |
| S4 — seeded defects and clean controls | 40/40 defects detected (16 overlap, 12 dropped scope, 12 unmatched), 0 false positives on 80 controls | pass |
| S5 — compile stability | 40/40 compiled configs stable, 0 manifest mismatches across 1,160 comparisons (3 save/reload cycles + 10 pattern-order permutations each) | pass |

Pinned environment: PEFT 0.21.3, Transformers 5.3.0, Torch 2.9.1+cpu, Python
3.12. The historical #3818 check runs in an isolated environment pinned to PEFT
0.21.0 (`requirements-historical.txt`). All 160 matrix configurations and both
historical reproductions use meta-device models only: no weights, checkpoints,
downloads, GPUs, or paid services.

Detailed evidence and narrative: [`reports/findings.md`](reports/findings.md),
[`docs/methodology.md`](docs/methodology.md), and the JSON reports in
[`reports/`](reports/).

## Quick start

```bash
# Main environment from the lockfile (torch CPU index configured in pyproject.toml)
uv sync --frozen

# Isolated PEFT 0.21.0 environment for the historical #3818 reproduction
bash experiments/setup_historical_env.sh

# Run the full gate (regenerates reports/*.json from real runs, writes gate.json)
uv run python experiments/check_gate.py

# Tests and lint
uv run pytest
uv run pytest -m "not live"
uv run ruff check .
uv build
```

Reproduce checked-in reports without rerunning:

```bash
uv run python experiments/check_gate.py --no-refresh
```

## CLI

All commands operate on JSON intent specs. The example below intentionally
overlaps generic and layer-specific pattern keys so `plan` reports the overlap
and `compile` freezes a stable explicit config; a non-overlapping spec verifies
with exit code 0.

```json
{
  "id": "attention-lora",
  "family": "qwen2",
  "target_modules": "model\\.layers\\.[01]\\.self_attn\\.(q_proj|v_proj)",
  "r": 8,
  "lora_alpha": 16,
  "rank_pattern": {"q_proj": 4, "layers\\.1\\.self_attn\\.q_proj": 16},
  "alpha_pattern": {"v_proj": 16, "layers\\.0\\.self_attn\\.v_proj": 64}
}
```

```bash
# Plan the intent, run real PEFT on a meta model, report issues / drift
uv run adapterintent plan --spec spec.json
uv run adapterintent plan --spec spec.json --json

# Diff two specs or manifests (exit 1 when different)
uv run adapterintent diff spec.json compiled.json

# Compile to an explicit, non-overlapping config and verify it
uv run adapterintent compile --spec spec.json --out compiled.json --json
```

Supported architecture families are `llama`, `qwen2`, `qwen3_moe` (Qwen3-MoE),
and `mistral`. A spec can optionally include a local `model_config` object;
otherwise a small deterministic 4-layer metadata-only configuration is used.
The compiler supports dense attention projections (`q_proj`, `k_proj`,
`v_proj`, `o_proj`). Its output uses exact full-path `target_modules` and
escaped full-path rank/alpha keys, so no two pattern keys can match the same
target and save/reload sorting or dict insertion order cannot change the
manifest.

`plan` detects overlapping `rank_pattern` / `alpha_pattern` keys, unmatched
target expressions or pattern keys, and scope mismatches between intended and
PEFT-observed targets (for example the PEFT #4328 Qwen3-MoE regex leaf collapse,
or exact-path targets bypassing `layers_to_transform`).

## Python API

```python
from adapterintent import (
    IntentSpec, build_manifest, build_model, compile_spec,
    detect_issues, inventory,
)
from adapterintent.peft_oracle import observe_spec

spec = IntentSpec(id="demo", family="llama", target_modules=["q_proj", "v_proj"], r=4, lora_alpha=8)
inv = inventory(build_model(spec.family))
intended = build_manifest(spec, inv)
observed = observe_spec(spec)           # real PEFT, meta device only
issues = detect_issues(spec, inv, observed)
compiled = compile_spec(spec, inv)      # explicit non-overlapping spec dict
```

## Scope and limitations

- **Metadata-only:** architectures are built from local Transformers configs on
  `torch.device("meta")`; no weights/checkpoints are read or written. For PEFT
  #3818 the real `LoraConfig` `adapter_config.json` writer/reader is exercised
  together with fresh meta-model wrapping; adapter tensor checkpoint I/O is not
  exercised because meta tensors cannot be copied to a checkpoint and is not
  needed for the scaling/rank mechanism.
- **Supported surface:** four small architecture families, dense attention
  projections for the compiler, standard LoRA scaling (`alpha / rank`), a
  single default adapter. No rsLoRA/DoRA/quantized models, MLP/expert compiler
  targeting, or training steps.
- **Synthetic matrix:** 160 deterministic configurations are a bounded
  correctness suite, not an empirical frequency survey of public adapters.
- **Prior art:** PEFT targeting/config documentation, PEFT issues
  [#3818](https://github.com/huggingface/peft/issues/3818) and
  [#4328](https://github.com/huggingface/peft/issues/4328), the
  [`lora-preflight`](https://pypi.org/project/lora-preflight/) adapter
  compatibility checker (serving-oriented), and vLLM PR
  [#59801](https://github.com/vllm-project/vllm/pull/59801) (per-module adapter
  scaling in serving). AdapterIntent is an authoring-time compiler/verifier, not
  a serving preflight replacement.
- No upstream issue/PR filing is performed by this project. Findings reproduce
  upstream reports on pinned versions; maintainer status is not claimed.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md).
