# AGENTS.md — adapterintent

## Purpose

Authoring-time LoRA intent planner/verifier/compiler using real PEFT on
PyTorch meta-device architectures. Gate-first project; pre-registered criteria
in `GATE.md`.

## Commands

- Sync main env: `uv sync --frozen`
- Historical PEFT 0.21.0 env: `bash experiments/setup_historical_env.sh`
- Full gate (regenerates reports, writes `reports/gate.json`):
  `uv run python experiments/check_gate.py`
- Re-evaluate checked-in reports only:
  `uv run python experiments/check_gate.py --no-refresh`
- Tests: `uv run pytest` (`uv run pytest -m "not live"` for unit only)
- Lint: `uv run ruff check .`
- Build: `uv build`

## Rules and gotchas

- CPU-only, meta-device only: never download model weights or checkpoints; never
  remove `torch.device("meta")` construction from architecture/evidence code.
- Pinned versions: PEFT 0.21.3, Transformers 5.3.0, Torch 2.9.1+cpu in the main
  env; PEFT 0.21.0 in `.runtime/env_peft0210` for the #3818 historical check.
  `run_historical.py` looks for `.runtime/env_peft0210/bin/python` or
  `ADAPTERINTENT_PEFT0210_PYTHON`.
- Do not hand-edit numbers in `reports/*.json` or `reports/findings.md`; rerun
  `experiments/check_gate.py` (reports are deterministic and checked in).
- Gate failure means do not create/push a public repo, tag, or release.
- `experiments/check_gate.py` exits non-zero when the gate fails; CI runs it
  fresh so `reports/gate.json` is verified against real execution.
- Historical #3818 exercises PEFT's real `LoraConfig` save/reload
  (`adapter_config.json`) plus meta-model re-instantiation; adapter tensor
  save/load is intentionally out of scope without weights.
- Keep generated/runtime environments under ignored `.runtime/`; never commit
  `.venv/`, `.runtime/`, caches, or `dist/`.
