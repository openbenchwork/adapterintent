#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3.12}"
uv venv --python "$PYTHON" .runtime/env_peft0210
uv pip install --python .runtime/env_peft0210/bin/python torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .runtime/env_peft0210/bin/python \
  transformers==5.3.0 peft==0.21.0
.runtime/env_peft0210/bin/python -c \
  "import peft, transformers, torch; print('historical env:', peft.__version__, transformers.__version__, torch.__version__)"
