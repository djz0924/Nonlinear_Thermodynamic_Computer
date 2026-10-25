#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG=${CONFIG:-configs/paper_v2_mnist.json}
PYTHON=${PYTHON:-python3}
BIN=${BIN:-}
ARGS=(--config "$CONFIG" --python "$PYTHON")
if [[ -n "$BIN" ]]; then
  ARGS+=(--binary "$BIN")
fi
exec "$PYTHON" scripts/build_paper_reservoirs_v2.py "${ARGS[@]}"
