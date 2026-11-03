#!/usr/bin/env bash
# External-benchmark model suite; arguments are passed to scripts/run_model_suite.py.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${DRSAM3_PYTHON:-python3}" "$SCRIPT_DIR/../scripts/run_model_suite.py" "$@"
