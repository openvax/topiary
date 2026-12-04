#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/scripts/resolve_python.sh"
resolve_topiary_python
unset SCRIPT_DIR

"${PYTHON}" -m ruff check topiary/ tests/
"${PYTHON}" -m ty check --python "${PYTHON}" --error-on-warning

echo 'Passes ruff and package-wide ty checks'
