#!/bin/bash
# Resubmit incomplete PSS jobs (timeouts / errors) up to max 2 attempts total.
#
# Usage:
#   ./run_pss_resubmit.sh
#   ./run_pss_resubmit.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REGISTRY="${PSS_REGISTRY:-${SCRIPT_DIR}/pss_results/pss_job_registry.json}"
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null)"
    fi
fi
export PYTHON_BIN
DRY_RUN=()
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=(--dry-run)
fi

if [ ! -f "$REGISTRY" ]; then
    echo "ERROR: Registry not found: $REGISTRY (run run_pss_batch.sh first)"
    exit 1
fi

"$PYTHON_BIN" "${SCRIPT_DIR}/pss_job_registry.py" --registry "$REGISTRY" sync-filesystem || true
"$PYTHON_BIN" "${SCRIPT_DIR}/pss_resubmit_jobs.py" --registry "$REGISTRY" "${DRY_RUN[@]}"
echo "Done. See ${SCRIPT_DIR}/pss_results/pss_job_failures.md"
