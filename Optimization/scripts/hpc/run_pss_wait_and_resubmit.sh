#!/bin/bash
# Wait for PSS SLURM jobs to finish, resubmit incomplete once, wait again, report failures.
#
# Usage:
#   ./run_pss_wait_and_resubmit.sh
#   ./run_pss_wait_and_resubmit.sh --poll-seconds 120

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
POLL_SECONDS="${PSS_POLL_SECONDS:-300}"
if [ "${1:-}" = "--poll-seconds" ] && [ -n "${2:-}" ]; then
    POLL_SECONDS="$2"
fi

_wait_for_pss_queue_empty() {
    local label="$1"
    echo "Waiting for PSS jobs to leave the queue ($label)..."
    while true; do
        if ! command -v squeue >/dev/null 2>&1; then
            echo "squeue not available; skipping wait ($label)"
            return 0
        fi
        local count
        # Match default SBATCH name (pss_opt) and legacy per-patient names (pss_814_A, …).
        count=$(squeue -h -u "${USER:-}" -o "%j" 2>/dev/null | grep -cE '^pss(_opt|_)' || true)
        count=${count:-0}
        if [ "$count" -eq 0 ]; then
            echo "  No running PSS jobs in queue."
            break
        fi
        echo "  ${count} pss_opt job(s) still running; sleeping ${POLL_SECONDS}s..."
        sleep "$POLL_SECONDS"
    done
}

_wait_for_pss_queue_empty "after initial batch"
bash "${SCRIPT_DIR}/run_pss_resubmit.sh"

_wait_for_pss_queue_empty "after resubmit round"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null)"
    fi
fi
REGISTRY="${PSS_REGISTRY:-${SCRIPT_DIR}/pss_results/pss_job_registry.json}"
"$PYTHON_BIN" "${SCRIPT_DIR}/pss_job_registry.py" --registry "$REGISTRY" sync-filesystem
"$PYTHON_BIN" "${SCRIPT_DIR}/pss_job_registry.py" --registry "$REGISTRY" write-failure-report

REGISTRY="${SCRIPT_DIR}/pss_results/pss_job_registry.json"
FAILURES=$("$PYTHON_BIN" -c "
import json
from pathlib import Path
p = Path('${REGISTRY}')
reg = json.loads(p.read_text())
failed = [k for k,v in reg.get('jobs',{}).items() if v.get('status')=='failed']
completed = [k for k,v in reg.get('jobs',{}).items() if v.get('status')=='completed']
print(len(completed), len(failed))
")

echo "PSS wait/resubmit done. Completed/failed: ${FAILURES}"
echo "See ${SCRIPT_DIR}/pss_results/pss_job_failures.md"
