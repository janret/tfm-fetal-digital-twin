#!/bin/bash
# Usage:
#   ./run_batch_adaptive_optimisation.sh <patient_id_1> <patient_id_2> ...
# Example:
#   ./run_batch_adaptive_optimisation.sh 952 933 924 814
# If no arguments are provided, all optimizable patients from the workbook are used.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null || true)"
    fi
fi

if [ "$#" -eq 0 ]; then
    if [ -z "${PYTHON_BIN:-}" ]; then
        echo "ERROR: PYTHON_BIN not set and no python3 found for workbook patient discovery"
        exit 1
    fi
    PATIENT_LIST=$(cd "${OPT_ROOT}" && "${PYTHON_BIN}" "${OPT_ROOT}/optimise.py" --list-optimisable-patients 2>/dev/null)
    read -r -a PATIENT_IDS <<< "${PATIENT_LIST}"
    if [ "${#PATIENT_IDS[@]}" -eq 0 ]; then
        echo "ERROR: No optimizable patients found in IMPACT_optimisation_patients.xlsx"
        exit 1
    fi
    echo "Resolved ${#PATIENT_IDS[@]} optimizable patients from workbook."
else
    PATIENT_IDS=("$@")
fi

mkdir -p "${SCRIPT_DIR}/logs"

for PATIENT_ID in "${PATIENT_IDS[@]}"; do
    echo "=========================================================="
    echo "Starting batch adaptive optimization for patient: ${PATIENT_ID}"
    echo "=========================================================="

    # We use sbatch if available (SLURM), otherwise run directly.
    if command -v sbatch >/dev/null 2>&1; then
        (cd "${SCRIPT_DIR}" && sbatch --export=ALL,PYTHON_BIN="${PYTHON_BIN}",ANGLE_INDEPENDENT_ONLY="${ANGLE_INDEPENDENT_ONLY:-false}" \
            run_adaptive_optimisation.sh "${PATIENT_ID}")
        echo "Adaptive job submitted for patient ${PATIENT_ID}"
    else
        (cd "${SCRIPT_DIR}" && bash run_adaptive_optimisation.sh "${PATIENT_ID}")
        echo "Finished adaptive optimization for patient ${PATIENT_ID}"
    fi
    echo ""
done

echo "Batch adaptive submission completed."
if [ "${ANGLE_INDEPENDENT_ONLY:-false}" = "true" ] || [ "${ANGLE_INDEPENDENT_ONLY:-false}" = "1" ]; then
    echo "Mode: angle-independent biomarkers only"
else
    echo "Mode: all biomarkers (default)"
fi
