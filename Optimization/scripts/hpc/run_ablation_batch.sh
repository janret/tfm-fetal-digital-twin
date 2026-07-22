#!/bin/bash
# Submit the full penalty ablation grid: 4 patients × 11 penalties = 44 jobs.
# Control baseline (all penalties active) uses existing pss_experiment_results/{patient}_C_seed42/.
#
# Usage:
#   ./run_ablation_batch.sh
#   ./run_ablation_batch.sh --local

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_LOCAL=false

for arg in "$@"; do
    case "$arg" in
        --local) RUN_LOCAL=true ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: $0 [--local]"
            exit 1
            ;;
    esac
done

PATIENTS=(814 952 933 924)
PENALTIES=(
    penalty_cco
    penalty_cor
    penalty_dom
    penalty_pressure
    penalty_sv
    penalty_vent_p
    penalty_sarc
    penalty_reg
    penalty_brain
    penalty_ga
    penalty_cardiac
)

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null)"
    fi
fi
export PYTHON_BIN

OUTPUT_ROOT="${SCRIPT_DIR}/ablation_study"
mkdir -p "${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_ROOT}"

JOB_COUNT=0
for PATIENT_ID in "${PATIENTS[@]}"; do
    for EXCLUDE_PENALTY in "${PENALTIES[@]}"; do
        JOB_COUNT=$((JOB_COUNT + 1))
        OUTPUT_DIR="${OUTPUT_ROOT}/patient_${PATIENT_ID}/exclude_${EXCLUDE_PENALTY}"
        LAMBDA=$("${SCRIPT_DIR}/pss_popsize.sh" "C")
        echo "=========================================================="
        echo "Ablation job ${JOB_COUNT}/44: patient=${PATIENT_ID} exclude=${EXCLUDE_PENALTY}"
        echo "  CMA-ES lambda=${LAMBDA} (cpus-per-task=${LAMBDA})"
        echo "  output_dir=${OUTPUT_DIR}"
        echo "=========================================================="
        if [ "$RUN_LOCAL" = true ] || ! command -v sbatch >/dev/null 2>&1; then
            (
                cd "${SCRIPT_DIR}"
                export OUTPUT_DIR
                export NO_PARAMETER_BOUNDS="${NO_PARAMETER_BOUNDS:-1}"
                POP_SIZE="${LAMBDA}" N_WORKERS="${LAMBDA}" \
                    bash run_ablation_experiment.sh "${PATIENT_ID}" "${EXCLUDE_PENALTY}"
            )
        else
            JOB_ID=$(cd "${SCRIPT_DIR}" && sbatch --parsable \
                --cpus-per-task="${LAMBDA}" \
                --export=ALL,OUTPUT_DIR="${OUTPUT_DIR}",NO_PARAMETER_BOUNDS="${NO_PARAMETER_BOUNDS:-1}",PYTHON_BIN="${PYTHON_BIN}" \
                run_ablation_experiment.sh "${PATIENT_ID}" "${EXCLUDE_PENALTY}")
            echo "  Submitted SLURM job ${JOB_ID}"
        fi
        echo ""
    done
done

echo "Ablation batch submission complete (${JOB_COUNT} jobs)."
echo "Output root: ${OUTPUT_ROOT}"
echo "Control baseline: pss_experiment_results/{patient}_C_seed42/"
