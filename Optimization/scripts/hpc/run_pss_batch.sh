#!/bin/bash
# Submit the full PSS benchmark: 4 patients × 3 sets × 3 seeds = 36 jobs.
#
# Usage:
#   ./run_pss_batch.sh
#   ./run_pss_batch.sh --local              # run sequentially without SLURM
#   ./run_pss_batch.sh --wait-resubmit      # submit, wait, auto-resubmit once
#   ./run_pss_batch.sh --local --wait-resubmit

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_LOCAL=false
WAIT_RESUBMIT=false

for arg in "$@"; do
    case "$arg" in
        --local) RUN_LOCAL=true ;;
        --wait-resubmit) WAIT_RESUBMIT=true ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: $0 [--local] [--wait-resubmit]"
            exit 1
            ;;
    esac
done

PATIENTS=(814 952 933 924)
SETS=(A B C)
SEEDS=(42 123 456)

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null)"
    fi
fi
export PYTHON_BIN
REGISTRY="${PSS_REGISTRY:-${SCRIPT_DIR}/pss_results/pss_job_registry.json}"
OUTPUT_ROOT="${SCRIPT_DIR}/pss_experiment_results"

mkdir -p "${SCRIPT_DIR}/logs"
mkdir -p "${SCRIPT_DIR}/pss_results"

"$PYTHON_BIN" "${SCRIPT_DIR}/pss_job_registry.py" --registry "$REGISTRY" init-batch \
    --patients "$(IFS=,; echo "${PATIENTS[*]}")" \
    --sets "$(IFS=,; echo "${SETS[*]}")" \
    --seeds "$(IFS=,; echo "${SEEDS[*]}")" \
    --output-root "$OUTPUT_ROOT"

JOB_COUNT=0
for PATIENT_ID in "${PATIENTS[@]}"; do
    for PSS_SET in "${SETS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            JOB_COUNT=$((JOB_COUNT + 1))
            PSS_JOB_KEY="${PATIENT_ID}_${PSS_SET}_seed${SEED}"
            OUTPUT_DIR="${OUTPUT_ROOT}/${PSS_JOB_KEY}"
            LAMBDA=$("${SCRIPT_DIR}/pss_popsize.sh" "${PSS_SET}")
            echo "=========================================================="
            echo "PSS job ${JOB_COUNT}/36: ${PSS_JOB_KEY} (attempt 1)"
            echo "  CMA-ES lambda=${LAMBDA} (cpus-per-task=${LAMBDA})"
            echo "  output_dir=${OUTPUT_DIR}"
            echo "=========================================================="
            if [ "$RUN_LOCAL" = true ] || ! command -v sbatch >/dev/null 2>&1; then
                (
                    cd "${SCRIPT_DIR}"
                    export PSS_JOB_KEY PSS_ATTEMPT=1 PSS_STABLE_OUTPUT=1 OUTPUT_DIR
                    export NO_PARAMETER_BOUNDS="${NO_PARAMETER_BOUNDS:-1}"
                    POP_SIZE="${LAMBDA}" N_WORKERS="${LAMBDA}" \
                        bash run_pss_experiment.sh "${PATIENT_ID}" "${PSS_SET}" "${SEED}"
                )
            else
                JOB_ID=$(cd "${SCRIPT_DIR}" && sbatch --parsable \
                    --cpus-per-task="${LAMBDA}" \
                    --export=ALL,PSS_JOB_KEY="${PSS_JOB_KEY}",PSS_ATTEMPT=1,PSS_STABLE_OUTPUT=1,OUTPUT_DIR="${OUTPUT_DIR}",NO_PARAMETER_BOUNDS="${NO_PARAMETER_BOUNDS:-1}",PYTHON_BIN="${PYTHON_BIN}",PSS_REGISTRY="${REGISTRY}" \
                    run_pss_experiment.sh "${PATIENT_ID}" "${PSS_SET}" "${SEED}")
                "$PYTHON_BIN" "${SCRIPT_DIR}/pss_job_registry.py" --registry "$REGISTRY" mark-submitted \
                    --key "$PSS_JOB_KEY" \
                    --attempt 1 \
                    --output-dir "$OUTPUT_DIR" \
                    --slurm-job-id "$JOB_ID"
                echo "  Submitted SLURM job ${JOB_ID}"
            fi
            echo ""
        done
    done
done

echo "PSS batch submission complete (${JOB_COUNT} jobs)."
echo "Registry: ${REGISTRY}"

if [ "$WAIT_RESUBMIT" = true ]; then
    if [ "$RUN_LOCAL" = true ]; then
        bash "${SCRIPT_DIR}/run_pss_resubmit.sh"
    else
        bash "${SCRIPT_DIR}/run_pss_wait_and_resubmit.sh"
    fi
fi
