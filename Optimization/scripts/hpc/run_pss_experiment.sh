#!/bin/bash
#SBATCH --job-name=pss_opt
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=48G
#SBATCH --output=logs/slurm_pss_%j.log
#SBATCH --error=logs/slurm_pss_%j.log
#SBATCH --partition=high
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Usage:
#   sbatch --cpus-per-task=<lambda> run_pss_experiment.sh <patient_id> <set_label> [seed]
#   lambda = 4 + floor(3*ln(K)) per PSS set (A:10, B:12, C:14). run_pss_batch.sh sets this.
# Example:
#   sbatch --cpus-per-task=12 run_pss_experiment.sh 952 B 42

set -euo pipefail

PATIENT_ID="${1:?Patient ID required}"
PSS_SET="${2:?Set label required (A, B, or C)}"
SEED="${3:-42}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

PSS_JOB_KEY="${PSS_JOB_KEY:-${PATIENT_ID}_${PSS_SET}_seed${SEED}}"
PSS_ATTEMPT="${PSS_ATTEMPT:-1}"
PSS_STABLE_OUTPUT="${PSS_STABLE_OUTPUT:-1}"
PSS_REGISTRY="${PSS_REGISTRY:-${WORK_DIR}/pss_results/pss_job_registry.json}"
_PSS_RUN_COMPLETE=0

_pss_classify_failure() {
    local exit_code="$1"
    if [ "$exit_code" -eq 0 ]; then
        if [ -f "${OUTPUT_DIR}/optimization_results.json" ] && [ -f "${OUTPUT_DIR}/pss_run_status.json" ]; then
            echo "complete"
            return 0
        fi
        if [ -f "${OUTPUT_DIR}/generation_states/best.json" ]; then
            echo "timeout"
            return 0
        fi
        echo "incomplete"
        return 0
    fi
    case "$exit_code" in
        137|143|124|-9|-15) echo "timeout" ;;
        *) echo "error" ;;
    esac
}

_pss_on_exit() {
    local exit_code=$?
    if [ "$_PSS_RUN_COMPLETE" = "1" ]; then
        return 0
    fi
    local reason
    reason="$(_pss_classify_failure "$exit_code")"
    if [ "$reason" = "complete" ]; then
        return 0
    fi
    if [ -n "${PYTHON_BIN:-}" ] && [ -f "${WORK_DIR}/scripts/pss_ops/pss_job_registry.py" ]; then
        "$PYTHON_BIN" "${WORK_DIR}/scripts/pss_ops/pss_job_registry.py" --registry "$PSS_REGISTRY" mark-incomplete \
            --key "$PSS_JOB_KEY" \
            --reason "$reason" \
            --exit-code "$exit_code" \
            --output-dir "$OUTPUT_DIR" 2>/dev/null || true
        "$PYTHON_BIN" "${WORK_DIR}/scripts/pss_ops/pss_job_registry.py" --registry "$PSS_REGISTRY" write-failure-report 2>/dev/null || true
    fi
    echo "PSS run incomplete: key=${PSS_JOB_KEY} attempt=${PSS_ATTEMPT} reason=${reason} exit=${exit_code}"
    echo "  output_dir=${OUTPUT_DIR}"
    echo "  See ${WORK_DIR}/pss_results/pss_job_failures.md"
}

trap _pss_on_exit EXIT

echo "====== PSS CMA-ES EXPERIMENT ======"
echo "Patient ID:     ${PATIENT_ID}"
echo "PSS set:        ${PSS_SET}"
echo "Seed:           ${SEED}"
echo "Job key:        ${PSS_JOB_KEY}"
echo "Attempt:        ${PSS_ATTEMPT}"
echo "Job ID:         ${SLURM_JOB_ID:-N/A}"
echo "Node:           ${SLURM_NODELIST:-N/A}"
echo "Start time:     $(date)"
echo ""

module load SUNDIALS/6.6.0-foss-2020b || true

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        PYTHON_BIN="$(which python3 2>/dev/null || which python 2>/dev/null || true)"
    fi
fi

if [ -z "${PYTHON_BIN:-}" ]; then
    echo "ERROR: No usable Python interpreter found"
    exit 1
fi

export PYTHONPATH="${WORK_DIR}:$(dirname "${WORK_DIR}"):$(dirname "${WORK_DIR}")/SA:${PYTHONPATH:-}"

SUNDIALS_ROOT="${SUNDIALS_ROOT:-/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b}"
export SUNDIALS_INCLUDE="${SUNDIALS_INCLUDE:-${SUNDIALS_ROOT}/include}"
export SUNDIALS_LIB="${SUNDIALS_LIB:-${SUNDIALS_ROOT}/lib}"

if [ ! -d "$SUNDIALS_INCLUDE" ] || [ ! -d "$SUNDIALS_LIB" ]; then
    CONDA_ENV_ROOT="$(cd "$(dirname "$PYTHON_BIN")/.." && pwd)"
    if [ -d "${CONDA_ENV_ROOT}/include" ] && [ -d "${CONDA_ENV_ROOT}/lib" ]; then
        SUNDIALS_ROOT="${CONDA_ENV_ROOT}"
        export SUNDIALS_INCLUDE="${CONDA_ENV_ROOT}/include"
        export SUNDIALS_LIB="${CONDA_ENV_ROOT}/lib"
    fi
fi

export LD_LIBRARY_PATH="${SUNDIALS_LIB}:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${SUNDIALS_LIB}:${LIBRARY_PATH:-}"
export CPATH="${SUNDIALS_INCLUDE}:${CPATH:-}"

T_FINAL=${T_FINAL:-20.0}
SIGMA0=${SIGMA0:-0.3}
LAMBDA_SARC=${LAMBDA_SARC:-0.5}
LAMBDA_REG=${LAMBDA_REG:-0.1}
SARC_BAND=${SARC_BAND:-2.0}
PARAMETER_SETS_JSON=${PARAMETER_SETS_JSON:-"${WORK_DIR}/pss_results/parameter_sets.json"}
NO_PARAMETER_BOUNDS=${NO_PARAMETER_BOUNDS:-1}

POP_SIZE=${POP_SIZE:-$("${WORK_DIR}/pss_popsize.sh" "$PSS_SET" "$PARAMETER_SETS_JSON")}
N_WORKERS=${N_WORKERS:-$POP_SIZE}
CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-$N_WORKERS}

if [ "$PSS_STABLE_OUTPUT" = "1" ]; then
    OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/pss_experiment_results/${PSS_JOB_KEY}}"
else
    TS=$(date +"%Y%m%d_%H%M%S")
    OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/pss_experiment_results/${PSS_JOB_KEY}_${TS}}"
fi

CLINICAL_DATA_XLSX=${CLINICAL_DATA_XLSX:-"${WORK_DIR}/data/IMPACT_optimisation_patients.xlsx"}
SA_RESULTS_DIR=${SA_RESULTS_DIR:-"$(dirname "${WORK_DIR}")/SA/results_sobol_only"}

mkdir -p "${WORK_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

if [ -f "${WORK_DIR}/scripts/pss_ops/pss_job_registry.py" ]; then
    "$PYTHON_BIN" "${WORK_DIR}/scripts/pss_ops/pss_job_registry.py" --registry "$PSS_REGISTRY" mark-started \
        --key "$PSS_JOB_KEY" \
        --attempt "$PSS_ATTEMPT" \
        --output-dir "$OUTPUT_DIR" \
        --slurm-job-id "${SLURM_JOB_ID:-}" || true
fi

if [ ! -f "${PARAMETER_SETS_JSON}" ]; then
    echo "ERROR: ${PARAMETER_SETS_JSON} not found. Run pss_rank_parameters.py first."
    exit 1
fi

$PYTHON_BIN -c "import cma" 2>/dev/null || $PYTHON_BIN -m pip install --user cma

OPT_ARGS=(
    --patient-id "$PATIENT_ID"
    --clinical-data-xlsx "$CLINICAL_DATA_XLSX"
    --output "$OUTPUT_DIR"
    --t_final "$T_FINAL"
    --seed "$SEED"
    --sigma0 "$SIGMA0"
    --lambda_sarc "$LAMBDA_SARC"
    --lambda_reg "$LAMBDA_REG"
    --sarc_band "$SARC_BAND"
    --n_workers "$N_WORKERS"
    --pss-set "$PSS_SET"
    --parameter-sets-json "$PARAMETER_SETS_JSON"
    --sa-results-dir "$SA_RESULTS_DIR"
)
if [ "${NO_PARAMETER_BOUNDS}" = "1" ]; then
    OPT_ARGS+=(--no-parameter-bounds)
fi
if [ -n "${WARM_START_JSON:-}" ] && [ -f "${WARM_START_JSON}" ]; then
    OPT_ARGS+=(--warm-start-json "$WARM_START_JSON")
    echo "  Warm-start:   ${WARM_START_JSON}"
elif [ "$PSS_ATTEMPT" -gt 1 ] && [ -f "${OUTPUT_DIR}/generation_states/best.json" ]; then
    OPT_ARGS+=(--warm-start-json "${OUTPUT_DIR}/generation_states/best.json")
    echo "  Warm-start:   ${OUTPUT_DIR}/generation_states/best.json"
fi

echo "  PSS set:      ${PSS_SET}"
echo "  SA bounds:    $([ "${NO_PARAMETER_BOUNDS}" = "1" ] && echo 'off (reg/GA penalties only)' || echo 'on')"
echo "  CMA-ES lambda (popsize): ${POP_SIZE}"
echo "  n_workers:    ${N_WORKERS}"
echo "  SLURM CPUs:   ${CPUS_PER_TASK}"
echo "Output: ${OUTPUT_DIR}"

set +e
time "$PYTHON_BIN" "${WORK_DIR}/optimise.py" "${OPT_ARGS[@]}"
EXIT_CODE=$?
set -e

if [ $EXIT_CODE -ne 0 ]; then
    echo "Optimization failed with exit code: $EXIT_CODE"
    exit $EXIT_CODE
fi

echo "Running per-run analysis..."
set +e
time "$PYTHON_BIN" "${WORK_DIR}/analyze.py" \
    --results-dir "$OUTPUT_DIR" \
    --log-file "${OUTPUT_DIR}/analysis_${PATIENT_ID}.log"
ANALYZE_EXIT=$?
set -e

if [ $ANALYZE_EXIT -ne 0 ]; then
    echo "WARNING: analyze.py exited with code $ANALYZE_EXIT (optimization results kept)"
fi

(
    cd "${WORK_DIR}"
    "$PYTHON_BIN" - <<PY
from pathlib import Path
from pss_job_registry import write_run_status, mark_completed

output_dir = Path("${OUTPUT_DIR}")
write_run_status(
    output_dir,
    key="${PSS_JOB_KEY}",
    attempt=int("${PSS_ATTEMPT}"),
    status="complete",
    extra={
        "patient_id": "${PATIENT_ID}",
        "pss_set": "${PSS_SET}",
        "seed": int("${SEED}"),
        "slurm_job_id": "${SLURM_JOB_ID:-}",
    },
)
registry = Path("${PSS_REGISTRY}")
if registry.exists():
    mark_completed("${PSS_JOB_KEY}", output_dir=str(output_dir), path=registry)
PY
)

_PSS_RUN_COMPLETE=1
echo "PSS experiment run complete: ${OUTPUT_DIR}"
