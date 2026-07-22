#!/bin/bash
#SBATCH --job-name=abl_opt
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=48G
#SBATCH --output=logs/slurm_ablation_%j.log
#SBATCH --error=logs/slurm_ablation_%j.log
#SBATCH --partition=high
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Usage:
#   sbatch --cpus-per-task=14 run_ablation_experiment.sh <patient_id> <exclude_penalty>
# Example:
#   sbatch --cpus-per-task=14 run_ablation_experiment.sh 814 penalty_pressure

set -euo pipefail

PATIENT_ID="${1:?Patient ID required}"
EXCLUDE_PENALTY="${2:?Exclude penalty required (e.g. penalty_pressure; use None for control)}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

PSS_SET="C"
SEED="42"
_ABLATION_RUN_COMPLETE=0

_ablation_write_status_stub() {
    local reason="$1"
    if [ -f "${OUTPUT_DIR}/optimization_status.json" ]; then
        return 0
    fi
    if [ -z "${PYTHON_BIN:-}" ]; then
        return 0
    fi
    "$PYTHON_BIN" - <<PY
import json
from pathlib import Path

out = Path("${OUTPUT_DIR}")
out.mkdir(parents=True, exist_ok=True)
payload = {
    "patient_id": "${PATIENT_ID}",
    "excluded_penalty": None if "${EXCLUDE_PENALTY}" in ("None", "none") else "${EXCLUDE_PENALTY}",
    "converged_via_patience": False,
    "wall_time_hours": None,
    "final_total_loss": None,
    "data_misfit_rmse": None,
    "requires_inspection": True,
    "termination_reason": "${reason}",
}
(out / "optimization_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
}

_ablation_on_exit() {
    local exit_code=$?
    if [ "$_ABLATION_RUN_COMPLETE" = "1" ]; then
        return 0
    fi
    local reason="error"
    case "$exit_code" in
        137|143|124|-9|-15) reason="sigterm" ;;
        0) reason="incomplete" ;;
    esac
    _ablation_write_status_stub "$reason"
    echo "Ablation run incomplete: patient=${PATIENT_ID} penalty=${EXCLUDE_PENALTY} reason=${reason} exit=${exit_code}"
    echo "  output_dir=${OUTPUT_DIR}"
}

trap _ablation_on_exit EXIT

echo "====== PENALTY ABLATION EXPERIMENT ======"
echo "Patient ID:       ${PATIENT_ID}"
echo "PSS set:          ${PSS_SET}"
echo "Seed:             ${SEED}"
echo "Exclude penalty:  ${EXCLUDE_PENALTY}"
echo "Job ID:           ${SLURM_JOB_ID:-N/A}"
echo "Node:             ${SLURM_NODELIST:-N/A}"
echo "Start time:       $(date)"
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
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-12}

POP_SIZE=${POP_SIZE:-$("${WORK_DIR}/pss_popsize.sh" "$PSS_SET" "$PARAMETER_SETS_JSON")}
N_WORKERS=${N_WORKERS:-$POP_SIZE}
CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-$N_WORKERS}

OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/ablation_study/patient_${PATIENT_ID}/exclude_${EXCLUDE_PENALTY}}"
CLINICAL_DATA_XLSX=${CLINICAL_DATA_XLSX:-"${WORK_DIR}/data/IMPACT_optimisation_patients.xlsx"}
SA_RESULTS_DIR=${SA_RESULTS_DIR:-"$(dirname "${WORK_DIR}")/SA/results_sobol_only"}

mkdir -p "${WORK_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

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
    --early_stop_patience "$EARLY_STOP_PATIENCE"
    --exclude_penalty "$EXCLUDE_PENALTY"
)
if [ "${NO_PARAMETER_BOUNDS}" = "1" ]; then
    OPT_ARGS+=(--no-parameter-bounds)
fi
if [ -n "${WARM_START_JSON:-}" ] && [ -f "${WARM_START_JSON}" ]; then
    OPT_ARGS+=(--warm-start-json "$WARM_START_JSON")
    echo "  Warm-start:   ${WARM_START_JSON}"
fi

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

_ABLATION_RUN_COMPLETE=1
echo "Ablation experiment run complete: ${OUTPUT_DIR}"
