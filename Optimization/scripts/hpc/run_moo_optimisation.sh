#!/bin/bash
#SBATCH --job-name=opt_moo
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=25
#SBATCH --mem=80G
#SBATCH --output=logs/slurm_moo_%j.log
#SBATCH --error=logs/slurm_moo_%j.log
#SBATCH --partition=high
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Usage:
#   sbatch run_moo_optimisation.sh <patient_id>
# Example:
#   sbatch run_moo_optimisation.sh 952

set -euo pipefail

PATIENT_ID="${1:-952}"
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

echo "====== BIOMARKER CALIBRATION MOO (NSGA-II) ======"
echo "Patient ID:    ${PATIENT_ID}"
echo "Formulation:   ${MOO_OBJECTIVE_FORMULATION:-grouped}"
echo "Velocity objs: ${INCLUDE_VELOCITY_OBJECTIVES:-true}"
echo "No LV timing:  ${NO_CARDIAC_TIMING_CONSTRAINT:-false}"
echo "Job ID:        ${SLURM_JOB_ID:-N/A}"
echo "Node:          ${SLURM_NODELIST:-N/A}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-4}"
echo "Start time:    $(date)"
echo ""

module load SUNDIALS/6.6.0-foss-2020b || true

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$HOME/.conda/envs/tfm_sa/bin/python3" ]; then
        PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
    else
        _WHICH_PY=$(which python3 2>/dev/null || which python 2>/dev/null || true)
        if [ -n "$_WHICH_PY" ]; then
            PYTHON_BIN="$_WHICH_PY"
        else
            echo "ERROR: No usable Python interpreter found"
            exit 1
        fi
    fi
fi

echo "Python binary: $PYTHON_BIN"
$PYTHON_BIN --version 2>&1 || { echo "ERROR: Python not found at $PYTHON_BIN"; exit 1; }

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
        echo "Using conda SUNDIALS from ${CONDA_ENV_ROOT}"
    fi
fi

export LD_LIBRARY_PATH="${SUNDIALS_LIB}:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${SUNDIALS_LIB}:${LIBRARY_PATH:-}"
export CPATH="${SUNDIALS_INCLUDE}:${CPATH:-}"

T_FINAL=${T_FINAL:-20.0}
SEED=${SEED:-42}
POP_SIZE=${POP_SIZE:-100}
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-10}
EARLY_STOP_TOL=${EARLY_STOP_TOL:-0.001}
LAMBDA_DIMENSIONLESS=${LAMBDA_DIMENSIONLESS:-2.0}
LAMBDA_VELOCITY=${LAMBDA_VELOCITY:-1.0}
LAMBDA_TIMING=${LAMBDA_TIMING:-1.0}
MOO_OBJECTIVE_FORMULATION=${MOO_OBJECTIVE_FORMULATION:-grouped}
INCLUDE_VELOCITY_OBJECTIVES=${INCLUDE_VELOCITY_OBJECTIVES:-true}
NO_CARDIAC_TIMING_CONSTRAINT=${NO_CARDIAC_TIMING_CONSTRAINT:-false}
CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}
N_WORKERS=${N_WORKERS:-$CPUS_PER_TASK}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}
TS=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_DIR}/results/${PATIENT_ID}_${TS}_moo"}
CLINICAL_DATA_XLSX=${CLINICAL_DATA_XLSX:-"${WORK_DIR}/data/IMPACT_optimisation_patients.xlsx"}

mkdir -p "${WORK_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

_moo_on_exit() {
    local code=$?
    if [ -f "${OUTPUT_DIR}/optimization_results.json" ]; then
        return "$code"
    fi
    if [ ! -d "${OUTPUT_DIR}/pareto_states" ] || [ -z "$(ls -A "${OUTPUT_DIR}/pareto_states"/generation_*.json 2>/dev/null)" ]; then
        return "$code"
    fi
    echo "MOO job ending without optimization_results.json — exporting from latest pareto snapshot..."
    "$PYTHON_BIN" "${WORK_DIR}/scripts/moo_export/export_moo_from_pareto_snapshot.py" \
        --results-dir "${OUTPUT_DIR}" \
        --patient-id "${PATIENT_ID}" \
        --re-eval knee || true
    return "$code"
}
trap _moo_on_exit EXIT

echo "  t_final:   ${T_FINAL}"
echo "  pop_size:           ${POP_SIZE}"
echo "  early_stop_patience: ${EARLY_STOP_PATIENCE}"
echo "  early_stop_tol:      ${EARLY_STOP_TOL}"
echo "  n_workers:          ${N_WORKERS}"
echo "  output:    ${OUTPUT_DIR}"
echo "  moo_formulation:      ${MOO_OBJECTIVE_FORMULATION}"
echo "  velocity_objectives:  ${INCLUDE_VELOCITY_OBJECTIVES}"
echo "  no_cardiac_timing:    ${NO_CARDIAC_TIMING_CONSTRAINT}"
echo ""

if [ ! -d "$SUNDIALS_INCLUDE" ] || [ ! -d "$SUNDIALS_LIB" ]; then
    echo "ERROR: SUNDIALS include/lib directories were not found."
    exit 1
fi

$PYTHON_BIN -c "import pymoo" 2>/dev/null || {
    echo "Installing pymoo into user site-packages..."
    $PYTHON_BIN -m pip install --user pymoo
}

MOO_ARGS=(
    --algorithm nsga2
    --patient-id "$PATIENT_ID"
    --clinical-data-xlsx "$CLINICAL_DATA_XLSX"
    --output "$OUTPUT_DIR"
    --t_final "$T_FINAL"
    --seed "$SEED"
    --pop-size "$POP_SIZE"
    --early_stop_patience "$EARLY_STOP_PATIENCE"
    --early_stop_tol "$EARLY_STOP_TOL"
    --n_workers "$N_WORKERS"
    --lambda_dimensionless "$LAMBDA_DIMENSIONLESS"
    --lambda_velocity "$LAMBDA_VELOCITY"
    --lambda_timing "$LAMBDA_TIMING"
    --moo-objective-formulation "$MOO_OBJECTIVE_FORMULATION"
)

if [ "${INCLUDE_VELOCITY_OBJECTIVES}" = "false" ] || [ "${INCLUDE_VELOCITY_OBJECTIVES}" = "0" ]; then
    MOO_ARGS+=(--no-velocity-objectives)
fi

if [ "${NO_CARDIAC_TIMING_CONSTRAINT}" = "true" ] || [ "${NO_CARDIAC_TIMING_CONSTRAINT}" = "1" ]; then
    MOO_ARGS+=(--no-cardiac-timing)
fi

_export_moo_snapshot_on_exit() {
    if [ -f "${OUTPUT_DIR}/optimization_results.json" ]; then
        return 0
    fi
    if [ ! -d "${OUTPUT_DIR}/pareto_states" ]; then
        return 0
    fi
    if ! compgen -G "${OUTPUT_DIR}/pareto_states/generation_"*.json > /dev/null; then
        return 0
    fi
    echo ""
    echo "====== EXPORTING FROM PARETO SNAPSHOT (timeout / interrupt) ======"
    "$PYTHON_BIN" "${WORK_DIR}/scripts/moo_export/export_moo_from_pareto_snapshot.py" \
        --results-dir "$OUTPUT_DIR" \
        --patient-id "$PATIENT_ID" \
        --clinical-data-xlsx "$CLINICAL_DATA_XLSX" \
        --run-analyze || {
            echo "WARNING: pareto snapshot export failed (see log above)"
            return 0
        }
    echo "Snapshot export completed: ${OUTPUT_DIR}/optimization_results.json"
}

trap _export_moo_snapshot_on_exit EXIT

time "$PYTHON_BIN" "${WORK_DIR}/optimise.py" "${MOO_ARGS[@]}"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    if [ -f "${OUTPUT_DIR}/optimization_results.json" ]; then
        echo "MOO optimizer exited with code ${EXIT_CODE}, but snapshot export produced optimization_results.json"
        EXIT_CODE=0
    else
        echo "MOO optimization failed with exit code: $EXIT_CODE"
        exit $EXIT_CODE
    fi
fi

if [ -f "${OUTPUT_DIR}/optimization_results.json" ]; then
    echo "Running Pareto analysis..."
    time "$PYTHON_BIN" "${WORK_DIR}/analyze_pareto.py" --results-dir "$OUTPUT_DIR"

    echo "Running analyze.py on knee-selected solution..."
    time "$PYTHON_BIN" "${WORK_DIR}/analyze.py" \
        --results-dir "$OUTPUT_DIR" \
        --log-file "${OUTPUT_DIR}/analysis_${PATIENT_ID}.log"
else
    echo "No optimization_results.json — skipped analyze (upload pareto_states and run export_moo_batch_from_snapshots.py)"
fi

echo "MOO job finished at: $(date)"
echo "Results: ${OUTPUT_DIR}"
