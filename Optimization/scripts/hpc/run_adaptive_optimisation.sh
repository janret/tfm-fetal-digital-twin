#!/bin/bash
#SBATCH --job-name=opt_adaptive
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=48G
#SBATCH --output=logs/slurm_adaptive_%j.log
#SBATCH --error=logs/slurm_adaptive_%j.log
#SBATCH --partition=high
# Exclude nodes verified to lack /soft SUNDIALS (jobs fail immediately otherwise).
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Usage:
#   sbatch run_adaptive_optimisation.sh <patient_id>
# Example:
#   sbatch run_adaptive_optimisation.sh 924
#
# Multi-stage adaptive constraint scaling (Option 2B).
# Does not modify optimise.py; uses run_adaptive_stages.py orchestrator.

set -euo pipefail

PATIENT_ID="${1:-952}"
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

echo "====== ADAPTIVE MULTI-STAGE OPTIMIZATION ======"
echo "Patient ID:    ${PATIENT_ID}"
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

# Some compute nodes do not mount /soft; fall back to the conda env used for Python.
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
SIGMA0=${SIGMA0:-0.3}
POP_SIZE=${POP_SIZE:-None}
SARC_BAND=${SARC_BAND:-2.0}
LAMBDA_SARC=${LAMBDA_SARC:-0.5}
LAMBDA_REG=${LAMBDA_REG:-0.1}
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-24}
ANGLE_INDEPENDENT_ONLY=${ANGLE_INDEPENDENT_ONLY:-false}
MAX_STAGES=${MAX_STAGES:-5}
MAX_STAGES_HARD_CAP=${MAX_STAGES_HARD_CAP:-6}
LAMBDA_SCALE_FACTOR=${LAMBDA_SCALE_FACTOR:-5.0}
PEAK_TOLERANCE_MMHG=${PEAK_TOLERANCE_MMHG:-5.0}
LAMBDA_VENTRICULAR_PRESSURE=${LAMBDA_VENTRICULAR_PRESSURE:-5.0}
SIGMA_DECAY=${SIGMA_DECAY:-0.7}
SIGMA_DECAY_MODE=${SIGMA_DECAY_MODE:-reset-on-escalation}
SUBPROCESS_STAGES=${SUBPROCESS_STAGES:-1}
CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}
N_WORKERS=${N_WORKERS:-$CPUS_PER_TASK}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}
TS=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_DIR}/results/${PATIENT_ID}_${TS}_adaptive"}
CLINICAL_DATA_XLSX=${CLINICAL_DATA_XLSX:-"${WORK_DIR}/data/IMPACT_optimisation_patients.xlsx"}

mkdir -p "${WORK_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

echo "Running adaptive optimization for patient ${PATIENT_ID}..."
echo "  max_stages:   ${MAX_STAGES} (hard cap ${MAX_STAGES_HARD_CAP})"
echo "  t_final:      ${T_FINAL}"
echo "  seed:         ${SEED}"
echo "  sigma0:       ${SIGMA0}"
echo "  sigma_decay:  ${SIGMA_DECAY} (${SIGMA_DECAY_MODE})"
echo "  lambda_vp:    ${LAMBDA_VENTRICULAR_PRESSURE}"
echo "  lambda_scale: ${LAMBDA_SCALE_FACTOR}"
echo "  peak_tol:     ${PEAK_TOLERANCE_MMHG} mmHg"
echo "  popsize:      ${POP_SIZE}"
echo "  n_workers:    ${N_WORKERS}"
echo "  early_stop:   ${EARLY_STOP_PATIENCE} generations/stage"
echo "  subprocess:   ${SUBPROCESS_STAGES}"
echo "  output:       ${OUTPUT_DIR}"
echo "  clinical xlsx:${CLINICAL_DATA_XLSX}"
echo "  angle_indep:  ${ANGLE_INDEPENDENT_ONLY}"
echo "  SUNDIALS inc: ${SUNDIALS_INCLUDE}"
echo "  SUNDIALS lib: ${SUNDIALS_LIB}"
echo ""

if [ ! -d "$SUNDIALS_INCLUDE" ] || [ ! -d "$SUNDIALS_LIB" ]; then
    echo "ERROR: SUNDIALS include/lib directories were not found."
    echo "       Set SUNDIALS_ROOT, SUNDIALS_INCLUDE, or SUNDIALS_LIB to the UPF module path."
    exit 1
fi

$PYTHON_BIN -c "import cma" 2>/dev/null || {
    echo "Installing cma package into user site-packages..."
    $PYTHON_BIN -m pip install --user cma
}

ADAPTIVE_ARGS=(
    --patient-id "$PATIENT_ID"
    --clinical-data-xlsx "$CLINICAL_DATA_XLSX"
    --output "$OUTPUT_DIR"
    --max-stages "$MAX_STAGES"
    --max-stages-hard-cap "$MAX_STAGES_HARD_CAP"
    --t_final "$T_FINAL"
    --seed "$SEED"
    --sigma0 "$SIGMA0"
    --sigma-decay "$SIGMA_DECAY"
    --sigma-decay-mode "$SIGMA_DECAY_MODE"
    --lambda-scale-factor "$LAMBDA_SCALE_FACTOR"
    --peak-tolerance-mmhg "$PEAK_TOLERANCE_MMHG"
    --lambda_ventricular_pressure "$LAMBDA_VENTRICULAR_PRESSURE"
    --lambda_sarc "$LAMBDA_SARC"
    --lambda_reg "$LAMBDA_REG"
    --sarc_band "$SARC_BAND"
    --n_workers "$N_WORKERS"
    --early_stop_patience "$EARLY_STOP_PATIENCE"
)

if [ -n "$POP_SIZE" ] && [ "$POP_SIZE" != "None" ]; then
    ADAPTIVE_ARGS+=(--popsize "$POP_SIZE")
fi

if [ "$SUBPROCESS_STAGES" != "1" ]; then
    ADAPTIVE_ARGS+=(--inprocess-stages)
fi

if [ "$ANGLE_INDEPENDENT_ONLY" = "true" ] || [ "$ANGLE_INDEPENDENT_ONLY" = "1" ]; then
    ADAPTIVE_ARGS+=(--angle-independent-only)
fi

# Analysis is run in this shell script (same as run_optimisation.sh), not inside the orchestrator.
ADAPTIVE_ARGS+=(--skip-analyze)

time "$PYTHON_BIN" "${WORK_DIR}/run_adaptive_stages.py" "${ADAPTIVE_ARGS[@]}"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "Adaptive optimization failed with exit code: $EXIT_CODE"
    echo "Check logs/slurm_adaptive_${SLURM_JOB_ID:-unknown}.log for details"
    exit $EXIT_CODE
fi

FINAL_STAGE_DIR=""
if [ -f "${OUTPUT_DIR}/final_stage.json" ]; then
    FINAL_STAGE_DIR=$($PYTHON_BIN -c "import json; print(json.load(open('${OUTPUT_DIR}/final_stage.json'))['final_stage_path'])")
fi

if [ -z "$FINAL_STAGE_DIR" ] || [ ! -d "$FINAL_STAGE_DIR" ]; then
    echo "ERROR: Adaptive run finished but final stage directory was not found."
    echo "       Check ${OUTPUT_DIR}/adaptive_stage_manifest.json"
    exit 1
fi

echo "Adaptive optimization completed successfully."
echo "Running analysis on final stage..."
time "$PYTHON_BIN" "${WORK_DIR}/analyze.py" \
    --results-dir "$FINAL_STAGE_DIR" \
    --log-file "${FINAL_STAGE_DIR}/analysis_${PATIENT_ID}.log"

echo ""
echo "All steps finished successfully for patient ${PATIENT_ID}"
echo "Adaptive root:  ${OUTPUT_DIR}"
echo "Final stage:    ${FINAL_STAGE_DIR}"
echo "Manifest:       ${OUTPUT_DIR}/adaptive_stage_manifest.json"
ls -lh "$FINAL_STAGE_DIR/" 2>/dev/null || echo "(final stage directory not found)"
echo "Job finished at: $(date)"
