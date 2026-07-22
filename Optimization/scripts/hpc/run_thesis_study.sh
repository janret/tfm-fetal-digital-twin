#!/bin/bash
#SBATCH --job-name=thesis_opt
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=48G
#SBATCH --output=logs/slurm_thesis_%j.log
#SBATCH --error=logs/slurm_thesis_%j.log
#SBATCH --partition=high
# Exclude nodes verified to lack /soft SUNDIALS (jobs fail immediately otherwise).
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Thesis objective-function study launcher (patient 933 by default).
#
# Usage:
#   sbatch run_thesis_study.sh <patient_id> <study>
#
# Studies:
#   A  Doppler-only baseline (--no-cardiac-timing)
#   B  Doppler + cardiac timing, lambda=0.3 (default weights, no sarc reg)
#   C  Doppler + cardiac timing, lambda=1.5 with --sarc_reg
#
# Examples:
#   sbatch run_thesis_study.sh 933 A
#   sbatch run_thesis_study.sh 933 C
#
# After jobs finish, update thesis_runs_933.manifest.json paths and run:
#   python3 Optimization/compare_optimization_runs.py \\
#       --manifest Optimization/thesis_runs_933.manifest.json --scan-generations

set -euo pipefail

PATIENT_ID="${1:-933}"
STUDY="${2:-B}"
STUDY="$(echo "$STUDY" | tr '[:lower:]' '[:upper:]')"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

echo "====== THESIS OPTIMIZATION STUDY ======"
echo "Patient ID:     ${PATIENT_ID}"
echo "Study arm:      ${STUDY}"
echo "Job ID:         ${SLURM_JOB_ID:-N/A}"
echo "Node:           ${SLURM_NODELIST:-N/A}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK:-4}"
echo "Start time:     $(date)"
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
CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}
N_WORKERS=${N_WORKERS:-$CPUS_PER_TASK}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}

TS=$(date +"%Y%m%d_%H%M%S")
CLINICAL_DATA_XLSX=${CLINICAL_DATA_XLSX:-"${WORK_DIR}/data/IMPACT_optimisation_patients.xlsx"}

case "$STUDY" in
    A)
        STUDY_LABEL="Doppler only (no cardiac timing)"
        OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_DIR}/results/${PATIENT_ID}_A_doppler_only_${TS}"}
        LAMBDA_CARDIAC_TIMING=${LAMBDA_CARDIAC_TIMING:-0.3}
        CARDIAC_TIMING_FLAG=(--no-cardiac-timing)
        SARC_REG_FLAG=()
        SARC_REG_VALUE=false
        ;;
    B)
        STUDY_LABEL="Doppler + timing (lambda=0.3)"
        OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_DIR}/results/${PATIENT_ID}_B_timing_l03_${TS}"}
        LAMBDA_CARDIAC_TIMING=${LAMBDA_CARDIAC_TIMING:-0.3}
        CARDIAC_TIMING_FLAG=()
        SARC_REG_FLAG=()
        SARC_REG_VALUE=false
        ;;
    C)
        STUDY_LABEL="Doppler + timing (lambda=1.5, sarc reg)"
        OUTPUT_DIR=${OUTPUT_DIR:-"${WORK_DIR}/results/${PATIENT_ID}_C_timing_l15_sarc_${TS}"}
        LAMBDA_CARDIAC_TIMING=${LAMBDA_CARDIAC_TIMING:-1.5}
        CARDIAC_TIMING_FLAG=()
        SARC_REG_FLAG=(--sarc_reg)
        SARC_REG_VALUE=true
        ;;
    *)
        echo "ERROR: Unknown study '${STUDY}'. Use A, B, or C."
        exit 1
        ;;
esac

mkdir -p "${WORK_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

cat > "${OUTPUT_DIR}/study_meta.json" <<EOF
{
  "study_id": "${STUDY}",
  "label": "${STUDY_LABEL}",
  "patient_id": ${PATIENT_ID},
  "cardiac_timing_enabled": $([ "${STUDY}" = "A" ] && echo false || echo true),
  "lambda_cardiac_timing": ${LAMBDA_CARDIAC_TIMING},
  "sarc_reg": ${SARC_REG_VALUE},
  "seed": ${SEED},
  "t_final": ${T_FINAL},
  "submitted_at": "$(date -Iseconds)"
}
EOF

echo "Study label:    ${STUDY_LABEL}"
echo "Output dir:     ${OUTPUT_DIR}"
echo "lambda_timing:  ${LAMBDA_CARDIAC_TIMING}"
echo "sarc_reg:       ${SARC_REG_VALUE}"
echo ""

if [ ! -d "$SUNDIALS_INCLUDE" ] || [ ! -d "$SUNDIALS_LIB" ]; then
    echo "ERROR: SUNDIALS include/lib directories were not found."
    exit 1
fi

$PYTHON_BIN -c "import cma" 2>/dev/null || {
    echo "Installing cma package into user site-packages..."
    $PYTHON_BIN -m pip install --user cma
}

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
    --lambda_cardiac_timing "$LAMBDA_CARDIAC_TIMING"
    --n_workers "$N_WORKERS"
    "${CARDIAC_TIMING_FLAG[@]}"
    "${SARC_REG_FLAG[@]}"
)

if [ -n "$POP_SIZE" ] && [ "$POP_SIZE" != "None" ]; then
    OPT_ARGS+=(--popsize "$POP_SIZE")
fi

echo "Running optimization..."
time "$PYTHON_BIN" "${WORK_DIR}/optimise.py" "${OPT_ARGS[@]}"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "Optimization failed with exit code: $EXIT_CODE"
    exit $EXIT_CODE
fi

echo "Optimization completed. Running analysis..."
time "$PYTHON_BIN" "${WORK_DIR}/analyze.py" \
    --results-dir "$OUTPUT_DIR" \
    --log-file "${OUTPUT_DIR}/analysis_${PATIENT_ID}.log"

echo ""
echo "Study ${STUDY} finished for patient ${PATIENT_ID}"
echo "Results: ${OUTPUT_DIR}"
echo "Next: update Optimization/thesis_runs_${PATIENT_ID}.manifest.json and run compare_optimization_runs.py"
ls -lh "$OUTPUT_DIR/" 2>/dev/null || true
echo "Job finished at: $(date)"
