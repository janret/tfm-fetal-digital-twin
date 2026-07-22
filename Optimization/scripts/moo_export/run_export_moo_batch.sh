#!/bin/bash
#SBATCH --job-name=moo_export
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm_moo_export_%j.log
#SBATCH --error=logs/slurm_moo_export_%j.log
#SBATCH --partition=high
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

module load SUNDIALS/6.6.0-foss-2020b || true

if [ -z "${PYTHON_BIN:-}" ]; then
    PYTHON_BIN="$HOME/.conda/envs/tfm_sa/bin/python3"
fi

SUNDIALS_ROOT="${SUNDIALS_ROOT:-/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b}"
export SUNDIALS_INCLUDE="${SUNDIALS_INCLUDE:-${SUNDIALS_ROOT}/include}"
export SUNDIALS_LIB="${SUNDIALS_LIB:-${SUNDIALS_ROOT}/lib}"
export LD_LIBRARY_PATH="${SUNDIALS_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${WORK_DIR}:$(dirname "${WORK_DIR}"):$(dirname "${WORK_DIR}")/SA:${PYTHONPATH:-}"

cd "${WORK_DIR}"
mkdir -p logs

ARGS=(export_moo_batch_from_snapshots.py --patients 814 924 933 952 --skip-existing --run-analyze)
if [ "$#" -gt 0 ]; then
    ARGS=("$@")
fi

echo "Running: $PYTHON_BIN ${ARGS[*]}"
time "$PYTHON_BIN" "${ARGS[@]}"
echo "Batch MOO export finished at: $(date)"
