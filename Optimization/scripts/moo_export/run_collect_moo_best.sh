#!/bin/bash
#SBATCH --job-name=moo_best
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm_moo_best_%j.log
#SBATCH --error=logs/slurm_moo_best_%j.log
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

RERUN_DIR="results/933_20260625_101830_moo_grouped_slot2_rerun"
if [ ! -f "${RERUN_DIR}/optimization_results.json" ]; then
    echo "Exporting missing 933 grouped rerun from pareto snapshot..."
    time "$PYTHON_BIN" "${SCRIPT_DIR}/export_moo_from_pareto_snapshot.py" \
        --results-dir "${RERUN_DIR}" \
        --patient-id 933 \
        --re-eval knee
else
    echo "933 grouped rerun already has optimization_results.json"
fi

echo "Collecting best solutions snapshot..."
time "$PYTHON_BIN" "${SCRIPT_DIR}/collect_moo_best_solutions.py" --copy-full-results
echo "Best solutions bundle written under moo_results/best_solutions/"
echo "Finished at: $(date)"
