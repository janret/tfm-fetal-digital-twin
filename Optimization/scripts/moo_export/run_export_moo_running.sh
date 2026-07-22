#!/bin/bash
#SBATCH --job-name=moo_export_run
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm_moo_export_running_%j.log
#SBATCH --error=logs/slurm_moo_export_running_%j.log
#SBATCH --partition=high
#SBATCH --exclude=node019,node020,node021,node022,node023,node024,node025,node026

# Export latest pareto snapshot for still-running MOO jobs (does not cancel them).

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    WORK_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # Optimization/ root (scripts live under scripts/<group>/)
    WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

module load SUNDIALS/6.6.0-foss-2020b || true
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/tfm_sa/bin/python3}"

SUNDIALS_ROOT="${SUNDIALS_ROOT:-/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b}"
export SUNDIALS_INCLUDE="${SUNDIALS_INCLUDE:-${SUNDIALS_ROOT}/include}"
export SUNDIALS_LIB="${SUNDIALS_LIB:-${SUNDIALS_ROOT}/lib}"
export LD_LIBRARY_PATH="${SUNDIALS_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${WORK_DIR}:$(dirname "${WORK_DIR}"):$(dirname "${WORK_DIR}")/SA:${PYTHONPATH:-}"

cd "${WORK_DIR}"
mkdir -p logs

# patient_id results_subdir (still-running showcase jobs)
RUNS=(
    "924 results/924_20260623_210747_moo"
    "814 results/814_20260624_122002_moo"
    "952 results/952_20260624_122001_moo"
    "933 results/933_20260624_122002_moo"
    "924 results/924_20260624_122002_moo"
    "814 results/814_20260624_122001_moo"
)

for entry in "${RUNS[@]}"; do
    patient_id="${entry%% *}"
    rel_dir="${entry#* }"
    results_dir="${WORK_DIR}/${rel_dir}"
  echo ""
  echo "=== Export patient ${patient_id} from ${rel_dir} (latest snapshot) ==="
  if [ ! -d "${results_dir}/pareto_states" ]; then
    echo "SKIP: no pareto_states in ${results_dir}"
    continue
  fi
  "$PYTHON_BIN" "${SCRIPT_DIR}/export_moo_from_pareto_snapshot.py" \
    --results-dir "${results_dir}" \
    --patient-id "${patient_id}" \
    --re-eval knee \
    --run-analyze
done

echo ""
echo "Running-job snapshot export finished at: $(date)"
