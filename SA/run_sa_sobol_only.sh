#!/bin/bash
#SBATCH --job-name=SA_only_sobol
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=32G
#SBATCH --output=logs/slurm_only_sobol_%j.log
#SBATCH --error=logs/slurm_only_sobol_%j.log
#SBATCH --partition=high
#SBATCH --exclusive

# UPF Cluster SLURM Script for Sobol-Only Sensitivity Analysis
# Skips Morris screening phase and runs Sobol directly on ALL parameters.
# Optimized for 1 FULL NODE (48 threads) with 3-day time limit.
# NOTE: Script uses multiprocessing (single node), do not request multi-node.
#
# Estimated simulations: ~151,552 (for 147 parameters, N=1024, Saltelli scheme)
# Estimated runtime: ~40+ hours depending on model speed

echo "====== SA ONLY-SOBOL ANALYSIS JOB ======"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: 32G"
echo "Time: $(date)"
echo ""

# Load required modules
echo "Loading required modules..."
module load SUNDIALS/6.6.0-foss-2020b

# Use direct Python binary from conda environment for reliable activation
PYTHON_BIN="/home/jregla/.conda/envs/tfm_sa/bin/python"

# Set Python path for module imports
export PYTHONPATH="${PYTHONPATH}:${SLURM_SUBMIT_DIR}:$(dirname "${SLURM_SUBMIT_DIR}")"

# CRITICAL: Set LD_LIBRARY_PATH for SUNDIALS locations on compute nodes
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b/lib

# Create logs directory if it doesn't exist
mkdir -p logs

# Run the Sobol-only SA analysis
echo ""
echo "Running Sobol-Only Sensitivity Analysis (skipping Morris screening)..."
echo "Parameters:"
echo "  - Morris phase: SKIPPED (--skip_morris)"
echo "  - Sobol samples: 1024 (Saltelli scheme: ~151,552 simulations for 147 params)"
echo "  - CPU cores: $SLURM_CPUS_PER_TASK"
echo "  - Output: results_sobol_only"
echo ""

time $PYTHON_BIN run_refined_sa.py \
  --skip_morris \
  --sobol_n 1024 \
  --cores $SLURM_CPUS_PER_TASK \
  --output results_sobol_only \
  --seed 42

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "SA only-sobol analysis completed successfully!"
    echo "Results saved to: results_sobol_only/"
    echo ""
    echo "Generated files:"
    ls -lh results_sobol_only/
else
    echo "SA only-sobol analysis failed with exit code: $EXIT_CODE"
    echo "Check logs/slurm_only_sobol_${SLURM_JOB_ID}.log for details"
fi

echo ""
echo "Job finished at: $(date)"
