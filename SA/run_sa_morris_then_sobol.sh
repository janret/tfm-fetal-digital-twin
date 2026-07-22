#!/bin/bash
#SBATCH --job-name=SA_full_analysis
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=32G
#SBATCH --output=logs/slurm_%j.log
#SBATCH --error=logs/slurm_%j.log
#SBATCH --partition=high
#SBATCH --exclusive

# UPF Cluster SLURM Script for Full Sensitivity Analysis
# Optimized for 1 FULL NODE (48 threads) with 3-day time limit
# NOTE: Script uses multiprocessing (single node), do not request multi-node.

echo "====== SA FULL ANALYSIS JOB ======"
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

# Run the SA analysis with optimized settings
echo ""
echo "Running Full Sensitivity Analysis..."
echo "Parameters:"
echo "  - Morris trajectories: 50"
echo "  - Morris convergence step: 50"
echo "  - Sobol samples: 1024"
echo "  - CPU cores: $SLURM_CPUS_PER_TASK"
echo ""

time $PYTHON_BIN run_refined_sa.py \
  --morris_n 50 \
  --convergence_step 50 \
  --sobol_n 1024 \
  --cores $SLURM_CPUS_PER_TASK \
  --output results_morris_then_sobol \
  --seed 42

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "SA analysis completed successfully!"
    echo "Results saved to: results_morris_then_sobol/"
    echo ""
    echo "Generated files:"
    ls -lh results_morris_then_sobol/
else
    echo "SA analysis failed with exit code: $EXIT_CODE"
    echo "Check logs/slurm_${SLURM_JOB_ID}.log for details"
fi

echo ""
echo "Job finished at: $(date)"
