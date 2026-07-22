import numpy as np
import pandas as pd
import os
import logging
from SALib.analyze import morris as ma
import json
import sys

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Paths
results_dir = 'results_morris_then_sobol'
x_path = os.path.join(results_dir, 'X_morris_final.npy')
y_path = os.path.join(results_dir, 'Y_morris_final.csv')

# Reconstruct Problem Dict
# We need names and bounds.
# We can get them from ParameterManager
sys.path.append(os.path.abspath('.'))
from sa_engine import SensitivityAnalysisEngine

# Dummy engine to get the problem dict
# We need nominal values. Let's load the saved ones if possible or fetch them.
# For analysis, we only need 'names' and 'bounds'.
# X_morris_final.npy is already in multipliers? No, it's absolute values?
# Wait, run_refined_sa.py line 348: all_X_morris = np.vstack([all_X_morris, X_batch])
# X_batch comes from generate_constrained_morris_samples, which returns multipliers.
# So all_X_morris contains multipliers [0.8, 1.2].

try:
    from .constraint_manager import ParameterManager
except ImportError:
    from constraint_manager import ParameterManager
param_manager = ParameterManager()
problem = param_manager.get_problem_dict()

# Initialize Engine for hierarchical analysis
# We don't need accurate nominals for just the hierarchical mapping
engine = SensitivityAnalysisEngine(nominal_values={}, output_dir=results_dir)
engine.problem = problem

logger.info(f"Loading data from {results_dir}...")
X = np.load(x_path)
Y_df = pd.read_csv(y_path)

num_vars = problem['num_vars'] # 146
trajectory_size = num_vars + 1 # 147
num_total_samples = X.shape[0]
num_trajectories = num_total_samples // trajectory_size

logger.info(f"Num total samples: {num_total_samples}")
logger.info(f"Num trajectories: {num_trajectories}")

important_indices_all = set()

for col in Y_df.columns:
    logger.info(f"Analyzing output: {col}")
    y_vals = Y_df[col].values[:num_trajectories * trajectory_size]
    X_vals = X[:num_trajectories * trajectory_size]
    
    y_reshaped = y_vals.reshape(num_trajectories, trajectory_size)
    X_reshaped = X_vals.reshape(num_trajectories, trajectory_size, num_vars)
    
    # Filter valid trajectories (no NaNs)
    valid_mask = ~np.any(np.isnan(y_reshaped), axis=1)
    num_valid = np.sum(valid_mask)
    
    if num_valid < 10:
        logger.warning(f"Too few valid trajectories for {col} ({num_valid}). Skipping.")
        continue
        
    X_filtered = X_reshaped[valid_mask].reshape(-1, num_vars)
    y_filtered = y_reshaped[valid_mask].reshape(-1)
    
    logger.info(f"  Running SALib with {num_valid} trajectories...")
    Si = ma.analyze(problem, X_filtered, y_filtered, conf_level=0.95)
    
    # Save results
    res_df = pd.DataFrame({
        'Parameter': problem['names'],
        'mu_star': Si['mu_star'],
        'sigma': Si['sigma']
    }).sort_values('mu_star', ascending=False)
    
    out_path = os.path.join(results_dir, f"morris_stats_{col}.csv")
    res_df.to_csv(out_path, index=False)
    logger.info(f"  Saved stats to {out_path}")
    
    # Detect important
    threshold = np.mean(Si['mu_star'])
    selected = np.where(Si['mu_star'] > threshold)[0]
    important_indices_all.update(selected)
    
    # Optional: Save hierarchical
    hier = engine.hierarchical_analysis.compute_hierarchical_sensitivity(Si)
    output_dir = os.path.join(results_dir, f"hier_{col}")
    os.makedirs(output_dir, exist_ok=True)
    engine.hierarchical_analysis.save_hierarchical_results(hier, output_dir)
    logger.info(f"  Saved hierarchical results to {output_dir}")

# --- Convergence Check (Manual) ---
logger.info("\nChecking Convergence (Jaccard Index)...")
STEP = 50
jaccard_history = []
last_set = set()

# Use CPR as primary indicator
Y_cpr = Y_df['CPR'].values[:num_trajectories * trajectory_size].reshape(num_trajectories, trajectory_size)
for n in range(STEP, num_trajectories + 1, STEP):
    y_sub = Y_cpr[:n]
    X_sub = X[:n * trajectory_size]
    
    valid_mask = ~np.any(np.isnan(y_sub), axis=1)
    if np.sum(valid_mask) < 10: continue
    
    X_f = X_sub.reshape(n, trajectory_size, num_vars)[valid_mask].reshape(-1, num_vars)
    y_f = y_sub[valid_mask].reshape(-1)
    
    Si = ma.analyze(problem, X_f, y_f, conf_level=0.95, print_to_console=False)
    threshold = np.mean(Si['mu_star'])
    current_set = set(np.where(Si['mu_star'] > threshold)[0])
    
    jaccard = 0.0
    if last_set:
        intersection = len(current_set.intersection(last_set))
        union = len(current_set.union(last_set))
        jaccard = intersection / union if union > 0 else 1.0
    
    jaccard_history.append({'N': n, 'Jaccard': jaccard, 'Selected': len(current_set)})
    last_set = current_set

logger.info("Jaccard History (CPR):")
for entry in jaccard_history:
    logger.info(f"  N={entry['N']}: Jaccard={entry['Jaccard']:.3f}, Count={entry['Selected']}")

important_list = [int(i) for i in sorted(list(important_indices_all))]
logger.info(f"\nTotal important parameters identified: {len(important_list)}")
print(f"IMPORTANT_INDICES={important_list}")

# Save the list for Sobol phase
with open(os.path.join(results_dir, 'important_indices.json'), 'w') as f:
    json.dump(important_list, f)
logger.info("Saved important_indices.json successfully.")
