"""
hierarchical_analysis.py
========================
Module 3: Hierarchical Decomposition of SA Results

Aggregate across 4 levels:
- Level 1: Individual parameters
- Level 2: Subgroups
- Level 3: Groups
- Level 4: System
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class HierarchicalAnalysis:
    """Decompose SA results across 4 hierarchical levels."""
    
    def __init__(self, param_hierarchy: Dict):
        """Initialize with hierarchical parameter structure."""
        self.param_hierarchy = param_hierarchy
        logger.info("HierarchicalAnalysis initialized")
    
    def compute_hierarchical_sensitivity(self, morris_results: Dict) -> Dict:
        """
        Aggregate Morris results to 4 hierarchical levels.
        
        FIX #10: ADD NORMALIZATION
        - Normalize aggregates by sqrt(n_params) to account for subgroup size disparity
        - Warn if n_max/n_min ratio > 10x
        - Preserve raw means for backward compatibility
        
        Input: morris_results from SALib with keys:
            - 'names': parameter names
            - 'mu_star': Morris μ* (importance)
            - 'sigma': Morris σ (non-linearity/interaction)
        
        Returns
        -------
        Dict with keys:
            - 'level1_parameters': DataFrame
            - 'level2_subgroups': DataFrame (now with normalized columns)
            - 'level3_groups': DataFrame (now with normalized columns)
            - 'level4_system': DataFrame
        """
        # --- Input validation for morris_results ---
        required_keys = ['names', 'mu_star', 'sigma']
        for key in required_keys:
            if key not in morris_results:
                msg = f"Required key '{key}' not found in Morris results."
                if key == 'mu_star' and 'mu' in morris_results:
                    msg += " Key 'mu' was found, perhaps you meant to use that?"
                raise KeyError(msg)
        
        # Check for consistent lengths
        len_names = len(morris_results['names'])
        if not all(len(morris_results[key]) == len_names for key in required_keys):
            lengths = {key: len(morris_results[key]) for key in required_keys}
            raise ValueError(f"Inconsistent lengths in Morris results: {lengths}")
            
        # Warn about NaNs
        if np.isnan(morris_results['mu_star']).any() or np.isnan(morris_results['sigma']).any():
            logger.warning("NaN values detected in Morris sensitivity indices ('mu_star' or 'sigma'). "
                           "These may cause issues in aggregation.")

        # Level 1: Individual parameters
        level1_df = pd.DataFrame({
            'Parameter': morris_results['names'],
            'mu_star': morris_results['mu_star'],
            'sigma': morris_results['sigma']
        })
        
        logger.info(f"Level 1: {len(level1_df)} individual parameters")
        
        # Level 2: Subgroups
        level2_data = []
        for group, subgroups in self.param_hierarchy.items():
            for subgroup, params in subgroups.items():
                mask = level1_df['Parameter'].isin(params)
                if mask.sum() > 0:
                    # Get values for this subgroup
                    mu_star_vals = level1_df[mask]['mu_star'].values
                    sigma_vals = level1_df[mask]['sigma'].values
                    n_params = mask.sum()
                    
                    # Raw means (for backward compatibility)
                    mu_avg = np.mean(mu_star_vals)
                    sigma_avg = np.mean(sigma_vals)
                    
                    # FIX #10: NORMALIZED means (account for subgroup size)
                    # Normalize by sqrt(n_params) to weight down small subgroups
                    mu_normalized = mu_avg / np.sqrt(max(1, n_params))
                    sigma_normalized = sigma_avg / np.sqrt(max(1, n_params))
                    
                    level2_data.append({
                        'Subgroup': subgroup,
                        'Group': group,
                        'mu_star_avg': mu_avg,
                        'sigma_avg': sigma_avg,
                        'mu_star_normalized': mu_normalized,  # NEW
                        'sigma_normalized': sigma_normalized,  # NEW
                        'n_params': n_params
                    })
        
        level2_df = pd.DataFrame(level2_data)
        
        # Log warning if subgroup sizes are very disparate
        if len(level2_df) > 1:
            n_max = level2_df['n_params'].max()
            n_min = level2_df['n_params'].min()
            ratio = n_max / n_min if n_min > 0 else np.inf
            if ratio > 10:
                logger.warning(
                    f"Level 2: Large disparity in subgroup sizes (max/min ratio = {ratio:.1f}). "
                    f"Consider using 'mu_star_normalized' for fair comparison between subgroups. "
                    f"Range: {n_min} to {n_max} parameters."
                )
        
        logger.info(f"Level 2: {len(level2_df)} subgroups")
        
        # Level 3: Groups
        level3_data = []
        for group in self.param_hierarchy.keys():
            mask = level2_df['Group'] == group
            if mask.sum() > 0:
                # Use normalized means for group-level aggregation
                mu_avg = level2_df[mask]['mu_star_normalized'].mean()
                sigma_avg = level2_df[mask]['sigma_normalized'].mean()
                n_params = level2_df[mask]['n_params'].sum()
                level3_data.append({
                    'Group': group,
                    'mu_star_avg': mu_avg,
                    'sigma_avg': sigma_avg,
                    'n_params': int(n_params)
                })
        
        level3_df = pd.DataFrame(level3_data).sort_values(
            by='mu_star_avg', ascending=False
        )
        logger.info(f"Level 3: {len(level3_df)} groups")
        
        # Level 4: System
        level4_data = {
            'System': 'Total',
            'mu_star_avg': level1_df['mu_star'].mean(),
            'sigma_avg': level1_df['sigma'].mean(),
            'n_params': len(level1_df)
        }
        level4_df = pd.DataFrame([level4_data])
        logger.info(f"Level 4: Global system summary")
        
        return {
            'level1_parameters': level1_df,
            'level2_subgroups': level2_df,
            'level3_groups': level3_df,
            'level4_system': level4_df
        }
    
    def plot_hierarchical_tornado(self, hier_results: Dict, output_dir: str) -> None:
        """
        Create 4-panel tornado plot visualization.
        
        FIX #16: DYNAMIC FIGSIZE
        - Scale figsize based on number of parameters
        - figsize = (20 + K/5, 12 + K/10) for K > 50
        - Minimum figsize (14, 10) for small hierarchies
        - Prevents text cutoff for large parameter sets
        """
        # Extract number of parameters for dynamic sizing
        n_params = len(hier_results['level1_parameters'])
        n_subgroups = len(hier_results['level2_subgroups'])
        n_groups = len(hier_results['level3_groups'])
        
        # FIX #16: DYNAMIC figsize calculation
        # Base case: (14, 10) for small hierarchies (K < 30)
        # Scaling: add height for each 5 additional params in subgroups
        if n_subgroups > 10:
            # Large hierarchy: scale more aggressively
            figsize_width = 20 + (n_subgroups / 5)
            figsize_height = 12 + (n_subgroups / 8)
        else:
            # Small hierarchy: use fixed size
            figsize_width = 14
            figsize_height = 10
        
        figsize = (figsize_width, figsize_height)
        logger.info(f"FIX #16: Dynamic figsize calculation:")
        logger.info(f"  Hierarchy size: {n_params} params, {n_subgroups} subgroups, {n_groups} groups")
        logger.info(f"  Selected figsize: {figsize}")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Panel 1: Top 20 parameters
        top20 = hier_results['level1_parameters'].nlargest(20, 'mu_star')
        axes[0, 0].barh(range(len(top20)), top20['mu_star'].values, color='steelblue')
        axes[0, 0].set_yticks(range(len(top20)))
        axes[0, 0].set_yticklabels(top20['Parameter'].values, fontsize=8)
        axes[0, 0].set_xlabel('µ* (Importance)')
        axes[0, 0].set_title('Panel 1: Top 20 Parameters')
        axes[0, 0].invert_yaxis()
        
        # Panel 2: Subgroups (using normalized means)
        subgroups = hier_results['level2_subgroups'].sort_values('mu_star_normalized', ascending=False)
        axes[0, 1].barh(range(len(subgroups)), subgroups['mu_star_normalized'].values, color='coral')
        axes[0, 1].set_yticks(range(len(subgroups)))
        axes[0, 1].set_yticklabels(subgroups['Subgroup'].values, fontsize=8)
        axes[0, 1].set_xlabel('Avg µ* (Normalized by sqrt(n))')
        axes[0, 1].set_title('Panel 2: Subgroups (Size-Corrected)')
        axes[0, 1].invert_yaxis()
        
        # Panel 3: Groups
        groups = hier_results['level3_groups']
        axes[1, 0].barh(range(len(groups)), groups['mu_star_avg'].values, color='seagreen')
        axes[1, 0].set_yticks(range(len(groups)))
        axes[1, 0].set_yticklabels(groups['Group'].values, fontsize=9)
        axes[1, 0].set_xlabel('Avg µ*')
        axes[1, 0].set_title('Panel 3: All Groups')
        axes[1, 0].invert_yaxis()
        
        # Panel 4: System total
        system_df = hier_results['level4_system']
        mu_star_avg = np.nan_to_num(system_df['mu_star_avg'].iloc[0])
        
        axes[1, 1].barh([0], [mu_star_avg], color='darkblue')
        axes[1, 1].set_yticks([0])
        axes[1, 1].set_yticklabels(['Global'], fontsize=10)
        axes[1, 1].set_xlabel('Avg µ*')
        axes[1, 1].set_title('Panel 4: System Total')
        
        plt.tight_layout()
        output_path = f"{output_dir}/hierarchical_tornado.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved tornado plot to {output_path}")
        plt.close()
    
    def save_hierarchical_results(self, hier_results: Dict, output_dir: str) -> None:
        """Save hierarchical results to CSV files."""
        hier_results['level1_parameters'].to_csv(
            f"{output_dir}/level1_parameters.csv", index=False
        )
        hier_results['level2_subgroups'].to_csv(
            f"{output_dir}/level2_subgroups.csv", index=False
        )
        hier_results['level3_groups'].to_csv(
            f"{output_dir}/level3_groups.csv", index=False
        )
        hier_results['level4_system'].to_csv(
            f"{output_dir}/level4_system.csv", index=False
        )
        logger.info(f"Saved all hierarchical CSVs to {output_dir}")

    def _get_flat_mapping(self) -> Dict[str, Tuple[str, str]]:
        """
        Convert nested hierarchy to flat mapping: param -> (Group, Subgroup).
        """
        mapping = {}
        for group, subgroups in self.param_hierarchy.items():
            for subgroup, params in subgroups.items():
                for param in params:
                    mapping[param] = (group, subgroup)
        return mapping

    def compute_sobol_hierarchical_sensitivity(self, sobol_df: pd.DataFrame) -> Dict:
        """
        Aggregate Sobol results in 4 levels using MEAN (not sum).
        
        Parameters
        ----------
        sobol_df : pd.DataFrame
            DataFrame with 'ST', 'S1' columns and parameter names (index or column).
            
        Returns
        -------
        Dict
            {'level1_parameters', 'level2_subgroups', 'level3_groups', 'level4_system'}
        """
        param_to_group_map = self._get_flat_mapping()
        
        # Prepare Level 1
        df = sobol_df.copy()
        if 'Parameter' not in df.columns:
            df['Parameter'] = df.index
            
        # Map Group/Subgroup
        # Use simple lookup, defaulting to Unknown if missing
        df['Group'] = df['Parameter'].map(lambda p: param_to_group_map.get(p, ('Unknown', 'Unknown'))[0])
        df['Subgroup'] = df['Parameter'].map(lambda p: param_to_group_map.get(p, ('Unknown', 'Unknown'))[1])
        
        # Check required columns
        required_cols = ['ST', 'S1']
        for col in required_cols:
            if col not in df.columns:
                 # Try finding them case-insensitive or warn
                 logger.warning(f"Column '{col}' not found in Sobol results. fill with 0")
                 df[col] = 0.0

        # Level 2: Subgroups (mean of ST, S1)
        # We need to handle agg for conf columns if they exist
        agg_dict = {
            'ST': ['mean', 'std'],
            'S1': ['mean', 'std']
        }
        if 'ST_conf' in df.columns: agg_dict['ST_conf'] = 'mean'
        if 'S1_conf' in df.columns: agg_dict['S1_conf'] = 'mean'
        
        level2 = df.groupby('Subgroup').agg(agg_dict)
        # Flatten MultiIndex columns
        level2.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in level2.columns.values]
        # Rename for consistency
        level2 = level2.rename(columns={'ST_mean': 'ST_mean', 'ST_std': 'ST_std', 'S1_mean': 'S1_mean', 'S1_std': 'S1_std'})
        
        # Add Count
        level2['Count'] = df.groupby('Subgroup').size()
        level2 = level2.reset_index()
        
        # Add Group info to Level 2
        # A subgroup should belong to one Group. We take the first match.
        subgroup_to_group = {}
        for idx, row in df.iterrows():
            subgroup_to_group[row['Subgroup']] = row['Group']
        level2['Group'] = level2['Subgroup'].map(subgroup_to_group)
        
        # Level 3: Groups (mean of ST, S1)
        # We aggregate from the original DF to weight parameters equally
        level3 = df.groupby('Group').agg({
            'ST': ['mean', 'std'],
            'S1': ['mean', 'std']
        })
        level3.columns = ['_'.join(col).strip() for col in level3.columns.values]
        level3['Count'] = df.groupby('Group').size()
        level3 = level3.reset_index()
        
        # Level 4: System global
        level4 = pd.DataFrame({
            'Metric': ['ST_mean', 'S1_mean', 'ST_std', 'Total_Params'],
            'Value': [df['ST'].mean(), df['S1'].mean(), df['ST'].std(), len(df)]
        })
        
        return {
            'level1_parameters': df.sort_values('ST', ascending=False),
            'level2_subgroups': level2.sort_values('ST_mean', ascending=False),
            'level3_groups': level3.sort_values('ST_mean', ascending=False),
            'level4_system': level4
        }
