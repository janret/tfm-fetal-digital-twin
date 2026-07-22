# Optimization scripts

Launchers and helpers grouped by role. Importable core modules stay in `Optimization/` (parent of this folder).

| Subfolder | Contents |
| --- | --- |
| `hpc/` | SLURM / batch entry points for CMA-ES, adaptive, MOO, PSS, ablation |
| `thesis/` | Thesis figure/table generators, compare notebooks, manifests |
| `moo_export/` | Pareto snapshot export and knee/best collection |
| `pss_ops/` | PSS job registry, resubmit, experiment analysis |
| `probes/` | Radius / velocity methodology checks |
| `repair/` | Utilities to rebuild incomplete result artifacts |

HPC scripts resolve the Optimization root as `../..` from `scripts/hpc/`. Prefer submitting jobs from `Optimization/` or via these scripts’ own path resolution. Clinical Excel path defaults to `Optimization/data/IMPACT_optimisation_patients.xlsx` (not in the public tree).
