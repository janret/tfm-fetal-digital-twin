"""
pymoo Problem wrapper for batched fetal hemodynamics MOO evaluation.

Uses a single externally-owned worker pool (no pymoo parallel wrappers).
"""

from __future__ import annotations

from typing import Callable, Tuple, List, Dict

import numpy as np
from pymoo.core.problem import Problem


BatchEvalFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, List[Dict]]]


class FetalHemodynamicsMOOProblem(Problem):
    """Batched multi-objective problem with box bounds on normalized parameters."""

    def __init__(
        self,
        n_var: int,
        n_obj: int,
        n_ieq_constr: int,
        batch_eval_fn: BatchEvalFn,
        xl: float = 0.0,
        xu: float = 1.0,
    ) -> None:
        super().__init__(
            n_var=n_var,
            n_obj=n_obj,
            n_ieq_constr=n_ieq_constr,
            xl=np.full(n_var, xl),
            xu=np.full(n_var, xu),
        )
        self._batch_eval_fn = batch_eval_fn

    def _evaluate(self, X, out, *args, **kwargs):
        F, G, _records = self._batch_eval_fn(np.asarray(X, dtype=np.float64))
        out["F"] = np.asarray(F, dtype=np.float64)
        out["G"] = np.asarray(G, dtype=np.float64)
