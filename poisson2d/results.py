"""Post-processing: error norms, convergence analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .solver_loop import SolverResult


def compute_errors(result: SolverResult) -> dict[str, float]:
    """Compute L1, L2, Linf error norms."""
    diff = result.solution - result.exact
    h = result.config.mesh.dx
    return {
        "L1": float(np.sum(np.abs(diff)) * h * h),
        "L2": float(np.sqrt(np.sum(diff ** 2) * h * h)),
        "Linf": float(np.max(np.abs(diff))),
    }


def estimate_order(h_values: np.ndarray, errors: np.ndarray) -> float:
    """Estimate convergence order by log-log regression."""
    if len(h_values) < 2:
        return 0.0
    mask = errors > 0
    if mask.sum() < 2:
        return 0.0
    log_h = np.log(h_values[mask])
    log_e = np.log(errors[mask])
    p = np.polyfit(log_h, log_e, 1)
    return float(p[0])
