"""Main entry point: assemble system and run solver."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .assembly import assemble_laplacian, assemble_rhs, build_grid, solution_to_grid
from .config import SimulationConfig
from .solvers.base import ConvergenceHistory, IterativeSolver


@dataclass
class SolverResult:
    """Container for solver output."""

    x_grid: np.ndarray  # (ny, nx) x-coordinates
    y_grid: np.ndarray  # (ny, nx) y-coordinates
    solution: np.ndarray  # (ny, nx) computed solution
    exact: np.ndarray  # (ny, nx) exact solution
    history: ConvergenceHistory
    solver_name: str
    config: SimulationConfig
    wall_time: float


def run_solver(config: SimulationConfig, solver: IterativeSolver) -> SolverResult:
    """Assemble the linear system and solve it.

    Returns a SolverResult with solution, exact, and convergence history.
    """
    mesh = config.mesh
    problem = config.problem

    A = assemble_laplacian(mesh)
    b = assemble_rhs(mesh, problem)
    x0 = np.zeros(mesh.n_unknowns)

    t0 = time.perf_counter()
    x, history = solver.solve(A, b, x0, config.solver_params.tol, config.solver_params.max_iter)
    wall_time = time.perf_counter() - t0

    X, Y = build_grid(mesh)
    solution_2d = solution_to_grid(x, mesh)
    exact_2d = problem.exact_fn(X, Y)

    return SolverResult(
        x_grid=X,
        y_grid=Y,
        solution=solution_2d,
        exact=exact_2d,
        history=history,
        solver_name=solver.name,
        config=config,
        wall_time=wall_time,
    )
