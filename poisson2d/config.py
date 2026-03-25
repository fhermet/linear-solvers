"""Configuration dataclasses for the 2D Poisson solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MeshConfig2D:
    """Uniform 2D mesh on a rectangular domain.

    nx and ny are the number of *interior* grid points.
    Total grid points including boundary: (nx+2) x (ny+2).
    """

    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    nx: int = 50
    ny: int = 50

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / (self.nx + 1)

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / (self.ny + 1)

    @property
    def n_unknowns(self) -> int:
        return self.nx * self.ny


@dataclass(frozen=True)
class SolverParams:
    """Iteration control parameters."""

    max_iter: int = 10000
    tol: float = 1e-10
    omega: float = 1.5  # SOR relaxation (only used by SOR)


@dataclass(frozen=True)
class PoissonProblem:
    """2D Poisson problem: -Laplacian(u) = f, u = g on boundary.

    Parameters
    ----------
    rhs_fn : callable (x, y) -> array
        Source term f(x, y).
    exact_fn : callable (x, y) -> array
        Exact solution u(x, y).
    bc_fn : callable (x, y) -> array
        Boundary condition g(x, y).
    label : str
        Human-readable name.
    """

    rhs_fn: Callable
    exact_fn: Callable
    bc_fn: Callable
    label: str = "poisson"


@dataclass
class SimulationConfig:
    """Aggregate configuration (mutable)."""

    mesh: MeshConfig2D = field(default_factory=MeshConfig2D)
    solver_params: SolverParams = field(default_factory=SolverParams)
    problem: PoissonProblem | None = None
