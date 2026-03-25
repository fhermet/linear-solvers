"""Predefined 2D Poisson problems with analytical solutions."""

from __future__ import annotations

import numpy as np

from .config import MeshConfig2D, PoissonProblem, SimulationConfig, SolverParams


# ---------------------------------------------------------------------------
# Problem 1: sin(pi*x) * sin(pi*y)
# ---------------------------------------------------------------------------

def _sin_sin_rhs(x, y):
    return 2.0 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(np.pi * y)

def _sin_sin_exact(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def _zero_bc(x, y):
    return np.zeros_like(np.asarray(x, dtype=float))

SIN_SIN = PoissonProblem(
    rhs_fn=_sin_sin_rhs,
    exact_fn=_sin_sin_exact,
    bc_fn=_zero_bc,
    label="sin-sin",
)


# ---------------------------------------------------------------------------
# Problem 2: polynomial (homogeneous Dirichlet)
# ---------------------------------------------------------------------------

def _poly_exact(x, y):
    return x ** 2 * y ** 2 * (1 - x) ** 2 * (1 - y) ** 2

def _poly_rhs(x, y):
    """Compute -Laplacian of x^2 y^2 (1-x)^2 (1-y)^2."""
    # d^2u/dx^2 = 2*y^2*(1-y)^2 * (1 - 6*x + 6*x^2)
    # d^2u/dy^2 = 2*x^2*(1-x)^2 * (1 - 6*y + 6*y^2)
    d2x = 2 * y ** 2 * (1 - y) ** 2 * (1 - 6 * x + 6 * x ** 2)
    d2y = 2 * x ** 2 * (1 - x) ** 2 * (1 - 6 * y + 6 * y ** 2)
    return -(d2x + d2y)

POLYNOMIAL = PoissonProblem(
    rhs_fn=_poly_rhs,
    exact_fn=_poly_exact,
    bc_fn=_zero_bc,
    label="polynomial",
)


# ---------------------------------------------------------------------------
# Problem 3: two modes
# ---------------------------------------------------------------------------

def _two_modes_exact(x, y):
    return (np.sin(np.pi * x) * np.sin(np.pi * y)
            + 0.5 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))

def _two_modes_rhs(x, y):
    return (2 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(np.pi * y)
            + 0.5 * 2 * (2 * np.pi) ** 2 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))

TWO_MODES = PoissonProblem(
    rhs_fn=_two_modes_rhs,
    exact_fn=_two_modes_exact,
    bc_fn=_zero_bc,
    label="two-modes",
)


# ---------------------------------------------------------------------------
# Problem 4: exponential (non-homogeneous BC)
# ---------------------------------------------------------------------------

def _exp_exact(x, y):
    return np.exp(x * y)

def _exp_rhs(x, y):
    """- Laplacian of exp(x*y) = -(y^2 + x^2) * exp(x*y)."""
    return (y ** 2 + x ** 2) * np.exp(x * y)

def _exp_bc(x, y):
    return np.exp(np.asarray(x, dtype=float) * np.asarray(y, dtype=float))

EXPONENTIAL = PoissonProblem(
    rhs_fn=_exp_rhs,
    exact_fn=_exp_exact,
    bc_fn=_exp_bc,
    label="exponential",
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_PROBLEMS = {
    "sin-sin": SIN_SIN,
    "polynomial": POLYNOMIAL,
    "two-modes": TWO_MODES,
    "exponential": EXPONENTIAL,
}


def make_config(
    problem_name: str = "sin-sin",
    nx: int = 50,
    ny: int | None = None,
    tol: float = 1e-10,
    max_iter: int = 10000,
    omega: float = 1.5,
) -> SimulationConfig:
    """Build a SimulationConfig from simple parameters."""
    if ny is None:
        ny = nx
    return SimulationConfig(
        mesh=MeshConfig2D(nx=nx, ny=ny),
        solver_params=SolverParams(max_iter=max_iter, tol=tol, omega=omega),
        problem=ALL_PROBLEMS[problem_name],
    )
