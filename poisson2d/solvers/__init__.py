"""Solver registry."""

from __future__ import annotations

from .base import IterativeSolver, ConvergenceHistory
from .jacobi import Jacobi
from .gauss_seidel import GaussSeidel
from .sor import SOR
from .conjugate_gradient import ConjugateGradient
from .gmres import GMRES_Solver
from .multigrid import Multigrid

SOLVER_REGISTRY: dict[str, type[IterativeSolver]] = {
    "jacobi": Jacobi,
    "gauss-seidel": GaussSeidel,
    "sor": SOR,
    "conjugate-gradient": ConjugateGradient,
    "gmres": GMRES_Solver,
    "multigrid": Multigrid,
}


def get_solver(name: str, **kwargs) -> IterativeSolver:
    """Instantiate a solver by name."""
    key = name.lower()
    if key not in SOLVER_REGISTRY:
        raise ValueError(
            f"Unknown solver {name!r}. Available: {available_solvers()}"
        )
    return SOLVER_REGISTRY[key](**kwargs)


def available_solvers() -> list[str]:
    """Return list of registered solver names."""
    return list(SOLVER_REGISTRY.keys())
