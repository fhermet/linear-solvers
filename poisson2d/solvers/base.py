"""Abstract base class for iterative linear solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import spmatrix


@dataclass
class ConvergenceHistory:
    """Tracks relative residual norm at each iteration."""

    residuals: list[float] = field(default_factory=list)

    @property
    def n_iterations(self) -> int:
        return len(self.residuals)

    @property
    def converged(self) -> bool:
        return len(self.residuals) > 0 and self.residuals[-1] <= 1.0


class IterativeSolver(ABC):
    """Abstract base class for iterative solvers of Ax = b."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    def solver_type(self) -> str:
        """'stationary', 'krylov', or 'multigrid'."""
        return "stationary"

    @abstractmethod
    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        """Solve Ax = b starting from x0.

        Returns (solution, convergence_history).
        Residuals in history are relative: ||r_k|| / ||r_0||.
        """
        ...
