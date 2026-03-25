"""Successive Over-Relaxation (SOR) solver — vectorized red-black."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix

from .base import ConvergenceHistory, IterativeSolver


def optimal_omega(n: int) -> float:
    """Optimal SOR relaxation for 2D Poisson on unit square.

    omega_opt = 2 / (1 + sin(pi * h)) where h = 1 / (n + 1).
    """
    h = 1.0 / (n + 1)
    return 2.0 / (1.0 + np.sin(np.pi * h))


class SOR(IterativeSolver):
    """SOR with red-black ordering (vectorized NumPy)."""

    def __init__(self, omega: float = 1.5):
        self._omega = omega

    @property
    def name(self) -> str:
        return f"SOR (ω={self._omega:.2f})"

    @property
    def omega(self) -> float:
        return self._omega

    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        n = A.shape[0]
        nx = int(np.round(np.sqrt(n)))
        ny = nx
        if nx * ny != n:
            raise ValueError("SOR requires nx == ny.")

        h = 1.0 / (nx + 1)
        hx2 = h * h
        hy2 = h * h
        coeff = 2.0 / hx2 + 2.0 / hy2
        omega = self._omega

        b_grid = b.reshape(ny, nx)
        u = np.zeros((ny + 2, nx + 2))
        u[1:-1, 1:-1] = x0.reshape(ny, nx)

        # Checkerboard masks
        jj, ii = np.mgrid[1:ny + 1, 1:nx + 1]

        history = ConvergenceHistory()
        r0_norm = np.linalg.norm(b - A @ x0)
        if r0_norm == 0.0:
            return x0.copy(), history

        for _ in range(max_iter):
            interior = u[1:-1, 1:-1]
            for color in (0, 1):
                mask = (ii + jj) % 2 == color
                neighbors = (
                    (u[1:-1, :-2] + u[1:-1, 2:]) / hx2
                    + (u[:-2, 1:-1] + u[2:, 1:-1]) / hy2
                    + b_grid
                )
                gs_val = neighbors / coeff
                interior[mask] = (1.0 - omega) * interior[mask] + omega * gs_val[mask]

            x_flat = u[1:-1, 1:-1].ravel()
            rel = np.linalg.norm(b - A @ x_flat) / r0_norm
            history.residuals.append(rel)
            if rel < tol:
                break

        return x_flat, history
