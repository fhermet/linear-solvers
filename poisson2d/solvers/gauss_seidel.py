"""Gauss-Seidel iterative solver (red-black ordering for vectorization)."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix

from .base import ConvergenceHistory, IterativeSolver


def _red_black_gs_step(u: np.ndarray, b_grid: np.ndarray, hx2: float, hy2: float, nx: int, ny: int) -> np.ndarray:
    """One red-black Gauss-Seidel sweep on a 2D grid.

    u has shape (ny+2, nx+2) including ghost/boundary cells.
    b_grid has shape (ny, nx) — source term on interior.
    """
    coeff = 2.0 / hx2 + 2.0 / hy2

    for color in (0, 1):  # 0=red, 1=black
        for j in range(1, ny + 1):
            for i in range(1, nx + 1):
                if (i + j) % 2 == color:
                    u[j, i] = (
                        (u[j, i - 1] + u[j, i + 1]) / hx2
                        + (u[j - 1, i] + u[j + 1, i]) / hy2
                        + b_grid[j - 1, i - 1]
                    ) / coeff
    return u


def _vectorized_gs_step(u: np.ndarray, b_grid: np.ndarray, hx2: float, hy2: float, nx: int, ny: int) -> np.ndarray:
    """Vectorized red-black Gauss-Seidel using checkerboard masks."""
    coeff = 2.0 / hx2 + 2.0 / hy2
    interior = u[1:-1, 1:-1]

    # Build checkerboard masks
    jj, ii = np.mgrid[1:ny + 1, 1:nx + 1]

    for color in (0, 1):
        mask = (ii + jj) % 2 == color
        neighbors = (
            (u[1:-1, :-2] + u[1:-1, 2:]) / hx2
            + (u[:-2, 1:-1] + u[2:, 1:-1]) / hy2
            + b_grid
        )
        interior[mask] = neighbors[mask] / coeff

    return u


class GaussSeidel(IterativeSolver):
    """Red-black Gauss-Seidel (vectorized NumPy)."""

    @property
    def name(self) -> str:
        return "Gauss-Seidel"

    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        # We work on the 2D grid directly (not sparse matrix) for performance.
        # Infer grid size from A.
        n = A.shape[0]
        nx = int(np.round(np.sqrt(n)))
        ny = nx
        if nx * ny != n:
            raise ValueError("Gauss-Seidel requires nx == ny.")

        # Recover mesh spacing from A diagonal: diag = 2/hx^2 + 2/hy^2
        # Assume unit square: h = 1/(nx+1)
        h = 1.0 / (nx + 1)
        hx2 = h * h
        hy2 = h * h

        b_grid = b.reshape(ny, nx)

        # Build padded array (ny+2, nx+2) with boundary = 0 (homogeneous Dirichlet)
        # For non-homogeneous BC, boundary values are already folded into b.
        u = np.zeros((ny + 2, nx + 2))
        u[1:-1, 1:-1] = x0.reshape(ny, nx)

        history = ConvergenceHistory()
        r0_norm = np.linalg.norm(b - A @ x0)
        if r0_norm == 0.0:
            return x0.copy(), history

        for _ in range(max_iter):
            u = _vectorized_gs_step(u, b_grid, hx2, hy2, nx, ny)
            x_flat = u[1:-1, 1:-1].ravel()
            rel = np.linalg.norm(b - A @ x_flat) / r0_norm
            history.residuals.append(rel)
            if rel < tol:
                break

        return x_flat, history
