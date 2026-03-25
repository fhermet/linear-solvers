"""Geometric multigrid V-cycle solver for 2D Poisson."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix
from scipy.sparse.linalg import spsolve

from .base import ConvergenceHistory, IterativeSolver


def _weighted_jacobi_smooth(A: spmatrix, b: np.ndarray, x: np.ndarray, n_sweeps: int, omega: float = 2.0 / 3.0) -> np.ndarray:
    """Weighted Jacobi smoother."""
    d_inv = 1.0 / A.diagonal()
    for _ in range(n_sweeps):
        r = b - A @ x
        x = x + omega * d_inv * r
    return x


def _restriction_1d(n_fine: int) -> np.ndarray:
    """Build 1D full-weighting restriction operator (n_coarse x n_fine).

    Maps from n_fine interior points to n_coarse = (n_fine - 1) // 2 interior points.
    """
    n_coarse = (n_fine - 1) // 2
    R = np.zeros((n_coarse, n_fine))
    for i in range(n_coarse):
        j = 2 * i + 1  # corresponding fine grid index
        R[i, j - 1] = 0.25
        R[i, j] = 0.5
        R[i, j + 1] = 0.25
    return R


def _build_operators(nx: int, ny: int, hx: float, hy: float):
    """Build Laplacian, restriction, and prolongation for one level."""
    from scipy.sparse import diags, kron, eye, csr_matrix

    # Laplacian
    diag_x = np.full(nx, 2.0 / (hx * hx))
    off_x = np.full(nx - 1, -1.0 / (hx * hx))
    Tx = diags([off_x, diag_x, off_x], [-1, 0, 1], shape=(nx, nx), format="csr")

    diag_y = np.full(ny, 2.0 / (hy * hy))
    off_y = np.full(ny - 1, -1.0 / (hy * hy))
    Ty = diags([off_y, diag_y, off_y], [-1, 0, 1], shape=(ny, ny), format="csr")

    Ix = eye(nx, format="csr")
    Iy = eye(ny, format="csr")
    A = kron(Iy, Tx, format="csr") + kron(Ty, Ix, format="csr")

    # Restriction (2D = R_y ⊗ R_x)
    nx_c = (nx - 1) // 2 if nx > 1 else 1
    ny_c = (ny - 1) // 2 if ny > 1 else 1

    if nx > 2 and ny > 2:
        Rx = csr_matrix(_restriction_1d(nx))
        Ry = csr_matrix(_restriction_1d(ny))
        R = kron(Ry, Rx, format="csr")
        P = (4.0 * R).T  # Prolongation = scaled transpose of restriction
    else:
        R = None
        P = None

    return A, R, P, nx_c, ny_c


class Multigrid(IterativeSolver):
    """Geometric multigrid V-cycle for 2D Poisson on uniform grid."""

    def __init__(self, n_pre: int = 2, n_post: int = 2, min_size: int = 3):
        self._n_pre = n_pre
        self._n_post = n_post
        self._min_size = min_size

    @property
    def name(self) -> str:
        return "Multigrid (V-cycle)"

    @property
    def solver_type(self) -> str:
        return "multigrid"

    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        # We need to know the grid dimensions to build the hierarchy.
        # Infer nx from A size: A is (nx*ny) x (nx*ny), assuming nx == ny.
        n_total = A.shape[0]
        nx = int(np.round(np.sqrt(n_total)))
        ny = nx
        if nx * ny != n_total:
            raise ValueError("Multigrid requires a square grid (nx == ny).")

        # Build multigrid hierarchy
        levels = self._build_hierarchy(nx, ny)

        x = x0.copy()
        history = ConvergenceHistory()
        r0_norm = np.linalg.norm(b - A @ x)

        if r0_norm == 0.0:
            return x, history

        for _ in range(max_iter):
            x = self._v_cycle(levels, 0, x, b)
            rel = np.linalg.norm(b - levels[0]["A"] @ x) / r0_norm
            history.residuals.append(rel)
            if rel < tol:
                break

        return x, history

    def _build_hierarchy(self, nx: int, ny: int) -> list[dict]:
        """Build operator hierarchy from fine to coarsest level."""
        levels = []
        # Assume unit square [0,1]^2
        cur_nx, cur_ny = nx, ny
        hx = 1.0 / (cur_nx + 1)
        hy = 1.0 / (cur_ny + 1)

        while cur_nx >= self._min_size and cur_ny >= self._min_size:
            A, R, P, nx_c, ny_c = _build_operators(cur_nx, cur_ny, hx, hy)
            levels.append({"A": A, "R": R, "P": P, "nx": cur_nx, "ny": cur_ny})

            if R is None or nx_c < self._min_size or ny_c < self._min_size:
                break

            cur_nx, cur_ny = nx_c, ny_c
            hx = 1.0 / (cur_nx + 1)
            hy = 1.0 / (cur_ny + 1)

        return levels

    def _v_cycle(self, levels: list[dict], level: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Recursive V-cycle."""
        A = levels[level]["A"]

        # Coarsest level: direct solve
        if level == len(levels) - 1 or levels[level]["R"] is None:
            return spsolve(A, b)

        # Pre-smoothing
        x = _weighted_jacobi_smooth(A, b, x, self._n_pre)

        # Compute residual and restrict
        r = b - A @ x
        R = levels[level]["R"]
        r_coarse = R @ r

        # Recurse on coarse grid
        e_coarse = np.zeros(r_coarse.shape[0])
        e_coarse = self._v_cycle(levels, level + 1, e_coarse, r_coarse)

        # Prolongate and correct
        P = levels[level]["P"]
        x = x + P @ e_coarse

        # Post-smoothing
        x = _weighted_jacobi_smooth(A, b, x, self._n_post)

        return x
