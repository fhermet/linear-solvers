"""Sparse matrix assembly for the 2D Poisson equation with 5-point stencil."""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags, csr_matrix, kron, eye

from .config import MeshConfig2D, PoissonProblem


def assemble_laplacian(mesh: MeshConfig2D) -> csr_matrix:
    """Build the (nx*ny) x (nx*ny) sparse Laplacian matrix.

    Uses the standard 5-point stencil:
        -u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1} + 4*u_{i,j}
    divided by h^2 (assuming dx == dy == h).

    Lexicographic ordering: point (i, j) -> index j * nx + i.
    """
    nx, ny = mesh.nx, mesh.ny
    hx, hy = mesh.dx, mesh.dy

    # 1D Laplacian in x-direction (nx x nx)
    diag_x = np.full(nx, 2.0 / (hx * hx))
    off_x = np.full(nx - 1, -1.0 / (hx * hx))
    Tx = diags([off_x, diag_x, off_x], [-1, 0, 1], shape=(nx, nx), format="csr")

    # 1D Laplacian in y-direction (ny x ny)
    diag_y = np.full(ny, 2.0 / (hy * hy))
    off_y = np.full(ny - 1, -1.0 / (hy * hy))
    Ty = diags([off_y, diag_y, off_y], [-1, 0, 1], shape=(ny, ny), format="csr")

    # 2D Laplacian via Kronecker product: A = Iy ⊗ Tx + Ty ⊗ Ix
    Ix = eye(nx, format="csr")
    Iy = eye(ny, format="csr")
    A = kron(Iy, Tx, format="csr") + kron(Ty, Ix, format="csr")
    return A


def build_grid(mesh: MeshConfig2D) -> tuple[np.ndarray, np.ndarray]:
    """Build 2D meshgrid of interior points.

    Returns (X, Y) arrays of shape (ny, nx).
    """
    x = np.linspace(mesh.x_min, mesh.x_max, mesh.nx + 2)[1:-1]
    y = np.linspace(mesh.y_min, mesh.y_max, mesh.ny + 2)[1:-1]
    return np.meshgrid(x, y)


def assemble_rhs(mesh: MeshConfig2D, problem: PoissonProblem) -> np.ndarray:
    """Build the RHS vector incorporating source term and Dirichlet BC.

    Returns a flat vector of length nx*ny.
    """
    nx, ny = mesh.nx, mesh.ny
    hx, hy = mesh.dx, mesh.dy
    X, Y = build_grid(mesh)

    # Source term on interior points
    b = problem.rhs_fn(X, Y).ravel()

    # Fold boundary conditions into RHS
    x_all = np.linspace(mesh.x_min, mesh.x_max, nx + 2)
    y_all = np.linspace(mesh.y_min, mesh.y_max, ny + 2)

    bc = problem.bc_fn

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            # Left boundary (i == 0)
            if i == 0:
                b[idx] += bc(x_all[0], y_all[j + 1]) / (hx * hx)
            # Right boundary (i == nx-1)
            if i == nx - 1:
                b[idx] += bc(x_all[nx + 1], y_all[j + 1]) / (hx * hx)
            # Bottom boundary (j == 0)
            if j == 0:
                b[idx] += bc(x_all[i + 1], y_all[0]) / (hy * hy)
            # Top boundary (j == ny-1)
            if j == ny - 1:
                b[idx] += bc(x_all[i + 1], y_all[ny + 1]) / (hy * hy)

    return b


def solution_to_grid(x: np.ndarray, mesh: MeshConfig2D) -> np.ndarray:
    """Reshape flat solution vector to (ny, nx) 2D grid."""
    return x.reshape(mesh.ny, mesh.nx)
