"""Jacobi iterative solver."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix

from .base import ConvergenceHistory, IterativeSolver


class Jacobi(IterativeSolver):
    """Jacobi iteration: x_{k+1} = D^{-1} (b - (L+U) x_k)."""

    @property
    def name(self) -> str:
        return "Jacobi"

    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        d_inv = 1.0 / A.diagonal()
        x = x0.copy()
        history = ConvergenceHistory()

        r0_norm = np.linalg.norm(b - A @ x)
        if r0_norm == 0.0:
            return x, history

        for _ in range(max_iter):
            r = b - A @ x
            rel = np.linalg.norm(r) / r0_norm
            history.residuals.append(rel)
            if rel < tol:
                break
            x = x + d_inv * r

        return x, history
