"""Conjugate Gradient solver (hand-rolled for per-iteration residual tracking)."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix

from .base import ConvergenceHistory, IterativeSolver


class ConjugateGradient(IterativeSolver):
    """Standard Conjugate Gradient for SPD systems."""

    @property
    def name(self) -> str:
        return "Conjugate Gradient"

    @property
    def solver_type(self) -> str:
        return "krylov"

    def solve(
        self,
        A: spmatrix,
        b: np.ndarray,
        x0: np.ndarray,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, ConvergenceHistory]:
        x = x0.copy()
        r = b - A @ x
        r0_norm = np.linalg.norm(r)
        history = ConvergenceHistory()

        if r0_norm == 0.0:
            return x, history

        p = r.copy()
        rs_old = r @ r

        for _ in range(max_iter):
            rel = np.sqrt(rs_old) / r0_norm
            history.residuals.append(rel)
            if rel < tol:
                break

            Ap = A @ p
            alpha = rs_old / (p @ Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = r @ r
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return x, history
