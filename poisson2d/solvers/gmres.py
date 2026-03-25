"""GMRES solver (scipy wrapper with residual callback)."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix
from scipy.sparse.linalg import gmres

from .base import ConvergenceHistory, IterativeSolver


class GMRES_Solver(IterativeSolver):
    """Restarted GMRES via scipy with per-iteration residual tracking."""

    def __init__(self, restart: int = 50):
        self._restart = restart

    @property
    def name(self) -> str:
        return "GMRES"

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
        history = ConvergenceHistory()
        r0_norm = np.linalg.norm(b - A @ x0)

        if r0_norm == 0.0:
            return x0.copy(), history

        def callback(r_norm):
            history.residuals.append(r_norm / r0_norm)

        try:
            x, info = gmres(
                A, b, x0=x0,
                rtol=tol,
                maxiter=max_iter,
                restart=min(self._restart, A.shape[0]),
                callback=callback,
                callback_type="pr_norm",
            )
        except TypeError:
            # Older scipy versions use 'tol' instead of 'rtol'
            x, info = gmres(
                A, b, x0=x0,
                tol=tol,
                maxiter=max_iter,
                restart=min(self._restart, A.shape[0]),
                callback=callback,
                callback_type="pr_norm",
            )

        # Ensure we have at least one residual entry
        if not history.residuals:
            final_r = np.linalg.norm(b - A @ x) / r0_norm
            history.residuals.append(final_r)

        return x, history
