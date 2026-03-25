#!/usr/bin/env python3
"""Main Streamlit page: compare iterative solvers on 2D Poisson equation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from poisson2d.results import compute_errors
from poisson2d.solvers import get_solver
from poisson2d.solver_loop import run_solver
from poisson2d.test_problems import make_config
from ui_common import (
    COLORS,
    MARKERS,
    SOLVER_LABELS,
    THESIS_LAYOUT,
    _LEGEND_COMMON,
    mesh_selector,
    problem_selector,
    solver_selector_multi,
    thesis_axis,
)

st.set_page_config(page_title="Linear Solvers", layout="wide")
st.title("Iterative Linear Solvers — 2D Poisson Equation")

st.markdown(
    "This app compares iterative methods for solving a large sparse linear system $Ax = b$. "
    "The system comes from discretizing the 2D Poisson equation $-\\nabla^2 u = f$ on a "
    "uniform grid using the 5-point finite difference stencil. This is the typical linear "
    "system that arises in CFD solvers (pressure correction, diffusion, etc.).\n\n"
    "Each solver starts from $x_0 = 0$ and iterates until the relative residual "
    "$\\|r_k\\| / \\|r_0\\|$ drops below the tolerance. The plot shows how fast each method "
    "converges — fewer iterations = faster solver.\n\n"
    "**Test problems** use the *method of manufactured solutions*: we pick a known exact "
    "solution $u(x,y)$, compute the corresponding source term $f = -\\nabla^2 u$, and "
    "check that the solver recovers $u$. This lets us measure the error precisely."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")
    problem_name = problem_selector("main")
    n = mesh_selector("main")
    with st.expander("Advanced parameters"):
        tol = st.select_slider(
            "Tolerance",
            options=[1e-6, 1e-8, 1e-10, 1e-12],
            value=1e-10,
            format_func=lambda x: f"{x:.0e}",
            key="main_tol",
        )
        max_iter = st.slider("Max iterations", 100, 50000, 10000, step=100, key="main_maxiter")

# ---------------------------------------------------------------------------
# Solver selection
# ---------------------------------------------------------------------------

selected = solver_selector_multi("main")

if not selected:
    st.info("Select at least one solver.")
    st.stop()

# ---------------------------------------------------------------------------
# Run solvers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def cached_solve(problem_name: str, n: int, tol: float, max_iter: int, solver_name: str, omega: float | None):
    config = make_config(problem_name, nx=n, tol=tol, max_iter=max_iter)
    kwargs = {"omega": omega} if omega else {}
    solver = get_solver(solver_name, **kwargs)
    result = run_solver(config, solver)
    errors = compute_errors(result)
    return (
        result.history.residuals,
        result.history.n_iterations,
        result.wall_time,
        result.solver_name,
        errors,
    )


with st.spinner("Running solvers..."):
    rows = []
    fig = go.Figure()

    for i, (solver_name, kwargs) in enumerate(selected):
        omega = kwargs.get("omega")
        residuals, n_iter, wt, display_name, errors = cached_solve(
            problem_name, n, tol, max_iter, solver_name, omega,
        )

        color = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]

        fig.add_trace(go.Scatter(
            x=list(range(len(residuals))),
            y=residuals,
            mode="lines",
            line=dict(color=color, width=2),
            name=display_name,
        ))

        rows.append({
            "Solver": display_name,
            "Iterations": n_iter,
            "Wall time (s)": f"{wt:.4f}",
            "L2 error": f"{errors['L2']:.2e}",
            "L∞ error": f"{errors['Linf']:.2e}",
            "Converged": "Yes" if (residuals and residuals[-1] < tol) else "No",
        })

    fig.update_xaxes(thesis_axis(title_text="Iteration"))
    fig.update_yaxes(thesis_axis(title_text="Relative residual ‖r‖/‖r₀‖", type="log", exponentformat="power"))
    fig.update_layout(
        **THESIS_LAYOUT,
        title=dict(
            text=f"Convergence — {problem_name} — {n}×{n} grid",
            font=dict(family="STIX Two Text, serif", size=17),
            x=0.0, xanchor="left",
        ),
        height=550, width=1000,
        legend=dict(**_LEGEND_COMMON),
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Summary")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
