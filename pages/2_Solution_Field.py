"""Streamlit page: 2D solution field visualization."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from poisson2d.solvers import get_solver
from poisson2d.solver_loop import run_solver
from poisson2d.test_problems import make_config
from poisson2d.results import compute_errors
from ui_common import (
    THESIS_LAYOUT,
    _LEGEND_COMMON,
    mesh_selector,
    problem_selector,
    solver_selector_single,
    thesis_axis,
)

st.set_page_config(page_title="Solution Field", layout="wide")
st.title("Solution Field")

st.markdown(
    "Visualize the computed solution, exact solution, and error field as 2D heatmaps."
)

with st.sidebar:
    st.header("Configuration")
    problem_name = problem_selector("field")
    n = mesh_selector("field")

solver_name, kwargs = solver_selector_single("field")


@st.cache_data(show_spinner=False)
def cached_solve_field(problem_name, n, solver_name, omega):
    config = make_config(problem_name, nx=n, tol=1e-10, max_iter=20000)
    kw = {"omega": omega} if omega else {}
    solver = get_solver(solver_name, **kw)
    result = run_solver(config, solver)
    errors = compute_errors(result)
    return (
        result.x_grid.tolist(),
        result.y_grid.tolist(),
        result.solution.tolist(),
        result.exact.tolist(),
        result.solver_name,
        result.history.n_iterations,
        result.wall_time,
        errors,
    )


omega = kwargs.get("omega")

with st.spinner("Solving..."):
    x_grid, y_grid, solution, exact, display_name, n_iter, wt, errors = cached_solve_field(
        problem_name, n, solver_name, omega,
    )

solution = np.array(solution)
exact = np.array(exact)
error = np.abs(solution - exact)

st.write(f"**{display_name}** — {n_iter} iterations — {wt:.4f}s — L2 error: {errors['L2']:.2e}")

# 3 heatmaps side by side
fig = make_subplots(
    rows=1, cols=3,
    subplot_titles=["Numerical solution", "Exact solution", "Absolute error"],
    horizontal_spacing=0.08,
)

# Shared colorscale for solution
vmin = min(solution.min(), exact.min())
vmax = max(solution.max(), exact.max())

for j, (data, title) in enumerate([
    (solution, "Numerical"),
    (exact, "Exact"),
    (error, "Error"),
], 1):
    if j <= 2:
        zmin, zmax = vmin, vmax
        colorscale = "Viridis"
    else:
        zmin, zmax = 0, error.max()
        colorscale = "Hot"

    fig.add_trace(go.Heatmap(
        z=data, x=np.array(x_grid)[0, :], y=np.array(y_grid)[:, 0],
        zmin=zmin, zmax=zmax,
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(len=0.8),
    ), row=1, col=j)

    fig.update_xaxes(thesis_axis(title_text="x"), row=1, col=j)
    fig.update_yaxes(thesis_axis(title_text="y", scaleanchor=f"x{j}", scaleratio=1), row=1, col=j)

fig.update_layout(
    **THESIS_LAYOUT,
    title=dict(
        text=f"{display_name} — {problem_name} — {n}×{n}",
        font=dict(family="STIX Two Text, serif", size=17),
        x=0.0, xanchor="left",
    ),
    height=450, width=1200,
)
fig.update_annotations(font=dict(family="STIX Two Text, serif", size=15), yshift=15)
st.plotly_chart(fig, use_container_width=True)
