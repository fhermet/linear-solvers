"""Streamlit page: effect of mesh size on solver convergence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from poisson2d.solvers import get_solver
from poisson2d.solvers.sor import optimal_omega
from poisson2d.solver_loop import run_solver
from poisson2d.test_problems import make_config
from poisson2d.results import compute_errors, estimate_order
from ui_common import (
    COLORS,
    MARKERS,
    THESIS_LAYOUT,
    _LEGEND_COMMON,
    problem_selector,
    solver_selector_multi,
    thesis_axis,
)

st.set_page_config(page_title="Mesh Size Study", layout="wide")
st.title("Mesh Size Study")

st.markdown(
    "Compare how different solvers scale with mesh refinement. "
    "Multigrid should show O(1) iteration count regardless of mesh size."
)

with st.sidebar:
    st.header("Configuration")
    problem_name = problem_selector("mesh")
    grid_sizes_str = st.text_input(
        "Grid sizes (space-separated)",
        "15 31 63 127",
        key="mesh_sizes",
    )
    max_iter = st.slider("Max iterations", 1000, 50000, 20000, step=1000, key="mesh_maxiter")

try:
    grid_sizes = sorted(int(x) for x in grid_sizes_str.split())
except ValueError:
    st.error("Invalid grid sizes. Enter space-separated integers.")
    st.stop()

# Use odd sizes for multigrid compatibility (2^k - 1)
st.caption(f"Grid sizes: {grid_sizes}. Use 2ᵏ−1 values (15, 31, 63, 127, 255) for multigrid compatibility.")

selected = solver_selector_multi("mesh")

if not selected:
    st.info("Select at least one solver.")
    st.stop()


@st.cache_data(show_spinner=False)
def cached_mesh_study(problem_name, grid_sizes_tuple, max_iter, solver_name, omega):
    rows = []
    for n in grid_sizes_tuple:
        config = make_config(problem_name, nx=n, tol=1e-10, max_iter=max_iter)
        kw = {"omega": omega or optimal_omega(n)} if solver_name == "sor" else {}
        solver = get_solver(solver_name, **kw)
        result = run_solver(config, solver)
        errors = compute_errors(result)
        rows.append({
            "n": n,
            "h": 1.0 / (n + 1),
            "iterations": result.history.n_iterations,
            "wall_time": result.wall_time,
            "L2": errors["L2"],
            "Linf": errors["Linf"],
            "converged": result.history.residuals[-1] < 1e-10 if result.history.residuals else False,
        })
    return rows


with st.spinner("Running mesh size study..."):
    all_data = {}
    for solver_name, kwargs in selected:
        omega = kwargs.get("omega")
        data = cached_mesh_study(problem_name, tuple(grid_sizes), max_iter, solver_name, omega)
        label = get_solver(solver_name, **({"omega": omega} if omega else {})).name
        all_data[label] = data

# --- Plot 1: Iterations vs grid size ---
fig1 = go.Figure()
for i, (label, data) in enumerate(all_data.items()):
    fig1.add_trace(go.Scatter(
        x=[d["n"] for d in data],
        y=[d["iterations"] for d in data],
        mode="lines+markers",
        line=dict(color=COLORS[i % len(COLORS)], width=2),
        marker=dict(symbol=MARKERS[i % len(MARKERS)], size=8),
        name=label,
    ))

fig1.update_xaxes(thesis_axis(title_text="Grid size n", type="log", exponentformat="power"))
fig1.update_yaxes(thesis_axis(title_text="Iterations to converge", type="log", exponentformat="power"))
fig1.update_layout(
    **THESIS_LAYOUT,
    title=dict(
        text="Iterations vs grid size",
        font=dict(family="STIX Two Text, serif", size=17),
        x=0.0, xanchor="left",
    ),
    height=500, width=900,
    legend=dict(**_LEGEND_COMMON),
)
st.plotly_chart(fig1, use_container_width=True)

# --- Plot 2: Wall time vs grid size ---
fig2 = go.Figure()
for i, (label, data) in enumerate(all_data.items()):
    fig2.add_trace(go.Scatter(
        x=[d["n"] for d in data],
        y=[d["wall_time"] for d in data],
        mode="lines+markers",
        line=dict(color=COLORS[i % len(COLORS)], width=2),
        marker=dict(symbol=MARKERS[i % len(MARKERS)], size=8),
        name=label,
    ))

fig2.update_xaxes(thesis_axis(title_text="Grid size n", type="log", exponentformat="power"))
fig2.update_yaxes(thesis_axis(title_text="Wall time (s)", type="log", exponentformat="power"))
fig2.update_layout(
    **THESIS_LAYOUT,
    title=dict(
        text="Wall time vs grid size",
        font=dict(family="STIX Two Text, serif", size=17),
        x=0.0, xanchor="left",
    ),
    height=500, width=900,
    legend=dict(**_LEGEND_COMMON),
)
st.plotly_chart(fig2, use_container_width=True)

# --- Plot 3: L2 error vs h (convergence order) ---
fig3 = go.Figure()
order_rows = []
for i, (label, data) in enumerate(all_data.items()):
    h_vals = np.array([d["h"] for d in data])
    l2_vals = np.array([d["L2"] for d in data])
    order = estimate_order(h_vals, l2_vals)

    fig3.add_trace(go.Scatter(
        x=h_vals, y=l2_vals,
        mode="lines+markers",
        line=dict(color=COLORS[i % len(COLORS)], width=2),
        marker=dict(symbol=MARKERS[i % len(MARKERS)], size=8),
        name=f"{label} (p={order:.2f})",
    ))
    order_rows.append({"Solver": label, "Order": f"{order:.2f}"})

# Reference slope O(h^2)
if all_data:
    first_data = next(iter(all_data.values()))
    h_ref = np.array([first_data[0]["h"], first_data[-1]["h"]])
    e_ref = first_data[0]["L2"] * (h_ref / h_ref[0]) ** 2
    fig3.add_trace(go.Scatter(
        x=h_ref, y=e_ref, mode="lines",
        line=dict(color="grey", width=1, dash="dash"),
        name="O(h²)",
    ))

fig3.update_xaxes(thesis_axis(title_text="h", type="log", exponentformat="power"))
fig3.update_yaxes(thesis_axis(title_text="L₂ error", type="log", exponentformat="power"))
fig3.update_layout(
    **THESIS_LAYOUT,
    title=dict(
        text=f"Spatial convergence — {problem_name}",
        font=dict(family="STIX Two Text, serif", size=17),
        x=0.0, xanchor="left",
    ),
    height=500, width=900,
    legend=dict(**_LEGEND_COMMON),
)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("Convergence orders")
st.dataframe(pd.DataFrame(order_rows), hide_index=True)
