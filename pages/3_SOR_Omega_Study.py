"""Streamlit page: SOR omega parameter study."""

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
from ui_common import (
    COLORS,
    THESIS_LAYOUT,
    _LEGEND_COMMON,
    mesh_selector,
    problem_selector,
    thesis_axis,
)

st.set_page_config(page_title="SOR Omega Study", layout="wide")
st.title("SOR Relaxation Parameter Study")

st.markdown(
    "Explore how the SOR relaxation parameter $\\omega$ affects convergence speed. "
    "The optimal value for the 2D Poisson problem on a unit square is "
    "$\\omega_{opt} = 2 / (1 + \\sin(\\pi h))$ where $h = 1/(n+1)$."
)

with st.sidebar:
    st.header("Configuration")
    problem_name = problem_selector("sor")
    n = mesh_selector("sor")
    max_iter = st.slider("Max iterations", 500, 20000, 5000, step=500, key="sor_maxiter")

omega_opt = optimal_omega(n)
st.info(f"Theoretical optimal ω = {omega_opt:.4f} for n={n}")

col1, col2, col3 = st.columns(3)
with col1:
    omega_min = st.number_input("ω min", 1.0, 1.98, 1.0, step=0.05, key="sor_omin")
with col2:
    omega_max = st.number_input("ω max", 1.01, 1.99, 1.98, step=0.05, key="sor_omax")
with col3:
    n_omega = st.slider("Number of ω values", 5, 30, 15, key="sor_nomega")

omega_values = np.linspace(omega_min, omega_max, n_omega)


@st.cache_data(show_spinner=False)
def cached_sor_study(problem_name, n, max_iter, omega_values_tuple):
    results = []
    for omega in omega_values_tuple:
        config = make_config(problem_name, nx=n, tol=1e-10, max_iter=max_iter, omega=omega)
        solver = get_solver("sor", omega=omega)
        result = run_solver(config, solver)
        results.append({
            "omega": omega,
            "iterations": result.history.n_iterations,
            "wall_time": result.wall_time,
            "residuals": result.history.residuals,
            "converged": result.history.residuals[-1] < 1e-10 if result.history.residuals else False,
        })
    return results


with st.spinner("Running SOR omega study..."):
    study = cached_sor_study(problem_name, n, max_iter, tuple(omega_values))

# --- Plot 1: Iterations vs omega ---
fig1 = go.Figure()

omegas = [r["omega"] for r in study]
iters = [r["iterations"] for r in study]
colors_pts = ["#d62728" if not r["converged"] else "#1f77b4" for r in study]

fig1.add_trace(go.Scatter(
    x=omegas, y=iters, mode="lines+markers",
    line=dict(color="#1f77b4", width=2),
    marker=dict(color=colors_pts, size=8),
    name="Iterations",
))

fig1.add_vline(x=omega_opt, line=dict(color="red", width=1.5, dash="dash"),
               annotation_text=f"ω_opt = {omega_opt:.3f}", annotation_position="top right")

fig1.update_xaxes(thesis_axis(title_text="ω"))
fig1.update_yaxes(thesis_axis(title_text="Iterations to converge"))
fig1.update_layout(
    **THESIS_LAYOUT,
    title=dict(
        text=f"SOR convergence vs ω — {problem_name} — {n}×{n}",
        font=dict(family="STIX Two Text, serif", size=17),
        x=0.0, xanchor="left",
    ),
    height=450, width=900,
    showlegend=False,
)
st.plotly_chart(fig1, use_container_width=True)

# --- Plot 2: Residual curves for selected omega values ---
st.markdown("#### Convergence curves for selected ω values")

# Pick a subset of omega values to show
show_indices = np.linspace(0, len(study) - 1, min(6, len(study)), dtype=int)

fig2 = go.Figure()
for idx, si in enumerate(show_indices):
    r = study[si]
    fig2.add_trace(go.Scatter(
        x=list(range(len(r["residuals"]))),
        y=r["residuals"],
        mode="lines",
        line=dict(color=COLORS[idx % len(COLORS)], width=2),
        name=f"ω = {r['omega']:.2f}",
    ))

fig2.update_xaxes(thesis_axis(title_text="Iteration"))
fig2.update_yaxes(thesis_axis(title_text="Relative residual", type="log", exponentformat="power"))
fig2.update_layout(
    **THESIS_LAYOUT,
    height=450, width=900,
    legend=dict(**_LEGEND_COMMON),
)
st.plotly_chart(fig2, use_container_width=True)
