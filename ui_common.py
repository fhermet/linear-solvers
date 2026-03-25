"""Shared UI constants, styles, and solver selector widgets for Streamlit pages."""

from __future__ import annotations

import streamlit as st

from poisson2d.solvers import available_solvers
from poisson2d.solvers.sor import optimal_omega

# ---------------------------------------------------------------------------
# Plotly thesis style (same as Euler 1D app)
# ---------------------------------------------------------------------------

COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]
MARKERS = [
    "circle", "square", "diamond", "triangle-up",
    "triangle-down", "cross", "x", "star",
]

_AXIS_COMMON = dict(
    showline=True,
    linewidth=1,
    linecolor="black",
    mirror=True,
    ticks="inside",
    tickwidth=1,
    ticklen=5,
    showgrid=True,
    gridcolor="#cccccc",
    gridwidth=0.5,
    tickfont=dict(family="STIX Two Text, serif", size=13),
    title=dict(font=dict(family="STIX Two Text, serif", size=15)),
)

THESIS_LAYOUT = dict(
    font=dict(family="STIX Two Text, serif", size=13),
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=60, r=20, t=80, b=60),
)

_LEGEND_COMMON = dict(
    font=dict(family="STIX Two Text, serif", size=12),
    bgcolor="rgba(255,255,255,0.95)",
    bordercolor="#cccccc",
    borderwidth=1,
)


def thesis_axis(**overrides):
    """Return axis dict merged with thesis defaults."""
    ax = dict(_AXIS_COMMON)
    if "title_text" in overrides:
        text = overrides.pop("title_text")
        ax["title"] = dict(text=text, font=dict(family="STIX Two Text, serif", size=15))
    ax.update(overrides)
    return ax


# ---------------------------------------------------------------------------
# Solver labels
# ---------------------------------------------------------------------------

SOLVER_LABELS = {
    "jacobi": "Jacobi",
    "gauss-seidel": "Gauss-Seidel",
    "sor": "SOR",
    "conjugate-gradient": "Conjugate Gradient",
    "gmres": "GMRES",
    "multigrid": "Multigrid (V-cycle)",
}

PROBLEM_LABELS = {
    "sin-sin": "sin(πx)·sin(πy)",
    "polynomial": "Polynomial",
    "two-modes": "Two modes",
    "exponential": "Exponential (non-homogeneous BC)",
}


# ---------------------------------------------------------------------------
# Selector widgets
# ---------------------------------------------------------------------------

def solver_selector_multi(key_prefix: str) -> list[tuple[str, dict]]:
    """Multi-solver selector with checkboxes + SOR omega slider.

    Returns list of (solver_name, kwargs_dict).
    """
    all_names = available_solvers()
    defaults = ["jacobi", "gauss-seidel", "conjugate-gradient", "multigrid"]

    selected = st.multiselect(
        "Solvers",
        all_names,
        default=[n for n in defaults if n in all_names],
        format_func=lambda x: SOLVER_LABELS.get(x, x),
        key=f"{key_prefix}_solvers",
    )

    omega = None
    if "sor" in selected:
        omega = st.slider(
            "SOR relaxation (ω)",
            1.0, 1.99, 1.5, step=0.01,
            key=f"{key_prefix}_omega",
        )

    result = []
    for name in selected:
        kwargs = {"omega": omega} if name == "sor" and omega else {}
        result.append((name, kwargs))

    return result


def solver_selector_single(key_prefix: str) -> tuple[str, dict]:
    """Single-solver selector.

    Returns (solver_name, kwargs_dict).
    """
    all_names = available_solvers()
    col1, col2 = st.columns(2)
    with col1:
        name = st.selectbox(
            "Solver",
            all_names,
            index=3,  # conjugate-gradient
            format_func=lambda x: SOLVER_LABELS.get(x, x),
            key=f"{key_prefix}_solver",
        )
    kwargs = {}
    if name == "sor":
        with col2:
            omega = st.slider(
                "SOR relaxation (ω)",
                1.0, 1.99, 1.5, step=0.01,
                key=f"{key_prefix}_omega",
            )
            kwargs["omega"] = omega

    return name, kwargs


def problem_selector(key_prefix: str) -> str:
    """Problem selector dropdown. Returns problem key."""
    return st.selectbox(
        "Test problem",
        list(PROBLEM_LABELS.keys()),
        format_func=lambda x: PROBLEM_LABELS[x],
        key=f"{key_prefix}_problem",
    )


def mesh_selector(key_prefix: str) -> int:
    """Grid size slider. Returns n (nx = ny = n)."""
    return st.slider(
        "Grid size (n×n interior points)",
        10, 200, 50, step=5,
        key=f"{key_prefix}_mesh",
    )
