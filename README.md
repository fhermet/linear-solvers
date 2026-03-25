# Iterative Linear Solvers — 2D Poisson Equation

Interactive Streamlit app to compare iterative linear solvers on the 2D Poisson equation with finite differences. Visualize convergence, solution fields, and scalability.

## Solvers

| Solver | Type | Key |
|---|---|---|
| Jacobi | Stationary | `jacobi` |
| Gauss-Seidel | Stationary | `gauss-seidel` |
| SOR | Stationary | `sor` |
| Conjugate Gradient | Krylov | `conjugate-gradient` |
| GMRES | Krylov | `gmres` |
| Multigrid (V-cycle) | Multigrid | `multigrid` |

## Test problems

| Problem | Exact solution | BC |
|---|---|---|
| sin-sin | sin(πx)·sin(πy) | Homogeneous Dirichlet |
| polynomial | x²y²(1-x)²(1-y)² | Homogeneous Dirichlet |
| two-modes | sin(πx)sin(πy) + 0.5·sin(2πx)sin(2πy) | Homogeneous Dirichlet |
| exponential | exp(xy) | Non-homogeneous Dirichlet |

## Getting started

```bash
pip install -r requirements.txt
streamlit run Linear_Solvers.py
```

## Pages

| Page | Description |
|---|---|
| Linear Solvers | Convergence comparison: residual vs iteration + summary table |
| Solution Field | 2D heatmaps: numerical solution, exact solution, error field |
| SOR Omega Study | Effect of relaxation parameter ω on SOR convergence |
| Mesh Size Study | Iterations & wall time vs grid size (shows multigrid O(1) scaling) |

## Usage as a library

```python
from poisson2d.test_problems import make_config
from poisson2d.solvers import get_solver
from poisson2d.solver_loop import run_solver
from poisson2d.results import compute_errors

config = make_config("sin-sin", nx=50)
solver = get_solver("conjugate-gradient")
result = run_solver(config, solver)
errors = compute_errors(result)
print(f"L2 error: {errors['L2']:.2e}, iterations: {result.history.n_iterations}")
```
