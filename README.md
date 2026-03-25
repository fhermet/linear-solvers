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

## Theoretical documentation

Detailed mathematical documentation is in the [`docs/`](docs/) folder:

1. [The 2D Poisson equation](docs/01_poisson_equation.md)
2. [Stationary iterative methods](docs/02_stationary_methods.md)
3. [Krylov subspace methods](docs/03_krylov_methods.md)
4. [Multigrid methods](docs/04_multigrid.md)
5. [Test cases](docs/05_test_cases.md)
6. [Bibliography](docs/bibliography.md)

## References

1. Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd Edition, SIAM, 2003.
2. W. L. Briggs, V. E. Henson, S. F. McCormick, *A Multigrid Tutorial*, 2nd Edition, SIAM, 2000.
3. L. N. Trefethen, D. Bau, *Numerical Linear Algebra*, SIAM, 1997.
4. R. J. LeVeque, *Finite Difference Methods for ODEs and PDEs*, SIAM, 2007.
