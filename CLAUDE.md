# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Interactive comparison tool for **iterative linear solvers** applied to the 2D Poisson equation with finite differences. The app lets users visualize convergence behavior, solution fields, and scalability of 6 solvers via a Streamlit interface.

The discrete problem is:

    A x = b

where A is the sparse SPD matrix from the 5-point Laplacian stencil on a uniform grid, and b incorporates the source term and Dirichlet boundary conditions.

## Commands

```bash
# Launch the Streamlit app
streamlit run Linear_Solvers.py

# Quick CLI test: run all solvers on sin-sin problem
python3 -c "
from poisson2d.test_problems import make_config
from poisson2d.solvers import get_solver, available_solvers
from poisson2d.solver_loop import run_solver
from poisson2d.results import compute_errors

config = make_config('sin-sin', nx=63)
for name in available_solvers():
    solver = get_solver(name)
    result = run_solver(config, solver)
    errors = compute_errors(result)
    print(f'{solver.name:25s} | iters={result.history.n_iterations:6d} | L2={errors[\"L2\"]:.2e}')
"
```

## Code architecture

### Overview

The code follows the same separation as the Euler 1D solver app:

1. **Configuration** (`poisson2d/config.py`) : problem definition (mesh, solver params, boundary conditions)
2. **Assembly** (`poisson2d/assembly.py`) : sparse matrix construction (5-point Laplacian)
3. **Solvers** (`poisson2d/solvers/`) : iterative methods with convergence tracking
4. **Solver loop** (`poisson2d/solver_loop.py`) : assemble + solve entry point
5. **Post-processing** (`poisson2d/results.py`) : error norms, convergence orders
6. **Interface** (`Linear_Solvers.py`, `pages/`, `ui_common.py`) : Streamlit multi-page app

Data flow:

```
SimulationConfig --> run_solver(config, solver) --> SolverResult
                          |
                     1. assemble_laplacian(mesh) --> A (sparse CSR)
                     2. assemble_rhs(mesh, problem) --> b (with BC folded in)
                     3. solver.solve(A, b, x0, tol, max_iter) --> (x, history)
```

### Configuration dataclasses (`config.py`)

All dataclasses are **frozen** except `SimulationConfig` (mutable aggregate):

| Dataclass | Description |
|---|---|
| `MeshConfig2D` | Uniform grid on rectangular domain. `nx`, `ny` = interior points. `dx`, `dy` derived. |
| `SolverParams` | `max_iter`, `tol`, `omega` (SOR relaxation) |
| `PoissonProblem` | `rhs_fn(x,y)`, `exact_fn(x,y)`, `bc_fn(x,y)`, `label` |
| `SimulationConfig` | Aggregates mesh + solver_params + problem |

### Sparse matrix assembly (`assembly.py`)

The 2D Laplacian is built via Kronecker products: `A = Iy ⊗ Tx + Ty ⊗ Ix` where `Tx`, `Ty` are 1D tridiagonal Laplacians. Format: CSR (scipy.sparse).

Key functions:
- `assemble_laplacian(mesh)` → `csr_matrix` of size `(nx*ny, nx*ny)`
- `assemble_rhs(mesh, problem)` → flat vector with BC folded in
- `build_grid(mesh)` → `(X, Y)` meshgrid arrays of shape `(ny, nx)`
- `solution_to_grid(x, mesh)` → reshape flat vector to `(ny, nx)`

**Grid ordering**: lexicographic — point `(i, j)` maps to index `j * nx + i`.

### Solver base class and registry (`solvers/`)

All solvers inherit from `IterativeSolver` (ABC) which defines:

| Method/Property | Description |
|---|---|
| `name` | Display name (abstract) |
| `solver_type` | `'stationary'`, `'krylov'`, or `'multigrid'` |
| `solve(A, b, x0, tol, max_iter)` | Abstract. Returns `(solution, ConvergenceHistory)` |

`ConvergenceHistory` stores relative residuals `||r_k|| / ||r_0||` at each iteration.

Registry pattern: `get_solver(name, **kwargs)` returns a solver instance.

### Implemented solvers

| Solver | Key | Implementation | Notes |
|---|---|---|---|
| Jacobi | `jacobi` | Vectorized (sparse matvec + diagonal scaling) | Fast but slow convergence |
| Gauss-Seidel | `gauss-seidel` | Red-black ordering, vectorized NumPy on 2D grid | ~2x faster convergence than Jacobi |
| SOR | `sor` | Red-black, vectorized. `omega` parameter. | `optimal_omega(n)` computes theoretical optimum |
| Conjugate Gradient | `conjugate-gradient` | Hand-rolled CG for per-iteration tracking | Best Krylov for SPD |
| GMRES | `gmres` | scipy.sparse.linalg.gmres with residual callback | General Krylov |
| Multigrid | `multigrid` | Geometric V-cycle: weighted Jacobi smoother, full-weighting restriction, bilinear prolongation | O(1) iterations, O(N) work |

**Important**: Gauss-Seidel and SOR work on the 2D grid directly (not via sparse matrix rows) for performance. They assume `nx == ny` and a unit square domain. The boundary values are assumed to be folded into the RHS.

### Multigrid details

- **Smoother**: weighted Jacobi (ω = 2/3), 2 pre + 2 post sweeps
- **Restriction**: full-weighting (1D operator applied via Kronecker)
- **Prolongation**: transpose of restriction, scaled by 4
- **Coarse solve**: direct (`scipy.sparse.linalg.spsolve`) when grid < `min_size`
- **Grid requirement**: `nx` should be `2^k - 1` (15, 31, 63, 127, 255) for clean coarsening

### Test problems (`test_problems.py`)

| Problem | `label` | Exact solution | BC |
|---|---|---|---|
| sin-sin | `"sin-sin"` | sin(πx)sin(πy) | Homogeneous Dirichlet |
| polynomial | `"polynomial"` | x²y²(1-x)²(1-y)² | Homogeneous Dirichlet |
| two-modes | `"two-modes"` | sin(πx)sin(πy) + 0.5·sin(2πx)sin(2πy) | Homogeneous Dirichlet |
| exponential | `"exponential"` | exp(xy) | Non-homogeneous Dirichlet |

`make_config(problem_name, nx, ...)` is the convenience factory returning a `SimulationConfig`.

### Solver loop (`solver_loop.py`)

`run_solver(config, solver)` returns a `SolverResult`:
- `x_grid`, `y_grid`: meshgrid arrays `(ny, nx)`
- `solution`, `exact`: 2D arrays `(ny, nx)`
- `history`: `ConvergenceHistory` with residuals list
- `solver_name`, `config`, `wall_time`

### Post-processing (`results.py`)

- `compute_errors(result)` → `{"L1": ..., "L2": ..., "Linf": ...}` using discrete quadrature
- `estimate_order(h_values, errors)` → convergence order by log-log regression

### Streamlit app

| File | Page | Content |
|---|---|---|
| `Linear_Solvers.py` | Linear Solvers | Residual vs iteration (log scale), summary table |
| `pages/2_Solution_Field.py` | Solution Field | 3 heatmaps: numerical, exact, error |
| `pages/3_SOR_Omega_Study.py` | SOR Omega Study | Iterations vs ω, convergence curves, optimal ω |
| `pages/4_Mesh_Size_Study.py` | Mesh Size Study | Iterations/time/error vs grid size (log-log) |

`ui_common.py` exports Plotly thesis style (`THESIS_LAYOUT`, `thesis_axis`, `COLORS`, `MARKERS`) and selector widgets (`solver_selector_multi`, `solver_selector_single`, `problem_selector`, `mesh_selector`).

## Conventions

- **Language**: code and UI in English
- **Environment**: Python 3.12. Dependencies: numpy, scipy, pandas, plotly, streamlit.
- **Immutability**: frozen dataclasses for sub-configs, mutable only for `SimulationConfig`.
- **Grid ordering**: lexicographic (row-major), point (i,j) → index j*nx + i.
- **Residuals**: always relative (`||r_k|| / ||r_0||`).
- **Plotly style**: STIX Two Text serif font, thesis-quality plots (same as Euler 1D app).
