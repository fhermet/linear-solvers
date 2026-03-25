# Chapter 4: Multigrid Methods

> **Prerequisites**: [Chapter 2 — Stationary Methods](02_stationary_methods.md) (Jacobi as a smoother, high/low frequency error), [Chapter 3 — Krylov Methods](03_krylov_methods.md) (CG convergence and condition number).

## Introduction

All methods seen so far share a fundamental limitation: their convergence degrades as the mesh is refined. Jacobi and Gauss-Seidel need $O(n^2)$ iterations, SOR and CG need $O(n)$ iterations. Is there a method that converges in $O(1)$ iterations regardless of $n$?

The answer is **yes** — and that method is multigrid. The core insight is elegant: Jacobi is bad at reducing smooth errors but excellent at reducing oscillatory errors. If we could somehow turn smooth errors into oscillatory ones, Jacobi would make short work of them. Multigrid achieves this by operating on a **hierarchy of grids**: smooth errors on a fine grid become oscillatory when projected onto a coarser grid.

This chapter explains the multigrid V-cycle as implemented in `poisson2d/solvers/multigrid.py`.

---

## §4.1 Why standard methods are slow

### Fourier analysis of Jacobi

Consider the error $e^{(k)} = x^{(k)} - x^*$ after $k$ Jacobi iterations. We can decompose it into Fourier modes on the grid:

$$e^{(k)}_{i,j} = \sum_{p,q=1}^{n} c_{p,q}^{(k)} \sin(p\pi x_i) \sin(q\pi y_j)$$

Each mode has a **frequency** characterized by $(p, q)$. After one Jacobi iteration, the amplitude of mode $(p, q)$ is multiplied by:

$$\mu_{p,q} = 1 - \frac{\lambda_{p,q}}{\lambda_{\max}/2} = 1 - \frac{\sin^2(p\pi h/2) + \sin^2(q\pi h/2)}{2}$$

| Mode type | Frequency | $\mu_{p,q}$ | Damping |
|---|---|---|---|
| High frequency | $p, q \approx n$ | $\mu \approx 0$ | Fast (killed in 1-2 iterations) |
| Low frequency | $p, q \approx 1$ | $\mu \approx 1 - O(h^2)$ | Very slow |

**Jacobi is an excellent smoother**: it rapidly eliminates oscillatory error components while leaving smooth components virtually untouched. This is the **smoothing property**.

---

## §4.2 The multigrid idea

### Two-grid correction

Observation: a smooth error on a fine grid with $n$ points looks oscillatory on a coarser grid with $n/2$ points. If we:

1. **Smooth** on the fine grid (remove oscillatory error)
2. **Restrict** the remaining (smooth) error to a coarser grid
3. **Solve** the error equation on the coarse grid
4. **Prolongate** (interpolate) the correction back to the fine grid
5. **Smooth** again on the fine grid

...then we've handled both high- and low-frequency errors!

### The error equation

After smoothing, the approximate solution $\tilde{x}$ has error $e = x^* - \tilde{x}$, which satisfies:

$$Ae = r \quad \text{where } r = b - A\tilde{x} \text{ is the residual}$$

We don't know $e$, but we know $r$. We can solve $A_c e_c = R \cdot r$ on a coarser grid (where $A_c$ is the coarse-grid Laplacian and $R$ is the restriction operator), then correct: $\tilde{x} \leftarrow \tilde{x} + P \cdot e_c$ where $P$ is the prolongation operator.

---

## §4.3 Multigrid components

### Grid hierarchy

Starting from the fine grid with $n$ interior points, we create progressively coarser grids by halving:

$$n \to \lfloor(n-1)/2\rfloor \to \ldots \to 3 \to 1$$

For clean coarsening, use $n = 2^k - 1$ (e.g., 15, 31, 63, 127, 255).

### Restriction (fine → coarse)

The **full-weighting** restriction operator averages fine-grid values to coarse-grid values. In 1D, for interior point $i$ on the coarse grid:

$$v_i^c = \frac{1}{4} v_{2i-1}^f + \frac{1}{2} v_{2i}^f + \frac{1}{4} v_{2i+1}^f$$

In 2D, the restriction is the tensor product of 1D restrictions: $R_{2D} = R_y \otimes R_x$.

### Prolongation (coarse → fine)

The **bilinear interpolation** operator maps coarse-grid values to the fine grid. In practice, $P = c \cdot R^T$ where $c$ is a scaling factor (4 in our implementation). This ensures that prolongation is the "adjoint" of restriction (up to scaling), which is important for the variational property of multigrid.

### Smoother

Any method that effectively damps high-frequency errors can serve as a smoother. Common choices:
- **Weighted Jacobi** with $\omega = 2/3$: used in the code. The weight $2/3$ is optimal for smoothing the 2D Laplacian — it minimizes the maximum amplification factor for the high-frequency modes.
- Gauss-Seidel (red-black): often more effective but harder to parallelize.

The code uses 2 pre-smoothing and 2 post-smoothing sweeps (configurable via `n_pre` and `n_post`).

### Coarse-grid solve

On the coarsest level, the system is small enough for a direct solve. The code uses `scipy.sparse.linalg.spsolve` when the grid has fewer than `min_size` points (default: 3).

---

## §4.4 The V-cycle

The **V-cycle** is the standard multigrid algorithm. Starting from the finest level:

```
Level 0 (fine):    smooth → restrict ↘
Level 1:                     smooth → restrict ↘
Level 2:                                smooth → restrict ↘
Level L (coarse):                                 exact solve
Level 2:                                smooth ← prolongate ↗
Level 1:                     smooth ← prolongate ↗
Level 0 (fine):    smooth ← prolongate ↗
```

The recursion has the shape of a "V" — hence the name.

### Algorithm (one V-cycle)

```
function V_CYCLE(level, x, b):
    if level == coarsest:
        return DIRECT_SOLVE(A[level], b)

    x ← SMOOTH(A[level], b, x, n_pre sweeps)     # Pre-smoothing
    r ← b - A[level] · x                           # Compute residual
    r_coarse ← R · r                                # Restrict residual
    e_coarse ← V_CYCLE(level+1, 0, r_coarse)       # Recurse
    x ← x + P · e_coarse                           # Prolongate and correct
    x ← SMOOTH(A[level], b, x, n_post sweeps)      # Post-smoothing
    return x
```

### Convergence

The convergence factor of the V-cycle is **bounded independently of $n$**:

$$\rho_{MG} \le C < 1$$

where $C$ is a constant depending on the number of smoothing steps and the problem, but **not on the grid size**. In practice, for the 2D Poisson equation with 2 pre + 2 post smoothing steps, $\rho_{MG} \approx 0.1$, meaning the residual is reduced by a factor of 10 at each V-cycle.

This gives an iteration count:

$$k = O\!\left(\ln\frac{1}{\epsilon}\right)$$

For $\epsilon = 10^{-10}$: about $k \approx 10$–$15$ V-cycles, **regardless of $n$**. This is exactly what we observe in the app.

### Work per V-cycle

Each level has $O(n_\ell^2)$ unknowns, and a smoothing sweep costs $O(n_\ell^2)$. The total work across all levels is:

$$W = O(n^2) + O\!\left(\frac{n^2}{4}\right) + O\!\left(\frac{n^2}{16}\right) + \ldots = O(n^2) \cdot \frac{1}{1 - 1/4} = O(n^2)$$

The geometric series converges: the coarse levels add only 33% overhead. Combined with $O(1)$ iterations, the **total work is $O(n^2)$** — linear in the number of unknowns.

---

## §4.5 Comparison of all methods

| Method | Iterations | Work per iteration | Total work |
|---|---|---|---|
| Jacobi | $O(n^2)$ | $O(n^2)$ | $O(n^4)$ |
| Gauss-Seidel | $O(n^2)$ | $O(n^2)$ | $O(n^4)$ |
| SOR (optimal) | $O(n)$ | $O(n^2)$ | $O(n^3)$ |
| CG | $O(n)$ | $O(n^2)$ | $O(n^3)$ |
| Multigrid | $O(1)$ | $O(n^2)$ | $O(n^2)$ |

Multigrid is the **optimal solver** for the Poisson equation: it solves the system in work proportional to the number of unknowns. No method can do better (you need at least $O(n^2)$ work to even read the data).

The "Mesh Size Study" page dramatically illustrates this: as $n$ increases, Jacobi/GS iteration counts explode, SOR/CG grow linearly, and multigrid stays flat at ~10–15 iterations.

---

## §4.6 Limitations and extensions

### Grid requirements

The current implementation requires:
- **Square grids**: $n_x = n_y$
- **$n = 2^k - 1$** for clean coarsening (15, 31, 63, 127, 255...)

Non-conforming sizes can still work (with rounding), but coarsening is less clean.

### Beyond geometric multigrid

The code implements **geometric multigrid**, which relies on knowing the grid structure. For unstructured meshes or complex geometries, **algebraic multigrid (AMG)** constructs the coarsening hierarchy from the matrix entries alone (no grid information needed). AMG is available in libraries like PyAMG and hypre.

### Multigrid as preconditioner

One of the most powerful combinations is **multigrid-preconditioned CG**: use one V-cycle as the preconditioner $M^{-1}$ in CG. This combines the $O(1)$ convergence of multigrid with the robustness and optimality guarantees of CG.
