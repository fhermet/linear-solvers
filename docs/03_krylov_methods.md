# Chapter 3: Krylov Subspace Methods

> **Prerequisites**: [Chapter 1 — The 2D Poisson Equation](01_poisson_equation.md) (SPD matrix, eigenvalues, condition number), [Chapter 2 — Stationary Methods](02_stationary_methods.md) (understanding of iteration and convergence rate).

## Introduction

Stationary methods use a fixed iteration matrix $G$ — the update rule never changes. Krylov subspace methods are fundamentally different: they construct the **optimal approximation** at each step from a growing subspace of vectors. Instead of blindly repeating the same correction, they use the information gathered from previous iterations to find the best possible direction.

The key idea: after $k$ iterations, a Krylov method has explored the subspace

$$\mathcal{K}_k(A, r_0) = \text{span}\{r_0, Ar_0, A^2 r_0, \ldots, A^{k-1} r_0\}$$

where $r_0 = b - Ax_0$ is the initial residual. Each matrix-vector product $A \cdot v$ "probes" the matrix in a new direction. The method then finds the best approximation to $x$ within $x_0 + \mathcal{K}_k$.

This chapter covers two Krylov methods: Conjugate Gradient (for SPD systems) and GMRES (for general systems). Implementations are in `poisson2d/solvers/conjugate_gradient.py` and `gmres.py`.

---

## §3.1 Conjugate Gradient (CG)

### The idea

CG solves SPD systems by minimizing the quadratic form (the "A-energy"):

$$\phi(x) = \frac{1}{2} x^T A x - b^T x$$

The minimum of $\phi$ is exactly the solution of $Ax = b$. CG generates a sequence of **A-conjugate** (or A-orthogonal) search directions $p_0, p_1, \ldots$ such that $p_i^T A p_j = 0$ for $i \neq j$. At each step, it performs an exact line search along $p_k$.

### Algorithm

Given $x_0$, set $r_0 = b - Ax_0$, $p_0 = r_0$.

For $k = 0, 1, 2, \ldots$:

$$\alpha_k = \frac{r_k^T r_k}{p_k^T A p_k} \qquad \text{(step size)}$$

$$x_{k+1} = x_k + \alpha_k p_k \qquad \text{(update solution)}$$

$$r_{k+1} = r_k - \alpha_k A p_k \qquad \text{(update residual)}$$

$$\beta_k = \frac{r_{k+1}^T r_{k+1}}{r_k^T r_k} \qquad \text{(conjugacy coefficient)}$$

$$p_{k+1} = r_{k+1} + \beta_k p_k \qquad \text{(new search direction)}$$

### Cost per iteration

| Operation | Cost |
|---|---|
| $Ap_k$ (sparse matvec) | $O(\text{nnz}) = O(5n^2)$ |
| 2 dot products ($r^Tr$, $p^TAp$) | $O(n^2)$ |
| 3 vector updates | $O(n^2)$ |
| **Total per iteration** | **$O(n^2)$** |

No matrix factorization, no triangular solves — just one sparse matvec and a few dot products per iteration.

### Convergence

CG converges in at most $n^2$ iterations (exact arithmetic), since the Krylov subspace eventually spans $\mathbb{R}^{n^2}$. In practice, convergence is much faster and depends on the **condition number** $\kappa(A)$:

$$\frac{\|e_k\|_A}{\|e_0\|_A} \le 2 \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^k$$

where $e_k = x_k - x^*$ is the error and $\|e\|_A = \sqrt{e^T A e}$ is the A-norm.

For the 2D Poisson Laplacian, $\kappa(A) = O(n^2)$, so:

$$\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{n}$$

giving an iteration count of $O(n)$ — the same as SOR with optimal $\omega$!

### Why CG appears to converge in very few iterations

In the app, you may observe CG converging in just 2-3 iterations on the sin-sin problem. This is **not a bug**. The sin-sin source term $f(x,y) = 2\pi^2 \sin(\pi x)\sin(\pi y)$ aligns with a single eigenvector of $A$. When the RHS has energy in only a few eigenmodes, CG converges in that many iterations (CG implicitly builds the optimal polynomial on the spectrum).

On the polynomial or exponential test problems, CG takes more iterations because the RHS has a broader spectral content.

### CG vs SOR

| Aspect | CG | SOR |
|---|---|---|
| Convergence | $O(n)$ | $O(n)$ with optimal $\omega$ |
| Parameter tuning | None (parameter-free) | Requires $\omega_{opt}$ (problem-dependent) |
| Work per iteration | 1 matvec + 5 vectors | 1 grid sweep |
| Memory | 4 extra vectors | 1 extra grid |
| Applicability | SPD only | Any diagonally dominant |

CG is generally preferred for SPD systems because it requires no parameter tuning.

---

## §3.2 GMRES

### Motivation

CG requires $A$ to be SPD. For non-symmetric or indefinite systems (common in CFD: convection-diffusion, Navier-Stokes), we need a more general method. GMRES (Generalized Minimal RESidual) solves this by minimizing the **residual norm** over the Krylov subspace:

$$x_k = \arg\min_{x \in x_0 + \mathcal{K}_k} \|b - Ax\|_2$$

### Algorithm (sketch)

GMRES builds an orthonormal basis $\{v_1, \ldots, v_k\}$ of $\mathcal{K}_k(A, r_0)$ via the **Arnoldi process** (modified Gram-Schmidt). At step $k$:

1. **Arnoldi step**: Compute $w = Av_k$, orthogonalize against $v_1, \ldots, v_k$ to get $v_{k+1}$. This produces an upper Hessenberg matrix $H_k$.
2. **Minimization**: Solve the small least-squares problem $\min_y \|r_0\|_2 e_1 - H_k y\|_2$ (size $k$).
3. **Solution**: $x_k = x_0 + V_k y_k$ where $V_k = [v_1, \ldots, v_k]$.

### Restarted GMRES

Full GMRES stores the entire Krylov basis — after $k$ iterations, it needs $k$ vectors of size $n^2$. For large problems, this becomes prohibitive. **Restarted GMRES(m)** restarts the algorithm every $m$ iterations, keeping memory bounded at $m$ vectors. The default restart in the code is $m = 50$.

### Implementation

The code uses `scipy.sparse.linalg.gmres` with a callback to capture the residual norm at each iteration. This is more robust than a hand-rolled implementation and handles edge cases (breakdown, convergence detection) correctly.

### When to use GMRES vs CG

| System | Best method |
|---|---|
| Symmetric positive definite | CG (cheaper per iteration, guaranteed convergence) |
| Symmetric indefinite | MINRES or GMRES |
| Non-symmetric | GMRES |
| General | GMRES (always works, but may be slower than specialized methods) |

For the Poisson problem, $A$ is SPD, so CG is theoretically optimal. GMRES is included for comparison and to illustrate a general-purpose Krylov solver.

---

## §3.3 Preconditioning (outlook)

The convergence of Krylov methods depends on $\kappa(A)$. **Preconditioning** transforms the system to reduce the condition number:

$$M^{-1}Ax = M^{-1}b$$

where $M$ is an easily invertible approximation to $A$. Good preconditioners for the Poisson equation include:
- Incomplete Cholesky (IC)
- Algebraic multigrid (AMG) — using multigrid as a preconditioner for CG
- SSOR (symmetric SOR)

Preconditioning is not implemented in the current code, but it would be the natural next step. In particular, multigrid-preconditioned CG combines the optimal convergence of multigrid with the robustness of CG.
