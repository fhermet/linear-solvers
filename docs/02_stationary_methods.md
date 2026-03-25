# Chapter 2: Stationary Iterative Methods

> **Prerequisites**: [Chapter 1 — The 2D Poisson Equation](01_poisson_equation.md) (linear system $Ax = b$, matrix properties, eigenvalues).

## Introduction

We now have a large sparse linear system $Ax = b$ with $A$ symmetric positive definite (SPD). For a $100 \times 100$ grid, $A$ is $10{,}000 \times 10{,}000$ — direct solvers (Gaussian elimination) would require $O(n^6)$ operations in 2D, which is prohibitive. Instead, we use **iterative methods**: starting from an initial guess $x^{(0)}$, we construct a sequence $x^{(1)}, x^{(2)}, \ldots$ that converges to the exact solution.

Stationary iterative methods have the general form:

$$x^{(k+1)} = G x^{(k)} + c$$

where $G$ is the **iteration matrix** (independent of $k$) and $c$ is a constant vector. The name "stationary" reflects that the update rule does not change between iterations. The convergence rate is governed by the **spectral radius** $\rho(G) = \max|\lambda_i(G)|$: convergence occurs if and only if $\rho(G) < 1$, and smaller $\rho(G)$ means faster convergence.

This chapter covers three classical stationary methods: Jacobi, Gauss-Seidel, and SOR. The implementations are in `poisson2d/solvers/`.

---

## §2.1 Jacobi method

### Splitting

Decompose $A = D + L + U$ where $D$ is the diagonal, $L$ is the strict lower triangle, and $U$ is the strict upper triangle. The Jacobi iteration solves only the diagonal part:

$$D x^{(k+1)} = b - (L + U) x^{(k)}$$

Component-wise:

$$x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j \neq i} a_{ij} x_j^{(k)} \right)$$

### Iteration matrix

$$G_J = -D^{-1}(L + U) = I - D^{-1}A$$

### Implementation

In the code (`jacobi.py`), Jacobi is implemented as:

```
x ← x + D⁻¹ · r    where r = b - Ax
```

This is equivalent but more efficient: we compute the residual $r$ via a single sparse matrix-vector product, then scale by the inverse diagonal. Fully vectorized with NumPy — no Python loops.

### Convergence for 2D Poisson

The spectral radius of the Jacobi iteration matrix for the 2D Poisson problem is:

$$\rho(G_J) = \cos(\pi h) \approx 1 - \frac{\pi^2 h^2}{2}$$

Since $h = 1/(n+1)$, we get $\rho(G_J) \approx 1 - \frac{\pi^2}{2n^2}$. The number of iterations to reduce the residual by a factor $\epsilon$ is:

$$k \approx \frac{\ln(1/\epsilon)}{-\ln \rho(G_J)} \approx \frac{2n^2}{\pi^2} \ln\frac{1}{\epsilon}$$

For $n = 63$ and $\epsilon = 10^{-10}$: $k \approx \frac{2 \cdot 63^2}{\pi^2} \cdot 23 \approx 18{,}500$. The observed count is ~19,100, consistent with theory.

**Key insight**: the iteration count grows as $O(n^2)$. Doubling the grid size quadruples the iterations. This is the fundamental limitation of Jacobi.

### Why Jacobi is slow: the smoothing property

Jacobi effectively damps **high-frequency** error components (oscillatory modes) in just a few iterations, but **low-frequency** components (smooth, slowly varying modes) converge extremely slowly. This observation is the foundation of multigrid methods (Chapter 4).

---

## §2.2 Gauss-Seidel method

### Idea

Gauss-Seidel improves upon Jacobi by using the **most recently computed values** as soon as they are available:

$$x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j < i} a_{ij} x_j^{(k+1)} - \sum_{j > i} a_{ij} x_j^{(k)} \right)$$

The key difference: the first sum uses values from iteration $k+1$ (already updated), not $k$.

### Splitting

$$(D + L) x^{(k+1)} = b - U x^{(k)}$$

Iteration matrix: $G_{GS} = -(D + L)^{-1} U$.

### Convergence for 2D Poisson

For SPD matrices, Gauss-Seidel always converges. Its spectral radius is the square of Jacobi's:

$$\rho(G_{GS}) = \rho(G_J)^2 = \cos^2(\pi h)$$

This means Gauss-Seidel needs **half the iterations** of Jacobi for the same accuracy. In practice, we observe ~9,700 iterations vs ~19,100 for Jacobi on a 63×63 grid — exactly the predicted 2:1 ratio.

### Red-black ordering

Classical Gauss-Seidel has a sequential dependency: updating point $i$ requires point $i-1$ to be already updated. This prevents vectorization.

**Red-black Gauss-Seidel** solves this by coloring the grid in a checkerboard pattern:
- **Red points**: $(i+j)$ even
- **Black points**: $(i+j)$ odd

All red points depend only on black neighbors (and vice versa). So we can update all red points simultaneously (vectorized), then all black points simultaneously. Each "sweep" (red + black) is equivalent to one Gauss-Seidel iteration.

This is the approach used in `gauss_seidel.py`: the updates are performed on the 2D grid using NumPy boolean masks, avoiding any Python loop over individual points.

---

## §2.3 Successive Over-Relaxation (SOR)

### Idea

SOR accelerates Gauss-Seidel by **over-correcting** each update with a relaxation parameter $\omega > 1$:

$$x_i^{(k+1)} = (1 - \omega) x_i^{(k)} + \omega \cdot x_i^{GS}$$

where $x_i^{GS}$ is the Gauss-Seidel update. When $\omega = 1$, SOR reduces to Gauss-Seidel.

### Convergence

SOR converges for $0 < \omega < 2$. The spectral radius depends on $\omega$:

$$\rho(G_{SOR}(\omega)) = \begin{cases} \omega - 1 & \text{if } \omega \ge \omega_{opt} \\ \text{complex expression} & \text{if } \omega < \omega_{opt} \end{cases}$$

### Optimal relaxation parameter

For the 2D Poisson problem on a uniform grid, the optimal $\omega$ is known analytically:

$$\omega_{opt} = \frac{2}{1 + \sin(\pi h)} = \frac{2}{1 + \sin\!\left(\frac{\pi}{n+1}\right)}$$

At this value, the spectral radius reaches its minimum:

$$\rho(G_{SOR}(\omega_{opt})) = \omega_{opt} - 1 \approx 1 - 2\pi h$$

The iteration count becomes:

$$k \approx \frac{n}{2\pi} \ln\frac{1}{\epsilon}$$

This is **$O(n)$** — a dramatic improvement over the $O(n^2)$ of Jacobi and Gauss-Seidel! For $n = 63$ and $\epsilon = 10^{-10}$: $k \approx \frac{63}{2\pi} \cdot 23 \approx 230$. Observed: ~307 iterations (the bound is asymptotic).

### The omega study

The "SOR Omega Study" page in the app shows the sensitivity of SOR to $\omega$:
- For $\omega < \omega_{opt}$: convergence improves as $\omega$ increases (reducing the GS spectral radius)
- At $\omega = \omega_{opt}$: minimum iterations
- For $\omega > \omega_{opt}$: convergence degrades rapidly, and for $\omega \ge 2$: divergence

The optimal value depends on $n$. For $n = 63$: $\omega_{opt} \approx 1.907$. For $n = 127$: $\omega_{opt} \approx 1.953$. As $n \to \infty$, $\omega_{opt} \to 2$.

---

## §2.4 Comparison summary

| Method | Spectral radius | Iterations ($\epsilon = 10^{-10}$) | Scaling |
|---|---|---|---|
| Jacobi | $\cos(\pi h) \approx 1 - \frac{\pi^2}{2n^2}$ | $O(n^2 \ln\frac{1}{\epsilon})$ | $O(n^2)$ |
| Gauss-Seidel | $\cos^2(\pi h) \approx 1 - \frac{\pi^2}{n^2}$ | $O(n^2 \ln\frac{1}{\epsilon})$ | $O(n^2)$ (half of Jacobi) |
| SOR (optimal) | $\omega_{opt} - 1 \approx 1 - 2\pi h$ | $O(n \ln\frac{1}{\epsilon})$ | $O(n)$ |

All three methods are easy to implement and require only $O(n^2)$ work per iteration (one grid sweep). The difference lies in the convergence rate:
- Jacobi: very slow, but trivially parallelizable
- Gauss-Seidel: 2× faster, but sequential (unless red-black)
- SOR: dramatically faster with optimal $\omega$, but $\omega_{opt}$ depends on the problem

None of these methods can achieve $O(1)$ iteration count — that requires multigrid (Chapter 4).
