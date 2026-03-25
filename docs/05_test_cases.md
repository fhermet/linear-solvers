# Chapter 5: Test Cases

> **Prerequisites**: [Chapter 1 — The 2D Poisson Equation](01_poisson_equation.md) (discretization, truncation error).

## Introduction

Rigorous verification of a numerical solver requires test problems with **known analytical solutions**. By comparing the computed solution to the exact one, we can measure the discretization error, verify the expected convergence order ($O(h^2)$ for the 5-point stencil), and detect implementation bugs.

The code provides four test problems, all on the unit square $\Omega = (0,1)^2$. Each is defined in `poisson2d/test_problems.py` as a `PoissonProblem` dataclass with three functions: `rhs_fn` (source term), `exact_fn` (analytical solution), and `bc_fn` (boundary values).

---

## §5.1 sin-sin (default benchmark)

### Definition

$$u(x,y) = \sin(\pi x)\sin(\pi y)$$

$$f(x,y) = 2\pi^2 \sin(\pi x)\sin(\pi y)$$

$$g = 0 \text{ on } \partial\Omega$$

### Why this is the standard benchmark

The sin-sin solution is an **eigenvector of the discrete Laplacian**. The $(p,q)$-th eigenvector of $A$ is $v_{p,q}(x_i, y_j) = \sin(p\pi x_i)\sin(q\pi y_j)$, with eigenvalue $\lambda_{p,q}$. The RHS excites only the $(1,1)$ mode, so the system $Ax = b$ is trivially solvable in the eigenbasis.

This explains why CG converges in very few iterations on this problem: the effective condition number is 1 (only one eigenmode is active).

### What it tests

- Basic correctness of matrix assembly and boundary conditions
- Second-order convergence ($O(h^2)$)
- Solver convergence to the correct solution

---

## §5.2 Polynomial

### Definition

$$u(x,y) = x^2 y^2 (1-x)^2 (1-y)^2$$

$$f(x,y) = -\left[\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right]$$

where the derivatives are computed analytically:

$$\frac{\partial^2 u}{\partial x^2} = 2y^2(1-y)^2(1 - 6x + 6x^2)$$

$$\frac{\partial^2 u}{\partial y^2} = 2x^2(1-x)^2(1 - 6y + 6y^2)$$

$$g = 0 \text{ on } \partial\Omega$$

### Properties

- The solution is a polynomial of degree 8 in $(x,y)$
- It vanishes on $\partial\Omega$ with zero first derivatives (smooth transition to boundary)
- The peak value is at the center: $u(0.5, 0.5) = (0.25)^4 = 1/256 \approx 0.0039$
- The source term excites many eigenmodes of $A$, making it a better test for iterative solvers than sin-sin

### What it tests

- Source term with broad spectral content
- Solver convergence on a problem where all eigenmodes are active
- Iteration counts closer to theoretical predictions

---

## §5.3 Two modes

### Definition

$$u(x,y) = \sin(\pi x)\sin(\pi y) + \frac{1}{2}\sin(2\pi x)\sin(2\pi y)$$

$$f(x,y) = 2\pi^2 \sin(\pi x)\sin(\pi y) + 4\pi^2 \sin(2\pi x)\sin(2\pi y)$$

$$g = 0 \text{ on } \partial\Omega$$

### Properties

- Superposition of the $(1,1)$ and $(2,2)$ eigenmodes
- The condition number seen by CG is $\lambda_{2,2}/\lambda_{1,1} = 4$ (only two active modes)
- CG should converge in at most 2 iterations (2 distinct eigenvalues in the RHS)

### What it tests

- Multi-frequency resolution
- CG convergence on a problem with known small effective condition number
- Reconstruction of solution with both low and high frequency components

---

## §5.4 Exponential (non-homogeneous BC)

### Definition

$$u(x,y) = e^{xy}$$

$$f(x,y) = (x^2 + y^2) e^{xy}$$

$$g(x,y) = e^{xy} \text{ on } \partial\Omega$$

### Derivation

$$\frac{\partial^2 u}{\partial x^2} = y^2 e^{xy}, \quad \frac{\partial^2 u}{\partial y^2} = x^2 e^{xy}$$

$$-\Delta u = -(y^2 + x^2)e^{xy} \implies f = (x^2 + y^2) e^{xy}$$

### Properties

- **Non-homogeneous Dirichlet BC**: $u \neq 0$ on $\partial\Omega$
- Tests the boundary condition folding in `assembly.py`: the boundary values are subtracted from the RHS vector
- The solution is not symmetric and varies exponentially
- Boundary values: $g(0,y) = 1$, $g(1,y) = e^y$, $g(x,0) = 1$, $g(x,1) = e^x$

### What it tests

- Correct handling of non-zero boundary conditions
- Assembly of RHS with boundary contributions
- Asymmetric solution reconstruction

---

## §5.5 Convergence verification

For all test problems, the 5-point stencil should exhibit **second-order convergence**:

$$\|u_h - u_{exact}\|_{L^2} = C \cdot h^2 + O(h^4)$$

This can be verified in the "Mesh Size Study" page by running any solver at multiple resolutions. The estimated order should be close to 2.0 for all problems.

Note that the convergence order measures the **discretization error** (how well the finite difference scheme approximates the PDE), not the **iteration error** (how close the iterative solution is to the discrete solution). To measure the discretization error, the iterative solver must converge to a tight tolerance (e.g., $10^{-10}$) so that the iteration error is negligible compared to $O(h^2)$.
