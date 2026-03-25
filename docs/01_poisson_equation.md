# Chapter 1: The 2D Poisson Equation

## Introduction

The Poisson equation is one of the most fundamental partial differential equations in mathematical physics. It appears in electrostatics (electric potential), heat conduction (steady-state temperature), fluid mechanics (pressure correction, stream function), gravitation (gravitational potential), and countless other applications.

In its simplest form, the Poisson equation reads:

$$-\nabla^2 u = f$$

where $u$ is the unknown field, $f$ is a given source term, and $\nabla^2 = \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}$ is the Laplacian operator. The negative sign is a convention that makes the resulting matrix positive definite.

This chapter presents the mathematical formulation and its discretization by finite differences. The implementation is in `poisson2d/assembly.py`.

---

## §1.1 Continuous problem

### Strong form

We seek $u: \Omega \to \mathbb{R}$ satisfying:

$$-\Delta u(x, y) = f(x, y) \quad \text{in } \Omega = (0, 1)^2$$

$$u(x, y) = g(x, y) \quad \text{on } \partial\Omega$$

where $f$ is a given source term and $g$ prescribes Dirichlet boundary conditions. The domain is the unit square for simplicity, but the method generalizes to any rectangle.

### Physical interpretation

Each term has a clear meaning:

| Term | Meaning |
|---|---|
| $-\Delta u$ | Measures how much $u$ at a point deviates from the average of its neighbors. In heat conduction, this is the local heat flux divergence. |
| $f(x, y)$ | Source or sink of the quantity. In heat conduction, a heat source. In electrostatics, a charge distribution. |
| $g(x, y)$ | Imposed value on the boundary. Fixed temperature, fixed potential, etc. |

### Well-posedness

The Poisson equation with Dirichlet boundary conditions is **well-posed**: for any $f \in L^2(\Omega)$ and $g$ continuous on $\partial\Omega$, there exists a unique solution $u \in H^1(\Omega)$. This is guaranteed by the Lax-Milgram theorem applied to the weak formulation.

---

## §1.2 Finite difference discretization

### The mesh

We discretize $\Omega = (0,1)^2$ with a uniform grid of $(n+2) \times (n+2)$ points (including boundary), where $n$ is the number of **interior points** in each direction. The mesh spacing is:

$$h = \frac{1}{n+1}$$

The grid points are:

$$x_i = i \cdot h, \quad y_j = j \cdot h, \quad i, j = 0, 1, \ldots, n+1$$

Points with $i = 0$, $i = n+1$, $j = 0$, or $j = n+1$ lie on the boundary. The interior points $(x_i, y_j)$ for $1 \le i, j \le n$ carry the $n^2$ unknowns.

### The 5-point stencil

We approximate the Laplacian using centered second-order finite differences:

$$\frac{\partial^2 u}{\partial x^2}\bigg|_{i,j} \approx \frac{u_{i-1,j} - 2u_{i,j} + u_{i+1,j}}{h^2}$$

$$\frac{\partial^2 u}{\partial y^2}\bigg|_{i,j} \approx \frac{u_{i,j-1} - 2u_{i,j} + u_{i,j+1}}{h^2}$$

Summing both and applying the negative sign:

$$-\Delta u\big|_{i,j} \approx \frac{4u_{i,j} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}}{h^2} = f_{i,j}$$

This is the **5-point stencil**: each interior unknown couples to its four direct neighbors.

### Truncation error

The centered differences are **second-order accurate**:

$$-\Delta_h u = -\Delta u + \frac{h^2}{12}\left(\frac{\partial^4 u}{\partial x^4} + \frac{\partial^4 u}{\partial y^4}\right) + O(h^4)$$

so the discretization error is $O(h^2)$. Halving the mesh spacing divides the error by 4. This is verified numerically in the "Mesh Size Study" page.

---

## §1.3 The linear system

### Lexicographic ordering

To assemble the system $Ax = b$, we number the interior unknowns in **lexicographic order**: point $(i, j)$ maps to index $k = (j-1) \cdot n + (i-1)$, i.e., row by row from bottom to top.

### Matrix structure

The resulting matrix $A$ has size $n^2 \times n^2$ and the following structure:

$$A = \frac{1}{h^2} \begin{pmatrix} T & -I & & \\ -I & T & -I & \\ & \ddots & \ddots & \ddots \\ & & -I & T \end{pmatrix}$$

where $T$ is the $n \times n$ tridiagonal matrix:

$$T = \begin{pmatrix} 4 & -1 & & \\ -1 & 4 & -1 & \\ & \ddots & \ddots & \ddots \\ & & -1 & 4 \end{pmatrix}$$

and $I$ is the $n \times n$ identity matrix.

Equivalently, using Kronecker products:

$$A = I_y \otimes T_x + T_y \otimes I_x$$

where $T_x$ and $T_y$ are 1D Laplacian matrices. This is exactly how the matrix is assembled in `assembly.py`.

### Matrix properties

| Property | Value | Implication |
|---|---|---|
| Size | $n^2 \times n^2$ | For $n = 100$: 10,000 unknowns |
| Sparsity | At most 5 nonzeros per row | Sparse storage essential |
| Symmetry | $A = A^T$ | Can use CG |
| Positive definiteness | All eigenvalues > 0 | Unique solution exists |
| Condition number | $\kappa(A) = O(n^2) = O(1/h^2)$ | Increases with refinement — iterative solvers slow down |

### Eigenvalues

The eigenvalues of $A$ are known analytically:

$$\lambda_{p,q} = \frac{4}{h^2}\left(\sin^2\frac{p\pi h}{2} + \sin^2\frac{q\pi h}{2}\right), \quad p, q = 1, \ldots, n$$

The smallest eigenvalue is $\lambda_{1,1} \approx 2\pi^2$ and the largest is $\lambda_{n,n} \approx 8/h^2$. The condition number is therefore:

$$\kappa(A) = \frac{\lambda_{\max}}{\lambda_{\min}} \approx \frac{4}{\pi^2 h^2} = \frac{4(n+1)^2}{\pi^2}$$

This $O(n^2)$ growth is why simple iterative methods (Jacobi, Gauss-Seidel) become very slow on fine grids, and why multigrid is essential.

### Right-hand side

The RHS vector $b$ contains the source term evaluated at interior points, plus contributions from Dirichlet boundary conditions:

$$b_k = f(x_i, y_j) + \frac{1}{h^2} \sum_{\text{neighbor on } \partial\Omega} g(\text{neighbor})$$

Boundary values are "folded" into the RHS. This way, the system only involves interior unknowns.

---

## §1.4 Test problems

The code provides four test problems with known analytical solutions, allowing rigorous verification.

### Problem 1: sin-sin (default)

$$u(x,y) = \sin(\pi x)\sin(\pi y), \quad f(x,y) = 2\pi^2 \sin(\pi x)\sin(\pi y)$$

Homogeneous Dirichlet BC ($u = 0$ on $\partial\Omega$). This is the standard Poisson benchmark. The solution is smooth and the Fourier modes align with the eigenvectors of $A$, which makes it an ideal test for convergence analysis.

### Problem 2: polynomial

$$u(x,y) = x^2 y^2 (1-x)^2 (1-y)^2$$

Homogeneous Dirichlet BC. The solution vanishes on the boundary along with its first derivatives. The source term is a polynomial of degree 4, so the discrete solution will not exactly match (unlike 1D where degree $\le 1$ is exact).

### Problem 3: two modes

$$u(x,y) = \sin(\pi x)\sin(\pi y) + \tfrac{1}{2}\sin(2\pi x)\sin(2\pi y)$$

Tests the solver's ability to resolve multiple frequency components simultaneously.

### Problem 4: exponential

$$u(x,y) = e^{xy}$$

Non-homogeneous Dirichlet BC: $g(x,y) = e^{xy}$ on $\partial\Omega$. Tests the boundary condition handling in the assembly.
