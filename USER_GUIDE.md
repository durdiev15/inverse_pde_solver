# `invheat` — User Documentation & Mathematical Reference

`invheat` is a modular, class-based Python library for **1D classical, Caputo-fractional, and general nonlocal-in-time direct and inverse heat equations**, built on an **unconditionally stable L1 implicit finite-difference scheme** paired with the **exact Discrete Adjoint (Discretize-then-Optimize) method** and **Tikhonov regularization**.

---

## 1. Governing PDE, Boundary Conditions, and Observations

On the space-time domain $(x, t) \in (0, L) \times (0, T]$, `invheat` solves direct and inverse problems for

$$D_t^{(k)} u(x, t) - \kappa\,u_{xx}(x, t) + q(x, t)\,u(x, t) = F(x, t) + f(t)\,g(x),$$

with initial condition $u(x, 0) = \varphi(x)$, constant thermal diffusivity/conductivity $\kappa > 0$, reaction/cooling coefficient $q(x, t)$ (time-dependent $q(t)$ or spatially dependent $q(x)$), known source $F(x,t)$, and optional separable source $f(t)g(x)$.

### 1.1 Nonlocal Time Operator $D_t^{(k)}$ (`Kernel`)
The nonlocal time operator is defined by the convolution derivative

$$(D_t^{(k)} u)(x, t) := \frac{d}{dt}\int_0^t k(t - \tau)\bigl(u(x, \tau) - u(x, 0)\bigr)\,d\tau = k_0\,\frac{\partial u}{\partial t} + \int_0^t k_{\text{reg}}(t - \tau)\,u_\tau(x,\tau)\,d\tau.$$

Built-in `Kernel` constructors:
| Constructor | Kernel $k(t)$ | Operator $D_t^{(k)} u$ |
|---|---|---|
| `Kernel.classical(k0=1.0)` | $k_0\,\delta(t)$ | $k_0\,u_t$ |
| `Kernel.caputo(alpha, a=1.0)` | $a\,\frac{t^{-\alpha}}{\Gamma(1-\alpha)}$ | $a\,\partial_{0+,t}^\alpha u$ ($0 < \alpha < 1$) |
| `Kernel.mobile_immobile(k0, a, alpha)` | $k_0\,\delta(t) + a\,\frac{t^{-\alpha}}{\Gamma(1-\alpha)}$ | $k_0\,u_t + a\,\partial_{0+,t}^\alpha u$ |
| `Kernel.tempered_caputo(alpha, lam, a, k0)` | $k_0\,\delta(t) + a\,e^{-\lambda t}\frac{t^{-\alpha}}{\Gamma(1-\alpha)}$ | Tempered Caputo derivative |
| `Kernel.custom(k_func, k0=0.0)` | $k_0\,\delta(t) + k_{\text{func}}(t)$ | Arbitrary integrable memory kernel |

### 1.2 Boundary Conditions (`BC`)
At either endpoint $x_b \in \{0, L\}$, `BC` supports static scalars, NumPy arrays, or time-dependent callables `g(t)`:
* **Dirichlet (`BC.dirichlet(value)`):** $u(x_b, t) = g(t)$.
* **Neumann (`BC.neumann(value)`):** $u_x(x_b, t) = g(t)$.
* **Robin (`BC.robin(a, b, value)`):** $a\,u(x_b, t) + b\,u_x(x_b, t) = g(t)$ ($b \neq 0$).
  *(Example: convective heat loss outward through $x=0$ is $-\kappa u_x(0,t) + h_c u(0,t) = 0 \implies$ `BC.robin(a=h_c, b=-kappa, value=0.0)`.)*

### 1.3 Overdetermination / Observation Conditions (`Observation`)
Every linear spatial measurement $\mathcal{M}[u(\cdot, t_n)] = h(t_n)$ is represented uniformly on the full grid $\mathbf{u}_{\text{full}}^n \in \mathbb{R}^{N_x+1}$ as an inner product $\mathbf{c}_{\text{full}}^T \mathbf{u}_{\text{full}}^n$:
* **Pointwise interior/boundary (`Observation.point(x0, data)` — IP1):** $u(x_0, t) = h(t)$ (uses linear interpolation if $x_0$ lies between grid nodes).
* **Weighted integral (`Observation.integral(omega, data)` — IP2):** $\int_0^L \omega(x)\,u(x, t)\,dx = h(t)$ (composite trapezoidal rule).
* **Left boundary flux (`Observation.flux_left(data)`):** $u_x(0, t) = h(t)$ via 2nd-order stencil $\frac{-3u_0 + 4u_1 - u_2}{2\Delta x}$.
* **Right boundary flux (`Observation.flux_right(data)`):** $u_x(L, t) = h(t)$ via 2nd-order stencil $\frac{u_{N_x-2} - 4u_{N_x-1} + 3u_{N_x}}{2\Delta x}$.
* **Boundary temperatures (`Observation.boundary_left(data)`, `Observation.boundary_right(data)`):** $u(0,t) = h(t)$ or $u(L,t) = h(t)$ (useful under Neumann/Robin BCs).
* **Final-time spatial profile (`Observation.final_time(data)`):** $u(x, T) = h(x)$ at $t = T$ (used to recover spatially dependent $q(x)$ via `solve_qx`).
* **Custom functional (`Observation.custom(c_full, data)`):** any discrete linear vector $\mathbf{c}_{\text{full}} \in \mathbb{R}^{N_x+1}$.

You may pass a **single `Observation`** (to recover $q(t)$ via `solve_q` or $f(t)$ via `solve_f`) or a **list of `Observation`s** (to recover $q(t)$, $f(t)$, or **both $(q(t), f(t))$ simultaneously** via `solve_qf`).

---

## 2. Numerical Methods Used in `invheat`

1. **L1 Nonlocal Time Discretization (`kernels.py`):**
   Approximating $u_\tau \approx (u^j - u^{j-1})/\Delta t$ on $[t_{j-1}, t_j]$ yields $(D_t^{(k)} u)^n \approx \sum_{j=1}^n w_{n-j}(u^j - u^{j-1})$ with exact interval averages $w_m = \frac{1}{\Delta t}\int_{m\Delta t}^{(m+1)\Delta t} k(s)\,ds$. Custom singular kernels are integrated in pure NumPy using 140 dyadic Gauss–Legendre panels near $s=0$.
2. **Second-Order Ghost-Point Spatial Discretization (`bcs.py`, `forward.py`):**
   Central differences approximate $\kappa u_{xx}$ on active unknowns; Neumann and Robin BCs eliminate ghost nodes $u_{-1}, u_{N_x+1}$ to second order $O(\Delta x^2)$, producing a tridiagonal operator $L_{\text{act}}$ (3 diagonals `dl`, `d`, `du`) and boundary forcing $\mathbf{b}_{\text{bc}}^n$. Each implicit step solves $((w_0 + q_n)I - L_{\text{act}})\mathbf{u}_{\text{act}}^n = \text{RHS}$ in $O(N_x)$ time via the general Thomas algorithm (`thomas_solve`).
3. **Exact Discrete Adjoint (`adjoint.py`):**
   Forming the discrete Lagrangian for $J = \frac{1}{2}\sum_m \beta_m \sum_{n=0}^{N_t} (\mathbf{c}_m^T \mathbf{u}^n - h_m^n)^2\Delta t + \text{reg}$ and setting $\partial\mathcal{L}/\partial\mathbf{u}_{\text{act}}^k = \mathbf{0}$ backward from $k = N_t \to 1$ yields the transpose tridiagonal system
   $$\bigl((w_0 + q_k)I - L_{\text{act}}^T\bigr)\mathbf{p}^k = \Delta t\sum_m \beta_m r_{m,k}\mathbf{c}_{\text{act},m} + \sum_{n=k+1}^{N_t}(w_{n-k-1} - w_{n-k})\mathbf{p}^n,$$
   where $L_{\text{act}}^T$ simply swaps `dl` and `du`. This gives machine-exact gradients $\frac{\partial J_{\text{mis}}}{\partial q_k} = -(\mathbf{p}^k)^T \mathbf{u}_{\text{act}}^k$ and $\frac{\partial J_{\text{mis}}}{\partial f_k} = +(\mathbf{p}^k)^T \mathbf{g}_{\text{act}}$ in **always 2 PDE solves per evaluation**.
4. **Coarse-Grid Parameterization, Tikhonov Regularization & Optimizers (`solver.py`):**
   Unknowns are represented on $K+1$ coarse nodes ($\mathbf{q} = W\mathbf{q}_c$, $\nabla_{\mathbf{q}_c} J = W^T \nabla_{\mathbf{q}} J$), regularized with `reg="L2"`, `"H1"`, or `"H2"` penalties, and minimized with `"CG"`, `"L-BFGS-B"` (supports `bounds`), or Gauss–Newton `"least_squares"`.

---

## 3. Class Overview

```text
invheat/
├── domain.py        -> class Domain1D(L, T, Nx, Nt)
├── kernels.py       -> class Kernel (.classical, .caputo, .mobile_immobile, .tempered_caputo, .custom)
├── bcs.py           -> class BC (.dirichlet, .neumann, .robin) + assemble_spatial_operator()
├── observations.py  -> class Observation (.point, .integral, .flux_left, .flux_right, .boundary_left/right, .final_time, .custom)
├── forward.py       -> thomas_solve(), forward_solve()
├── adjoint.py       -> adjoint_solve(), gradient_wrt_q(), gradient_wrt_qx(), gradient_wrt_f()
├── plotting.py      -> publication_style(), plot_coefficient(), plot_comparison(),
│                       plot_observations(), plot_field(), plot_summary(), plot_convergence()
└── solver.py        -> class InverseProblem (.solve_direct, .solve_q, .solve_qx, .solve_f, .solve_qf, .check_gradient, .check_gradient_qx)
                        class InverseResult (dataclass)
```

---

## 4. Quickstart Examples

### Example A: Nonlocal (IP1) Pointwise Observation (`examples/ex1_ip1_kernels.py`)
```python
import numpy as np
from invheat import Domain1D, Kernel, BC, Observation, InverseProblem

dom = Domain1D(L=np.pi, T=1.0, Nx=60, Nt=200)
ker = Kernel.mobile_immobile(k0=1.0, a=1.0, alpha=0.5)

prob = InverseProblem(
    domain=dom,
    kernel=ker,
    bc_left=BC.dirichlet(0.0),
    bc_right=BC.dirichlet(0.0),
    phi=lambda x: np.sin(x),
    F=F_func,
    obs=Observation.point(x0=np.pi / 2, data=h_data),
)

res = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-7, method="CG")
print(res.q)
```

### Example B: (IP2) Weighted Integral + Mixed Robin/Neumann BCs (`examples/ex2_ip2_integral_robin.py`)
```python
prob = InverseProblem(
    domain=Domain1D(L=1.0, T=1.0, Nx=60, Nt=160),
    kernel=Kernel.tempered_caputo(alpha=0.6, lam=0.5, a=1.0, k0=1.0),
    bc_left=BC.robin(a=1.0, b=-0.5, value=0.0),
    bc_right=BC.neumann(value=0.0),
    phi=lambda x: 1.0 + 0.5 * np.cos(np.pi * x),
    F=lambda x, t: 2.0 * (1.0 + 0.3 * t) * (1.0 - 0.2 * x),
    obs=Observation.integral(omega=lambda x: 1.0 + x, data=h_integral),
    kappa=0.5,
)
res = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-8, method="L-BFGS-B", bounds=(0.0, 5.0))
```

### Example C: Simultaneous Recovery of $(q(t), f(t))$ from Two Boundary Fluxes (`examples/ex4_simultaneous_qf.py`)
```python
prob = InverseProblem(
    domain=Domain1D(L=np.pi, T=1.0, Nx=80, Nt=200),
    kernel=Kernel.classical(1.0),
    bc_left=BC.dirichlet(0.0),
    bc_right=BC.dirichlet(0.0),
    phi=lambda x: np.sin(x),
    g=lambda x: np.sin(x) + np.sin(2.0 * x),
    obs=[Observation.flux_left(h1_data), Observation.flux_right(h2_data)],
)
res = prob.solve_qf(q0=0.5, f0=2.0, K=20, reg="H2", reg_alpha=1e-7, method="least_squares")
# Recovered q(t) -> res.q, recovered f(t) -> res.f, temperature u(x,t) -> res.u
```

### Verifying Gradients on Any Custom Problem
```python
rel_err_q, rel_err_f = prob.check_gradient(q_test=1.2, f_test=0.8)
print(f"Adjoint vs FD relative error: q(t)={rel_err_q:.2e}, f(t)={rel_err_f:.2e}")

rel_err_qx = prob.check_gradient_qx(qx_test=1.2)
print(f"Adjoint vs FD relative error: q(x)={rel_err_qx:.2e}")
```

### Example D: Spatially Dependent $q(x)$ from Terminal Data $u(x, T) = h(x)$ (`examples/ex5_spatial_qx_terminal.py`)
```python
prob = InverseProblem(
    domain=Domain1D(L=np.pi, T=1.0, Nx=60, Nt=150),
    kernel=Kernel.caputo(alpha=0.6),
    bc_left=BC.neumann(0.0),
    bc_right=BC.neumann(0.0),
    phi=lambda x: 1.0 + 0.4 * np.cos(x),
    F=F_fn,
    obs=Observation.final_time(data=h_terminal),
)
res = prob.solve_qx(qx0=1.0, Kx=20, reg="H2", reg_alpha=1e-7, method="L-BFGS-B")
# Recovered spatial coefficient q(x) -> res.qx
```

### Example E: Publication-Quality Plots & Multi-Format Saving (`examples/ex6_publication_plots.py`)
All plotting helpers default to 22pt publication typography (`font_size=22.0`, frameless legends, inward ticks, STIX serif math) and accept `save_path`, `formats=("pdf", "png")` (or `.eps`, `.svg`), `dpi=300`, `transparent=False`, and `use_tex=False`:
```python
from invheat import plot_coefficient, plot_comparison, plot_observations, plot_field, plot_summary

plot_coefficient(res, exact=q_exact, save_path="figures/fig1_q", formats=("pdf", "png"), dpi=300)
plot_observations(res, exact_data=h_exact, save_path="figures/fig2_obs.pdf")
plot_field(res, u_exact=u_exact, kind="both", save_path="figures/fig3_field.png")
plot_summary(res, q_exact=q_exact, u_exact=u_exact, save_path="figures/fig4_summary")
```
