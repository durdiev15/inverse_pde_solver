# Inverse heat equation solver (`invheat`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durdiev15/inverse_pde_solver/blob/main/invheat_tutorial.ipynb)
[![Tests](https://github.com/durdiev15/inverse_pde_solver/actions/workflows/tests.yml/badge.svg)](https://github.com/durdiev15/inverse_pde_solver/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

`invheat` is a modular Python package for solving direct and inverse 1D heat equations, including both standard parabolic problems and nonlocal-in-time fractional models. It uses an implicit L1 time scheme, exact discrete adjoint gradients, and Tikhonov regularization (`L2`, `H1`, and `H2`) so you can recover unknown time-dependent coefficients and heat sources from sensor measurements in a few lines of code.

## What this library solves

On $(x, t) \in (0, L) \times (0, T]$, `invheat` solves the general 1D direct and inverse equation

$$D_t^{(k)} u(x, t) - \kappa\,\frac{\partial^2 u}{\partial x^2}(x, t) + q(x, t)\,u(x, t) = F(x, t) + f(t)\,g(x), \qquad u(x, 0) = \varphi(x),$$

where:
- $D_t^{(k)} u(x, t) = \frac{d}{dt}\int_0^t k(t-\tau)\bigl(u(x,\tau) - u(x,0)\bigr)\,d\tau$ is a classical time derivative, a Caputo fractional derivative, a mobile/immobile operator, a tempered Caputo derivative, or any custom memory kernel $k(t)$.
- $\kappa > 0$ is the thermal diffusivity, $\varphi(x)$ is the initial temperature, and $F(x, t) + f(t)g(x)$ is the heat source.
- The reaction/cooling coefficient $q(x, t)$ can be specified or recovered as either a time-dependent function $q(t)$ or a spatially dependent function $q(x)$ (or their sum when solving direct problems).

You can mix and match:
- Unknowns: time-dependent $q(t)$ (`solve_q`), spatially dependent $q(x)$ (`solve_qx`), source intensity $f(t)$ (`solve_f`), or both $q(t)$ and $f(t)$ simultaneously (`solve_qf`).
- Boundary conditions at $x = 0$ and $x = L$: `BC.dirichlet`, `BC.neumann`, and `BC.robin` (with constants, arrays, or time functions).
- Sensor measurements: pointwise interior temperature (`Observation.point`), weighted spatial integrals (`Observation.integral`), boundary heat fluxes (`Observation.flux_left`, `Observation.flux_right`), boundary temperatures (`Observation.boundary_left`, `Observation.boundary_right`), final-time spatial snapshots $u(x, T) = h(x)$ (`Observation.final_time`), or custom linear combinations (`Observation.custom`).
- Optimizers: conjugate gradient (`CG`), `L-BFGS-B` (with optional box bounds), and `least_squares`.

## Example results

Recovery of the reaction/heat-capacity coefficient $q(t)$ from a single interior sensor across classical, pure Caputo, and mobile/immobile memory kernels:

![Recovery of q(t) across three memory kernels](assets/kernels_ip1.png)

Simultaneous recovery of two unknown functions, $q(t)$ and $f(t)$, together with the reconstructed temperature field $u(x,t)$ from two boundary heat-flux measurements:

![Simultaneous recovery of q(t), f(t), and u(x,t)](assets/simultaneous_qf.png)

Recovery of a spatially dependent coefficient $q(x)$ and temperature field $u(x, t)$ from a final-time temperature profile $u(x, T) = h(x)$ for a Caputo fractional heat equation ($\alpha = 0.6$, Neumann boundary conditions):

![Spatial q(x) and u(x,t) recovery from u(x,T)](assets/qx_terminal.png)

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/durdiev15/inverse_pde_solver.git
```

Or clone the repository and install in editable mode:

```bash
git clone https://github.com/durdiev15/inverse_pde_solver.git
cd inverse_pde_solver
pip install -e .
```

To try the interactive guide and all five analytical benchmark problems without installing anything locally, open [the tutorial notebook in Google Colab](https://colab.research.google.com/github/durdiev15/inverse_pde_solver/blob/main/invheat_tutorial.ipynb) and run `!pip install -q git+https://github.com/durdiev15/inverse_pde_solver.git` in the first cell.

## Quick start

```python
import numpy as np
from invheat import Domain1D, Kernel, BC, Observation, InverseProblem

dom = Domain1D(L=np.pi, T=1.0, Nx=60, Nt=200)

prob = InverseProblem(
    domain=dom,
    kernel=Kernel.caputo(alpha=0.5),
    bc_left=BC.dirichlet(0.0),
    bc_right=BC.dirichlet(0.0),
    phi=np.sin(dom.x),
    obs=Observation.point(x0=0.5 * np.pi, data=measured_h),
)

result = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-7, method="CG")
```

To create and save a publication-ready summary figure in both vector PDF (for LaTeX) and 300 DPI PNG:

```python
from invheat import plot_summary

plot_summary(
    result,
    q_exact=q_exact,
    u_exact=u_exact,
    save_path="figures/summary",
    formats=("pdf", "png"),
    dpi=300,
)
```

## Files in this repository

- `invheat/` — core library (`Domain1D`, `Kernel`, `BC`, `Observation`, `forward_solve`, `adjoint_solve`, `InverseProblem`, `InverseResult`, `plotting`)
- `invheat_tutorial.ipynb` — step-by-step class user guide and five analytical PDE benchmarks with plots
- `USER_GUIDE.md` — full reference manual and equations
- `examples/` — standalone Python scripts for direct, inverse, and plotting setups
- `tests/` — automated checks for quadrature, boundary conditions, discrete adjoint gradients, inverse solvers, and plotting

## Running the tests

```bash
python tests/test_invheat.py
```

## License and citation

This software is open-source under the [MIT License](LICENSE).

If you use `invheat` in academic work or publications, please cite the accompanying paper (full bibliographic details and BibTeX will be added here once published) as well as this repository via [CITATION.cff](CITATION.cff).
