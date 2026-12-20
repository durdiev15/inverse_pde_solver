# `invheat` — Direct & Inverse 1D Nonlocal/Parabolic PDE Solver

A modular Python library for solving direct and inverse 1D heat and nonlocal-in-time (fractional Caputo / mobile-immobile / custom memory kernel) PDE problems using **implicit L1 time discretization**, **exact discrete adjoint gradients**, and **Tikhonov regularization** (`L2`, `H1`, `H2`).

## Model Equation

On $(x, t) \in (0, L) \times (0, T]$, `invheat` solves:

$$D_t^{(k)} u(x, t) - \kappa\,u_{xx}(x, t) + q(t)\,u(x, t) = F(x, t) + f(t)\,g(x), \qquad u(x, 0) = \varphi(x),$$

with arbitrary linear boundary conditions (`BC.dirichlet`, `BC.neumann`, `BC.robin`) and linear overdetermination sensors (`Observation.point`, `Observation.integral`, `Observation.flux_left`, `Observation.flux_right`, `Observation.boundary_left`, `Observation.boundary_right`, `Observation.custom`).

## Repository Structure

- `invheat/` — Core package (`Domain1D`, `Kernel`, `BC`, `Observation`, `forward_solve`, `adjoint_solve`, `InverseProblem`, `InverseResult`)
- `invheat_tutorial.ipynb` — Class-by-class user guide and 5 analytical PDE benchmarks with embedded plots
- `USER_GUIDE.md` — Full API reference and mathematical formulation
- `examples/` — Standalone example scripts
- `tests/` — Unit and adjoint gradient verification tests
- `ip1_adjoint_derivations.tex` / `.pdf` — Step-by-step discrete adjoint derivations

## Quick Start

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
    obs=Observation.point(x0=0.5 * np.pi, data=...),
)
res = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-7, method="CG")
```

## Running Tests

```bash
python tests/test_invheat.py
```

## License & Citation

This project is open-source and licensed under the [MIT License](LICENSE).

If you use `invheat` in academic research, software, or publications, **please cite the accompanying paper** (full bibliographic citation and BibTeX entry will be added here upon publication) as well as this repository (`CITATION.cff`).

