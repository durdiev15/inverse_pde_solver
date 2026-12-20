"""Example 2: (IP2) Weighted spatial integral observation with mixed Robin + Neumann BCs
and a Tempered Caputo custom kernel.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import BC, Domain1D, InverseProblem, Kernel, Observation


def run():
    dom = Domain1D(L=1.0, T=1.0, Nx=60, Nt=160)
    ker = Kernel.tempered_caputo(alpha=0.6, lam=0.5, a=1.0, k0=1.0)

    # Convective Robin cooling at x=0: u(0,t) - 0.5*u_x(0,t) = 0; insulated Neumann at x=L: u_x(1,t) = 0
    bc_L = BC.robin(a=1.0, b=-0.5, value=0.0)
    bc_R = BC.neumann(value=0.0)

    q_true = 1.2 + 0.6 * np.cos(np.pi * dom.t)
    omega = lambda x: 1.0 + x  # spatial weight omega(x)

    # Generate synthetic integral data h(t) = int_0^1 omega(x) u(x,t) dx via forward solve
    prob_gen = InverseProblem(
        domain=dom,
        kernel=ker,
        bc_left=bc_L,
        bc_right=bc_R,
        phi=lambda x: 1.0 + 0.5 * np.cos(np.pi * x),
        F=lambda x, t: 2.0 * (1.0 + 0.3 * t) * (1.0 - 0.2 * x),
        obs=Observation.integral(omega=omega, data=0.0),
        kappa=0.5,
    )
    u_true = prob_gen.solve_direct(q=q_true)
    h_integral = prob_gen.evaluate_observations(u_true)[0]

    # Solve inverse problem (IP2) from integral measurement h_integral
    prob_inv = InverseProblem(
        domain=dom,
        kernel=ker,
        bc_left=bc_L,
        bc_right=bc_R,
        phi=lambda x: 1.0 + 0.5 * np.cos(np.pi * x),
        F=lambda x, t: 2.0 * (1.0 + 0.3 * t) * (1.0 - 0.2 * x),
        obs=Observation.integral(omega=omega, data=h_integral),
        kappa=0.5,
    )

    res = prob_inv.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-8, method="L-BFGS-B", bounds=(0.0, 5.0))
    l2_err = np.sqrt(np.mean((res.q - q_true) ** 2))
    print(f"IP2 Robin+Neumann Tempered Kernel | nit={res.nit} | L2_err={l2_err:.3e} | max_err={np.max(np.abs(res.q - q_true)):.3e}")


if __name__ == "__main__":
    run()
