"""Example 4: Simultaneous recovery of TWO unknown coefficients q(t) and f(t)
in u_t - u_xx + q(t) u = f(t) g(x) from two boundary heat fluxes u_x(0,t)=h1(t), u_x(pi,t)=h2(t).
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import BC, Domain1D, InverseProblem, Kernel, Observation


def run():
    dom = Domain1D(L=np.pi, T=1.0, Nx=80, Nt=200)
    t, x = dom.t, dom.x

    q_exact = t
    f_exact = (2.0 + np.exp(-2.0 * t)) * np.exp(-0.5 * t**2)
    h1_exact = np.exp(-0.5 * t**2) * (3.0 - 2.0 * np.exp(-4.0 * t))
    h2_exact = np.exp(-0.5 * t**2) * (-1.0 + 2.0 * np.exp(-2.0 * t) - 2.0 * np.exp(-4.0 * t))

    prob = InverseProblem(
        domain=dom,
        kernel=Kernel.classical(1.0),
        bc_left=BC.dirichlet(0.0),
        bc_right=BC.dirichlet(0.0),
        phi=np.sin(x),
        F=0.0,
        g=np.sin(x) + np.sin(2.0 * x),
        obs=[Observation.flux_left(h1_exact), Observation.flux_right(h2_exact)],
    )

    res = prob.solve_qf(q0=0.5, f0=2.0, K=20, reg="H2", reg_alpha=1e-7, method="least_squares")
    err_q = np.linalg.norm(res.q - q_exact) / np.linalg.norm(q_exact)
    err_f = np.linalg.norm(res.f - f_exact) / np.linalg.norm(f_exact)
    print(f"Simultaneous (q, f) recovery | rel_L2(q)={err_q:.3e} | rel_L2(f)={err_f:.3e}")


if __name__ == "__main__":
    run()
