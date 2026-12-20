"""Example 3: Left boundary heat-flux observation u_x(0, t) = h(t) with 2% measurement noise,
comparing L2, H1, and H2 Tikhonov regularization.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import BC, Domain1D, InverseProblem, Kernel, Observation


def run():
    dom = Domain1D(L=np.pi, T=1.0, Nx=80, Nt=200)
    q_exact = 1.0 + dom.t
    h_exact = np.exp(-2.0 * dom.t - 0.5 * dom.t**2)

    rng = np.random.default_rng(42)
    delta = 0.02  # 2% relative uniform noise
    h_noisy = h_exact * (1.0 + delta * rng.uniform(-1.0, 1.0, size=dom.t.shape))

    prob = InverseProblem(
        domain=dom,
        kernel=Kernel.classical(1.0),
        bc_left=BC.dirichlet(0.0),
        bc_right=BC.dirichlet(0.0),
        phi=np.sin(dom.x),
        F=0.0,
        obs=Observation.flux_left(data=h_noisy),
    )

    for reg_kind, alpha_reg in [("L2", 1e-4), ("H1", 1e-3), ("H2", 1e-4)]:
        res = prob.solve_q(q0=1.0, K=20, reg=reg_kind, reg_alpha=alpha_reg, method="least_squares")
        rel_l2 = np.linalg.norm(res.q - q_exact) / np.linalg.norm(q_exact)
        print(f"Noisy Flux ({reg_kind}, reg_alpha={alpha_reg:.0e}) | rel_L2_err={rel_l2:.3e} | max_err={np.max(np.abs(res.q - q_exact)):.3e}")


if __name__ == "__main__":
    run()
