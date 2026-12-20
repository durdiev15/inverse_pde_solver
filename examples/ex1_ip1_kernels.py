"""Example 1: Nonlocal (IP1) pointwise observation comparing Classical, Caputo,
and Mobile/Immobile fractional kernels.
"""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import BC, Domain1D, InverseProblem, Kernel, Observation


def run():
    dom = Domain1D(L=np.pi, T=1.0, Nx=60, Nt=200)
    alpha = 0.5

    cases = [
        ("Classical (k0=1, a=0)", 1.0, 0.0, Kernel.classical(k0=1.0)),
        ("Pure Caputo (k0=0, a=1)", 0.0, 1.0, Kernel.caputo(alpha=alpha, a=1.0)),
        ("Mobile/Immobile (k0=1, a=1)", 1.0, 1.0, Kernel.mobile_immobile(k0=1.0, a=1.0, alpha=alpha)),
    ]

    for label, k0, a, ker in cases:
        t, x = dom.t, dom.x
        T_t = 1.0 + k0 * t + a * (t ** (1.0 + alpha))
        q_exact = 1.0 + 0.3 * k0 * t + a * alpha * np.sin(np.pi * t)

        dT_dt = k0 + a * (1.0 + alpha) * (t ** alpha)
        dT_cap = k0 * (t ** (1.0 - alpha)) / math.gamma(2.0 - alpha) + a * math.gamma(2.0 + alpha) * t
        F = (k0 * dT_dt + a * dT_cap + (1.0 + q_exact) * T_t)[:, None] * np.sin(x[None, :])

        prob = InverseProblem(
            domain=dom,
            kernel=ker,
            bc_left=BC.dirichlet(0.0),
            bc_right=BC.dirichlet(0.0),
            phi=np.sin(x),
            F=F,
            obs=Observation.point(x0=0.5 * np.pi, data=T_t),
        )

        res = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-7, method="CG")
        l2_err = np.sqrt(np.mean((res.q - q_exact) ** 2))
        max_err = np.max(np.abs(res.q - q_exact))
        print(f"{label:28s} | nit={res.nit:3d} | L2_err={l2_err:.3e} | max_err={max_err:.3e}")


if __name__ == "__main__":
    run()
