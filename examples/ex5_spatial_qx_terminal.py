"""Example 5: Recovering spatially dependent q(x) from final-time measurement u(x, T) = h(x).

Solves:
    D_{0+,t}^alpha u - u_xx + q(x) u = F(x, t),    0 < x < pi,  0 < t <= 1,
    u_x(0, t) = u_x(pi, t) = 0,  u(x, 0) = 1 + 0.4 cos(x),  u(x, T) = h(x).
"""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import BC, Domain1D, InverseProblem, Kernel, Observation


def main():
    dom = Domain1D(L=np.pi, T=1.0, Nx=60, Nt=150)
    alpha = 0.6
    ker = Kernel.caputo(alpha=alpha)

    qx_exact = 1.0 + 0.6 * np.sin(dom.x)
    X_fn = lambda x: 1.0 + 0.4 * np.cos(x)
    T_fn = lambda t: 1.0 + t ** (1.0 + alpha)
    h_terminal = T_fn(dom.T) * X_fn(dom.x)

    def F_fn(X, T_grid):
        qx_grid = 1.0 + 0.6 * np.sin(X)
        dT_cap = math.gamma(2.0 + alpha) * T_grid
        return dT_cap * X_fn(X) + 0.4 * T_fn(T_grid) * np.cos(X) + qx_grid * T_fn(T_grid) * X_fn(X)

    prob = InverseProblem(
        domain=dom,
        kernel=ker,
        bc_left=BC.neumann(0.0),
        bc_right=BC.neumann(0.0),
        phi=X_fn,
        F=F_fn,
        obs=Observation.final_time(data=h_terminal),
    )

    rel_grad = prob.check_gradient_qx(qx_test=1.2)
    print(f"Adjoint gradient check wrt q(x): rel_err = {rel_grad:.3e}")

    res = prob.solve_qx(qx0=1.0, Kx=20, reg="H2", reg_alpha=1e-7, method="L-BFGS-B", bounds=(0.0, 5.0))
    rel_l2 = np.linalg.norm(res.qx - qx_exact) / np.linalg.norm(qx_exact)
    print(f"Recovered q(x): nit={res.nit}, rel_L2_err={rel_l2:.3e}, max_err={np.max(np.abs(res.qx - qx_exact)):.3e}")


if __name__ == "__main__":
    main()
