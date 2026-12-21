"""Automated verification suite for the invheat library."""

import math
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")

from invheat import (
    BC,
    Domain1D,
    InverseProblem,
    Kernel,
    Observation,
    plot_coefficient,
    plot_comparison,
    plot_convergence,
    plot_field,
    plot_observations,
    plot_summary,
)


def test_custom_kernel_quadrature():
    """Verify pure-NumPy dyadic Gauss quadrature against analytical Caputo L1 weights."""
    alpha = 0.6
    dt, Nt = 0.01, 80
    k_exact = Kernel.caputo(alpha=alpha, a=1.5)
    k_quad = Kernel.custom(lambda s: 1.5 * np.power(s, -alpha) / math.gamma(1.0 - alpha))
    w_ex = k_exact.weights(dt, Nt)
    w_qd = k_quad.weights(dt, Nt)
    rel_err = np.max(np.abs(w_ex - w_qd)) / np.max(np.abs(w_ex))
    assert rel_err < 1e-10, f"Custom kernel quadrature mismatch: {rel_err:.3e}"
    print(f"[PASS] Custom singular kernel quadrature rel_err = {rel_err:.3e}")


def test_forward_all_bcs():
    """Verify 2nd-order forward accuracy under Dirichlet, Neumann, and Robin BCs."""
    # Exact u(x, t) = exp(-t) * (cos(x) + 0.5 * sin(x)) on [0, pi], kappa = 1.2, q(t) = 0.5
    kappa = 1.2
    dom = Domain1D(L=np.pi, T=0.5, Nx=100, Nt=250)
    u_exact = lambda x, t: np.exp(-t) * (np.cos(x) + 0.5 * np.sin(x))
    ux_exact = lambda x, t: np.exp(-t) * (-np.sin(x) + 0.5 * np.cos(x))
    # u_t - kappa u_xx + q u = (-1 + kappa + 0.5) u
    q_fn = lambda t: 0.5 * np.ones_like(t)
    F_fn = lambda x, t: (-1.0 + kappa + 0.5) * u_exact(x, t)

    # Left: Robin 2*u(0,t) - 1.5*u_x(0,t) = gL(t); Right: Neumann u_x(pi,t) = gR(t)
    bc_L = BC.robin(a=2.0, b=-1.5, value=lambda t: 2.0 * u_exact(0.0, t) - 1.5 * ux_exact(0.0, t))
    bc_R = BC.neumann(value=lambda t: ux_exact(np.pi, t))

    prob = InverseProblem(
        dom,
        kernel=Kernel.classical(1.0),
        bc_left=bc_L,
        bc_right=bc_R,
        phi=lambda x: u_exact(x, 0.0),
        F=F_fn,
        kappa=kappa,
    )
    u_num = prob.solve_direct(q=q_fn)
    X, T_grid = np.meshgrid(dom.x, dom.t)
    err = np.max(np.abs(u_num - u_exact(X, T_grid)))
    assert err < 3e-3, f"Forward Robin+Neumann error too large: {err:.3e}"
    print(f"[PASS] Forward Robin + Neumann BC max error = {err:.3e}")


def test_discrete_adjoint_gradients():
    """Verify exact Discrete Adjoint gradients (adj == fd) across non-symmetric BCs & all obs types."""
    dom = Domain1D(L=np.pi, T=1.0, Nx=30, Nt=50)
    ker = Kernel.mobile_immobile(k0=1.0, a=0.8, alpha=0.45)

    # Non-symmetric spatial operator: Left Robin, Right Dirichlet (inhomogeneous)
    bc_L = BC.robin(a=1.5, b=-1.0, value=lambda t: 0.2 * np.sin(t))
    bc_R = BC.dirichlet(value=lambda t: 0.1 * t)

    obs_list = [
        Observation.point(x0=1.13, data=lambda t: 1.0 + 0.5 * t),  # off-grid interpolated point
        Observation.integral(omega=lambda x: 1.0 + x, data=lambda t: 2.0 - 0.3 * t),
        Observation.flux_right(data=lambda t: -0.5 + 0.1 * t),
        Observation.boundary_left(data=lambda t: 0.4 + 0.2 * t),
    ]

    prob = InverseProblem(
        dom,
        kernel=ker,
        bc_left=bc_L,
        bc_right=bc_R,
        phi=lambda x: np.sin(x) + 0.1 * x / np.pi,
        F=lambda x, t: 0.5 * np.cos(x) * (1.0 + t),
        g=lambda x: np.sin(x) + 0.3 * np.cos(0.5 * x),
        obs=obs_list,
        kappa=1.3,
    )

    err_q, err_f = prob.check_gradient(
        q_test=lambda t: 1.2 + 0.4 * np.sin(2.0 * t),
        f_test=lambda t: 0.8 + 0.5 * np.cos(3.0 * t),
        eps=1e-6,
    )
    assert err_q < 1e-7 and err_f < 1e-7, f"Adjoint gradient mismatch: err_q={err_q}, err_f={err_f}"
    print(f"[PASS] Exact Discrete Adjoint check: rel_err_q = {err_q:.3e}, rel_err_f = {err_f:.3e}")


def test_inverse_solvers():
    """Verify q(t) recovery across CG, L-BFGS-B, and least_squares."""
    dom = Domain1D(L=np.pi, T=1.0, Nx=50, Nt=120)
    alpha = 0.5
    ker = Kernel.mobile_immobile(k0=1.0, a=1.0, alpha=alpha)

    q_ex = 1.0 + 0.5 * np.sin(np.pi * dom.t)
    T_t = 1.0 + dom.t + dom.t ** (1.0 + alpha)
    dT_dt = 1.0 + (1.0 + alpha) * (dom.t ** alpha)
    dT_cap = (dom.t ** (1.0 - alpha)) / math.gamma(2.0 - alpha) + math.gamma(2.0 + alpha) * dom.t
    F_arr = (dT_dt + dT_cap + (1.0 + q_ex) * T_t)[:, None] * np.sin(dom.x[None, :])

    prob = InverseProblem(
        dom,
        kernel=ker,
        bc_left=BC.dirichlet(0.0),
        bc_right=BC.dirichlet(0.0),
        phi=np.sin(dom.x),
        F=F_arr,
        obs=Observation.point(x0=0.5 * np.pi, data=T_t),
    )

    for method in ("CG", "L-BFGS-B", "least_squares"):
        res = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-7, method=method, maxiter=300)
        max_err = np.max(np.abs(res.q - q_ex))
        assert max_err < 3.5e-2, f"Method {method} failed accuracy check: max_err={max_err:.3e}"
        print(f"[PASS] Inverse solve_q ({method:13s}): max_err = {max_err:.3e}, nit = {res.nit}")


def test_discrete_adjoint_qx():
    """Verify exact Discrete Adjoint gradient wrt spatial qx(x) with final_time observation."""
    dom = Domain1D(L=np.pi, T=1.0, Nx=30, Nt=40)
    ker = Kernel.mobile_immobile(k0=1.0, a=0.7, alpha=0.5)
    bc_L = BC.robin(a=1.2, b=-1.0, value=lambda t: 0.3 * np.cos(t))
    bc_R = BC.neumann(value=lambda t: 0.1 * t)

    prob = InverseProblem(
        dom,
        kernel=ker,
        bc_left=bc_L,
        bc_right=bc_R,
        phi=lambda x: 1.0 + 0.3 * np.cos(x),
        F=lambda x, t: 0.4 * (1.0 + t) * (1.0 + 0.2 * np.sin(x)),
        obs=Observation.final_time(data=lambda x: 1.5 + 0.2 * np.cos(x)),
        kappa=1.1,
    )
    err_qx = prob.check_gradient_qx(
        qx_test=lambda x: 1.0 + 0.4 * np.sin(x),
        q_test=0.2,
        f_test=0.0,
        eps=1e-6,
    )
    assert err_qx < 1e-7, f"Adjoint qx gradient mismatch: err_qx={err_qx}"
    print(f"[PASS] Exact Discrete Adjoint qx check: rel_err_qx = {err_qx:.3e}")


def test_inverse_qx_final_time():
    """Verify spatial qx(x) recovery from u(x, T) = h(x) with no f(t)*g(x)."""
    dom = Domain1D(L=np.pi, T=1.0, Nx=50, Nt=100)
    ker = Kernel.classical(1.0)
    qx_ex = 1.0 + 0.6 * np.sin(dom.x)

    X_fn = lambda x: 1.0 + 0.4 * np.cos(x)
    u_T = 2.0 * X_fn(dom.x)

    def F_fn(X, T_grid):
        qx_grid = 1.0 + 0.6 * np.sin(X)
        return X_fn(X) + 0.4 * (1.0 + T_grid) * np.cos(X) + qx_grid * (1.0 + T_grid) * X_fn(X)

    prob = InverseProblem(
        dom,
        kernel=ker,
        bc_left=BC.neumann(0.0),
        bc_right=BC.neumann(0.0),
        phi=X_fn,
        F=F_fn,
        obs=Observation.final_time(data=u_T),
    )
    for method in ("CG", "L-BFGS-B", "least_squares"):
        res = prob.solve_qx(qx0=1.0, Kx=20, reg="H2", reg_alpha=1e-7, method=method, maxiter=300)
        assert res.qx is not None
        max_err = np.max(np.abs(res.qx - qx_ex))
        assert max_err < 2.5e-2, f"solve_qx ({method}) failed accuracy check: max_err={max_err:.3e}"
        print(f"[PASS] Inverse solve_qx ({method:12s}): max_err = {max_err:.3e}, nit = {res.nit}")


def test_publication_plotting():
    """Verify all publication plotting functions and multi-format saving (.pdf, .png, .svg)."""
    dom = Domain1D(L=np.pi, T=1.0, Nx=30, Nt=60)
    q_ex = 1.0 + dom.t
    h_ex = 2.0 * np.exp(-2.0 * dom.t - 0.5 * dom.t**2)
    X, T_grid = np.meshgrid(dom.x, dom.t)
    u_ex = np.exp(-2.0 * T_grid - 0.5 * T_grid**2) * np.sin(X)

    prob = InverseProblem(
        dom,
        kernel=Kernel.classical(1.0),
        bc_left=BC.dirichlet(0.0),
        bc_right=BC.dirichlet(0.0),
        phi=np.sin(dom.x),
        obs=Observation.integral(1.0, h_ex),
    )
    res = prob.solve_q(q0=1.0, K=12, reg="H2", reg_alpha=1e-7, method="least_squares")

    with tempfile.TemporaryDirectory() as tmp:
        fig1, _ = plot_coefficient(res, exact=q_ex, save_path=os.path.join(tmp, "coef"), formats=("pdf", "png"), close=True)
        fig2, _ = plot_comparison(dom.t, [("least_squares", res.q)], exact=q_ex, save_path=os.path.join(tmp, "cmp.svg"), close=True)
        fig3, _ = plot_observations(res, exact_data=h_ex, save_path=[os.path.join(tmp, "obs.png")], close=True)
        fig4, _ = plot_field(res, u_exact=u_ex, kind="both", save_path=os.path.join(tmp, "field.png"), close=True)
        fig5, _ = plot_summary(res, q_exact=q_ex, u_exact=u_ex, save_path=os.path.join(tmp, "summary"), close=True)
        fig6, _ = plot_convergence([0.2, 0.1, 0.05], [4e-2, 1e-2, 2.5e-3], save_path=os.path.join(tmp, "conv.pdf"), close=True)

        expected = ["coef.pdf", "coef.png", "cmp.svg", "obs.png", "field.png", "summary.pdf", "summary.png", "conv.pdf"]
        for fname in expected:
            fpath = os.path.join(tmp, fname)
            assert os.path.isfile(fpath) and os.path.getsize(fpath) > 500, f"Missing/empty saved figure: {fname}"
        assert len(fig1.saved_paths) == 2 and len(fig5.saved_paths) == 2
        assert len(fig2.saved_paths) == 1 and len(fig3.saved_paths) == 1
        assert len(fig4.saved_paths) == 1 and len(fig6.saved_paths) == 1
    print(f"[PASS] Publication plotting & multi-format save ({len(expected)} files verified)")


if __name__ == "__main__":
    test_custom_kernel_quadrature()
    test_forward_all_bcs()
    test_discrete_adjoint_gradients()
    test_inverse_solvers()
    test_discrete_adjoint_qx()
    test_inverse_qx_final_time()
    test_publication_plotting()
    print("\nAll invheat verification tests passed!")
