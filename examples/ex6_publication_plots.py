"""Example 6: Publication-quality figures with multi-format vector/raster saving."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from invheat import (
    BC,
    Domain1D,
    InverseProblem,
    Kernel,
    Observation,
    plot_coefficient,
    plot_comparison,
    plot_field,
    plot_observations,
    plot_summary,
)


def main():
    dom = Domain1D(L=np.pi, T=1.0, Nx=60, Nt=150)
    q_exact = 1.0 + dom.t
    h_exact = 2.0 * np.exp(-2.0 * dom.t - 0.5 * dom.t**2)
    X, T_grid = np.meshgrid(dom.x, dom.t)
    u_exact = np.exp(-2.0 * T_grid - 0.5 * T_grid**2) * np.sin(X)

    rng = np.random.default_rng(7)
    h_noisy = h_exact * (1.0 + 0.02 * rng.uniform(-1.0, 1.0, size=dom.t.shape))

    prob = InverseProblem(
        domain=dom,
        kernel=Kernel.classical(1.0),
        bc_left=BC.dirichlet(0.0),
        bc_right=BC.dirichlet(0.0),
        phi=np.sin(dom.x),
        obs=Observation.integral(omega=1.0, data=h_noisy),
    )

    res_noreg = prob.solve_q(q0=1.0, K=20, reg=None, method="least_squares")
    res_reg = prob.solve_q(q0=1.0, K=20, reg="H2", reg_alpha=1e-6, method="least_squares")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "figures")

    # Save single coefficient figure in both PDF (vector for LaTeX) and PNG (300 DPI)
    fig1, _ = plot_coefficient(
        res_reg,
        exact=q_exact,
        title=r"Recovered $q(t)$ from noisy integral data ($2\%$ noise)",
        save_path=os.path.join(out_dir, "fig1_q_recovered"),
        formats=("pdf", "png"),
        dpi=300,
        close=True,
    )

    # Compare regularization levels on one axes
    fig2, _ = plot_comparison(
        dom.t,
        curves=[
            (r"Unregularized ($\lambda = 0$)", res_noreg.q),
            (r"Tikhonov $H^2$ ($\lambda = 10^{-6}$)", res_reg.q),
        ],
        exact=q_exact,
        title="Effect of Tikhonov regularization under 2% noise",
        save_path=os.path.join(out_dir, "fig2_reg_comparison"),
        formats=("pdf", "png"),
        close=True,
    )

    # Observation fit + residual panel
    fig3, _ = plot_observations(
        res_reg,
        exact_data=h_exact,
        title="Integral observation fit and residual",
        save_path=os.path.join(out_dir, "fig3_observations.png"),
        close=True,
    )

    # 3-panel summary figure + 2D field heatmap
    fig4, _ = plot_summary(
        res_reg,
        q_exact=q_exact,
        u_exact=u_exact,
        save_path=os.path.join(out_dir, "fig4_summary"),
        formats=("pdf", "png"),
        close=True,
    )
    fig5, _ = plot_field(
        res_reg,
        u_exact=u_exact,
        kind="both",
        save_path=os.path.join(out_dir, "fig5_field_both.png"),
        close=True,
    )

    print("Saved publication figures:")
    for f in (fig1, fig2, fig3, fig4, fig5):
        print(" ", [str(p) for p in f.saved_paths])


if __name__ == "__main__":
    main()
