"""High-level InverseProblem class supporting CG, L-BFGS-B, and least_squares
with L2, H1, and H2 Tikhonov regularization.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.optimize import least_squares, minimize

from .adjoint import adjoint_solve, gradient_wrt_f, gradient_wrt_q, gradient_wrt_qx
from .bcs import BC, assemble_spatial_operator
from .domain import ArrayOrFn1D, ArrayOrFn2D, Domain1D
from .forward import forward_solve
from .kernels import Kernel
from .observations import Observation


@dataclass
class InverseResult:
    """Container for inverse and forward problem results."""

    q: np.ndarray
    f: np.ndarray
    u: np.ndarray
    t: np.ndarray
    x: np.ndarray
    cost: float
    nit: int
    nfev: int
    success: bool
    message: str
    obs_pred: List[np.ndarray]
    obs_data: List[np.ndarray]
    qx: Optional[np.ndarray] = None


def _build_interp_matrix(grid_fine: np.ndarray, K: Optional[int]) -> Tuple[np.ndarray, float, int]:
    """Build linear interpolation matrix W: (N + 1, K + 1) from coarse to fine 1D grid."""
    N = grid_fine.shape[0] - 1
    L_end = float(grid_fine[-1])
    if K is None or K >= N:
        return np.eye(N + 1, dtype=float), L_end / N, N
    if K < 2:
        raise ValueError("Coarse grid parameter K must be at least 2 (or None for full fine grid).")
    grid_coarse = np.linspace(0.0, L_end, K + 1, dtype=float)
    W = np.zeros((N + 1, K + 1), dtype=float)
    for k in range(K + 1):
        ek = np.zeros(K + 1, dtype=float)
        ek[k] = 1.0
        W[:, k] = np.interp(grid_fine, grid_coarse, ek)
    return W, L_end / K, K


def _tikhonov_cost_and_grad(
    vc: np.ndarray,
    reg: Optional[str],
    reg_alpha: float,
    dt_c: float,
) -> Tuple[float, np.ndarray]:
    """Compute Tikhonov penalty 0.5 * reg_alpha * ||D vc||^2 * dt_c and its exact gradient."""
    grad = np.zeros_like(vc)
    if reg is None or reg_alpha <= 0.0:
        return 0.0, grad

    kind = reg.upper()
    if kind == "L2":
        cost = 0.5 * reg_alpha * float(np.sum(vc**2)) * dt_c
        grad = (reg_alpha * dt_c) * vc
        return cost, grad

    if kind == "H1":
        dv = np.diff(vc) / dt_c
        cost = 0.5 * reg_alpha * float(np.sum(dv**2)) * dt_c
        c = reg_alpha / dt_c
        d1 = vc[1:] - vc[:-1]
        grad[:-1] -= c * d1
        grad[1:] += c * d1
        return cost, grad

    if kind == "H2":
        if vc.shape[0] < 3:
            raise ValueError("H2 regularization requires at least 3 parameter nodes (K >= 2).")
        d2v = np.diff(vc, n=2) / (dt_c * dt_c)
        cost = 0.5 * reg_alpha * float(np.sum(d2v**2)) * dt_c
        c = reg_alpha / (dt_c**3)
        d2 = vc[2:] - 2.0 * vc[1:-1] + vc[:-2]
        grad[:-2] += c * d2
        grad[1:-1] -= 2.0 * c * d2
        grad[2:] += c * d2
        return cost, grad

    raise ValueError(f"Unknown regularization kind '{reg}'. Choose 'L2', 'H1', 'H2', or None.")


def _tikhonov_residual(vc: np.ndarray, reg: Optional[str], reg_alpha: float, dt_c: float) -> np.ndarray:
    """Residual vector r_reg such that 0.5 * sum(r_reg^2) equals _tikhonov_cost_and_grad cost."""
    if reg is None or reg_alpha <= 0.0:
        return np.empty(0, dtype=float)
    scale = np.sqrt(reg_alpha * dt_c)
    kind = reg.upper()
    if kind == "L2":
        return scale * vc
    if kind == "H1":
        return scale * (np.diff(vc) / dt_c)
    if kind == "H2":
        return scale * (np.diff(vc, n=2) / (dt_c * dt_c))
    raise ValueError(f"Unknown regularization kind '{reg}'. Choose 'L2', 'H1', 'H2', or None.")


class InverseProblem:
    """General 1D nonlocal/parabolic direct and inverse heat problem solver.

    Models:
        D_t^{(k)} u(x, t) - kappa * u_xx(x, t) + (q(t) + qx(x)) u(x, t) = F(x, t) + f(t) g(x),
        x in (0, L),  t in (0, T],
    subject to arbitrary linear BCs (Dirichlet, Neumann, Robin) at x=0 and x=L,
    initial condition u(x, 0) = phi(x), and one or more observations (time-series or final_time).
    """

    def __init__(
        self,
        domain: Domain1D,
        kernel: Optional[Kernel] = None,
        bc_left: Optional[BC] = None,
        bc_right: Optional[BC] = None,
        phi: ArrayOrFn1D = 0.0,
        F: ArrayOrFn2D = 0.0,
        g: ArrayOrFn1D = 0.0,
        obs: Optional[Union[Observation, Sequence[Observation]]] = None,
        kappa: float = 1.0,
    ) -> None:
        self.domain = domain
        self.kernel = kernel if kernel is not None else Kernel.classical(1.0)
        self.bc_left = bc_left if bc_left is not None else BC.dirichlet(0.0)
        self.bc_right = bc_right if bc_right is not None else BC.dirichlet(0.0)
        self.kappa = float(kappa)

        self.phi_full = self.domain.eval_space(phi)
        self.F_full = self.domain.eval_spacetime(F)
        self.g_full = self.domain.eval_space(g)
        self.w = self.kernel.weights(self.domain.dt, self.domain.Nt)

        (
            self.dl_L,
            self.d_L,
            self.du_L,
            self.b_bc,
            self.s_act,
            self.g_left,
            self.g_right,
        ) = assemble_spatial_operator(self.domain, self.bc_left, self.bc_right, self.kappa)

        if obs is None:
            self.observations: List[Observation] = []
        elif isinstance(obs, Observation):
            self.observations = [obs]
        else:
            self.observations = list(obs)

        self._obs_built: List[Tuple[Optional[np.ndarray], np.ndarray, float]] = []
        for ob in self.observations:
            c_full, h_arr = ob.build(self.domain)
            self._obs_built.append((c_full, h_arr, ob.weight))

    def solve_direct(
        self,
        q: ArrayOrFn1D = 0.0,
        f: ArrayOrFn1D = 0.0,
        qx: ArrayOrFn1D = 0.0,
    ) -> np.ndarray:
        """Solve the forward PDE for given q(t), qx(x), and f(t), returning u of shape (Nt + 1, Nx + 1)."""
        q_arr = self.domain.eval_time(q)
        f_arr = self.domain.eval_time(f)
        qx_arr = self.domain.eval_space(qx)
        return forward_solve(
            q_arr,
            f_arr,
            self.phi_full,
            self.F_full,
            self.g_full,
            self.w,
            self.dl_L,
            self.d_L,
            self.du_L,
            self.b_bc,
            self.s_act,
            self.g_left,
            self.g_right,
            qx_act=qx_arr[self.s_act],
        )

    def evaluate_observations(self, u_full: np.ndarray) -> List[np.ndarray]:
        """Evaluate all configured observation functionals on a temperature field u_full."""
        preds: List[np.ndarray] = []
        for c_full, _, _ in self._obs_built:
            preds.append(u_full[-1].copy() if c_full is None else (u_full @ c_full))
        return preds

    @staticmethod
    def _init_coarse_guess_1d(guess: ArrayOrFn1D, fine_grid: np.ndarray, K_eff: int) -> np.ndarray:
        g_c = np.linspace(0.0, float(fine_grid[-1]), K_eff + 1, dtype=float)
        if callable(guess):
            arr = np.asarray(guess(g_c), dtype=float)
            return np.full(K_eff + 1, float(arr), dtype=float) if arr.shape == () else arr.copy()
        if np.ndim(guess) == 0:
            return np.full(K_eff + 1, float(guess), dtype=float)
        arr = np.asarray(guess, dtype=float)
        if arr.shape == (K_eff + 1,):
            return arr.copy()
        if arr.shape == fine_grid.shape:
            return np.interp(g_c, fine_grid, arr)
        raise ValueError(f"Initial guess must be scalar, callable, or length {K_eff + 1} (got {arr.shape}).")

    def _init_coarse_guess(self, guess: ArrayOrFn1D, K_eff: int) -> np.ndarray:
        return self._init_coarse_guess_1d(guess, self.domain.t, K_eff)

    def _misfit_and_adjoint_rhs(self, u_full: np.ndarray) -> Tuple[float, np.ndarray, List[np.ndarray]]:
        if not self._obs_built:
            raise RuntimeError("At least one Observation is required to solve an inverse problem.")
        dt, dx = self.domain.dt, self.domain.dx
        m_act = self.d_L.shape[0]
        adj_rhs = np.zeros((self.domain.Nt + 1, m_act), dtype=float)
        misfit_cost = 0.0
        res_list: List[np.ndarray] = []

        for c_full, h_arr, weight in self._obs_built:
            if c_full is None:
                res = u_full[-1, self.s_act] - h_arr[self.s_act]
                res_list.append(res)
                misfit_cost += 0.5 * weight * dx * float(np.sum(res**2))
                adj_rhs[-1] += (dx * weight) * res
            else:
                pred = u_full @ c_full
                res = pred - h_arr
                res_list.append(res)
                misfit_cost += 0.5 * weight * float(np.sum(res**2)) * dt
                c_act = c_full[self.s_act]
                adj_rhs += (dt * weight) * res[:, None] * c_act[None, :]

        return misfit_cost, adj_rhs, res_list

    def _misfit_residual_parts(self, u_full: np.ndarray) -> List[np.ndarray]:
        dt, dx = self.domain.dt, self.domain.dx
        parts: List[np.ndarray] = []
        for c_full, h_arr, weight in self._obs_built:
            if c_full is None:
                parts.append(np.sqrt(weight * dx) * (u_full[-1, self.s_act] - h_arr[self.s_act]))
            else:
                parts.append(np.sqrt(weight * dt) * ((u_full @ c_full) - h_arr))
        return parts

    def solve_q(
        self,
        q0: ArrayOrFn1D = 1.0,
        f_known: ArrayOrFn1D = 0.0,
        K: Optional[int] = 25,
        reg: Optional[str] = "H2",
        reg_alpha: float = 1e-7,
        method: str = "CG",
        maxiter: int = 500,
        tol: float = 1e-9,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> InverseResult:
        """Recover unknown reaction/heat-capacity coefficient q(t)."""
        W, dt_c, K_eff = _build_interp_matrix(self.domain.t, K)
        qc0 = self._init_coarse_guess(q0, K_eff)
        f_arr = self.domain.eval_time(f_known)
        dt = self.domain.dt

        def obj_and_grad(qc: np.ndarray) -> Tuple[float, np.ndarray]:
            q_fine = W @ qc
            u_full = self.solve_direct(q=q_fine, f=f_arr)
            J_mis, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
            J_reg, g_reg = _tikhonov_cost_and_grad(qc, reg, reg_alpha, dt_c)

            p = adjoint_solve(q_fine, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L)
            gq_fine = gradient_wrt_q(p, u_full, self.s_act)
            return J_mis + J_reg, (W.T @ gq_fine) + g_reg

        def res_vec(qc: np.ndarray) -> np.ndarray:
            q_fine = W @ qc
            u_full = self.solve_direct(q=q_fine, f=f_arr)
            parts = self._misfit_residual_parts(u_full)
            r_reg = _tikhonov_residual(qc, reg, reg_alpha, dt_c)
            if r_reg.size > 0:
                parts.append(r_reg)
            return np.concatenate(parts)

        qc_opt, cost, nit, nfev, ok, msg = self._run_optimizer(
            qc0, obj_and_grad, res_vec, method, maxiter, tol, bounds
        )
        q_rec = W @ qc_opt
        u_rec = self.solve_direct(q=q_rec, f=f_arr)
        return InverseResult(
            q=q_rec,
            f=f_arr,
            u=u_rec,
            t=self.domain.t,
            x=self.domain.x,
            cost=cost,
            nit=nit,
            nfev=nfev,
            success=ok,
            message=msg,
            obs_pred=self.evaluate_observations(u_rec),
            obs_data=[h_arr.copy() for (_, h_arr, _) in self._obs_built],
        )

    def solve_f(
        self,
        f0: ArrayOrFn1D = 1.0,
        q_known: ArrayOrFn1D = 0.0,
        K: Optional[int] = 25,
        reg: Optional[str] = "H2",
        reg_alpha: float = 1e-7,
        method: str = "CG",
        maxiter: int = 500,
        tol: float = 1e-9,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> InverseResult:
        """Recover unknown source intensity f(t) multiplying known spatial profile g(x)."""
        if np.all(np.abs(self.g_full[self.s_act]) < 1e-15):
            raise ValueError("Spatial source profile g(x) is identically zero on active nodes.")
        W, dt_c, K_eff = _build_interp_matrix(self.domain.t, K)
        fc0 = self._init_coarse_guess(f0, K_eff)
        q_arr = self.domain.eval_time(q_known)
        dt = self.domain.dt

        def obj_and_grad(fc: np.ndarray) -> Tuple[float, np.ndarray]:
            f_fine = W @ fc
            u_full = self.solve_direct(q=q_arr, f=f_fine)
            J_mis, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
            J_reg, g_reg = _tikhonov_cost_and_grad(fc, reg, reg_alpha, dt_c)

            p = adjoint_solve(q_arr, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L)
            gf_fine = gradient_wrt_f(p, self.g_full, self.s_act)
            return J_mis + J_reg, (W.T @ gf_fine) + g_reg

        def res_vec(fc: np.ndarray) -> np.ndarray:
            f_fine = W @ fc
            u_full = self.solve_direct(q=q_arr, f=f_fine)
            parts = self._misfit_residual_parts(u_full)
            r_reg = _tikhonov_residual(fc, reg, reg_alpha, dt_c)
            if r_reg.size > 0:
                parts.append(r_reg)
            return np.concatenate(parts)

        fc_opt, cost, nit, nfev, ok, msg = self._run_optimizer(
            fc0, obj_and_grad, res_vec, method, maxiter, tol, bounds
        )
        f_rec = W @ fc_opt
        u_rec = self.solve_direct(q=q_arr, f=f_rec)
        return InverseResult(
            q=q_arr,
            f=f_rec,
            u=u_rec,
            t=self.domain.t,
            x=self.domain.x,
            cost=cost,
            nit=nit,
            nfev=nfev,
            success=ok,
            message=msg,
            obs_pred=self.evaluate_observations(u_rec),
            obs_data=[h_arr.copy() for (_, h_arr, _) in self._obs_built],
        )

    def solve_qf(
        self,
        q0: ArrayOrFn1D = 1.0,
        f0: ArrayOrFn1D = 1.0,
        K: Optional[int] = 25,
        reg: Optional[str] = "H2",
        reg_alpha: float = 1e-7,
        method: str = "L-BFGS-B",
        maxiter: int = 800,
        tol: float = 1e-10,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> InverseResult:
        """Simultaneously recover both q(t) and f(t) from two or more observations."""
        if len(self._obs_built) < 2:
            raise ValueError("Simultaneous recovery of (q, f) requires at least 2 observations.")
        if np.all(np.abs(self.g_full[self.s_act]) < 1e-15):
            raise ValueError("Spatial source profile g(x) is identically zero on active nodes.")

        W, dt_c, K_eff = _build_interp_matrix(self.domain.t, K)
        n_c = K_eff + 1
        theta0 = np.concatenate([self._init_coarse_guess(q0, K_eff), self._init_coarse_guess(f0, K_eff)])
        dt = self.domain.dt

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            qc, fc = theta[:n_c], theta[n_c:]
            q_fine, f_fine = W @ qc, W @ fc
            u_full = self.solve_direct(q=q_fine, f=f_fine)
            J_mis, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
            Jq_reg, gq_reg = _tikhonov_cost_and_grad(qc, reg, reg_alpha, dt_c)
            Jf_reg, gf_reg = _tikhonov_cost_and_grad(fc, reg, reg_alpha, dt_c)

            p = adjoint_solve(q_fine, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L)
            gq_fine = gradient_wrt_q(p, u_full, self.s_act)
            gf_fine = gradient_wrt_f(p, self.g_full, self.s_act)
            grad = np.concatenate([(W.T @ gq_fine) + gq_reg, (W.T @ gf_fine) + gf_reg])
            return J_mis + Jq_reg + Jf_reg, grad

        def res_vec(theta: np.ndarray) -> np.ndarray:
            qc, fc = theta[:n_c], theta[n_c:]
            u_full = self.solve_direct(q=W @ qc, f=W @ fc)
            parts = self._misfit_residual_parts(u_full)
            rq = _tikhonov_residual(qc, reg, reg_alpha, dt_c)
            rf = _tikhonov_residual(fc, reg, reg_alpha, dt_c)
            if rq.size > 0:
                parts.extend([rq, rf])
            return np.concatenate(parts)

        th_opt, cost, nit, nfev, ok, msg = self._run_optimizer(
            theta0, obj_and_grad, res_vec, method, maxiter, tol, bounds
        )
        q_rec = W @ th_opt[:n_c]
        f_rec = W @ th_opt[n_c:]
        u_rec = self.solve_direct(q=q_rec, f=f_rec)
        return InverseResult(
            q=q_rec,
            f=f_rec,
            u=u_rec,
            t=self.domain.t,
            x=self.domain.x,
            cost=cost,
            nit=nit,
            nfev=nfev,
            success=ok,
            message=msg,
            obs_pred=self.evaluate_observations(u_rec),
            obs_data=[h_arr.copy() for (_, h_arr, _) in self._obs_built],
        )

    def solve_qx(
        self,
        qx0: ArrayOrFn1D = 1.0,
        q_known: ArrayOrFn1D = 0.0,
        f_known: ArrayOrFn1D = 0.0,
        Kx: Optional[int] = 20,
        reg: Optional[str] = "H2",
        reg_alpha: float = 1e-7,
        method: str = "CG",
        maxiter: int = 500,
        tol: float = 1e-9,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> InverseResult:
        """Recover spatially dependent reaction/heat-capacity coefficient qx(x)."""
        Wx, dx_c, K_eff = _build_interp_matrix(self.domain.x, Kx)
        qxc0 = self._init_coarse_guess_1d(qx0, self.domain.x, K_eff)
        q_arr = self.domain.eval_time(q_known)
        f_arr = self.domain.eval_time(f_known)

        def obj_and_grad(qxc: np.ndarray) -> Tuple[float, np.ndarray]:
            qx_fine = Wx @ qxc
            qx_act = qx_fine[self.s_act]
            u_full = self.solve_direct(q=q_arr, f=f_arr, qx=qx_fine)
            J_mis, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
            J_reg, g_reg = _tikhonov_cost_and_grad(qxc, reg, reg_alpha, dx_c)

            p = adjoint_solve(q_arr, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L, qx_act=qx_act)
            gqx_fine = gradient_wrt_qx(p, u_full, self.s_act)
            return J_mis + J_reg, (Wx.T @ gqx_fine) + g_reg

        def res_vec(qxc: np.ndarray) -> np.ndarray:
            qx_fine = Wx @ qxc
            u_full = self.solve_direct(q=q_arr, f=f_arr, qx=qx_fine)
            parts = self._misfit_residual_parts(u_full)
            r_reg = _tikhonov_residual(qxc, reg, reg_alpha, dx_c)
            if r_reg.size > 0:
                parts.append(r_reg)
            return np.concatenate(parts)

        qxc_opt, cost, nit, nfev, ok, msg = self._run_optimizer(
            qxc0, obj_and_grad, res_vec, method, maxiter, tol, bounds
        )
        qx_rec = Wx @ qxc_opt
        u_rec = self.solve_direct(q=q_arr, f=f_arr, qx=qx_rec)
        return InverseResult(
            q=q_arr,
            f=f_arr,
            u=u_rec,
            t=self.domain.t,
            x=self.domain.x,
            cost=cost,
            nit=nit,
            nfev=nfev,
            success=ok,
            message=msg,
            obs_pred=self.evaluate_observations(u_rec),
            obs_data=[h_arr.copy() for (_, h_arr, _) in self._obs_built],
            qx=qx_rec,
        )

    def check_gradient_qx(
        self,
        qx_test: ArrayOrFn1D = 1.0,
        q_test: ArrayOrFn1D = 0.0,
        f_test: ArrayOrFn1D = 0.0,
        eps: float = 1e-6,
    ) -> float:
        """Compare exact discrete adjoint gradient wrt spatial qx(x) against central finite differences."""
        qx_arr = self.domain.eval_space(qx_test)
        q_arr = self.domain.eval_time(q_test)
        f_arr = self.domain.eval_time(f_test)

        u_full = self.solve_direct(q=q_arr, f=f_arr, qx=qx_arr)
        _, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
        p = adjoint_solve(q_arr, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L, qx_act=qx_arr[self.s_act])
        gqx_adj = gradient_wrt_qx(p, u_full, self.s_act)

        act_indices = np.arange(self.domain.Nx + 1)[self.s_act]
        sample = np.unique([act_indices[0], act_indices[1], act_indices[len(act_indices) // 2], act_indices[-2], act_indices[-1]])
        err_qx, norm_qx = 0.0, 1e-30
        for idx in sample:
            qp, qm = qx_arr.copy(), qx_arr.copy()
            qp[idx] += eps
            qm[idx] -= eps
            Jp = self._misfit_and_adjoint_rhs(self.solve_direct(q=q_arr, f=f_arr, qx=qp))[0]
            Jm = self._misfit_and_adjoint_rhs(self.solve_direct(q=q_arr, f=f_arr, qx=qm))[0]
            fd_qx = (Jp - Jm) / (2.0 * eps)
            err_qx = max(err_qx, abs(gqx_adj[idx] - fd_qx))
            norm_qx = max(norm_qx, abs(fd_qx))
        return err_qx / norm_qx

    def check_gradient(
        self,
        q_test: ArrayOrFn1D = 1.0,
        f_test: ArrayOrFn1D = 1.0,
        eps: float = 1e-6,
    ) -> Tuple[float, float]:
        """Compare exact discrete adjoint gradients (wrt q and f) against central finite differences.

        Returns
        -------
        rel_err_q, rel_err_f : tuple of float
            Maximum relative discrepancy between adjoint and finite-difference gradients.
        """
        q_arr = self.domain.eval_time(q_test)
        f_arr = self.domain.eval_time(f_test)

        u_full = self.solve_direct(q=q_arr, f=f_arr)
        _, adj_rhs, _ = self._misfit_and_adjoint_rhs(u_full)
        p = adjoint_solve(q_arr, adj_rhs, self.w, self.dl_L, self.d_L, self.du_L)
        gq_adj = gradient_wrt_q(p, u_full, self.s_act)
        gf_adj = gradient_wrt_f(p, self.g_full, self.s_act)

        indices = np.unique([0, 1, self.domain.Nt // 2, self.domain.Nt - 1, self.domain.Nt])
        err_q, norm_q = 0.0, 1e-30
        err_f, norm_f = 0.0, 1e-30
        for idx in indices:
            qp, qm = q_arr.copy(), q_arr.copy()
            qp[idx] += eps
            qm[idx] -= eps
            Jp = self._misfit_and_adjoint_rhs(self.solve_direct(q=qp, f=f_arr))[0]
            Jm = self._misfit_and_adjoint_rhs(self.solve_direct(q=qm, f=f_arr))[0]
            fd_q = (Jp - Jm) / (2.0 * eps)
            err_q = max(err_q, abs(gq_adj[idx] - fd_q))
            norm_q = max(norm_q, abs(fd_q))

            if np.any(np.abs(self.g_full[self.s_act]) > 1e-15):
                fp, fm = f_arr.copy(), f_arr.copy()
                fp[idx] += eps
                fm[idx] -= eps
                Jfp = self._misfit_and_adjoint_rhs(self.solve_direct(q=q_arr, f=fp))[0]
                Jfm = self._misfit_and_adjoint_rhs(self.solve_direct(q=q_arr, f=fm))[0]
                fd_f = (Jfp - Jfm) / (2.0 * eps)
                err_f = max(err_f, abs(gf_adj[idx] - fd_f))
                norm_f = max(norm_f, abs(fd_f))

        return err_q / norm_q, err_f / norm_f

    @staticmethod
    def _run_optimizer(
        x0: np.ndarray,
        obj_and_grad,
        res_vec,
        method: str,
        maxiter: int,
        tol: float,
        bounds: Optional[Tuple[float, float]],
    ) -> Tuple[np.ndarray, float, int, int, bool, str]:
        m_norm = method.strip().lower()
        if m_norm in ("least_squares", "lsq", "trf"):
            lsq_bounds = (-np.inf, np.inf) if bounds is None else bounds
            sol = least_squares(
                res_vec,
                x0,
                method="trf",
                bounds=lsq_bounds,
                ftol=tol,
                xtol=tol,
                gtol=tol,
                max_nfev=maxiter,
            )
            return sol.x, float(sol.cost), int(sol.nfev), int(sol.nfev), bool(sol.success), str(sol.message)

        if m_norm == "cg":
            if bounds is not None:
                raise ValueError("Method 'CG' does not support bounds; use 'L-BFGS-B' or 'least_squares'.")
            sol = minimize(
                obj_and_grad,
                x0,
                method="CG",
                jac=True,
                options={"gtol": tol, "maxiter": maxiter},
            )
            return sol.x, float(sol.fun), int(sol.nit), int(sol.nfev), bool(sol.success), str(sol.message)

        if m_norm in ("l-bfgs-b", "lbfgsb", "lbfgs"):
            bnds = None if bounds is None else [bounds] * x0.shape[0]
            sol = minimize(
                obj_and_grad,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bnds,
                options={"ftol": tol * 1e-3, "gtol": tol, "maxiter": maxiter},
            )
            return sol.x, float(sol.fun), int(sol.nit), int(sol.nfev), bool(sol.success), str(sol.message)

        raise ValueError(f"Unsupported optimizer '{method}'. Choose 'CG', 'L-BFGS-B', or 'least_squares'.")
