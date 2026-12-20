"""Exact Discrete Adjoint solver (Discretize-then-Optimize) using L_act^T and observation vectors c."""

from __future__ import annotations
from typing import Optional
import numpy as np
from .forward import thomas_solve


def adjoint_solve(
    q: np.ndarray,
    adj_rhs_act: np.ndarray,
    w: np.ndarray,
    dl_L: np.ndarray,
    d_L: np.ndarray,
    du_L: np.ndarray,
    qx_act: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve the exact discrete adjoint system backward in time (k = Nt -> 1):

        ((w[0] + q[k]) I + diag(qx_act) - L_act^T) p^k
            = adj_rhs_act[k] + sum_{n=k+1}^{Nt} (w[n-k-1] - w[n-k]) p^n.

    Notice that taking the transpose L_act^T of a tridiagonal matrix simply swaps its
    subdiagonal dl_L and superdiagonal du_L.

    Returns
    -------
    p : ndarray, shape (Nt + 1, m_act)
        Discrete adjoint vectors at steps k = 1 .. Nt (p[0] = 0).
    """
    Nt = w.shape[0]
    m_act = d_L.shape[0]
    p = np.zeros((Nt + 1, m_act), dtype=float)

    dw = np.zeros(Nt, dtype=float)
    if Nt > 1:
        dw[1:] = w[:-1] - w[1:]

    # Transpose of A_k = (w[0] + q[k]) I + diag(qx_act) - L_act swaps subdiagonal and superdiagonal
    sub_T = -du_L
    sup_T = -dl_L
    d_eff = d_L if qx_act is None else (d_L - qx_act)

    for k in range(Nt, 0, -1):
        rhs = adj_rhs_act[k].copy()
        if k < Nt:
            rhs += np.dot(dw[1:Nt - k + 1], p[k + 1:Nt + 1])

        diag_T = (w[0] + q[k]) - d_eff
        p[k] = thomas_solve(sub_T, diag_T, sup_T, rhs)

    return p


def gradient_wrt_q(p: np.ndarray, u_full: np.ndarray, s_act: slice) -> np.ndarray:
    """Exact discrete misfit gradient dJ_misfit / dq(t_k) = -(p^k)^T u_act^k for k = 1..Nt."""
    grad = np.zeros(u_full.shape[0], dtype=float)
    grad[1:] = -np.sum(p[1:] * u_full[1:, s_act], axis=1)
    return grad


def gradient_wrt_qx(p: np.ndarray, u_full: np.ndarray, s_act: slice) -> np.ndarray:
    """Exact discrete misfit gradient dJ_misfit / dq(x_i) = -sum_{k=1}^{Nt} p_i^k u_i^k for active i."""
    grad = np.zeros(u_full.shape[1], dtype=float)
    grad[s_act] = -np.sum(p[1:] * u_full[1:, s_act], axis=0)
    return grad


def gradient_wrt_f(p: np.ndarray, g_full: np.ndarray, s_act: slice) -> np.ndarray:
    """Exact discrete misfit gradient dJ_misfit / df_k = +(p^k)^T g_act for k = 1..Nt."""
    grad = np.zeros(p.shape[0], dtype=float)
    grad[1:] = np.dot(p[1:], g_full[s_act])
    return grad
