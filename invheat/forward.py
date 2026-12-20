"""Implicit L1 finite-difference forward solver and general O(N) Thomas tridiagonal solver."""

from __future__ import annotations
from typing import Optional
import numpy as np


def thomas_solve(dl: np.ndarray, d: np.ndarray, du: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a general (possibly non-symmetric) tridiagonal system A x = rhs in O(m) operations.

    Parameters
    ----------
    dl : ndarray, shape (m - 1,)
        Subdiagonal entries A[i+1, i] for i = 0 .. m - 2.
    d : ndarray, shape (m,)
        Main diagonal entries A[i, i] for i = 0 .. m - 1.
    du : ndarray, shape (m - 1,)
        Superdiagonal entries A[i, i+1] for i = 0 .. m - 2.
    rhs : ndarray, shape (m,)
        Right-hand side vector.
    """
    m = d.shape[0]
    if m == 1:
        return np.array([rhs[0] / d[0]], dtype=float)

    cp = np.empty(m - 1, dtype=float)
    dp = np.empty(m, dtype=float)

    cp[0] = du[0] / d[0]
    dp[0] = rhs[0] / d[0]
    for i in range(1, m - 1):
        denom = d[i] - dl[i - 1] * cp[i - 1]
        cp[i] = du[i] / denom
        dp[i] = (rhs[i] - dl[i - 1] * dp[i - 1]) / denom

    dp[m - 1] = (rhs[m - 1] - dl[m - 2] * dp[m - 2]) / (d[m - 1] - dl[m - 2] * cp[m - 2])

    x = np.empty(m, dtype=float)
    x[m - 1] = dp[m - 1]
    for i in range(m - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def forward_solve(
    q: np.ndarray,
    f: np.ndarray,
    phi_full: np.ndarray,
    F_full: np.ndarray,
    g_full: np.ndarray,
    w: np.ndarray,
    dl_L: np.ndarray,
    d_L: np.ndarray,
    du_L: np.ndarray,
    b_bc: np.ndarray,
    s_act: slice,
    g_left: Optional[np.ndarray] = None,
    g_right: Optional[np.ndarray] = None,
    qx_act: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve D_t^{(k)} u - kappa u_xx + (q(t) + qx(x)) u = F(x, t) + f(t) g(x) implicitly for n = 1..Nt.

    At each step n = 1 .. Nt, solves on active nodes:
        ((w[0] + q[n]) I + diag(qx_act) - L_act) u_act^n
            = w[0] u_act^{n-1} - sum_{j=1}^{n-1} w[n-j] (u_act^j - u_act^{j-1})
              + F_act^n + f[n] g_act + b_bc^n.

    Returns
    -------
    u_full : ndarray, shape (Nt + 1, Nx + 1)
        Full space-time temperature field including boundary nodes.
    """
    Nt = w.shape[0]
    Nx_plus_1 = phi_full.shape[0]
    u_full = np.zeros((Nt + 1, Nx_plus_1), dtype=float)
    u_full[0] = phi_full

    u_prev = u_full[0, s_act].copy()
    m_act = u_prev.shape[0]
    du_hist = np.zeros((Nt, m_act), dtype=float)

    F_act = F_full[:, s_act]
    g_act = g_full[s_act]

    sub = -dl_L
    sup = -du_L
    d_eff = d_L if qx_act is None else (d_L - qx_act)

    for n in range(1, Nt + 1):
        rhs = w[0] * u_prev + F_act[n] + f[n] * g_act + b_bc[n]
        if n > 1:
            rhs -= np.dot(w[n - 1:0:-1], du_hist[:n - 1])

        diag = (w[0] + q[n]) - d_eff
        u_new = thomas_solve(sub, diag, sup, rhs)

        du_hist[n - 1] = u_new - u_prev
        u_full[n, s_act] = u_new
        if g_left is not None:
            u_full[n, 0] = g_left[n]
        if g_right is not None:
            u_full[n, -1] = g_right[n]
        u_prev = u_new

    return u_full
