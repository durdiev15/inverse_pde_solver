"""Boundary conditions (Dirichlet, Neumann, Robin) and tridiagonal spatial operator assembly.

Boundary condition convention at endpoint x_b in {0, L}:
- Dirichlet:  u(x_b, t) = g(t)
- Neumann:    u_x(x_b, t) = g(t)             (special case of Robin with a=0, b=1)
- Robin:      a * u(x_b, t) + b * u_x(x_b, t) = g(t)   (b != 0)

Assembles the second-order finite-difference approximation of kappa * u_xx on the active unknowns:
    kappa * u_xx(x_act, t_n) ≈ L_act @ u_act^n + b_bc^n.
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from .domain import ArrayOrFn1D, Domain1D


class BC:
    """Linear boundary condition at x = 0 or x = L."""

    def __init__(self, kind: str, a: float = 0.0, b: float = 0.0, value: ArrayOrFn1D = 0.0) -> None:
        if kind not in ("dirichlet", "robin"):
            raise ValueError(f"Unsupported BC kind: {kind}")
        if kind == "robin" and abs(b) < 1e-15:
            raise ValueError("Robin/Neumann BC requires b != 0 (use BC.dirichlet when b == 0).")
        self.kind = kind
        self.a = float(a)
        self.b = float(b)
        self.value = value

    @classmethod
    def dirichlet(cls, value: ArrayOrFn1D = 0.0) -> "BC":
        """Prescribe temperature u(x_b, t) = value(t)."""
        return cls(kind="dirichlet", a=1.0, b=0.0, value=value)

    @classmethod
    def neumann(cls, value: ArrayOrFn1D = 0.0) -> "BC":
        """Prescribe spatial derivative u_x(x_b, t) = value(t)."""
        return cls(kind="robin", a=0.0, b=1.0, value=value)

    @classmethod
    def robin(cls, a: float, b: float, value: ArrayOrFn1D = 0.0) -> "BC":
        """Prescribe general Robin condition a * u(x_b, t) + b * u_x(x_b, t) = value(t)."""
        return cls(kind="robin", a=a, b=b, value=value)

    def __repr__(self) -> str:
        if self.kind == "dirichlet":
            return "BC.dirichlet(...)"
        if self.a == 0.0 and self.b == 1.0:
            return "BC.neumann(...)"
        return f"BC.robin(a={self.a}, b={self.b})"


def assemble_spatial_operator(
    domain: Domain1D,
    bc_left: BC,
    bc_right: BC,
    kappa: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, slice, Optional[np.ndarray], Optional[np.ndarray]]:
    """Assemble tridiagonal diagonals (dl, d, du) of kappa*D_xx and boundary RHS vector b_bc.

    Returns
    -------
    dl : ndarray, shape (m_act - 1,)
        Subdiagonal of L_act.
    d : ndarray, shape (m_act,)
        Main diagonal of L_act.
    du : ndarray, shape (m_act - 1,)
        Superdiagonal of L_act.
    b_bc : ndarray, shape (Nt + 1, m_act)
        Time-dependent boundary contribution added to the forward PDE RHS.
    s_act : slice
        Slice mapping full grid (Nx + 1,) to active unknowns (m_act,).
    g_left : ndarray or None
        Prescribed left Dirichlet values u(0, t_n) if bc_left is Dirichlet, else None.
    g_right : ndarray or None
        Prescribed right Dirichlet values u(L, t_n) if bc_right is Dirichlet, else None.
    """
    if kappa <= 0.0:
        raise ValueError("Thermal diffusivity/conductivity kappa must be positive.")

    dx = domain.dx
    c_diff = kappa / (dx * dx)

    i_start = 1 if bc_left.kind == "dirichlet" else 0
    i_end = domain.Nx if bc_right.kind == "dirichlet" else (domain.Nx + 1)
    s_act = slice(i_start, i_end)
    m_act = i_end - i_start

    dl = np.full(max(m_act - 1, 0), c_diff, dtype=float)
    d = np.full(m_act, -2.0 * c_diff, dtype=float)
    du = np.full(max(m_act - 1, 0), c_diff, dtype=float)
    b_bc = np.zeros((domain.Nt + 1, m_act), dtype=float)

    val_L = domain.eval_time(bc_left.value)
    val_R = domain.eval_time(bc_right.value)
    g_left: Optional[np.ndarray] = None
    g_right: Optional[np.ndarray] = None

    # Left boundary x = 0
    if bc_left.kind == "dirichlet":
        g_left = val_L
        b_bc[:, 0] += c_diff * val_L
    else:
        # 2nd-order ghost-point elimination at i = 0: a_L u_0 + b_L (u_1 - u_{-1}) / (2 dx) = val_L
        d[0] = c_diff * (-2.0 + 2.0 * dx * bc_left.a / bc_left.b)
        if m_act > 1:
            du[0] = 2.0 * c_diff
        b_bc[:, 0] += -(2.0 * kappa / (dx * bc_left.b)) * val_L

    # Right boundary x = L
    if bc_right.kind == "dirichlet":
        g_right = val_R
        b_bc[:, -1] += c_diff * val_R
    else:
        # 2nd-order ghost-point elimination at i = Nx: a_R u_Nx + b_R (u_{Nx+1} - u_{Nx-1}) / (2 dx) = val_R
        d[-1] = c_diff * (-2.0 - 2.0 * dx * bc_right.a / bc_right.b)
        if m_act > 1:
            dl[-1] = 2.0 * c_diff
        b_bc[:, -1] += (2.0 * kappa / (dx * bc_right.b)) * val_R

    return dl, d, du, b_bc, s_act, g_left, g_right
