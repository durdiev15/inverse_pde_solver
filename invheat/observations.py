"""Overdetermination / observation functionals L[u(., t)] = h(t).

Every linear observation functional on the spatial grid x_0, ..., x_{Nx} is represented
uniformly as an inner product:
    L_h[u^n] = c_full^T u_full^n.
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from .domain import ArrayOrFn1D, Domain1D


class Observation:
    """Linear spatial observation functional L[u(., t)] = h(t).

    Factory constructors:
    - Observation.point(x0, data):          u(x0, t) = h(t)  (IP1, linear interpolation if off-grid)
    - Observation.integral(omega, data):    int_0^L omega(x) u(x, t) dx = h(t)  (IP2, trapezoidal rule)
    - Observation.flux_left(data):          u_x(0, t) = h(t)  (2nd-order one-sided stencil)
    - Observation.flux_right(data):         u_x(L, t) = h(t)  (2nd-order one-sided stencil)
    - Observation.boundary_left(data):      u(0, t) = h(t)    (for Neumann/Robin problems)
    - Observation.boundary_right(data):     u(L, t) = h(t)    (for Neumann/Robin problems)
    - Observation.final_time(data):         u(x, T) = h(x)    (terminal spatial profile at t = T)
    - Observation.custom(c_full, data):     c_full^T u_full^n = h(t_n)
    """

    def __init__(
        self,
        kind: str,
        data: ArrayOrFn1D,
        weight: float = 1.0,
        x0: Optional[float] = None,
        omega: Optional[ArrayOrFn1D] = None,
        c_custom: Optional[np.ndarray] = None,
    ) -> None:
        if weight <= 0.0:
            raise ValueError("Observation weight must be positive.")
        self.kind = kind
        self.data = data
        self.weight = float(weight)
        self.x0 = x0
        self.omega = omega
        self.c_custom = c_custom

    @classmethod
    def point(cls, x0: float, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Pointwise temperature observation u(x0, t) = h(t) (IP1)."""
        return cls(kind="point", data=data, weight=weight, x0=float(x0))

    @classmethod
    def integral(cls, omega: ArrayOrFn1D, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Weighted spatial integral observation int_0^L omega(x) u(x, t) dx = h(t) (IP2)."""
        return cls(kind="integral", data=data, weight=weight, omega=omega)

    @classmethod
    def flux_left(cls, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Left boundary derivative observation u_x(0, t) = h(t)."""
        return cls(kind="flux_left", data=data, weight=weight)

    @classmethod
    def flux_right(cls, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Right boundary derivative observation u_x(L, t) = h(t)."""
        return cls(kind="flux_right", data=data, weight=weight)

    @classmethod
    def boundary_left(cls, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Left boundary temperature observation u(0, t) = h(t) (useful under Neumann/Robin BC)."""
        return cls(kind="point", data=data, weight=weight, x0=0.0)

    @classmethod
    def boundary_right(cls, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Right boundary temperature observation u(L, t) = h(t) (useful under Neumann/Robin BC)."""
        return cls(kind="boundary_right", data=data, weight=weight)

    @classmethod
    def custom(cls, c_full: np.ndarray, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Custom discrete observation vector c_full of shape (Nx + 1,)."""
        return cls(kind="custom", data=data, weight=weight, c_custom=np.asarray(c_full, dtype=float))

    @classmethod
    def final_time(cls, data: ArrayOrFn1D, weight: float = 1.0) -> "Observation":
        """Final-time spatial observation u(x, T) = h(x) at t = T."""
        return cls(kind="final_time", data=data, weight=weight)

    def build(self, domain: Domain1D) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Build observation operator and target data array h.

        For time-series observations, returns (c_full (Nx + 1,), h_arr (Nt + 1,)).
        For final_time observations, returns (None, h_space (Nx + 1,)).
        """
        if self.kind == "final_time":
            h_space = domain.eval_space(self.data)
            return None, h_space

        c = np.zeros(domain.Nx + 1, dtype=float)
        dx = domain.dx

        if self.kind == "point":
            assert self.x0 is not None
            if not (0.0 - 1e-12 <= self.x0 <= domain.L + 1e-12):
                raise ValueError(f"Observation point x0={self.x0} lies outside [0, {domain.L}].")
            x_clamped = min(max(self.x0, 0.0), domain.L)
            pos = x_clamped / dx
            idx = min(int(np.floor(pos)), domain.Nx - 1)
            theta = pos - idx
            c[idx] = 1.0 - theta
            c[idx + 1] = theta

        elif self.kind == "boundary_right":
            c[-1] = 1.0

        elif self.kind == "integral":
            assert self.omega is not None
            w_arr = domain.eval_space(self.omega)
            quad = np.full(domain.Nx + 1, dx, dtype=float)
            quad[0] = 0.5 * dx
            quad[-1] = 0.5 * dx
            c = quad * w_arr

        elif self.kind == "flux_left":
            # 2nd-order forward difference for u_x(0): (-3 u_0 + 4 u_1 - u_2) / (2 dx)
            c[0] = -3.0 / (2.0 * dx)
            c[1] = 4.0 / (2.0 * dx)
            c[2] = -1.0 / (2.0 * dx)

        elif self.kind == "flux_right":
            # 2nd-order backward difference for u_x(L): (u_{Nx-2} - 4 u_{Nx-1} + 3 u_{Nx}) / (2 dx)
            c[-3] = 1.0 / (2.0 * dx)
            c[-2] = -4.0 / (2.0 * dx)
            c[-1] = 3.0 / (2.0 * dx)

        elif self.kind == "custom":
            assert self.c_custom is not None
            if self.c_custom.shape != (domain.Nx + 1,):
                raise ValueError(
                    f"Custom c_full must have shape ({domain.Nx + 1},), got {self.c_custom.shape}."
                )
            c = self.c_custom.copy()

        else:
            raise ValueError(f"Unknown observation kind: {self.kind}")

        h_arr = domain.eval_time(self.data)
        return c, h_arr

    def __repr__(self) -> str:
        if self.kind == "point":
            return f"Observation.point(x0={self.x0})"
        return f"Observation.{self.kind}()"
