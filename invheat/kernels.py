"""Nonlocal-in-time memory kernels k(t) and L1 convolution weight computation.

Models the nonlocal time derivative:
    (D_t^{(k)} u)(x, t) = d/dt int_0^t k(t - tau) (u(x, tau) - u(x, 0)) dtau.
"""

from __future__ import annotations
import math
from typing import Callable, Optional
import numpy as np


class Kernel:
    """Memory kernel k(t) for the nonlocal time derivative D_t^{(k)}.

    Supports:
    - Classical parabolic derivative: k(t) = k0 * delta(t)  ->  k0 * u_t
    - Pure Caputo fractional derivative: k(t) = a * t^(-alpha) / Gamma(1 - alpha)
    - Mobile/immobile fractional operator: k(t) = k0 * delta(t) + a * t^(-alpha) / Gamma(1 - alpha)
    - Tempered Caputo derivative: k(t) = k0 * delta(t) + a * exp(-lam * t) * t^(-alpha) / Gamma(1 - alpha)
    - Custom callable kernel: k(t) = k0 * delta(t) + k_func(t) for any integrable k_func(t) on (0, T]
    """

    def __init__(
        self,
        kind: str,
        k0: float = 0.0,
        a: float = 0.0,
        alpha: float = 0.5,
        k_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        name: str = "",
    ) -> None:
        if k0 < 0.0 or a < 0.0:
            raise ValueError("Kernel coefficients k0 and a must be non-negative.")
        if kind in ("caputo", "mobile_immobile") and not (0.0 < alpha < 1.0):
            raise ValueError("Fractional order alpha must satisfy 0 < alpha < 1.")
        if kind != "custom" and (k0 + a <= 0.0):
            raise ValueError("At least one of k0 or a must be positive.")
        if kind == "custom" and k_func is None and k0 <= 0.0:
            raise ValueError("Custom kernel requires k_func or k0 > 0.")

        self.kind = kind
        self.k0 = float(k0)
        self.a = float(a)
        self.alpha = float(alpha)
        self.k_func = k_func
        self.name = name or kind

    @classmethod
    def classical(cls, k0: float = 1.0) -> "Kernel":
        """Classical first-order time derivative k0 * du/dt."""
        return cls(kind="classical", k0=k0, a=0.0, alpha=0.5, name=f"classical(k0={k0})")

    @classmethod
    def caputo(cls, alpha: float, a: float = 1.0) -> "Kernel":
        """Pure Caputo fractional derivative a * partial_t^alpha u (0 < alpha < 1)."""
        return cls(kind="caputo", k0=0.0, a=a, alpha=alpha, name=f"caputo(alpha={alpha}, a={a})")

    @classmethod
    def mobile_immobile(cls, k0: float = 1.0, a: float = 1.0, alpha: float = 0.5) -> "Kernel":
        """Mobile/immobile operator k0 * u_t + a * partial_t^alpha u."""
        return cls(
            kind="mobile_immobile",
            k0=k0,
            a=a,
            alpha=alpha,
            name=f"mobile_immobile(k0={k0}, a={a}, alpha={alpha})",
        )

    @classmethod
    def tempered_caputo(cls, alpha: float, lam: float, a: float = 1.0, k0: float = 0.0) -> "Kernel":
        """Tempered fractional kernel k0*delta(t) + a*exp(-lam*t)*t^(-alpha)/Gamma(1-alpha)."""
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must satisfy 0 < alpha < 1.")
        inv_g = a / math.gamma(1.0 - alpha)
        fn = lambda s: inv_g * np.exp(-lam * s) * np.power(s, -alpha)
        return cls(
            kind="custom",
            k0=k0,
            k_func=fn,
            name=f"tempered_caputo(alpha={alpha}, lam={lam}, a={a}, k0={k0})",
        )

    @classmethod
    def custom(
        cls,
        k_func: Callable[[np.ndarray], np.ndarray],
        k0: float = 0.0,
        name: str = "custom",
    ) -> "Kernel":
        """General memory kernel k(t) = k0 * delta(t) + k_func(t), integrated via Gauss quadrature."""
        return cls(kind="custom", k0=k0, k_func=k_func, name=name)

    def weights(self, dt: float, Nt: int) -> np.ndarray:
        """Compute L1 convolution weights w[m] = (1/dt) * int_{m*dt}^{(m+1)*dt} k(s) ds for m=0..Nt-1."""
        if self.kind in ("classical", "caputo", "mobile_immobile"):
            w = np.zeros(Nt, dtype=float)
            if self.a > 0.0:
                m = np.arange(Nt, dtype=float)
                c = self.a * (dt ** (-self.alpha)) / math.gamma(2.0 - self.alpha)
                w = c * (np.power(m + 1.0, 1.0 - self.alpha) - np.power(m, 1.0 - self.alpha))
            w[0] += self.k0 / dt
            return w

        # Custom callable k_func: pure-NumPy Gauss-Legendre quadrature
        # Uses geometric dyadic subdivision on [0, dt] to accurately handle integrable singularities s^(-alpha).
        w = np.zeros(Nt, dtype=float)
        if self.k_func is not None:
            xi, wi = np.polynomial.legendre.leggauss(12)  # [-1, 1]

            # m = 0: dyadic panels [2^(-p)*dt, 2^(-p+1)*dt] for p = 1..140
            n_dyadic = 140
            p = np.arange(1, n_dyadic + 1, dtype=float)
            a0 = dt * np.power(2.0, -p)
            b0 = dt * np.power(2.0, -p + 1.0)
            mid0 = 0.5 * (a0 + b0)[:, None]
            half0 = 0.5 * (b0 - a0)[:, None]
            pts0 = mid0 + half0 * xi[None, :]
            vals0 = np.asarray(self.k_func(pts0), dtype=float)
            int0 = float(np.sum(half0 * vals0 * wi[None, :]))
            w[0] = int0 / dt

            # m = 1 .. Nt - 1: smooth intervals [m*dt, (m+1)*dt] (16-pt Gauss-Legendre)
            if Nt > 1:
                xi16, wi16 = np.polynomial.legendre.leggauss(16)
                m = np.arange(1, Nt, dtype=float)
                am = (m * dt)[:, None]
                half = 0.5 * dt
                pts = am + half * (1.0 + xi16[None, :])
                vals = np.asarray(self.k_func(pts), dtype=float)
                w[1:] = np.sum(0.5 * vals * wi16[None, :], axis=1)

        w[0] += self.k0 / dt
        return w

    def __repr__(self) -> str:
        return f"Kernel({self.name})"
