"""1D spatial-temporal grid and function evaluation helpers."""

from __future__ import annotations
from typing import Callable, Union
import numpy as np

ArrayOrFn1D = Union[float, int, np.ndarray, Callable[[np.ndarray], np.ndarray]]
ArrayOrFn2D = Union[float, int, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]


class Domain1D:
    """Uniform 1D space-time grid on [0, L] x [0, T].

    Parameters
    ----------
    L : float
        Spatial domain length (x in [0, L]).
    T : float
        Final time (t in [0, T]).
    Nx : int
        Number of spatial subintervals (Nx + 1 grid nodes, Nx >= 3).
    Nt : int
        Number of time steps (Nt + 1 time levels, Nt >= 2).
    """

    def __init__(self, L: float, T: float, Nx: int, Nt: int) -> None:
        if L <= 0.0 or T <= 0.0:
            raise ValueError("Domain lengths L and T must be strictly positive.")
        if Nx < 3:
            raise ValueError("Nx must be at least 3 for second-order boundary stencils.")
        if Nt < 2:
            raise ValueError("Nt must be at least 2.")

        self.L = float(L)
        self.T = float(T)
        self.Nx = int(Nx)
        self.Nt = int(Nt)
        self.dx = self.L / self.Nx
        self.dt = self.T / self.Nt
        self.x = np.linspace(0.0, self.L, self.Nx + 1, dtype=float)
        self.t = np.linspace(0.0, self.T, self.Nt + 1, dtype=float)

    def eval_space(self, val: ArrayOrFn1D) -> np.ndarray:
        """Evaluate a scalar, array, or callable fn(x) onto shape (Nx + 1,)."""
        if callable(val):
            arr = np.asarray(val(self.x), dtype=float)
            if arr.shape == ():
                arr = np.full(self.Nx + 1, float(arr), dtype=float)
        elif np.ndim(val) == 0:
            arr = np.full(self.Nx + 1, float(val), dtype=float)
        else:
            arr = np.asarray(val, dtype=float).copy()
        if arr.shape != (self.Nx + 1,):
            raise ValueError(f"Expected spatial array of shape ({self.Nx + 1},), got {arr.shape}.")
        return arr

    def eval_time(self, val: ArrayOrFn1D) -> np.ndarray:
        """Evaluate a scalar, array, or callable fn(t) onto shape (Nt + 1,)."""
        if callable(val):
            arr = np.asarray(val(self.t), dtype=float)
            if arr.shape == ():
                arr = np.full(self.Nt + 1, float(arr), dtype=float)
        elif np.ndim(val) == 0:
            arr = np.full(self.Nt + 1, float(val), dtype=float)
        else:
            arr = np.asarray(val, dtype=float).copy()
        if arr.shape != (self.Nt + 1,):
            raise ValueError(f"Expected temporal array of shape ({self.Nt + 1},), got {arr.shape}.")
        return arr

    def eval_spacetime(self, val: ArrayOrFn2D) -> np.ndarray:
        """Evaluate a scalar, array, or callable fn(x, t) onto shape (Nt + 1, Nx + 1)."""
        shape = (self.Nt + 1, self.Nx + 1)
        if callable(val):
            X, T_grid = np.meshgrid(self.x, self.t)
            arr = np.asarray(val(X, T_grid), dtype=float)
            if arr.shape == ():
                arr = np.full(shape, float(arr), dtype=float)
        elif np.ndim(val) == 0:
            arr = np.full(shape, float(val), dtype=float)
        else:
            arr = np.asarray(val, dtype=float).copy()
        if arr.shape != shape:
            raise ValueError(f"Expected space-time array of shape {shape}, got {arr.shape}.")
        return arr

    def __repr__(self) -> str:
        return f"Domain1D(L={self.L:.4g}, T={self.T:.4g}, Nx={self.Nx}, Nt={self.Nt})"
