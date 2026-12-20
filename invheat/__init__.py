"""invheat: 1D nonlocal and parabolic direct & inverse heat equation library."""

from .adjoint import adjoint_solve, gradient_wrt_f, gradient_wrt_q, gradient_wrt_qx
from .bcs import BC, assemble_spatial_operator
from .domain import Domain1D
from .forward import forward_solve, thomas_solve
from .kernels import Kernel
from .observations import Observation
from .solver import InverseProblem, InverseResult

__all__ = [
    "Domain1D",
    "Kernel",
    "BC",
    "Observation",
    "InverseProblem",
    "InverseResult",
    "forward_solve",
    "adjoint_solve",
    "thomas_solve",
    "assemble_spatial_operator",
    "gradient_wrt_q",
    "gradient_wrt_qx",
    "gradient_wrt_f",
]

__version__ = "0.1.1"
