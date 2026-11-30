"""
Algoritmos de reconstrucción: punto de entrada de compatibilidad.

Este módulo re-exporta las implementaciones que viven en:

- measurements.py    : extract_measurement_vector
- linear_solvers.py  : solve_least_squares, solve_svd_linearized,
                       jacobian_diagnostics
- gauss_newton.py    : gauss_newton_regularized

La API pública no cambia: `from eit_lib import solve_least_squares` y
`from eit_lib.inversion import ...` siguen funcionando igual.
"""

from .measurements import extract_measurement_vector
from .linear_solvers import (
    solve_least_squares,
    solve_svd_linearized,
    jacobian_diagnostics,
)
from .gauss_newton import gauss_newton_regularized

__all__ = [
    "extract_measurement_vector",
    "solve_least_squares",
    "solve_svd_linearized",
    "jacobian_diagnostics",
    "gauss_newton_regularized",
]
