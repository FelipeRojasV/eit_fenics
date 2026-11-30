"""
Utilidades de representación malla <-> vector.

Garantiza:
- Ninguna celda sin marcador se asigna a un parámetro.
- La asignación usa el dofmap de FEniCS (no asume cell_index == dof_index).
- Detección de marcadores inválidos.
"""

from ._fenics_check import require_fenics
require_fenics()

from fenics import FunctionSpace, Function, cells
import numpy as np


def reconstruct_quadrants(mesh, subdomains, sigma_values, marker_to_param=None):
    """
    Construye una Function DG0 con un valor constante por subdominio.

    La asignación usa V.dofmap().cell_dofs(cell.index())[0] para obtener el
    DOF global correspondiente a cada celda. Para DG0 el elemento tiene un
    único DOF por celda, pero no se asume que su índice global coincida con
    el índice de celda.

    Lanza RuntimeError si alguna celda tiene marcador 0 o fuera de rango.
    """
    if marker_to_param is None:
        marker_to_param = {1: 0, 2: 1, 3: 2, 4: 3}

    sigma_values = np.asarray(sigma_values, dtype=float)
    if sigma_values.shape != (4,):
        raise ValueError(
            f"sigma_values debe tener shape (4,), recibido {sigma_values.shape}"
        )

    V = FunctionSpace(mesh, "DG", 0)
    func = Function(V)
    dofmap = V.dofmap()
    coeffs = func.vector().get_local().copy()

    for cell in cells(mesh):
        marker = int(subdomains[cell])
        if marker not in marker_to_param:
            raise RuntimeError(
                f"Celda {cell.index()} con marcador inválido {marker}. "
                f"Marcadores permitidos: {sorted(marker_to_param)}."
            )
        dof = int(dofmap.cell_dofs(cell.index())[0])
        coeffs[dof] = sigma_values[marker_to_param[marker]]

    func.vector().set_local(coeffs)
    func.vector().apply("insert")
    return func


def quadrant_values_from_vector(sigma_values, marker_to_param=None):
    """Devuelve dict marcador -> valor de conductividad."""
    if marker_to_param is None:
        marker_to_param = {1: 0, 2: 1, 3: 2, 4: 3}
    return {m: float(sigma_values[i]) for m, i in marker_to_param.items()}
