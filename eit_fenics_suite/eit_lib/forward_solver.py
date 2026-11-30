"""
Resolvedor del problema directo para EIT en FEniCS Legacy.

Convención Seo-Woo:
  - E_0 es la fuente (potencial 0, corriente entrante).
  - E_j (j = 1, 2, 3) son sumideros (corriente saliente).
  - Los potenciales u_j en E_k son negativos (u_j|E_0 = 0, u_j|E_k < 0).
  - f_j(k) = u_j|E_k < 0, como en el libro.

La corriente en E_0 NO se impone explícitamente: resulta del balance de
corriente y de la condición de Dirichlet u=0 en E_0. El término
g0 * v * ds(10) sería redundante (v=0 en E_0), por eso se omite.

NOTA sobre el jacobiano (ver sensitivity.py): el prefactor 1/I es positivo,
pero las sensibilidades cruzadas A[(j,k),m] con j!=k pueden tener
cualquier signo. Solo la diagonal (j=k) es estrictamente positiva.
"""

from ._fenics_check import require_fenics
require_fenics()

from fenics import (
    FunctionSpace, DirichletBC, Constant, TrialFunction, TestFunction,
    dot, grad, dx, solve, Function, assemble,
)
import numpy as np


class EITForwardSolver:
    def __init__(self, geometry, current_intensity=1.0):
        self.geom = geometry
        self.I = current_intensity
        self.V = FunctionSpace(self.geom.mesh, "Lagrange", 1)
        self.bc = DirichletBC(self.V, Constant(0.0), self.geom.boundaries, 10)

    def solve(self, sigma_func, injection_electrode_idx):
        """
        Resuelve P_j[sigma]: corriente inyectada por E_0 y retornando por E_j.
        """
        tag_ej = self.geom.electrode_ids[injection_electrode_idx - 1]
        area_ej = self.geom.area_Ek[injection_electrode_idx - 1]
        if area_ej <= 0.0:
            raise ValueError(
                f"Electrodo E{injection_electrode_idx} tiene área 0 en esta malla. "
                f"Aumenta nx, ny o electrode_width."
            )

        u = TrialFunction(self.V)
        v = TestFunction(self.V)
        gj = Constant(-self.I / area_ej)

        a = sigma_func * dot(grad(u), grad(v)) * dx
        L = gj * v * self.geom.ds(tag_ej)

        u_sol = Function(self.V)
        solve(a == L, u_sol, self.bc)
        return u_sol

    def measure_voltages(self, u_sol):
        """
        f_j(k) = u_j(E_k). Negativo cuando E_k es sumidero y E_0 es tierra.
        """
        voltages = np.zeros(3)
        for k_idx, tag in enumerate(self.geom.electrode_ids):
            area_k = self.geom.area_Ek[k_idx]
            voltages[k_idx] = assemble(u_sol * self.geom.ds(tag)) / area_k
        return voltages

    def compute_ntd_matrix(self, sigma_func):
        """Matriz F_sigma 3x3 para inyecciones j=1,2,3."""
        F = np.zeros((3, 3))
        potentials = []
        for j in range(1, 4):
            u_j = self.solve(sigma_func, j)
            potentials.append(u_j)
            F[j - 1, :] = self.measure_voltages(u_j)
        return F, potentials
