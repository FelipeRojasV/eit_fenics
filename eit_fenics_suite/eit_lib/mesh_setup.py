"""
Definición de geometrías, fronteras de electrodos y partición de subdominios.

Numeración de cuadrantes: coincide con Seo-Woo (Fig. 1.13).
    Ω1: inferior izquierda (x<0,  y<0)   -> marcador 1
    Ω2: inferior derecha   (x>=0, y<0)   -> marcador 2
    Ω3: superior izquierda (x<0,  y>=0)  -> marcador 3
    Ω4: superior derecha   (x>=0, y>=0)  -> marcador 4

El vector sigma_values se indexa como sigma_values[marker - 1], de modo
que sigma_values[0] = σ_Ω1, ..., sigma_values[3] = σ_Ω4.
"""

from ._fenics_check import require_fenics
require_fenics()

from fenics import (
    RectangleMesh, Point, MeshFunction, SubDomain, Measure, assemble, Constant,
    near,
)
import numpy as np


class EITGeometry:
    """
    Geometría rectangular [-1, 1]^2 con 4 electrodos superficiales:
    E0 (fondo, tierra), E1 (derecha), E2 (techo), E3 (izquierda).
    """

    # Mapa marcador -> índice de parámetro (0..3) en el vector sigma.
    INTERNAL_MARKER_TO_PARAM = {1: 0, 2: 1, 3: 2, 4: 3}

    def __init__(self, nx=32, ny=32, electrode_width=0.4):
        self.nx = nx
        self.ny = ny
        self.w = electrode_width / 2.0

        self.mesh = RectangleMesh(Point(-1.0, -1.0), Point(1.0, 1.0), nx, ny)
        self.boundaries = MeshFunction(
            "size_t", self.mesh, self.mesh.topology().dim() - 1
        )
        self.boundaries.set_all(0)

        w_val = self.w

        class Electrode0(SubDomain):
            def inside(self, x, on_boundary):
                return on_boundary and near(x[1], -1.0) and abs(x[0]) <= w_val

        class Electrode1(SubDomain):
            def inside(self, x, on_boundary):
                return on_boundary and near(x[0], 1.0) and abs(x[1]) <= w_val

        class Electrode2(SubDomain):
            def inside(self, x, on_boundary):
                return on_boundary and near(x[1], 1.0) and abs(x[0]) <= w_val

        class Electrode3(SubDomain):
            def inside(self, x, on_boundary):
                return on_boundary and near(x[0], -1.0) and abs(x[1]) <= w_val

        self.e0 = Electrode0()
        self.e1 = Electrode1()
        self.e2 = Electrode2()
        self.e3 = Electrode3()

        self.e0.mark(self.boundaries, 10)
        self.e1.mark(self.boundaries, 11)
        self.e2.mark(self.boundaries, 12)
        self.e3.mark(self.boundaries, 13)

        self.ds = Measure("ds", domain=self.mesh, subdomain_data=self.boundaries)
        self.electrode_ids = [11, 12, 13]

        self.area_E0 = assemble(Constant(1.0) * self.ds(10))
        self.area_Ek = [
            assemble(Constant(1.0) * self.ds(tag)) for tag in self.electrode_ids
        ]

        # --- Partición en cuadrantes: numeración bibliográfica ---
        # Asignación directa por midpoint. Ninguna celda puede quedar sin
        # marcador. La frontera x=0 se asigna al lado derecho (Ω2/Ω4) y
        # la frontera y=0 al lado superior (Ω3/Ω4), con eps para absorber
        # redondeos.
        self.subdomains = MeshFunction(
            "size_t", self.mesh, self.mesh.topology().dim()
        )
        self.subdomains.set_all(0)

        from fenics import cells as _cells
        eps = 1e-14
        for c in _cells(self.mesh):
            mp = c.midpoint()
            x, y = mp.x(), mp.y()
            if x < eps and y < eps:
                marker = 1   # Ω1: inferior izquierda
            elif x >= -eps and y < eps:
                marker = 2   # Ω2: inferior derecha
            elif x < eps and y >= -eps:
                marker = 3   # Ω3: superior izquierda
            else:
                marker = 4   # Ω4: superior derecha
            self.subdomains[c] = marker

        self.dx = Measure("dx", domain=self.mesh, subdomain_data=self.subdomains)

        # Verificación de integridad
        counts = {1: 0, 2: 0, 3: 0, 4: 0}
        unmarked = 0
        for c in _cells(self.mesh):
            m = int(self.subdomains[c])
            if m in counts:
                counts[m] += 1
            else:
                unmarked += 1
        if unmarked:
            raise RuntimeError(
                f"{unmarked} celdas sin marcador de cuadrante. "
                f"Conteos: {counts}."
            )
        self._quadrant_marker_counts = counts

    def electrode_areas(self):
        """Áreas de los 4 electrodos en orden [E0, E1, E2, E3]."""
        return [self.area_E0] + list(self.area_Ek)

    def quadrant_marker_counts(self):
        """Número de celdas por marcador (1..4). Útil para tests."""
        return dict(self._quadrant_marker_counts)
