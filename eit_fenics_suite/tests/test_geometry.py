"""Propiedades geométricas de la partición en cuadrantes.

Numeración de cuadrantes: coincide con Seo-Woo (Fig. 1.13).
    Ω1: inferior izquierda (x<0,  y<0)   -> marcador 1
    Ω2: inferior derecha   (x>=0, y<0)   -> marcador 2
    Ω3: superior izquierda (x<0,  y>=0)  -> marcador 3
    Ω4: superior derecha   (x>=0, y>=0)  -> marcador 4
"""

import numpy as np
import pytest
from fenics import cells

from eit_lib import EITGeometry, reconstruct_quadrants
from eit_lib.quadrant_ordering import (
    internal_to_bibliographic, bibliographic_to_internal, grid_for_imshow,
)


@pytest.mark.parametrize("n", [8, 16, 33])
def test_all_cells_marked(n):
    geom = EITGeometry(nx=n, ny=n)
    markers = [int(geom.subdomains[c]) for c in cells(geom.mesh)]
    assert all(m in (1, 2, 3, 4) for m in markers), "Celda con marcador inválido"
    counts = geom.quadrant_marker_counts()
    assert sum(counts.values()) == geom.mesh.num_cells()
    assert all(counts[m] > 0 for m in (1, 2, 3, 4))


def test_quadrant_markers_correct_position():
    """Verifica la numeración bibliográfica en cada cuadrante."""
    geom = EITGeometry(nx=10, ny=10)
    for c in cells(geom.mesh):
        mp = c.midpoint()
        m = int(geom.subdomains[c])
        x, y = mp.x(), mp.y()
        if x < 0 and y < 0:
            assert m == 1, f"Celda ({x:.3f},{y:.3f}) marcador {m} != Ω1"
        elif x >= 0 and y < 0:
            assert m == 2, f"Celda ({x:.3f},{y:.3f}) marcador {m} != Ω2"
        elif x < 0 and y >= 0:
            assert m == 3, f"Celda ({x:.3f},{y:.3f}) marcador {m} != Ω3"
        else:
            assert m == 4, f"Celda ({x:.3f},{y:.3f}) marcador {m} != Ω4"


def test_reconstruct_quadrants_values_physical():
    """Evalúa la DG0 en el midpoint de cada celda (no usa cell.index()==dof)."""
    geom = EITGeometry(nx=8, ny=8)
    sig = np.array([1.1, 2.2, 3.3, 4.4])
    f = reconstruct_quadrants(geom.mesh, geom.subdomains, sig)

    for c in cells(geom.mesh):
        mp = c.midpoint()
        val = f(mp)
        marker = int(geom.subdomains[c])
        expected = sig[marker - 1]
        assert np.isclose(val, expected, atol=1e-12), (
            f"Celda {c.index()} marcador {marker}: esperado {expected}, obtenido {val}"
        )


def test_reconstruct_quadrants_rejects_unmarked():
    geom = EITGeometry(nx=4, ny=4)
    # Forzar un marcador 0
    from fenics import cells as _cells
    for c in _cells(geom.mesh):
        geom.subdomains[c] = 0
        break
    with pytest.raises(RuntimeError):
        reconstruct_quadrants(geom.mesh, geom.subdomains, np.ones(4))


def test_ordering_roundtrip():
    """Con permutación identidad, la ida y vuelta es trivial."""
    v = np.arange(4, dtype=float)
    assert np.allclose(bibliographic_to_internal(internal_to_bibliographic(v)), v)


def test_grid_for_imshow_orientation():
    # Nueva numeración: [Ω1 inf.izq, Ω2 inf.der, Ω3 sup.izq, Ω4 sup.der]
    v = np.array([1.0, 2.0, 3.0, 4.0])
    g = grid_for_imshow(v, origin="lower")
    # Con origin="lower", fila 0 = inferior:
    #   inferior izq = Ω1 = 1, inferior der = Ω2 = 2
    #   superior izq = Ω3 = 3, superior der = Ω4 = 4
    assert g[0, 0] == 1 and g[0, 1] == 2
    assert g[1, 0] == 3 and g[1, 1] == 4
