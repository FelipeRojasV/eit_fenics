"""
Conversión entre la numeración de cuadrantes interna (mesh_setup) y la
numeración BIBLIOGRÁFICA de Seo-Woo (Fig. 1.13).

Desde la revisión final, ambas numeraciones coinciden:
    Ω1: inferior izquierda
    Ω2: inferior derecha
    Ω3: superior izquierda
    Ω4: superior derecha

Las funciones se conservan como identidad para mantener compatibilidad
con el resto del software (imports, tests y figuras existentes).
"""

import numpy as np

# Permutaciones identidad: interno y bibliográfico coinciden.
PERM_INTERNAL_TO_BIB = np.array([0, 1, 2, 3], dtype=int)
PERM_BIB_TO_INTERNAL = np.array([0, 1, 2, 3], dtype=int)


def internal_to_bibliographic(vec_internal):
    """Identidad: la numeración interna ya coincide con la bibliográfica."""
    return np.asarray(vec_internal)


def bibliographic_to_internal(vec_bib):
    """Identidad: inversa trivial de internal_to_bibliographic."""
    return np.asarray(vec_bib)


def grid_for_imshow(vec_internal, origin="lower"):
    """
    Matriz 2x2 para imshow coherente con origin.

    Con origin="lower", la fila 0 debe ser la fila INFERIOR.
    Orden interno (= bibliográfico):
        fila inferior: [Ω1 (izq), Ω2 (der)] = [vec[0], vec[1]]
        fila superior: [Ω3 (izq), Ω4 (der)] = [vec[2], vec[3]]

    Con origin="lower":
        fila 0 (inferior) = [vec[0], vec[1]]
        fila 1 (superior) = [vec[2], vec[3]]
    """
    v = np.asarray(vec_internal, dtype=float)
    grid = np.array([[v[0], v[1]],
                     [v[2], v[3]]])
    if origin == "upper":
        grid = grid[::-1, :]
    return grid
