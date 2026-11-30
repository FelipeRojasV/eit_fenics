"""
Extracción de vectores de medición a partir de la matriz NtD.

Funciones puras de numpy. No dependen de FEniCS ni de petsc4py, lo que
permite testearlas sin entorno DOLFIN.
"""

import numpy as np

from .constants import PAIRS_INDEP


def extract_measurement_vector(F_matrix, pairs=PAIRS_INDEP, symmetrize=True):
    """
    Extrae el vector de mediciones independientes de una matriz NtD F (3x3).

    Parámetros
    ----------
    F_matrix : array_like (3, 3)
        Matriz NtD con F[j-1, k-1] = f_j(k).
    pairs : iterable de (j, k)
        Pares de mediciones. Por defecto, los seis pares independientes
        por reciprocidad (j <= k) de PAIRS_INDEP.
    symmetrize : bool
        Si True, promedia F[j-1, k-1] y F[k-1, j-1].
        Si False, toma F[j-1, k-1] directamente.

    Devuelve
    -------
    b : ndarray (len(pairs),)
    """
    b = np.zeros(len(pairs))
    for idx, (j, k) in enumerate(pairs):
        if symmetrize:
            b[idx] = 0.5 * (F_matrix[j - 1, k - 1] + F_matrix[k - 1, j - 1])
        else:
            b[idx] = F_matrix[j - 1, k - 1]
    return b
