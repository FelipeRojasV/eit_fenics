"""
Pruebas de los algoritmos de inversión.

Incluye:
- Extracción de mediciones (simetrizada y cruda).
- Recuperación por mínimos cuadrados en el caso sin ruido.
- Dimensiones de la TSVD.
- Comportamiento del backtracking cuando ningún paso reduce el residuo.

El último test no depende de la extracción simetrizada real de DOLFIN:
construye una matriz F 3x3 cuya extracción simetrizada es exactamente
b_sim = K * ||sigma - sigma0|| * b_meas, de modo que el residuo crece
al alejarse de sigma0 y ningún paso es aceptado.
"""

import numpy as np

from eit_lib import (
    extract_measurement_vector,
    solve_least_squares,
    solve_svd_linearized,
    gauss_newton_regularized,
)
from eit_lib.constants import PAIRS_INDEP


PAIRS = PAIRS_INDEP  # alias local

A_DEMO = np.array([
    [-1.25, -0.15, -0.05, -0.35],
    [-0.45, -0.40, -0.08, -0.12],
    [-0.30, -0.08, -0.08, -0.28],
    [-0.15, -1.35, -0.32, -0.06],
    [-0.08, -0.42, -0.35, -0.10],
    [-0.05, -0.10, -1.40, -0.25],
])


def _extract_sym_local(F):
    """Replica local de extract_measurement_vector(F, PAIRS, symmetrize=True)."""
    b = np.zeros(len(PAIRS))
    for i, (j, k) in enumerate(PAIRS):
        b[i] = 0.5 * (F[j - 1, k - 1] + F[k - 1, j - 1])
    return b


def _F_from_sym(b_sym):
    """
    Construye una matriz F 3x3 cuya extracción simetrizada sea b_sym.

    Para pares con j != k, se coloca b_sym[idx] en ambas posiciones
    (j-1, k-1) y (k-1, j-1), de modo que el promedio 0.5*(x+x) = x.
    Para pares con j == k, se coloca b_sym[idx] en la diagonal.
    """
    F = np.zeros((3, 3))
    for idx, (j, k) in enumerate(PAIRS):
        if j == k:
            F[j - 1, k - 1] = b_sym[idx]
        else:
            F[j - 1, k - 1] = b_sym[idx]
            F[k - 1, j - 1] = b_sym[idx]
    return F


def test_extract_symmetrize_flag():
    F = np.array([
        [-2.00, -1.30, -1.10],
        [-1.31, -2.30, -1.40],
        [-1.10, -1.40, -2.50],
    ])
    b_sym = extract_measurement_vector(F, PAIRS, symmetrize=True)
    b_raw = extract_measurement_vector(F, PAIRS, symmetrize=False)
    assert b_sym[0] == b_raw[0]
    assert b_raw[1] == F[0, 1]
    assert b_sym[1] == 0.5 * (F[0, 1] + F[1, 0])


def test_least_squares_recovers_noiseless():
    x_true = np.array([0.7, -0.3, 0.1, 0.4])
    b = A_DEMO @ x_true
    x_rec = solve_least_squares(A_DEMO, b, alpha=0.0)
    assert np.allclose(x_rec, x_true, atol=1e-10)


def test_svd_returns_correct_shapes():
    delta_b = A_DEMO @ np.array([0.7, -0.3, 0.1, 0.4])
    x_rec, S, U, Vt = solve_svd_linearized(A_DEMO, delta_b, n_singular_values=4)
    assert x_rec.shape == (4,)
    assert S.shape == (4,)
    assert U.shape == (6, 4)
    assert Vt.shape == (4, 4)


def test_backtracking_exhausted_does_not_increase_residual():
    """
    Forward artificial cuyo residuo crece al alejarse de sigma0.

    Se construye b_sim(sigma) = K * ||sigma - sigma0|| * b_meas, con K grande.
    En sigma = sigma0, b_sim = 0 y el residuo es ||b_meas||.
    Para cualquier sigma != sigma0 alcanzable por el backtracking,
    ||b_sim|| = K * t * ||b_meas|| con t > 0, de modo que
    ||r_try|| = ||b_meas|| * |1 - K*t| > ||b_meas|| = ||r_actual||
    si K*t > 2. El backtracking agota sus intentos sin aceptar el paso y
    el algoritmo termina con 'backtracking_exhausted' sin actualizar sigma.
    """
    b_meas = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    sigma0 = np.ones(4)
    K = 100.0

    def forward_bad(sigma):
        t = float(np.linalg.norm(np.asarray(sigma) - sigma0))
        b_sim = K * t * b_meas
        F = _F_from_sym(b_sim)
        # Verificación interna: la extracción simetrizada debe coincidir.
        assert np.allclose(_extract_sym_local(F), b_sim)
        return F, [None, None, None]

    def jac_bad(pots):
        return np.ones((6, 4))

    r = gauss_newton_regularized(
        forward=forward_bad,
        jacobian=jac_bad,
        b_meas=b_meas,
        sigma0=sigma0,
        alpha=1e-3,
        max_iter=3,
        tol_res_rel=1e-12,
        backtrack_max=2,
        backtrack_factor=0.5,
        verbose=False,
    )

    assert r["termination_reason"] == "backtracking_exhausted"
    # sigma no debe haber cambiado
    assert np.allclose(r["sigma"], sigma0)
    # El residuo final debe ser >= el residuo inicial (no se aceptó mejora)
    assert r["final_res_abs"] >= np.linalg.norm(b_meas) - 1e-12
