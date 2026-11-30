"""
Verificación del jacobiano mediante diferencias finitas centrales.

Compara A_adjunta (producto de gradientes) contra A_FD (perturbación del
forward). Si el signo global del jacobiano se invierte, la prueba debe fallar.
"""

import numpy as np
import pytest
from fenics import FunctionSpace, interpolate, Expression

from eit_lib import (
    EITGeometry, EITForwardSolver, EITSensitivity,
    extract_measurement_vector, reconstruct_quadrants,
)
from eit_lib.constants import PAIRS_INDEP

PAIRS = PAIRS_INDEP  # alias local


def _make_forward_and_jac(nx=16, inhomogeneous=False):
    geom = EITGeometry(nx=nx, ny=nx)
    solver = EITForwardSolver(geom, current_intensity=1.0)
    sens = EITSensitivity(geom, current_intensity=1.0)

    if inhomogeneous:
        # sigma heterogénea por cuadrante (valores elegidos, no bibliográficos)
        sigma_base = np.array([1.6, 0.8, 1.2, 0.9])
    else:
        sigma_base = np.ones(4)

    def forward(sigma_vec):
        sf = reconstruct_quadrants(geom.mesh, geom.subdomains, sigma_vec)
        F, pots = solver.compute_ntd_matrix(sf)
        b = extract_measurement_vector(F, PAIRS, symmetrize=True)
        return b, pots

    def jac(pots):
        return sens.build_jacobian(pots, num_params=4)

    return forward, jac, sigma_base


def _fd_jacobian(forward, sigma_base, eps=1e-5):
    """Jacobiano por diferencias finitas centrales."""
    m = len(sigma_base)
    b0, _ = forward(sigma_base)
    A_fd = np.zeros((len(b0), m))
    for j in range(m):
        sp = sigma_base.copy(); sp[j] += eps
        sm = sigma_base.copy(); sm[j] -= eps
        bp, _ = forward(sp)
        bm, _ = forward(sm)
        A_fd[:, j] = (bp - bm) / (2.0 * eps)
    return A_fd


@pytest.mark.parametrize("inhomogeneous", [False, True])
def test_jacobian_fd_matches_adjoint(inhomogeneous):
    forward, jac, sigma_base = _make_forward_and_jac(nx=16, inhomogeneous=inhomogeneous)
    b0, pots0 = forward(sigma_base)
    A_adj = jac(pots0)
    A_fd = _fd_jacobian(forward, sigma_base, eps=1e-5)

    rel_err = np.linalg.norm(A_adj - A_fd, ord="fro") / np.linalg.norm(A_fd, ord="fro")
    print(f"\n[FD] inhomogeneous={inhomogeneous}  rel_err={rel_err:.3e}")

    # Tolerancia: O(eps^2) + error de discretización de la extracción de voltajes.
    # eps=1e-5 -> error de truncamiento ~1e-10; dominan errores de redondeo
    # y el promedio en electrodos. 1e-3 es holgado pero detecta signos invertidos
    # (que producen rel_err ~ 2).
    assert rel_err < 1e-3, f"Jacobiano FD no coincide: rel_err={rel_err:.3e}"


def test_jacobian_detects_global_sign_flip():
    forward, jac, sigma_base = _make_forward_and_jac(nx=16, inhomogeneous=True)
    _, pots0 = forward(sigma_base)
    A_adj = jac(pots0)
    A_fd = _fd_jacobian(forward, sigma_base, eps=1e-5)

    rel_err_ok = np.linalg.norm(A_adj - A_fd) / np.linalg.norm(A_fd)
    rel_err_flip = np.linalg.norm(-A_adj - A_fd) / np.linalg.norm(A_fd)
    assert rel_err_ok < 1e-3
    assert rel_err_flip > 1.0, "La prueba no detecta inversión global de signo"
