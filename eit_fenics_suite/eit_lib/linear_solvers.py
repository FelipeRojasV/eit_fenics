"""
Solvers lineales regularizados y diagnósticos del jacobiano.

solve_least_squares usa exclusivamente LUSolver de DOLFIN con 'umfpack'.
No hay fallback a numpy.linalg.solve.
"""

import numpy as np

try:
    from petsc4py import PETSc
    from dolfin import PETScMatrix, PETScVector, LUSolver
except ImportError as exc:
    raise ImportError(
        "\n"
        "==============================================================\n"
        " linear_solvers requiere petsc4py y DOLFIN con backend PETSc.\n"
        " Esta suite no incluye fallback a numpy.linalg.solve.\n"
        "==============================================================\n"
    ) from exc


def solve_least_squares(A, delta_b, alpha=1e-4):
    """
    Resuelve (A^T A + alpha I) x = A^T delta_b usando LUSolver('umfpack').

    Matriz AIJ (dispersa llena) con petsc4py. Sin fallback a numpy.
    """
    A = np.asarray(A, dtype=np.float64)
    delta_b = np.asarray(delta_b, dtype=np.float64)
    AtA = A.T @ A + alpha * np.eye(A.shape[1])
    Atb = A.T @ delta_b
    n = AtA.shape[0]

    pet_mat = PETSc.Mat()
    pet_mat.createAIJ((n, n), nnz=n * n)
    pet_mat.setUp()
    for i in range(n):
        for j in range(n):
            pet_mat.setValue(i, j, float(AtA[i, j]))
    pet_mat.assemblyBegin()
    pet_mat.assemblyEnd()

    M = PETScMatrix(pet_mat)

    pet_b = PETSc.Vec().createWithArray(
        np.ascontiguousarray(Atb, dtype=np.float64)
    )
    b = PETScVector(pet_b)

    pet_x = PETSc.Vec().create(comm=PETSc.COMM_WORLD)
    pet_x.setSizes(n)
    pet_x.setUp()
    x = PETScVector(pet_x)

    try:
        LUSolver("umfpack").solve(M, x, b)
    except RuntimeError as exc:
        raise RuntimeError(
            "\n"
            " LUSolver('umfpack') falló al resolver el sistema.\n"
            f" Error original: {exc}\n"
            " Prueba LUSolver('mumps') o LUSolver('superlu').\n"
        ) from exc

    return np.array(x.get_local())


def solve_svd_linearized(A, delta_b, n_singular_values=4):
    """TSVD: A = U S V^T, usando r valores singulares principales."""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    r = min(n_singular_values, len(S))
    delta_sigma = np.zeros(A.shape[1])
    for i in range(r):
        if S[i] > 1e-12:
            delta_sigma += ((U[:, i].dot(delta_b)) / S[i]) * Vt[i, :]
    return delta_sigma, S, U, Vt


def jacobian_diagnostics(A):
    """Rango, valores singulares y condición de A."""
    S = np.linalg.svd(A, compute_uv=False)
    rank = int(np.sum(S > 1e-12 * S[0])) if S[0] > 0 else 0
    cond = float(S[0] / S[-1]) if S[-1] > 0 else float("inf")
    return {"rank": rank, "S": S, "cond": cond}
