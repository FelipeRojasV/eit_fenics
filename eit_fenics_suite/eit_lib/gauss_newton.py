"""
Gauss-Newton regularizado con backtracking estricto.

No importa petsc4py ni dolfin: el solver lineal y la extracción de
mediciones se inyectan desde linear_solvers y measurements.
"""

import numpy as np
import time

from .constants import PAIRS_INDEP
from .measurements import extract_measurement_vector
from .linear_solvers import solve_least_squares


def gauss_newton_regularized(
    forward,
    jacobian,
    b_meas,
    sigma0,
    alpha=1e-3,
    max_iter=10,
    tol_res_rel=1e-4,
    bounds=(0.2, 5.0),
    backtrack_max=5,
    backtrack_factor=0.5,
    verbose=True,
):
    """
    Gauss-Newton regularizado con backtracking estricto.

    Criterio de aceptación del paso:
      - Se reduce step mientras ||r_try|| > ||r_actual||.
      - Si ningún step <= 1 reduce el residuo, NO se actualiza sigma y se
        termina con 'backtracking_exhausted'.
      - Nunca se acepta un paso que aumente el residuo no lineal.

    Devuelve dict con historial y motivo de terminación. El último elemento
    de history_res_rel corresponde a la conductividad final evaluada.
    """
    lo, hi = bounds
    sigma = np.clip(np.asarray(sigma0, dtype=float), lo, hi)
    b_meas = np.asarray(b_meas, dtype=float)
    nb = np.linalg.norm(b_meas)

    history_res_abs = []
    history_res_rel = []
    history_sigma = [sigma.copy()]
    history_dsigma_norm = []
    accepted_steps = 0

    t0 = time.perf_counter()
    reason = "max_iter_reached"
    prev_res = None

    def extract_sym(F):
        return extract_measurement_vector(F, PAIRS_INDEP, symmetrize=True)

    for it in range(max_iter):
        F, pots = forward(sigma)
        b_sim = extract_sym(F)
        r = b_meas - b_sim
        res_abs = float(np.linalg.norm(r))
        res_rel = res_abs / nb if nb > 0 else res_abs
        history_res_abs.append(res_abs)
        history_res_rel.append(res_rel)

        if verbose:
            print(f"  [GN] it {it+1}: ||r||={res_abs:.4e}  rel={res_rel:.3e}  "
                  f"sigma={np.round(sigma, 4)}")

        if res_rel < tol_res_rel:
            reason = "tol_res_rel_reached"
            break
        if prev_res is not None and abs(prev_res - res_abs) < 1e-14 * max(prev_res, 1.0):
            reason = "stagnation"
            break

        A = jacobian(pots)
        try:
            dsigma = solve_least_squares(A, r, alpha=alpha)
        except RuntimeError:
            reason = "linsolve_failed"
            break

        history_dsigma_norm.append(float(np.linalg.norm(dsigma)))

        step = 1.0
        accepted = False
        for bt in range(backtrack_max + 1):
            sigma_try = np.clip(sigma + step * dsigma, lo, hi)
            F_try, _ = forward(sigma_try)
            b_try = extract_sym(F_try)
            r_try = b_meas - b_try
            res_try = float(np.linalg.norm(r_try))
            if res_try <= res_abs:
                sigma = sigma_try
                accepted = True
                accepted_steps += 1
                if bt > 0 and verbose:
                    print(f"           backtrack: step={step:.4f}, "
                          f"||r_try||={res_try:.4e}")
                break
            step *= backtrack_factor

        if not accepted:
            reason = "backtracking_exhausted"
            break

        history_sigma.append(sigma.copy())
        prev_res = res_abs

    elapsed = time.perf_counter() - t0

    F_final, _ = forward(sigma)
    b_final = extract_sym(F_final)
    r_final = b_meas - b_final
    final_res_abs = float(np.linalg.norm(r_final))
    final_res_rel = final_res_abs / nb if nb > 0 else final_res_abs

    if history_res_abs and not np.isclose(history_res_abs[-1], final_res_abs):
        history_res_abs[-1] = final_res_abs
        history_res_rel[-1] = final_res_rel

    return {
        "sigma": sigma,
        "history_res_abs": np.array(history_res_abs),
        "history_res_rel": np.array(history_res_rel),
        "history_sigma": np.array(history_sigma),
        "history_dsigma_norm": np.array(history_dsigma_norm),
        "n_iter": len(history_res_abs),
        "accepted_steps": accepted_steps,
        "elapsed": elapsed,
        "termination_reason": reason,
        "final_res_abs": final_res_abs,
        "final_res_rel": final_res_rel,
        "F_final": F_final,
        "b_final": b_final,
    }
