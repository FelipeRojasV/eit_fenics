"""Validación del Ejercicio 1 iterativo. No sobrescribe resultados oficiales."""

import numpy as np
import pytest

from exercises.ex1_forward_inverse_1_1 import run_exercise_1, F_meas_table


def test_ex1_converges_and_preserves_bibliographic_data():
    r = run_exercise_1(alpha=1e-3, max_iter=10, tol_res_rel=1e-4,
                       verbose=False, save_outputs=False)
    assert r["n_iter"] >= 1
    reason = r["termination_reason"]
    assert reason in ("tol_res_rel_reached", "max_iter_reached",
                      "stagnation", "backtracking_exhausted")

    # Coherencia criterio <-> residuo final
    if reason == "tol_res_rel_reached":
        assert r["final_res_rel"] < 1e-4
    elif reason == "max_iter_reached":
        assert r["final_res_rel"] >= 1e-4  # no se alcanzó la tolerancia
    # stagnation y backtracking_exhausted no imponen cota sobre final_res_rel,
    # pero el residuo final debe ser finito y positivo
    assert np.isfinite(r["final_res_rel"]) and r["final_res_rel"] > 0

    assert np.all(r["sigma"] >= 0.2 - 1e-12)
    assert np.all(r["sigma"] <= 5.0 + 1e-12)

    # Datos bibliográficos intactos
    assert np.allclose(F_meas_table, np.array([
        [-2.0285, -1.3025, -1.0962],
        [-1.3068, -2.3413, -1.3633],
        [-1.1053, -1.3724, -2.5987],
    ]))


def test_ex1_residual_decreases():
    r = run_exercise_1(alpha=1e-3, max_iter=6, tol_res_rel=1e-6,
                       verbose=False, save_outputs=False)
    h = r["history_res_rel"]
    assert h[0] > 0
    # El residuo final no debe superar al inicial (backtracking estricto)
    assert r["final_res_rel"] <= h[0] + 1e-12


def test_ex1_history_matches_final():
    r = run_exercise_1(alpha=1e-3, max_iter=8, tol_res_rel=1e-6,
                       verbose=False, save_outputs=False)
    # El último historial debe coincidir con la evaluación final
    assert np.isclose(r["history_res_rel"][-1], r["final_res_rel"],
                      rtol=1e-10, atol=1e-14)


def test_ex1_no_overwrites_official_outputs(tmp_path, monkeypatch):
    """Verifica que save_outputs=False no escribe en plots/ ni results/raw/."""
    import exercises.ex1_forward_inverse_1_1 as ex1
    import eit_lib.results_io as rio

    plots_before = set()
    raw_before = set()

    # Rutas oficiales
    import os
    base = os.path.dirname(ex1.__file__)
    plots_dir = os.path.join(base, "..", "plots")
    raw_dir = rio.RAW_DIR

    if os.path.isdir(plots_dir):
        plots_before = set(os.listdir(plots_dir))
    if os.path.isdir(raw_dir):
        raw_before = set(os.listdir(raw_dir))

    run_exercise_1(alpha=1e-3, max_iter=3, tol_res_rel=1e-6,
                   verbose=False, save_outputs=False)

    plots_after = set(os.listdir(plots_dir)) if os.path.isdir(plots_dir) else set()
    raw_after = set(os.listdir(raw_dir)) if os.path.isdir(raw_dir) else set()

    assert plots_before == plots_after, "save_outputs=False escribió en plots/"
    assert raw_before == raw_after, "save_outputs=False escribió en results/raw/"
