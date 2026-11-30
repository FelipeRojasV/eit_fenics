"""
Análisis computacional y generación de tablas/figuras (Ex1–Ex4).

Lee results/raw/*.npz. Si falta un crudo, ejecuta el ejercicio correspondiente.

Granularidad: --only table1 | table2 | table3 | gn | tsvd | all
"""

import argparse
import csv
import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eit_lib import (
    EITGeometry, EITForwardSolver, EITSensitivity,
    extract_measurement_vector, reconstruct_quadrants,
    solve_least_squares, solve_svd_linearized,
)
from eit_lib.constants import PAIRS_INDEP
from eit_lib.results_io import load_raw, raw_exists

try:
    from fenics import set_log_level
    set_log_level(40)  # 40 = ERROR
except Exception:
    pass

PLOTS_DIR = os.path.join(ROOT_DIR, "plots")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

PAIRS = PAIRS_INDEP  # alias local


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def save_table(name, headers, rows, caption="", label=""):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, f"{name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    md_path = os.path.join(RESULTS_DIR, f"{name}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        if caption:
            f.write(f"### {caption}\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            f.write("| " + " | ".join(str(c) for c in row) + " |\n")

    tex_path = os.path.join(RESULTS_DIR, f"{name}.tex")
    col_spec = "l" + "c" * (len(headers) - 1)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n")
        if caption:
            f.write(f"\\caption{{{caption}}}\n")
        if label:
            f.write(f"\\label{{{label}}}\n")
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n\\hline\n")
        f.write(" & ".join(headers) + " \\\\\n\\hline\n")
        for row in rows:
            esc = [str(c).replace("_", "\\_").replace("%", "\\%") for c in row]
            f.write(" & ".join(esc) + " \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    print(f"[Tabla] {os.path.relpath(md_path, ROOT_DIR)}")


def add_relative_noise(vec, rel_level, rng):
    if rel_level <= 0.0:
        return vec.copy()
    noise = rng.standard_normal(len(vec))
    noise /= np.linalg.norm(noise)
    return vec + rel_level * np.linalg.norm(vec) * noise


def ensure_raw(name, runner_module, runner_func):
    if not raw_exists(name):
        print(f"[Crudo] {name}.npz ausente. Ejecutando {runner_module.__name__}...")
        runner_func()
    data = load_raw(name)
    if data is None:
        raise RuntimeError(f"No se pudo generar/leer results/raw/{name}.npz")
    return data


def load_ex1():
    from exercises.ex1_forward_inverse_1_1 import run_exercise_1
    return ensure_raw("ex1", sys.modules[run_exercise_1.__module__], run_exercise_1)


def load_ex2():
    from exercises.ex2_reciprocity import run_exercise_2
    return ensure_raw("ex2", sys.modules[run_exercise_2.__module__], run_exercise_2)


def load_ex3():
    from exercises.ex3_least_squares import run_exercise_3
    return ensure_raw("ex3", sys.modules[run_exercise_3.__module__], run_exercise_3)


def load_ex4():
    from exercises.ex4_linearized_svd import run_exercise_4
    return ensure_raw("ex4", sys.modules[run_exercise_4.__module__], run_exercise_4)


# ---------------------------------------------------------------------------
# Tabla 1: resumen de verificación Ex1–Ex4
# ---------------------------------------------------------------------------

def generate_table1_verification_summary():
    print("\n>>> Tabla 1: verificación Ex1–Ex4")
    rows = []

    d1 = load_ex1()
    rows.append([
        "Ex 1: GN iterativo (Problema 1.1)",
        f"Malla 32x32, alpha={float(d1['alpha']):.0e}, máx_iter={int(d1['max_iter'])}",
        "err(6 sim.) / err(9 orig.)",
        f"{float(d1['err_6_fin'])*100:.3f}% / {float(d1['err_9_fin'])*100:.3f}%",
        f"σ_bib={np.round(d1['sigma_final_bib'], 3).tolist()}, "
        f"iter={int(d1['n_iter'])}, razón={str(d1['termination_reason'])}",
    ])

    d2 = load_ex2()
    max_asym = float(np.max(np.abs(d2["F"] - d2["F"].T)))
    frob_asym = float(np.linalg.norm(d2["F"] - d2["F"].T, ord="fro"))
    rows.append([
        "Ex 2: Reciprocidad", "Malla 36x36, sigma gaussiana",
        "max|F-F^T| / ||F-F^T||_F", f"{max_asym:.2e} / {frob_asym:.2e}",
        f"Simetría verificada (N_indep={int(d2['n_indep'])})",
    ])

    d3 = load_ex3()
    rel_err3 = np.linalg.norm(d3["sigma_recon"] - d3["sigma_true"]) / np.linalg.norm(d3["sigma_true"])
    rows.append([
        "Ex 3: Gauss-Newton sintético",
        "Malla 32x32, alpha=1e-4, ruido=0.005",
        "Error relativo σ (posible inverse crime)",
        f"{rel_err3 * 100:.2f}%",
        f"{len(d3['history_res'])} iteraciones",
    ])

    d4 = load_ex4()
    rel_err4 = np.linalg.norm(d4["delta_recon"] - d4["delta_true"]) / np.linalg.norm(d4["delta_true"])
    rows.append([
        "Ex 4: TSVD", "Malla 32x32, r=4, ruido=0.002",
        "cond(A) / Error relativo Δσ",
        f"{float(d4['cond_A']):.2f} / {rel_err4 * 100:.2f}%",
        f"s_1={d4['S'][0]:.3e}, s_4={d4['S'][-1]:.3e}",
    ])

    save_table(
        "tabla1_resumen_verificacion",
        ["Experimento", "Configuración", "Métrica clave", "Valor obtenido", "Observación"],
        rows,
        caption="Resumen de verificación numérica (Ejercicios 1 a 4).",
        label="tab:resumen_verificacion",
    )


# ---------------------------------------------------------------------------
# Tabla 2: matriz de tests vía pytest
# ---------------------------------------------------------------------------

class _ResultCollector:
    def __init__(self):
        self.results = []
        self.start = None
        self.elapsed = 0.0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.results.append((report.nodeid, report.outcome))
        elif report.when == "setup" and report.outcome == "skipped":
            self.results.append((report.nodeid, "skipped"))

    def pytest_sessionstart(self, session):
        self.start = time.perf_counter()

    def pytest_sessionfinish(self, session, exitstatus):
        if self.start is not None:
            self.elapsed = time.perf_counter() - self.start


def generate_table2_pytest_matrix():
    print("\n>>> Tabla 2: matriz de tests")
    import pytest

    tolerances = {
        "test_ntd_matrix_symmetric_for_homogeneous_sigma": "atol = 1e-8",
        "test_electrode_areas_consistency": "rtol = 1e-5 (np.allclose)",
        "test_extract_symmetrize_flag": "Igualdad exacta",
        "test_least_squares_recovers_noiseless": "atol = 1e-10",
        "test_svd_returns_correct_shapes": "Dimensiones exactas",
        "test_reciprocity_holds_for_inhomogeneous_sigma": "atol = 1e-6",
        "test_jacobian_fd_matches_adjoint": "rel_err < 1e-3",
        "test_jacobian_detects_global_sign_flip": "rel_err_flip > 1",
        "test_backtracking_exhausted_does_not_increase_residual": "termination_reason exacto",
        "test_all_cells_marked": "Sin celdas con marcador 0",
        "test_quadrant_markers_correct_position": "Midpoint coherente con marcador",
        "test_reconstruct_quadrants_values_physical": "atol = 1e-12 (eval midpoint)",
        "test_reconstruct_quadrants_rejects_unmarked": "RuntimeError esperado",
        "test_ordering_roundtrip": "Permutación invertible",
        "test_grid_for_imshow_orientation": "Filas inferior/superior coherentes",
        "test_ex1_converges_and_preserves_bibliographic_data": "Datos intactos, razón válida",
        "test_ex1_residual_decreases": "final_res_rel <= inicial",
        "test_ex1_history_matches_final": "rtol = 1e-10",
        "test_ex1_no_overwrites_official_outputs": "plots/ y raw/ sin cambios",
    }

    collector = _ResultCollector()
    tests_dir = os.path.join(ROOT_DIR, "tests")
    exit_code = pytest.main(
        ["-q", "--tb=no", "-p", "no:cacheprovider", tests_dir],
        plugins=[collector],
    )

    rows = []
    for nodeid, outcome in collector.results:
        module_file, _, test_name = nodeid.partition("::")
        tol = tolerances.get(test_name, "Verificación estándar")
        rows.append([module_file, test_name, tol, outcome.upper()])

    if not rows:
        rows.append(["tests/", "Sin resultados", "-", f"exit {exit_code}"])

    rows.append([
        "Resumen suite", f"Total: {len(rows)} pruebas",
        f"Tiempo total: {collector.elapsed:.2f} s",
        "OK" if exit_code == 0 else f"CODE {int(exit_code)}",
    ])

    save_table(
        "tabla2_pruebas_unitarias",
        ["Archivo de prueba", "Caso de prueba", "Criterio / Tolerancia", "Estado"],
        rows,
        caption="Resultados de la verificación automatizada mediante pytest.",
        label="tab:pruebas_unitarias",
    )


# ---------------------------------------------------------------------------
# Tabla 3 + Figura: convergencia de malla
# ---------------------------------------------------------------------------

def run_mesh_convergence_study():
    from fenics import FunctionSpace, Expression, interpolate
    import time as _t

    print("\n>>> Tabla 3 + Gráficos: convergencia de malla")
    resolutions = [16, 32, 64, 128]
    ref_n = 128

    sigma_expr = Expression(
        "1.0 + 0.9 * exp(-4.0*(pow(x[0]-0.2, 2) + pow(x[1]-0.1, 2)))",
        degree=2,
    )

    def solve_at(n):
        t_setup0 = _t.perf_counter()
        geom = EITGeometry(nx=n, ny=n)
        solver = EITForwardSolver(geom, current_intensity=1.0)
        sens = EITSensitivity(geom, current_intensity=1.0)
        V_cg = FunctionSpace(geom.mesh, "Lagrange", 1)
        sigma = interpolate(sigma_expr, V_cg)
        t_setup = _t.perf_counter() - t_setup0

        t_fwd0 = _t.perf_counter()
        F, pots = solver.compute_ntd_matrix(sigma)
        t_fwd = _t.perf_counter() - t_fwd0

        t_jac0 = _t.perf_counter()
        _ = sens.build_jacobian(pots, num_params=4)
        t_jac = _t.perf_counter() - t_jac0

        return {
            "geom": geom, "solver": solver, "sens": sens,
            "F": F, "pots": pots,
            "t_setup": t_setup, "t_fwd": t_fwd, "t_jac": t_jac,
            "areas": geom.electrode_areas(),
        }

    ref = solve_at(ref_n)
    b_ref = extract_measurement_vector(ref["F"], PAIRS, symmetrize=True)

    rows, dofs_list, t_setup_list, t_fwd_list, t_jac_list = [], [], [], [], []
    asym_list, err_list, areas_list = [], [], []

    for n in resolutions:
        r = ref if n == ref_n else solve_at(n)
        b = extract_measurement_vector(r["F"], PAIRS, symmetrize=True)
        err = float(np.linalg.norm(b - b_ref) / np.linalg.norm(b_ref))
        max_asym = float(np.max(np.abs(r["F"] - r["F"].T)))

        dofs_list.append(r["solver"].V.dim())
        t_setup_list.append(r["t_setup"])
        t_fwd_list.append(r["t_fwd"])
        t_jac_list.append(r["t_jac"])
        asym_list.append(max(max_asym, 1e-16))
        err_list.append(err)
        areas_list.append(r["areas"])

        rows.append([
            f"{n} x {n}", f"{r['geom'].mesh.num_cells()}", f"{r['solver'].V.dim()}",
            f"{max_asym:.2e}", f"{err:.3e}",
            f"{r['t_setup']:.4f}", f"{r['t_fwd']:.4f}", f"{r['t_jac']:.4f}",
            f"{r['t_setup'] + r['t_fwd'] + r['t_jac']:.4f}",
            f"{r['areas'][0]:.4f}", f"{r['areas'][1]:.4f}",
            f"{r['areas'][2]:.4f}", f"{r['areas'][3]:.4f}",
        ])

    save_table(
        "tabla3_desempeno_malla",
        ["Malla", "Celdas", "DOFs CG(1)", "max|F-F^T|", "err(b) vs 128",
         "t_setup [s]", "t_forward [s]", "t_jacobiano [s]", "t_total [s]",
         "|E0|", "|E1|", "|E2|", "|E3|"],
        rows,
        caption=("Convergencia de malla medida sobre voltajes (ref: 128x128). "
                 "Tiempos reales, incluida la malla de referencia."),
        label="tab:desempeno_malla",
    )

    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    idx_plot = [i for i, n in enumerate(resolutions) if n != ref_n]
    axes[0].loglog([resolutions[i] for i in idx_plot],
                   [max(err_list[i], 1e-16) for i in idx_plot],
                   "s--", color="#d62728", lw=2, ms=7,
                   label=r"$\|b_n - b_{\mathrm{ref}}\|\,/\,\|b_{\mathrm{ref}}\|$")
    axes[0].set_xlabel("Resolución de malla")
    axes[0].set_ylabel("Error relativo de los voltajes")
    axes[0].set_title(
        "Convergencia de los voltajes respecto\nde la malla de referencia",
        fontsize=11,
    )
    axes[0].set_xticks([resolutions[i] for i in idx_plot])
    axes[0].set_xticklabels([str(resolutions[i]) for i in idx_plot])
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend(fontsize=9)

    axes[1].plot(dofs_list, t_fwd_list, "o-", color="#2ca02c", lw=2, ms=6,
                 label="Problema directo")
    axes[1].plot(dofs_list, t_jac_list, "s--", color="#ff7f0e", lw=2, ms=6,
                 label="Ensamblaje del jacobiano")
    axes[1].plot(dofs_list, np.array(t_fwd_list) + np.array(t_jac_list),
                 "^:", color="#9467bd", lw=2, ms=6,
                 label="Problema directo + jacobiano")
    axes[1].set_xlabel("Grados de libertad (CG(1))")
    axes[1].set_ylabel("Tiempo [s]")
    axes[1].set_title(
        "Costo computacional en función\nde los grados de libertad",
        fontsize=11,
    )
    axes[1].set_xticks(dofs_list)
    axes[1].set_xticklabels([str(d) for d in dofs_list])
    axes[1].legend(fontsize=9)
    axes[1].grid(True, ls="--", alpha=0.5)

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "analysis_mesh_convergence.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Gráfico] {os.path.relpath(out, ROOT_DIR)}")

    # Figura condicional: longitudes efectivas de los electrodos
    areas_ref = np.array(areas_list[-1])
    diffs = [np.abs(np.array(a) - areas_ref) / np.maximum(areas_ref, 1e-14)
             for a in areas_list]
    max_diff = max(float(np.max(d)) for d in diffs)
    if max_diff > 0.01:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        markers = ["o", "s", "^", "D"]
        for k, name in enumerate(["E0", "E1", "E2", "E3"]):
            ys = [areas_list[i][k] for i in range(len(resolutions))]
            ax.plot(resolutions, ys, marker=markers[k], color=colors[k],
                    lw=2, ms=7, label=name)
        ax.set_xlabel("Resolución de malla")
        ax.set_ylabel("Longitud efectiva del electrodo")
        ax.set_title(
            "Longitud efectiva de los electrodos\nsegún la resolución de malla",
            fontsize=11,
        )
        ax.set_xticks(resolutions)
        ax.set_xticklabels([str(n) for n in resolutions])
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")
        plt.tight_layout()
        out_len = os.path.join(PLOTS_DIR, "analysis_electrode_effective_lengths.png")
        plt.savefig(out_len, dpi=300)
        plt.close()
        print(f"[Gráfico] {os.path.relpath(out_len, ROOT_DIR)}")
    else:
        print(f"[Gráfico] Omitido: longitudes efectivas varían <1% "
              f"(máx {max_diff*100:.3f}%); ver tabla 3.")


# ---------------------------------------------------------------------------
# Figura: GN, regularización y ruido
# ---------------------------------------------------------------------------

def run_gn_regularization_noise_study():
    print("\n>>> Gráfico: GN regularización/ruido")
    geom = EITGeometry(nx=32, ny=32)
    solver = EITForwardSolver(geom, current_intensity=1.0)
    sens = EITSensitivity(geom, current_intensity=1.0)

    sigma_true = np.array([2.5, 1.0, 1.0, 1.0])
    sigma_exact = reconstruct_quadrants(geom.mesh, geom.subdomains, sigma_true)
    F_true, _ = solver.compute_ntd_matrix(sigma_exact)
    b_true = extract_measurement_vector(F_true, PAIRS, symmetrize=False)

    alphas = np.logspace(-6, -1, 11)
    noise_levels = [0.001, 0.01, 0.05]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    rng = np.random.default_rng(123)

    noisy = {eta: add_relative_noise(b_true, eta, rng) for eta in noise_levels}
    err_curves = {eta: [] for eta in noise_levels}
    res_hist = {}

    for eta in noise_levels:
        b_meas = noisy[eta]
        for alpha in alphas:
            sigma_k = np.ones(4)
            hist = []
            for _ in range(6):
                sf = reconstruct_quadrants(geom.mesh, geom.subdomains, sigma_k)
                F_k, pots_k = solver.compute_ntd_matrix(sf)
                b_k = extract_measurement_vector(F_k, PAIRS, symmetrize=False)
                res = b_meas - b_k
                hist.append(float(np.linalg.norm(res)))
                A_k = sens.build_jacobian(pots_k, num_params=4)
                sigma_k = np.clip(sigma_k + solve_least_squares(A_k, res, alpha=alpha), 0.2, 5.0)
                if hist[-1] < 1e-4:
                    break
            err_curves[eta].append(
                float(np.linalg.norm(sigma_k - sigma_true) / np.linalg.norm(sigma_true) * 100)
            )
            if np.isclose(alpha, 1e-4):
                res_hist[eta] = hist

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for eta, col in zip(noise_levels, colors):
        axes[0].semilogx(alphas, err_curves[eta], "o-", color=col, lw=2, ms=5,
                         label=rf"Ruido {eta*100:.1f}%")
    axes[0].axvline(1e-4, color="gray", ls=":", lw=1.5)
    axes[0].set_xlabel(r"Parámetro de regularización $\alpha$")
    axes[0].set_ylabel("Error relativo de la conductividad reconstruida [%]")
    axes[0].set_title("Influencia de la regularización y el ruido", fontsize=11)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, which="both", ls="--", alpha=0.5)

    for eta, col in zip(noise_levels, colors):
        h = res_hist.get(eta, [])
        if h:
            axes[1].semilogy(range(1, len(h) + 1), h, "s-", color=col, lw=2, ms=5,
                             label=rf"Ruido {eta*100:.1f}%")
    axes[1].set_xlabel("Iteración de Gauss-Newton")
    axes[1].set_ylabel(r"$\|r\|$ (residuo absoluto)")
    axes[1].set_title(r"Evolución del residuo para $\alpha = 10^{-4}$", fontsize=11)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "analysis_gn_regularization_noise.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Gráfico] {os.path.relpath(out, ROOT_DIR)}")


# ---------------------------------------------------------------------------
# Figura: TSVD truncamiento
# ---------------------------------------------------------------------------

def run_tsvd_truncation_study():
    print("\n>>> Gráfico: TSVD truncamiento")
    from fenics import Function, FunctionSpace

    geom = EITGeometry(nx=32, ny=32)
    solver = EITForwardSolver(geom, current_intensity=1.0)
    sens = EITSensitivity(geom, current_intensity=1.0)

    V_dg = FunctionSpace(geom.mesh, "DG", 0)
    sigma0 = Function(V_dg)
    sigma0.vector()[:] = 1.0
    _, pots0 = solver.compute_ntd_matrix(sigma0)
    A = sens.build_jacobian(pots0, num_params=4)

    delta_true = np.array([0.7, -0.3, 0.1, 0.4])
    delta_b_exact = A @ delta_true

    ranks = [1, 2, 3, 4]
    noise_levels = [0.005, 0.02, 0.08]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    n_trials = 50
    rng = np.random.default_rng(2026)

    mean_err = {eta: [] for eta in noise_levels}
    std_err = {eta: [] for eta in noise_levels}
    tik_ref = {}

    for eta in noise_levels:
        trials = [add_relative_noise(delta_b_exact, eta, rng) for _ in range(n_trials)]
        for r in ranks:
            errs = []
            for db in trials:
                d_rec, _, _, _ = solve_svd_linearized(A, db, n_singular_values=r)
                errs.append(float(np.linalg.norm(d_rec - delta_true) / np.linalg.norm(delta_true) * 100))
            mean_err[eta].append(float(np.mean(errs)))
            std_err[eta].append(float(np.std(errs)))
        tik = []
        for db in trials:
            d_tik = solve_least_squares(A, db, alpha=1e-3)
            tik.append(float(np.linalg.norm(d_tik - delta_true) / np.linalg.norm(delta_true) * 100))
        tik_ref[eta] = float(np.mean(tik))

    _, S, _, _ = solve_svd_linearized(A, delta_b_exact, n_singular_values=4)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for eta, col in zip(noise_levels, colors):
        axes[0].errorbar(ranks, mean_err[eta], yerr=std_err[eta], fmt="o-",
                         color=col, lw=2, ms=5, capsize=4,
                         label=rf"TSVD, ruido {eta*100:.1f}%")
        axes[0].axhline(tik_ref[eta], color=col, ls=":", lw=1.3, alpha=0.8,
                        label=rf"Tikhonov, ruido {eta*100:.1f}%")
    axes[0].set_xticks(ranks)
    axes[0].set_xlabel("Rango de truncamiento $r$")
    axes[0].set_ylabel("Error relativo medio [%]")
    axes[0].set_title(
        "Error de reconstrucción según el rango de truncamiento\n"
        "(50 realizaciones de ruido; barras: desviación estándar)",
        fontsize=10,
    )
    axes[0].legend(fontsize=7.5, ncol=2, loc="best")
    axes[0].grid(True, ls="--", alpha=0.5)

    idx = np.arange(1, len(S) + 1)
    w_tsvd = np.array([1.0 if i <= 3 else 0.0 for i in idx])
    w_tik_3 = (S ** 2) / (S ** 2 + 1e-3)
    w_tik_2 = (S ** 2) / (S ** 2 + 1e-2)
    axes[1].plot(idx, w_tsvd, "s--", color="#d62728", lw=2, ms=7, label="TSVD, $r=3$")
    axes[1].plot(idx, w_tik_3, "o-", color="#1f77b4", lw=2, ms=7,
                 label=r"Tikhonov, $\alpha=10^{-3}$")
    axes[1].plot(idx, w_tik_2, "^-", color="#2ca02c", lw=2, ms=7,
                 label=r"Tikhonov, $\alpha=10^{-2}$")
    axes[1].set_xticks(idx)
    axes[1].set_ylim(-0.05, 1.1)
    axes[1].set_xlabel("Modo singular $i$")
    axes[1].set_ylabel("Factor de filtro $w_i$")
    axes[1].set_title("Factores de filtro espectral", fontsize=11)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, ls="--", alpha=0.5)

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "analysis_tsvd_truncation.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Gráfico] {os.path.relpath(out, ROOT_DIR)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SECTIONS = {
    "table1": generate_table1_verification_summary,
    "table2": generate_table2_pytest_matrix,
    "table3": run_mesh_convergence_study,
    "gn": run_gn_regularization_noise_study,
    "tsvd": run_tsvd_truncation_study,
}


def main():
    parser = argparse.ArgumentParser(description="Benchmark y análisis EIT (Ex1–Ex4)")
    parser.add_argument("--only", default="all",
                        help="table1|table2|table3|gn|tsvd|all")
    args = parser.parse_args()

    if args.only == "all":
        targets = ["table1", "table2", "table3", "gn", "tsvd"]
    elif args.only in SECTIONS:
        targets = [args.only]
    else:
        parser.error(f"--only inválido: {args.only}")

    for t in targets:
        SECTIONS[t]()

    print("\n[OK] Análisis completado.")


if __name__ == "__main__":
    main()
