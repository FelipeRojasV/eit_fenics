"""
Ejercicio 1: Problema 1.1 — reconstrucción iterativa (Gauss-Newton).

Datos de referencia: tabla bibliográfica de Seo-Woo (p. 16).
No son datos experimentales: el enunciado plantea una simulación numérica.

Numeración de cuadrantes: coincide con Seo-Woo (Fig. 1.13).
    Ω1: inferior izquierda, Ω2: inferior derecha,
    Ω3: superior izquierda, Ω4: superior derecha.
"""

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eit_lib.results_io import save_raw
from eit_lib import (
    EITGeometry,
    EITForwardSolver,
    EITSensitivity,
    extract_measurement_vector,
    reconstruct_quadrants,
    gauss_newton_regularized,
    jacobian_diagnostics,
)
from eit_lib.constants import PAIRS_INDEP

from fenics import Function, FunctionSpace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Tabla bibliográfica de Seo-Woo (p. 16). NO MODIFICAR.
F_meas_table = np.array([
    [-2.0285, -1.3025, -1.0962],
    [-1.3068, -2.3413, -1.3633],
    [-1.1053, -1.3724, -2.5987],
])

PAIRS = PAIRS_INDEP  # alias local


def run_exercise_1(alpha=1e-3, max_iter=10, tol_res_rel=1e-4,
                   verbose=True, save_outputs=True):
    print("\n[Ej1] reconstrucción iterativa (Gauss-Newton)")

    geom = EITGeometry(nx=32, ny=32)
    solver = EITForwardSolver(geom, current_intensity=1.0)
    sens = EITSensitivity(geom, current_intensity=1.0)

    b_meas = extract_measurement_vector(F_meas_table, PAIRS, symmetrize=True)
    nb = np.linalg.norm(b_meas)

    def forward(sigma_vec):
        sf = reconstruct_quadrants(geom.mesh, geom.subdomains, sigma_vec)
        F, pots = solver.compute_ntd_matrix(sf)
        return F, pots

    def jac(pots):
        return sens.build_jacobian(pots, num_params=4)

    sigma0 = np.ones(4)
    F0, pots0 = forward(sigma0)
    b0 = extract_measurement_vector(F0, PAIRS, symmetrize=True)
    A0 = jac(pots0)
    diag0 = jacobian_diagnostics(A0)
    print(f"  sigma inicial: {sigma0}")
    print(f"  cond(A0) = {diag0['cond']:.3f}, rank(A0) = {diag0['rank']}")
    print(f"  S(A0) = {np.round(diag0['S'], 4)}")

    result = gauss_newton_regularized(
        forward=forward,
        jacobian=jac,
        b_meas=b_meas,
        sigma0=sigma0,
        alpha=alpha,
        max_iter=max_iter,
        tol_res_rel=tol_res_rel,
        bounds=(0.2, 5.0),
        verbose=verbose,
    )

    sigma_final = result["sigma"]
    F_final = result["F_final"]

    b_sim_ini = b0
    b_sim_fin = result["b_final"]

    b_orig_meas_9 = F_meas_table.flatten()
    b_orig_sim_9_ini = F0.flatten()
    b_orig_sim_9_fin = F_final.flatten()

    err_6 = float(np.linalg.norm(b_sim_fin - b_meas) / nb)
    err_9 = float(np.linalg.norm(b_orig_sim_9_fin - b_orig_meas_9)
                  / np.linalg.norm(b_orig_meas_9))
    err_6_ini = float(np.linalg.norm(b_sim_ini - b_meas) / nb)
    err_9_ini = float(np.linalg.norm(b_orig_sim_9_ini - b_orig_meas_9)
                      / np.linalg.norm(b_orig_meas_9))

    print(f"  sigma_final = {np.round(sigma_final, 4)}")
    print(f"  iteraciones (evaluaciones) = {result['n_iter']}, "
          f"pasos aceptados = {result['accepted_steps']}, "
          f"razón = {result['termination_reason']}")
    print(f"  err voltajes (6 simetrizados) inicial = {err_6_ini*100:.3f} %")
    print(f"  err voltajes (6 simetrizados) final   = {err_6*100:.3f} %")
    print(f"  err voltajes (9 originales)   inicial = {err_9_ini*100:.3f} %")
    print(f"  err voltajes (9 originales)   final   = {err_9*100:.3f} %")
    print(f"  tiempo = {result['elapsed']:.3f} s")

    if save_outputs:
        # --- Figura principal de Ex1 (3 paneles) ---
        # sigma_final ya está en numeración bibliográfica.
        grid = np.asarray(sigma_final).reshape(2, 2)
        # grid[0, :] = fila inferior = [Ω1, Ω2]
        # grid[1, :] = fila superior = [Ω3, Ω4]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        # Panel 1: conductividad reconstruida
        ax = axes[0]
        im = ax.imshow(grid, cmap="viridis", origin="lower",
                       extent=[-1, 1, -1, 1])
        ax.set_title("Conductividad reconstruida\n(numeración bibliográfica)",
                     fontsize=11)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        labels_quad = [["Ω1", "Ω2"], ["Ω3", "Ω4"]]
        vmin, vmax = float(np.min(grid)), float(np.max(grid))
        for i in range(2):
            for j in range(2):
                val = grid[i, j]
                norm = 0.5 if vmax == vmin else (val - vmin) / (vmax - vmin)
                color = "black" if norm > 0.5 else "white"
                ax.text(-0.5 + j, -0.5 + i,
                        f"${labels_quad[i][j]}$\n${val:.3f}$",
                        ha="center", va="center", color=color, fontsize=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$\sigma$")

        # Panel 2: evolución del residuo relativo
        ax = axes[1]
        hist_rel = result["history_res_rel"]
        n_eval = len(hist_rel)
        ax.semilogy(np.arange(1, n_eval + 1), hist_rel, "o-",
                    color="#d62728", lw=2, ms=6)
        ax.axhline(tol_res_rel, color="gray", ls=":",
                   label=rf"Tolerancia $= {tol_res_rel:.0e}$")
        ax.set_xlabel("Evaluación del residuo")
        ax.set_ylabel(r"$\|r\| \,/\, \|b_{\mathrm{ref}}\|$")
        ax.set_title("Evolución del residuo relativo", fontsize=11)
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend(fontsize=9)

        # Panel 3: voltajes independientes de referencia
        ax = axes[2]
        labels = [rf"$f_{{{j}}}({k})$" for j, k in PAIRS]
        x = np.arange(len(labels))
        w = 0.27
        ax.bar(x - w, b_meas, w, label="Datos bibliográficos simetrizados",
               color="#1f77b4")
        ax.bar(x, b_sim_ini, w, label=r"Simulación inicial ($\sigma = 1$)",
               color="#ff7f0e")
        ax.bar(x + w, b_sim_fin, w, label="Simulación final", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45)
        ax.set_ylabel("Voltaje")
        ax.set_title("Voltajes independientes de referencia", fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, ls="--", alpha=0.5, axis="y")

        plt.tight_layout()
        plot_path = os.path.join(os.path.dirname(__file__), "..", "plots",
                                 "ex1_forward_inverse_1_1.png")
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plt.savefig(plot_path, dpi=300)
        plt.close()

        # --- Figura nueva: evolución de los parámetros de conductividad ---
        # history_sigma ya está en numeración bibliográfica.
        hist_sigma = np.asarray(result["history_sigma"])  # (n_pasos+1, 4)
        n_pasos = hist_sigma.shape[0]
        x_steps = np.arange(n_pasos)

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        markers = ["o", "s", "^", "D"]
        for k in range(4):
            ax.plot(x_steps, hist_sigma[:, k],
                    marker=markers[k], color=colors[k], lw=2, ms=7,
                    label=rf"$\Omega_{{{k+1}}}$ (bibliográfica)")
        ax.set_xlabel("Actualizaciones aceptadas de Gauss-Newton")
        ax.set_ylabel(r"Conductividad $\sigma$")
        ax.set_title("Evolución de los parámetros de conductividad", fontsize=11)
        ax.set_xticks(x_steps)
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        sigma_plot_path = os.path.join(os.path.dirname(__file__), "..", "plots",
                                       "ex1_sigma_history.png")
        plt.savefig(sigma_plot_path, dpi=300)
        plt.close()

        # --- Guardar NPZ ---
        save_raw("ex1", {
            "F_meas_table": F_meas_table,
            "F_sim_ini": F0,
            "F_sim_fin": F_final,
            "A0": A0,
            "cond_A0": np.array(diag0["cond"]),
            "rank_A0": np.array(diag0["rank"]),
            "S_A0": diag0["S"],
            "b_meas": b_meas,
            "b_sim_ini": b_sim_ini,
            "b_sim_fin": b_sim_fin,
            "b_orig_meas_9": b_orig_meas_9,
            "b_orig_sim_9_ini": b_orig_sim_9_ini,
            "b_orig_sim_9_fin": b_orig_sim_9_fin,
            "sigma0": sigma0,
            "sigma_final": sigma_final,
            "sigma_final_bib": sigma_final,  # ya en numeración bibliográfica
            "history_res_abs": result["history_res_abs"],
            "history_res_rel": result["history_res_rel"],
            "history_sigma": result["history_sigma"],
            "history_dsigma_norm": result["history_dsigma_norm"],
            "n_iter": np.array(result["n_iter"]),
            "accepted_steps": np.array(result["accepted_steps"]),
            "elapsed": np.array(result["elapsed"]),
            "termination_reason": np.array(result["termination_reason"]),
            "err_6_ini": np.array(err_6_ini),
            "err_6_fin": np.array(err_6),
            "err_9_ini": np.array(err_9_ini),
            "err_9_fin": np.array(err_9),
            "alpha": np.array(alpha),
            "max_iter": np.array(max_iter),
        })
        print(f"  [Guardado] {os.path.normpath(plot_path)}")
        print(f"  [Guardado] {os.path.normpath(sigma_plot_path)}")

    return result


if __name__ == "__main__":
    run_exercise_1()
