"""
Ejercicio 2: reciprocidad f_j(k) = f_k(j) y conteo de mediciones independientes.
"""

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eit_lib.results_io import save_raw
from eit_lib import EITGeometry, EITForwardSolver

from fenics import FunctionSpace, interpolate, Expression
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_exercise_2():
    print("\n[Ej2] reciprocidad y mediciones independientes")

    geom = EITGeometry(nx=36, ny=36)
    solver = EITForwardSolver(geom, current_intensity=1.0)

    V_sigma = FunctionSpace(geom.mesh, "Lagrange", 1)
    sigma_expr = Expression(
        "1.0 + 0.9 * exp(-4.0*(pow(x[0]-0.2, 2) + pow(x[1]-0.1, 2)))",
        degree=2,
    )
    sigma = interpolate(sigma_expr, V_sigma)
    F, _ = solver.compute_ntd_matrix(sigma)

    diff_12 = abs(F[0, 1] - F[1, 0])
    diff_13 = abs(F[0, 2] - F[2, 0])
    diff_23 = abs(F[1, 2] - F[2, 1])

    print(f"  |f1(2)-f2(1)| = {diff_12:.2e}")
    print(f"  |f1(3)-f3(1)| = {diff_13:.2e}")
    print(f"  |f2(3)-f3(2)| = {diff_23:.2e}")

    n = 3
    n_indep = n * (n + 1) // 2
    print(f"  Mediciones independientes: {n_indep}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # Panel izquierdo: asimetría de la NtD
    ax = axes[0]
    asym = np.abs(F - F.T)
    im = ax.imshow(asym, cmap="hot_r", origin="upper")
    ax.set_title("Asimetría de la matriz NtD", fontsize=11)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["1", "2", "3"])
    ax.set_yticklabels(["1", "2", "3"])
    ax.set_xlabel(r"Índice $k$")
    ax.set_ylabel(r"Índice $j$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$|F - F^{T}|$")
    cbar.formatter.set_powerlimits((-2, 2))

    # Panel derecho: reciprocidad de Green
    ax = axes[1]
    vals_jk = np.array([F[0, 1], F[0, 2], F[1, 2]])
    vals_kj = np.array([F[1, 0], F[2, 0], F[2, 1]])
    ax.scatter(vals_jk, vals_kj, color="#d62728", s=80,
               label=r"$f_j(k)$ vs $f_k(j)$", zorder=3)
    lim_lo = float(min(vals_jk.min(), vals_kj.min())) * 1.05
    lim_hi = float(max(vals_jk.max(), vals_kj.max())) * 1.05
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1.2,
            label=r"$y = x$")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$f_j(k)$")
    ax.set_ylabel(r"$f_k(j)$")
    ax.set_title("Reciprocidad de Green", fontsize=11)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best")

    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), "..", "plots",
                             "ex2_reciprocity.png")
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close()

    save_raw("ex2", {
        "F": F,
        "diff_12": np.array(diff_12),
        "diff_13": np.array(diff_13),
        "diff_23": np.array(diff_23),
        "n_indep": np.array(n_indep),
    })
    print(f"  [Guardado] {os.path.normpath(plot_path)}")


if __name__ == "__main__":
    run_exercise_2()
