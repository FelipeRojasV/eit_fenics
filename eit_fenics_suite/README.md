# EIT FEniCS Legacy Suite

Biblioteca modular en Python sobre FEniCS Legacy (dolfin 2019.1.0) para la
resolución y el análisis numérico de problemas directos e inversos en
Tomografía de Impedancia Eléctrica (EIT). El desarrollo sigue el marco
matemático de Ammari, Seo y Woo en *Mathematical Modeling in Biomedical
Imaging I*, y cubre los ejercicios 1 a 4 del capítulo: problema directo e
inverso en un sistema de cuatro electrodos, verificación de la relación de
reciprocidad, reconstrucción por mínimos cuadrados no lineales y
reconstrucción linealizada mediante descomposición en valores singulares.

El caso de conductividad compleja (Two-Channel EIT, Example 1.5 del texto)
no forma parte de esta versión. Se trata de un problema de naturaleza
espectroscópica que se aparta del objetivo central de reconstrucción de la
conductividad en el dominio.

La suite requiere FEniCS Legacy y no incluye modo fallback. Si FEniCS no
está disponible, cualquier importación de `eit_lib` lanza `ImportError`.

## Instalación

    conda create -n fenics -c conda-forge fenics=2019.1.0 matplotlib scipy numpy pytest petsc4py
    conda activate fenics
    pip install -e .

## Estructura

    eit_fenics_suite/
    ├── eit_lib/                  Núcleo de la biblioteca
    │   ├── _fenics_check.py       Verificación de dependencia FEniCS
    │   ├── constants.py           PAIRS_INDEP y constantes compartidas
    │   ├── mesh_setup.py          Geometría, electrodos, cuadrantes
    │   ├── forward_solver.py      Problema directo (FEM)
    │   ├── sensitivity.py         Jacobiano adjunto
    │   ├── measurements.py        Extracción de vectores de medición
    │   ├── linear_solvers.py      LS regularizado (LUSolver) y TSVD
    │   ├── gauss_newton.py        Gauss-Newton con backtracking estricto
    │   ├── inversion.py           Re-exportador de compatibilidad
    │   ├── representation.py      DG0 <-> vector con dofmap explícito
    │   ├── quadrant_ordering.py   Conversión interna <-> bibliográfica
    │   └── results_io.py          E/S de NPZ
    ├── exercises/                Ejercicios 1 a 4
    ├── analysis/                 Orquestador de tablas y figuras
    ├── tests/                    Pruebas con pytest
    ├── results/                  Tablas .csv, .md y .tex (+ raw/)
    ├── plots/                    Figuras .png a 300 dpi
    ├── run_all.py
    ├── pyproject.toml
    └── README.md

## Uso

    python run_all.py
    python analysis/benchmark_analysis.py --only table1
    python analysis/benchmark_analysis.py --only table3
    python analysis/benchmark_analysis.py --only gn
    python analysis/benchmark_analysis.py --only tsvd

Secciones: `table1`, `table2`, `table3`, `gn`, `tsvd`, `all`.

Los ejercicios `exercises/exK_*.py` aceptan `save_outputs=False` para
ejecutarse sin escribir en `plots/` ni `results/raw/`. Los tests usan ese
modo para no sobrescribir los resultados oficiales.

## Salidas

Tablas en `results/` (`.csv`, `.md`, `.tex`):

- `tabla1_resumen_verificacion`: errores de voltaje de Ex1, reciprocidad de
  Ex2, error relativo de Ex3 y `cond(A)`/error de Ex4.
- `tabla2_pruebas_unitarias`: matriz de 22 tests vía API de pytest.
- `tabla3_desempeno_malla`: DOFs, error de voltajes respecto de la malla
  128×128, tiempos (`t_setup`, `t_forward`, `t_jacobiano`) y longitudes
  efectivas de los cuatro electrodos para mallas 16, 32, 64 y 128.

Figuras en `plots/` (300 dpi):

- `ex1_forward_inverse_1_1.png`: conductividad reconstruida (numeración
  bibliográfica), evolución del residuo relativo y voltajes de referencia.
- `ex1_sigma_history.png`: trayectoria de los cuatro parámetros de
  conductividad durante Gauss-Newton.
- `ex2_reciprocity.png`: asimetría de la matriz NtD y reciprocidad de Green.
- `ex3_least_squares_convergence.png`: evolución del residuo y conductividad
  reconstruida (numeración bibliográfica).
- `ex4_svd_spectrum_modes.png`: espectro de valores singulares y
  reconstrucción TSVD (numeración bibliográfica).
- `analysis_mesh_convergence.png`: convergencia de voltajes y costo
  computacional.
- `analysis_gn_regularization_noise.png`: influencia de la regularización y
  el ruido; evolución del residuo.
- `analysis_tsvd_truncation.png`: error de reconstrucción según rango de
  truncamiento y factores de filtro espectral.
- `analysis_electrode_effective_lengths.png` (condicional): longitudes
  efectivas de E0–E3 por resolución; se genera solo si varían más de 1 %
  respecto de la malla de referencia.

Los ejercicios guardan sus crudos en `results/raw/exK.npz`; el análisis los
lee. Si faltan, ejecuta el ejercicio correspondiente antes de construir la
tabla. Para forzar la regeneración con la versión actual del código:

    rm -f results/raw/*.npz results/tabla*.{csv,md,tex} plots/*.png
    python run_all.py

## Pruebas

    pytest -v

22 pruebas, todas ejecutadas contra DOLFIN/PETSc real. Se omiten
automáticamente si FEniCS no está disponible. Los tests no sobrescriben
`plots/` ni `results/raw/`.

Cobertura principal:

- Jacobiano adjunto vs. diferencias finitas centrales (homogéneo y
  heterogéneo) y detección de inversión global de signo.
- Backtracking estricto: no se acepta un paso que aumente el residuo;
  `termination_reason` distingue `tol_res_rel_reached`, `max_iter_reached`,
  `stagnation` y `backtracking_exhausted`.
- DG0: asignación por `dofmap.cell_dofs`, verificación física en el midpoint
  y rechazo de marcadores inválidos.
- Geometría: todas las celdas marcadas, posición de cada cuadrante y
  orientación de `imshow`.
- Recuperación sin ruido por mínimos cuadrados, dimensiones de TSVD y
  simetrización de mediciones.
- Ex1 iterativo: coherencia entre historial y residuo final, no crecimiento
  del residuo y no sobrescritura de resultados oficiales.

## Numeración de cuadrantes

La numeración coincide con Seo-Woo (Fig. 1.13):

    Ω1: inferior izquierda  (x < 0,  y < 0)   -> marcador 1
    Ω2: inferior derecha    (x >= 0, y < 0)   -> marcador 2
    Ω3: superior izquierda  (x < 0,  y >= 0)  -> marcador 3
    Ω4: superior derecha    (x >= 0, y >= 0)  -> marcador 4

El vector `sigma_values` se indexa como `sigma_values[marker - 1]`. Las
funciones `internal_to_bibliographic` y `bibliographic_to_internal` de
`eit_lib/quadrant_ordering.py` se conservan como identidad para
compatibilidad con el resto del software y con los tests.

## Limitaciones declaradas

El proyecto mantiene deliberadamente las siguientes simplificaciones:

- **Modelo de electrodos**: flujo uniforme y medición del potencial mediante
  promedio espacial. No se impone equipotencialidad sobre el electrodo
  activo. No se incorpora impedancia de contacto. No se implementa shunt
  ni CEM.
- **Parametrización**: cuatro cuadrantes completos de conductividad
  constante. Se omite la región periférica Ω0 de conductividad conocida
  (Fig. 1.13).
- **Mediciones**: nueve voltajes, de los cuales como máximo seis son
  independientes por reciprocidad. Los pares recíprocos de los datos
  bibliográficos se simetrizan solo para la inversión; la tabla original
  se conserva intacta.
- **Regularización**: Tikhonov sobre los incrementos de conductividad en
  cada iteración de Gauss-Newton, no sobre σ directamente.
- **Identificabilidad**: el sistema 6×4 es sobredeterminado, pero esto no
  garantiza unicidad. La identificabilidad local depende del rango y
  condicionamiento del jacobiano. En la parametrización de cuatro cuadrantes
  se ha observado `cond(A) ≈ 8.6`; esto no contradice el mal planteamiento
  general de EIT.
- **Validación sintética**: Ex3 y Ex4 generan datos con la misma
  discretización usada para reconstruir (posible inverse crime). Verifican
  coherencia interna del algoritmo, no exactitud física del jacobiano.
  `tests/test_sensitivity.py` sí valida el jacobiano independientemente
  mediante diferencias finitas.
- **Reciprocidad**: la simetría de la matriz NtD no demuestra convergencia
  de malla ni signo del jacobiano. La tabla 3 compara voltajes frente a la
  malla 128×128 como referencia.
- **Datos del Problema 1.1**: son datos bibliográficos / voltajes de
  referencia tabulados por Seo y Woo, no datos experimentales.

## Jacobiano

El prefactor `1/I` es positivo; las sensibilidades de los autopotenciales
son no negativas; las sensibilidades cruzadas pueden presentar ambos
signos. No todos los elementos del jacobiano son positivos.
