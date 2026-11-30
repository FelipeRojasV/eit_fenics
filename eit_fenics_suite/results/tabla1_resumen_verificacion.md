### Resumen de verificación numérica (Ejercicios 1 a 4).

| Experimento | Configuración | Métrica clave | Valor obtenido | Observación |
| --- | --- | --- | --- | --- |
| Ex 1: GN iterativo (Problema 1.1) | Malla 32x32, alpha=1e-03, máx_iter=10 | err(6 sim.) / err(9 orig.) | 1.044% / 1.292% | σ_bib=[0.459, 0.799, 0.778, 1.095], iter=8, razón=stagnation |
| Ex 2: Reciprocidad | Malla 36x36, sigma gaussiana | max|F-F^T| / ||F-F^T||_F | 8.88e-16 / 1.29e-15 | Simetría verificada (N_indep=6) |
| Ex 3: Gauss-Newton sintético | Malla 32x32, alpha=1e-4, ruido=0.005 | Error relativo σ (posible inverse crime) | 0.41% | 6 iteraciones |
| Ex 4: TSVD | Malla 32x32, r=4, ruido=0.002 | cond(A) / Error relativo Δσ | 8.60 / 0.52% | s_1=1.730e+00, s_4=2.013e-01 |
