"""
Constantes compartidas por la suite EIT.

PAIRS_INDEP define los seis pares (j, k) de mediciones independientes
por reciprocidad, con j <= k, para un sistema de cuatro electrodos
(E0 fuente, E1, E2, E3 sumideros). Coincide con la convención de
Seo-Woo (Problema 1.1) y con la usada en todos los módulos.
"""

# Pares (j, k) con j <= k; j, k en {1, 2, 3}.
PAIRS_INDEP = (
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
)

__all__ = ["PAIRS_INDEP"]
