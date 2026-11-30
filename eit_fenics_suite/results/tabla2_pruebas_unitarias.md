### Resultados de la verificación automatizada mediante pytest.

| Archivo de prueba | Caso de prueba | Criterio / Tolerancia | Estado |
| --- | --- | --- | --- |
| tests/test_ex1_iterative.py | test_ex1_converges_and_preserves_bibliographic_data | Datos intactos, razón válida | PASSED |
| tests/test_ex1_iterative.py | test_ex1_residual_decreases | final_res_rel <= inicial | PASSED |
| tests/test_ex1_iterative.py | test_ex1_history_matches_final | rtol = 1e-10 | PASSED |
| tests/test_ex1_iterative.py | test_ex1_no_overwrites_official_outputs | plots/ y raw/ sin cambios | PASSED |
| tests/test_forward.py | test_ntd_matrix_symmetric_for_homogeneous_sigma | atol = 1e-8 | PASSED |
| tests/test_forward.py | test_electrode_areas_consistency | rtol = 1e-5 (np.allclose) | PASSED |
| tests/test_geometry.py | test_all_cells_marked[8] | Verificación estándar | PASSED |
| tests/test_geometry.py | test_all_cells_marked[16] | Verificación estándar | PASSED |
| tests/test_geometry.py | test_all_cells_marked[33] | Verificación estándar | PASSED |
| tests/test_geometry.py | test_quadrant_markers_correct_position | Midpoint coherente con marcador | PASSED |
| tests/test_geometry.py | test_reconstruct_quadrants_values_physical | atol = 1e-12 (eval midpoint) | PASSED |
| tests/test_geometry.py | test_reconstruct_quadrants_rejects_unmarked | RuntimeError esperado | PASSED |
| tests/test_geometry.py | test_ordering_roundtrip | Permutación invertible | PASSED |
| tests/test_geometry.py | test_grid_for_imshow_orientation | Filas inferior/superior coherentes | PASSED |
| tests/test_inversion.py | test_extract_symmetrize_flag | Igualdad exacta | PASSED |
| tests/test_inversion.py | test_least_squares_recovers_noiseless | atol = 1e-10 | PASSED |
| tests/test_inversion.py | test_svd_returns_correct_shapes | Dimensiones exactas | PASSED |
| tests/test_inversion.py | test_backtracking_exhausted_does_not_increase_residual | termination_reason exacto | PASSED |
| tests/test_reciprocity.py | test_reciprocity_holds_for_inhomogeneous_sigma | atol = 1e-6 | PASSED |
| tests/test_sensitivity.py | test_jacobian_fd_matches_adjoint[False] | Verificación estándar | PASSED |
| tests/test_sensitivity.py | test_jacobian_fd_matches_adjoint[True] | Verificación estándar | PASSED |
| tests/test_sensitivity.py | test_jacobian_detects_global_sign_flip | rel_err_flip > 1 | PASSED |
| Resumen suite | Total: 22 pruebas | Tiempo total: 3.71 s | OK |
