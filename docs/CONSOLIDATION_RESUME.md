# Seguimiento de la campaña final de consolidación

Documento operativo para reanudar sin repetir investigaciones. Prevalecen los informes específicos citados.

- **Punto de partida:** `fb0ab8a` (registro multistart IRLS aceptado; CI: cinco trabajos de regresión aprobados, aceptación científica fallida en tres golden).
- **Checkpoints:** `d43fc7b` preregistro IRLS; `3d7d324` Etapa 2; `0eb4d7c` auditoría (optimalidad local RMN, xfail verificados, protocolo manual); `429e9b1` instalación aislada; `810d7c4` enmienda 1 del preregistro (presupuesto 220 h-CPU, decidida sin observar resultados).
- **CI:** `3d7d324` y `0eb4d7c`: cinco trabajos de regresión aprobados; aceptación científica fallida (tres golden, conocido). Conclusión global: fallo.
- **Etapa actual:** campaña IRLS en ejecución (worktree congelado en `d43fc7b`, 14 procesos, grupo de procesos 10557, iniciada 2026-12-02 10:48). Fin previsto ≈ 2026-12-03 01:00 si la carga ajena no crece. Vigilante de presupuesto: `scratchpad/budget_watch.py` (no versionado) envía SIGTERM al grupo al llegar a 220 h-CPU sumando `seconds` y lo anota en `run.log`. Si la sesión se pierde, comprobar el presupuesto a mano con el mismo cálculo antes de reanudar.
- **Pendiente tras la campaña:** `summarize` → `summary.json`, análisis según el preregistro, `NMR_IRLS_FULL_REFIT.md`, integración (solo si la regla §9 se cumple), Etapa 5 (matriz, dictamen y candidato), retirar el worktree.

## Hecho en esta campaña

- `validation/irls_refit_campaign.py`: campaña reanudable (procedencia de `coverage_campaign`), métodos A/B/C, diagnóstico de parada prematura de Powell; `tests/test_irls_refit_campaign.py` (reanudación con línea truncada, rechazo de contrato y procedencia).
- `validation/irls_refit_perf.py` → `validation/results/irls_campaign/perf.json`: coste por réplica.
- `validation/stage_powell_12_survey.py` → `validation/results/irls_campaign/powell_12_survey.json`: Powell productivo en cuatro diseños 1:2 — agotamiento de 2000 evaluaciones en uno (10/10) y "éxito" lejos del mínimo en otros (9/10 y 7/10 con brecha relativa > 1e−4). Limitación del optimizador, no del IRLS.
- `docs/IRLS_CAMPAIGN_PREREGISTRATION.md`: preregistro fijado antes de los resultados.

## Campaña pendiente / en curso

Worktree congelado: `../hmfit-irls-campaign` en el commit del preregistro. Salida: `validation/results/irls_campaign/raw/` del repositorio principal (no versionar hasta terminar). Reanudar (misma orden; omite realizaciones completas):

```
cd ../hmfit-irls-campaign
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 setsid nohup \
  ../GUI_HM_fit/.venv/bin/python -m validation.irls_refit_campaign run \
  ../GUI_HM_fit/validation/results/irls_campaign/raw --workers 14 \
  >> ../GUI_HM_fit/validation/results/irls_campaign/run.log 2>&1 &
```

Si el worktree no existe: `git worktree add ../hmfit-irls-campaign <commit del preregistro>`. Resumen: `python -m validation.irls_refit_campaign summarize <raw> --json <summary.json>`. No editar el worktree mientras corre.

- Etapa 2 (`3d7d324`): `validation/stage_derivatives_benchmark.py`, `validation/stage_equilibrium_derivatives_eval.py`, resultados en `validation/results/derivatives/`; decisión en `DERIVATIVES_DESIGN.md`. Corrección productiva en `hmfit_core/utils/errors.py` (`model_settings_log_beta_jacobian`) con `tests/test_model_settings_uncertainty.py`.
- Salvaguarda no destructiva de optimalidad local en RMN (`local_optimality` en `export_data`, notas y `irls_diagnostics`; desactivable con `local_optimality_check=False`, que usa `IRLSRefitter` en réplicas): `tests/test_nmr_local_optimality.py`.
- `validation/manual_validation_inputs.py` y `MANUAL_VALIDATION_PROTOCOL.md` completado (falta SHA candidato).
- Banco de literatura repetido tras los cambios: 2 reproducidos, 4 parciales, 3 no reproducidos, 1 no soportado (sin cambio).
- Nota operativa: la prueba smoke de `coverage_campaign` falla si la suite se lanza sin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` (la procedencia registra los hilos y la ejecución los fija); es la salvaguarda funcionando, no un defecto. Ejecutar la suite siempre con esas variables, como en CI.

## Siguientes etapas

3. Auditoría: suite, aceptación científica separada, xfail, CI.
4. Protocolo manual con candidato.
5. Dictamen e informe.

## Decisiones científicas pendientes

- Fiabilidad de Powell en 1:2: implementada solo la advertencia diagnóstica; cambiar optimizador, tolerancias o pulir la solución por defecto queda como propuesta para el autor.
- Integración de full-refit IRLS según la regla del preregistro.
