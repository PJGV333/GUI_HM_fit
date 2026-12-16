# Seguimiento de la campaña final de consolidación

Documento operativo para reanudar sin repetir investigaciones. Prevalecen los informes específicos citados.

- **Punto de partida:** `fb0ab8a` (registro multistart IRLS aceptado; CI: cinco trabajos de regresión aprobados, aceptación científica fallida en tres golden).
- **Checkpoints:** `d43fc7b` preregistro IRLS; `3d7d324` Etapa 2; `0eb4d7c` auditoría (optimalidad local RMN, xfail verificados, protocolo manual); `429e9b1` instalación aislada; `810d7c4` enmienda 1 del preregistro (presupuesto 220 h-CPU, decidida sin observar resultados). `5c660c2` campaña suspendida. **`96a737e` optimización Newton–Raphson integrada** (`INT` del procedimiento de equivalencia).
- **Pruebas en `96a737e`:** suite local 847 aprobadas, 0 fallidas, 3 omitidas, 8 deseleccionadas, 16 xfail (6 min 17 s, un proceso, `nice 10`); aceptación científica separada: los 3 fallos golden conocidos.
- **CI:** `3d7d324` y `0eb4d7c`: cinco trabajos de regresión aprobados; aceptación científica fallida (tres golden, conocido). Conclusión global: fallo.
- **Estado de la campaña IRLS: SUSPENDIDA** el 2026-12-02 13:30 MST a petición del autor, para liberar la computadora (SIGTERM al grupo de procesos de la campaña; vigilante detenido antes). Sin resultados estadísticos consultados. Integridad verificada: sin líneas truncadas, filas inválidas, duplicados ni huecos; manifiesto con una única procedencia (`d43fc7b`, limpia); worktree intacto en `d43fc7b`. Las realizaciones en curso al detener (≤ 14) no se escribieron y se recalcularán al reanudar.

| Celda | Completas / N | Avance |
|---|---:|---:|
| p11-homo | 44 / 400 | 11.0 % |
| p11-hetero | 43 / 400 | 10.8 % |
| p12-homo | 40 / 200 | 20.0 % |
| p12-hetero | 39 / 200 | 19.5 % |
| c11-common | 43 / 200 | 21.5 % |
| c12-weak | 41 / 100 | 41.0 % |
| **Total** | **250 / 1500** | **16.7 %** |

Presupuesto consumido: 36.6 h-CPU (suma de `seconds`) de 220 (enmienda 1). Reanudar **solo con autorización del autor**, con el mismo código (`d43fc7b`); no mezclar con otra implementación sin estrategia de equivalencia aprobada.

### Reanudar la campaña y su vigilante

```
R=/home/unison-pjgv/Documentos/GitHub/GUI_HM_fit/validation/results/irls_campaign
cd /home/unison-pjgv/Documentos/GitHub/hmfit-irls-campaign      # worktree en d43fc7b; comprobar: git rev-parse HEAD; git status --short (vacío)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 setsid nohup \
  /home/unison-pjgv/Documentos/GitHub/GUI_HM_fit/.venv/bin/python -m validation.irls_refit_campaign run $R/raw --workers 14 \
  >> $R/run.log 2>&1 &
PGID=$!          # setsid: el PID del lanzador es el grupo de procesos de la campaña
cd /home/unison-pjgv/Documentos/GitHub/GUI_HM_fit
nohup .venv/bin/python -m validation.irls_campaign_budget_watch $R/raw $R/run.log $PGID --cap-h 220 \
  >> $R/budget_watch.log 2>&1 &
```

Detener de forma ordenada: matar primero el vigilante y después `kill -TERM -<PGID>`; verificar con `ps -eo pid,pgid,args | awk '$2==<PGID>'`. El vigilante solo lee recuentos y `seconds`.

## Optimización Newton–Raphson (integrada)

Camino rápido de Newton–Raphson y caché exacta limitada a bootstrap, integrados desde `perf/nr-fast-path` tras la revisión de seguridad (`NR_PERFORMANCE.md` §7). La campaña IRLS sigue **suspendida** con `d43fc7b`.

Hay un procedimiento de equivalencia entre procedencias preparado y sin ejecutar: `IRLS_PROVENANCE_EQUIVALENCE.md`. Sus comandos usan `INT` = el commit integrado indicado en «Checkpoints». No ejecutarlo, no combinar filas, no reanudar y no cambiar el preregistro sin autorización del autor.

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

Si el worktree no existe (comprobar que el commit sea exactamente `d43fc7b`): `git worktree add ../hmfit-irls-campaign <commit del preregistro>`. Resumen: `python -m validation.irls_refit_campaign summarize <raw> --json <summary.json>`. No editar el worktree mientras corre.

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
