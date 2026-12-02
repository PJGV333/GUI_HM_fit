# Seguimiento de la campaña final de consolidación

Documento operativo para reanudar sin repetir investigaciones. Prevalecen los informes específicos citados.

- **Punto de partida:** `fb0ab8a` (registro multistart IRLS aceptado; CI: cinco trabajos de regresión aprobados, aceptación científica fallida en tres golden).
- **Último checkpoint:** commit del preregistro IRLS (este archivo se publicó con él).
- **Etapa actual:** 1 — campaña confirmatoria full-refit IRLS RMN en ejecución desde un worktree congelado.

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

## Siguientes etapas

2. Benchmark de derivadas (cinética consecutiva/reversible/global/Arrhenius/Eyring) frente a diferencias finitas productivas; decidir integración solo con ventaja reproducible.
3. Auditoría: suite, aceptación científica separada, literatura, xfail, CI.
4. Protocolo manual con candidato.
5. Dictamen e informe.

## Decisiones científicas pendientes

- Fiabilidad de Powell en 1:2 (falsa convergencia/agotamiento): proponer salvaguarda diagnóstica no destructiva; cambiar optimizador o tolerancias requiere autorización.
- Integración de full-refit IRLS según la regla del preregistro.
