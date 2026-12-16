# Consolidación de estabilidad: checkpoint de auditoría

**Estado: incompleta.** No se ha iniciado la Fase 4. Este informe no certifica las etapas pendientes.

**Seguimiento posterior a `2fd03e9`:** E.4 cerrada administrativamente con E4-C, sin solución general ni integración; detalles en `STABILITY_E4_SOLVER.md`. Las tablas y secciones antiguas son históricas; cuando difieren, prevalece este seguimiento y el informe específico más reciente.

| Etapa actual | Estado | Commit | Evidencia | Limitaciones | CI |
|---|---|---|---|---|---|
| E.4 | Cerrada administrativamente, E4-C | `4967989` | Comparación BVLS/Newton/SVD y controles locales de escala y presupuesto | Sin candidato general; salvaguardas E.3 vigentes | [CI del cierre aprobada](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46714131805); `103d4e2` fue cancelada tras aprobar cuatro trabajos |
| E.5 y estadísticas | Transparencia cerrada; aceptación científica separada por autorización | `0049b0b` | `STABILITY_E5_SPECTROSCOPY.md`, regresión del estimador y aceptación explícita | Tres pruebas de aceptación fallan con RMS real; incertidumbre penalizada sin validar | [CI separada](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46732762505): cinco trabajos de regresión aprobados; aceptación científica fallida en los tres casos |
| Full-refit IRLS RMN | Reajuste experimental en memoria; Errors bloqueado | `b7adbed`, `17056b8`, `e50ee06` | `NMR_IRLS_FULL_REFIT.md`; equivalencia 1:1 y 1:2, límites y diagnóstico por ciclo; prueba dirigida posterior de presupuesto Powell agotado | Sin calibración de cobertura, integración ni campaña confirmatoria; no todos los modos de fallo están ensayados | [CI `d67def2`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46739225895): cinco trabajos de regresión aprobados, aceptación científica fallida |
| Derivadas genéricas | Prototipos experimentales, incluido Jacobiano residual sin restricciones y temperatura constante | `a5a9987`, `27030b2`, `6f4b5a1`, `abf52d3` | `DERIVATIVES_DESIGN.md`, diferencias del residuo completo y ajuste sintético | Faltan temperatura variable, ácido-base, validación general y ventaja demostrada; sin integración | [CI `abf52d3`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46741712554): cinco trabajos de regresión aprobados; aceptación científica fallida |
| Auditoría final y protocolo manual | En curso; protocolo en borrador | `5a77065` | Banco de literatura en `79974cc`; `MANUAL_VALIDATION_PROTOCOL.md` | Sin candidato congelado ni evaluación independiente del autor | — |

Suite local de regresión en `27030b2`: **1 fallida, 781 aprobadas, 3 omitidas, 8 deseleccionadas y 16 xfail**, con 375 advertencias. La prueba fallida esperaba un SE enorme para K2; el resultado se encontraba a 0.00003754 de su cota inferior, por lo que la nueva salvaguarda devuelve SE no disponible y advertencia. Se actualizó la prueba para exigir explícitamente proximidad a la cota, máscara y advertencia. La suite completa repetida en `d67def2` terminó con **782 aprobadas, 3 omitidas, 8 deseleccionadas y 16 xfail**, 375 advertencias. La aceptación científica se ejecutó por separado en la misma revisión: **3 fallidas**, con el umbral original intacto. Una suite de regresión verde no implica aceptación científica.

En `abf52d3`, la suite local completa de regresión dio **787 aprobadas, 3 omitidas, 8 deseleccionadas y 16 xfail**, con 375 advertencias. La [CI](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46741712554) terminó con sus cinco trabajos de regresión Linux, Windows y JAX aprobados, pero el trabajo científico falló en los tres casos golden; la conclusión global es fallo, no aprobación. Los logs de ese trabajo muestran tres aserciones `RMS_enh <= 1.5 * RMS_default` fallidas.

### Capacidades y pendientes de esta investigación

| Estado | Alcance |
|---|---|
| Implementado y comprobado localmente | Regresión y consistencia de resultados para los casos ensayados; entrada RMN en memoria equivalente al archivo en los casos de prueba; rechazo explícito de fallo Powell por presupuesto |
| Implementado con limitaciones | RMN con IRLS histórico: incertidumbre analítica condicionada a pesos finales; advertencia conservadora de proximidad a cotas, no certificado KKT |
| Experimental | Full-refit IRLS fuera de Errors; sensibilidades de equilibrio y cinética, Jacobiano residual sin restricciones y temperatura constante en casos limitados |
| Deshabilitado | Full-refit IRLS en Errors; HC2/HC3 sin formulación validada; derivadas experimentales en el optimizador productivo |
| No soportado / sin validación | Cobertura IRLS completa; derivadas residuales NNLS y conjuntos activos; temperatura variable; soporte general ácido-base; ajustes de desplazamientos límite fijos del caso de literatura indicado |

Para reanudar: mantener E.4/E.5 cerradas; ampliar el refit experimental a los optimizadores coherentes y a muestras homocedásticas/heterocedásticas, registrar todos los arranques fallidos, medir el coste en memoria y fijar diseño, semillas, precisión y umbrales antes de cualquier campaña confirmatoria reanudable. No integrar Errors hasta validar sus condiciones. Ampliar las pruebas de derivadas y comparación de ajustes antes de considerar integración. Revisar resultados finales de CI, exportaciones y xfail; completar el protocolo manual y no congelar candidato si persisten regresiones inesperadas o incertidumbres sin salvaguarda. El dictamen de consolidación continúa **C: incompleta**; las pruebas locales verdes no sustituyen validación estadística ni la evaluación independiente del autor.

El banco de literatura se repitió en `d67def2` con Python 3.14.10, NumPy 2.4.2 y SciPy 1.17.1: dos casos reproducidos, cuatro parciales, tres no reproducidos y uno no soportado; la orden terminó con código 0, que no significa que las referencias hayan pasado. El JSON se guardó temporalmente en `$TMPDIR/hmfit-literature-d67def2.json`; los criterios y datos no se cambiaron. `pip check` no encontró incompatibilidades declaradas. No es la evaluación experimental independiente.

| Etapa | Estado | Commit | Pruebas | Limitaciones |
|---|---|---|---|---|
| Suite y baselines RMN | Baselines condicionales validados | `6237ee3` | Cinco casos y covarianza independiente | No valida incertidumbre IRLS completa |
| Cobertura RMN unitaria | Funcional; reanudación con procedencia estricta | `8a36cc0` | Smoke y pruebas de procedencia | Sin campaña confirmatoria; la huella cubre cambios Git rastreados y fuentes Python productivas sin seguimiento |
| Retirada `explicit_lm` | Completada en procesadores | `a7947b4` | Guardas, regresiones RMN y espectroscopía; suite local | Código experimental y comparaciones históricas conservados fuera de producción |
| Solver interior | Etapa E: reproducción completada; corrección pendiente | Checkpoint de reproducción | Tres casos golden, 300/600/3000 | La referencia histórica no establece convergencia ni valida una corrección |
| Derivadas genéricas | Pendiente | — | Prototipos especializados probados | No hay motor genérico |
| Integración cinética | Pendiente | — | Prototipo aislado de primer orden | Sin integración productiva |
| Full-refit IRLS | Bloqueado por seguridad | `916fbe6` y anteriores | Guardas de incertidumbre | No recalcula IRLS por réplica |
| HC2/HC3 | Desactivado por decisión de alcance | Véase salvaguarda abajo | Rechazo de resultados históricos | No aplicable en las rutas actuales sin formulación validada; no es una afirmación universal |
| CI multiplataforma | Aprobada para `a7947b4` | `a7947b4` | [Linux, Windows y JAX aislado](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43924668503) | No valida las etapas pendientes |

## Campaña final de consolidación (2026-12-02): Etapas 2 y 3

Seguimiento operativo y órdenes de reanudación: `CONSOLIDATION_RESUME.md`.

**Etapa 2 (`3d7d324`).** Derivadas evaluadas y no integradas: el Jacobiano analítico cinético coincide con las diferencias finitas productivas (error relativo ≤ 1.6e−6, mismos nfev/njev y SE ≤ 1e−5 relativo) pero no da ventaja reproducible (aceleración 0.72–1.32). Las sensibilidades de equilibrio no aportan ventaja productiva y el adaptador rechaza soluciones productivas a escala mM/µM por la tolerancia absoluta del Newton–Raphson. Se corrigió un defecto real: con `Step by step` o `Non-cooperative`, el SE analítico de RMN y UV-Vis se calculaba para log β acumulada y se mostraba con las etiquetas escalonadas (1:2 RMN: 0.224 en vez de 0.036). Constantes y resultados `Free` sin cambio. Detalle: `DERIVATIVES_DESIGN.md`.

**Salvaguarda de optimalidad local en RMN.** Tras el ajuste, un pulido Nelder–Mead diagnóstico desde la solución informada, con los pesos realmente usados, busca un objetivo menor; si lo encuentra (brecha relativa > 1e−6 y paso > 1e−3 log), el informe, las notas y el XLSX advierten que Powell se detuvo antes de un mínimo local. Nunca cambia constantes ni SE; «sin mejora» no certifica optimalidad. Las réplicas de full-refit la omiten (`local_optimality_check=False`) para no alterar coste ni estimador. Motivo: `validation/results/irls_campaign/powell_12_survey.json` (Powell informa éxito lejos del mínimo en 1:2). Pruebas: `tests/test_nmr_local_optimality.py`. Cambiar optimizador, tolerancias o adoptar el punto pulido es una decisión del autor no tomada.

**Suite y aceptación (árbol de trabajo sobre `3d7d324`).** `QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -q -rfEs`: 804 aprobadas, 1 fallida, 3 omitidas, 8 deseleccionadas, 16 xfail (21 min 46 s con la campaña IRLS en paralelo). La fallida es el smoke de `coverage_campaign`: su salvaguarda de procedencia detectó que yo editaba archivos rastreados durante la ejecución; repetida sin ediciones pasa (y sin `OPENBLAS/OMP_NUM_THREADS=1` falla por el mismo motivo, porque la procedencia registra los hilos). No es un defecto, pero la suite debe ejecutarse sin editar el árbol y con esas variables, como en CI. Aceptación científica por separado (`-m scientific_acceptance`): **3 fallidas**, los tres golden con `RMS_enh ≤ 1.5·RMS_default`, umbral sin cambio. `pip check`: sin incompatibilidades.

**Literatura.** `validation.literature_benchmark run`: 2 reproducidos, 4 parciales, 3 no reproducidos, 1 no soportado (sin cambio respecto al histórico; configuración sin `weights_mode`, es decir IRLS histórico). Nuevo diagnóstico `validation/stage_literature_unit_weights.py` → `validation/results/literature/unit_weights.json`: la misma comparación preregistrada por la ruta productiva con `weights_mode='unit'` (valor por defecto de proyectos nuevos) da **8 reproducidos**, 1 no reproducido (`r09a-qx-dil`, RMS +7.2 %, igual al cálculo independiente) y 1 no soportado. Fijado en `tests/test_literature_unit_weights.py` (9 pruebas). Criterios, referencias y baselines no se tocaron.

### Campaña IRLS suspendida y optimización Newton–Raphson integrada

**Campaña.** Suspendida a petición del autor el 2026-12-02 13:30, con 250/1500 realizaciones (16.7 %) y 36.6 h-CPU consumidas, integridad verificada y worktree `d43fc7b` intacto. No se ha consultado ningún resultado estadístico. Todo el dictamen sobre full-refit IRLS queda **pendiente**: la capacidad sigue siendo experimental y está bloqueada en Errors.

**Rendimiento** (`NR_PERFORMANCE.md`). El solver de equilibrio ocupaba ~92 % del tiempo de los ajustes RMN. Se integró desde `perf/nr-fast-path`:
- un camino rápido que realiza las mismas operaciones de punto flotante;
- una caché exacta de soluciones limitada a `bootstrap_full_refit` y al hilo que la abre.

Garantías:
- el solver original se conserva y resuelve todo lo que el camino rápido no cubre;
- las interfaces privadas de NumPy se verifican al importar y, si fallan, se usa el original;
- sin dependencias nuevas.

Identidad binaria en todo lo ensayado (53 826 puntos y una repetición binaria de 18 999), y salidas completas idénticas en binario en todos los benchmarks. Ganancias: ajustes RMN 2.1–2.4×, réplicas IRLS 2.2–2.4×, realizaciones bootstrap 2.3–2.8×; sin ventaja en UV-Vis 1:1, donde el solver no domina.

**Pendiente:** un procedimiento de equivalencia entre procedencias, preparado y sin ejecutar (`IRLS_PROVENANCE_EQUIVALENCE.md`), condiciona cualquier uso del código nuevo en la campaña.

### Clasificación final de los 16 xfail (todos estrictos; ninguno retirado ni añadido)

| xfail | Clasificación | Evidencia |
|---|---|---|
| `test_acid_base::test_custom_model_dimensions_start_without_forced_roles` | Defecto pendiente de GUI (comportamiento esperado por decidir) | Diferido a Fase 4 GUI; no abierta |
| `test_acid_base::test_gui_potentiometry_validation_warns_for_operational_ph` | Defecto pendiente de GUI (decisión del autor) | Ídem |
| `test_literature_bc50::test_r09a_ratio_at_fixed_cation_is_15_4` | Discrepancia de referencia (redondeo publicado) | 15.4 = cociente de valores redondeados; HM fit 15.52 |
| `test_bc50_tables_reproduce_preregistered[r09b-spec-r / -b / -d-x]` (3) | Discrepancia de referencia (redondeo de tabla impresa) | 2.7–4.6 % de celdas a 0.50–0.55 unidades impresas; `LITERATURE_BENCHMARK.md` §7.1 |
| `test_literature_reproduces_published_fit[r09a-r1-5sp, r09b-r-qx, r09a-r1-11-3n, r09a-p2-058, r09a-p2-106, r09a-r1-3sp]` (6) | Limitación científica del estimador IRLS histórico (no defecto) | **Verificada** con la ruta productiva: con pesos unitarios los seis reproducen (`tests/test_literature_unit_weights.py`) |
| `r09a-qx-dil` en `reproduces_published_fit` y `forward_model_at_published_constants` (2) | Discrepancia de referencia (datos impresos y RMS publicado incompatibles) | No reproduce tampoco con pesos unitarios: +7.2 % RMS |
| `test_literature_reproduces_published_fit[r09b-d-qx]` | No soportado (desplazamientos límite fijos) | §6.3 |
| `test_spectro_absgrp_equivalence::test_absgrp_shared_groups_reduce_optical_components` | Defecto pendiente del optimizador externo (Powell), no de los grupos | Desde (5, 3) Powell se detiene en un valle estrecho y curvo en (5.210, 2.928), RMS 2.18e−5; desde (5.2, 2.9) el mismo ajuste agrupado llega a (5.2009, 2.9023), RMS 5.22e−6 (pasa); un objetivo NNLS agrupado independiente pulido desde el punto de parada llega al mismo mínimo. Motivo del xfail actualizado; sigue estricto |

El último caso y la encuesta RMN 1:2 muestran la misma limitación: **Powell puede detenerse antes del mínimo, incluso informando éxito**. En UV-Vis no hay aún advertencia de optimalidad local externa (sí la interior de E.3); propuesta para el autor: añadir el mismo pulido diagnóstico no destructivo en espectroscopía. No se implementó para no abrir el procesador espectroscópico durante el cierre.

## Línea base

- Rama de partida `origin/fix/stable-phase3-optimizers`, tras `git fetch`: `0ed96a3911ac14fbe07a7e0ea0115c06aa93072b`. Árbol limpio. Rama de trabajo `fix/stability-consolidation-phase1-3`.
- Linux, `.venv/bin/python` 3.14.9, NumPy 2.4.2, SciPy 1.17.1, pytest 9.0.2; `pip check`: sin incompatibilidades declaradas. JAX y jaxlib no están instalados; sus rutas no se han validado aquí.
- `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`: 606 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail, 283 advertencias, 173.04 s. Las advertencias incluyen opciones desconocidas del optimizador y desbordamientos cinéticos. Es una prueba local, no CI multiplataforma.
- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m validation.literature_benchmark run --json /tmp/hmfit-consolidation-literature.json`: terminó con código 0. El código de salida no significa que todos los casos reproduzcan la referencia: por ejemplo `r09a-r1-5sp`, R2: 0.7670 frente a 0.7825, diferencia -0.0155, tolerancia 0.0067. Los criterios y referencias no se modificaron. La salida completa es reproducible con ese comando; `/tmp` no forma parte del checkpoint.
- La suite incluye las pruebas sintéticas y de literatura seleccionadas por defecto. No se han repetido aún todas las campañas Monte Carlo ni las comparaciones por optimizador; las tablas históricas están en los informes anteriores y `validation/results/`.

## Inventario inicial y decisiones

| Ruta | Situación de partida | Decisión solicitada / estado |
|---|---|---|
| `explicit_lm` | `hmfit_core/utils/explicit_lm.py`; procesadores de RMN y espectroscopía y full-refit GUI; pruebas y scripts de comparación | Retirado de selectores y full-refit GUI con rechazo explícito; los procesadores aún lo ejecutan: retirada de producción **pendiente** |
| SciPy/Powell | En producción | Conservar; regresión por completar |
| JAX | Cinética: `hmfit/kinetics/model/kinetics_model.py`, `hmfit_gui_qt/tabs/kinetics_tab.py` y selector; importaciones opcionales en `hmfit_core/utils/errors.py`; job CI separado | Selector retirado y ajuste de cinética rechaza backend JAX; código JAX y dependencias indirectas **pendientes de retirar o aislar**. No está instalado aquí |
| IRLS RMN | Histórico; selección de pesos y diagnósticos parciales en Fase 3 | Conservar para configuraciones antiguas; coherencia con Errors y último ciclo **pendiente de auditoría** |
| HC2/HC3 experimental | `validation/uncertainty_methods.py` usaba suma de cuadrados de concentraciones como leverage | Cálculo inválido desactivado en la campaña: HC2/HC3 se declaran no aplicables para OLS, NNLS y penalización; la corrección fundamentada y repetición de campañas **pendientes** |
| Grados de libertad | Truncamientos a 1 en `kinetics_tab.py` y `hmfit_core/utils/errors.py` | Eliminados en esas rutas; auditoría de todos los usos y convenciones **pendiente** |
| Solver interior espectral | Diferencia 300/3000 iteraciones documentada en Fase 3 | Diagnóstico independiente y KKT **pendientes** |
| Sensibilidades implícitas y cinéticas | Véase `DERIVATIVES_DESIGN.md` | Sensibilidades experimentales 1:1 y cinética irreversible de primer orden probadas; otros modelos **pendientes**, sin integración productiva |

`hmfit_confignmrT2.json` configura Powell; la auditoría de migración de todos los formatos antiguos no está completada. La búsqueda de rutas usa `rg 'explicit_lm|\\bjax\\b|jaxlib'` sobre código, GUI, pruebas, configuración y CI; los resultados históricos no deben borrarse.

## Repetición local de la línea base y auditoría de xfail

En `0a4c33d`, `QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q -rxfEs` terminó con 606 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 283 advertencias en 175,04 s. Las omitidas son el fichero experimental RMN ausente y dos pruebas JAX sin dependencia instalada. No es CI multiplataforma. El banco de literatura se ejecutó de nuevo con `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m validation.literature_benchmark run --json "$TMPDIR/hmfit-consolidation-literature-current.json"`: código 0, dos casos reproducidos, cuatro parciales, tres no reproducidos y uno no soportado; código 0 no equivale a superar todas las referencias. El JSON temporal no es un artefacto versionado.

Clasificación individual provisional de los 16 xfail, basada en sus motivos y en `docs/LITERATURE_BENCHMARK.md`; no se retiró ninguno ni se afirma haber resuelto sus causas:

- Defecto pendiente de GUI: `test_custom_model_dimensions_start_without_forced_roles` y `test_gui_potentiometry_validation_warns_for_operational_ph` (`tests/test_acid_base.py`).
- Discrepancia de referencia/redondeo, limitación científica conocida: `test_r09a_ratio_at_fixed_cation_is_15_4` y los tres parámetros `r09b-spec-r`, `r09b-spec-b`, `r09b-spec-d-x` de `test_bc50_tables_reproduce_preregistered` (`tests/test_literature_bc50.py`).
- Diferencias ligadas al estimador IRLS, pendiente contrastar tras consolidar pesos: parámetros `r09a-p2-058`, `r09a-p2-106`, `r09a-r1-11-3n`, `r09a-r1-3sp`, `r09a-r1-5sp`, `r09b-r-qx` de `test_literature_reproduces_published_fit` (`tests/test_literature_benchmark.py`).
- Discrepancia no resuelta entre datos/modelo y referencia: `r09a-qx-dil` tanto en `test_literature_reproduces_published_fit` como en `test_literature_forward_model_at_published_constants` (`tests/test_literature_benchmark.py`); no se presupone cuál es su causa definitiva.
- Característica no soportada: `test_literature_reproduces_published_fit[r09b-d-qx]`, desplazamientos límite fijos.
- Defecto pendiente o limitación del modelo espectral: `test_absgrp_shared_groups_reduce_optical_components` (`tests/test_spectro_absgrp_equivalence.py`); causa raíz aún sin verificar.

## Salvaguarda HC2/HC3

La suma de cuadrados de concentraciones usada anteriormente depende de unidades y no es la diagonal del proyector estadístico. Se ha retirado ese cálculo de la campaña experimental, sin sustituirlo por un leverage lineal que ignore parámetros de molestia, sensibilidad no lineal o restricciones. Las tres clases de estimador (OLS, NNLS y penalización suave) devuelven `not_applicable`, razón explícita y valores no disponibles. Un resumen conserva ese estado y una reanudación rechaza filas históricas afectadas antes de escribir. Las pruebas dirigidas cubren estas condiciones, pero no demuestran todavía una fórmula HC2/HC3 válida.

Tras este cambio, la suite local con el mismo entorno terminó con 608 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 284 advertencias en 179,38 s; después se agregó y ejecutó por separado una prueba adicional de reanudación (14 pruebas dirigidas aprobadas). La advertencia adicional observada provino del integrador BDF de SciPy. No se ejecutó CI multiplataforma.

El generador `validation.make_unc_report` identifica como invalidados los HC2/HC3 numéricos históricos, no los grafica y conserva intactos los resúmenes fuente. Una ejecución sobre copias temporales de 21 resúmenes produjo 14 filas HC invalidadas y 21 figuras; no regeneró ni sobrescribió los informes históricos del repositorio. La etiqueta `no aplicable` se reserva para los resultados nuevos así declarados. Otros consumidores directos de los archivos históricos todavía deben tratar esos valores como invalidados. La suite local posterior a esta salvaguarda terminó con 610 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 282 advertencias en 176,74 s.

## Retirada parcial de JAX del ajuste de cinética

El selector normal solo ofrece SciPy. Los archivos de configuración que solicitan JAX u otro backend no reconocido se rechazan antes de modificar el mecanismo o parámetros, indicando que la migración a SciPy debe ser explícita; los archivos sin clave de backend mantienen SciPy. La entrada programática del ajuste también rechaza cualquier backend distinto de SciPy antes de cargar el modelo. Se retiró la implementación JAX previamente inaccesible del ajuste; permanece en la historia Git. La proyección experimental de JAX se trasladó de la pestaña cinética a `validation/jax_kinetics.py`, conservando su prueba de comparación; el árbol sintáctico del cuerpo coincide con el original. También se retiraron de la pestaña las funciones de covarianza y conversión usadas exclusivamente por la antigua ruta JAX. La integración JAX de paso fijo se trasladó del modelo productivo a `validation.jax_kinetics.solve_concentrations_jax(model, ...)`: el cuerpo también coincide sintácticamente con el original, pero ya no existe el método público anterior y no se sustituye silenciosamente por SciPy. Permanecen referencias opcionales en otras rutas; su auditoría está pendiente. No se han repetido las comparaciones numéricas JAX, pues JAX no está instalado.

Tras retirar el código inaccesible del ajuste, las pruebas específicas de cinética dieron 27 aprobadas y 2 omitidas; la suite local completa dio 613 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 283 advertencias en 179,11 s. No es CI multiplataforma.

Tras aislar la proyección y retirar las funciones muertas de la pestaña, las pruebas dirigidas dieron 25 aprobadas y 2 omitidas (las comparaciones JAX). La suite completa dio 666 aprobadas, 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail; los fallos son los seis conocidos de cobertura RMN y baselines históricos, descritos más abajo.

Tras trasladar la integración experimental del modelo, las pruebas dirigidas de cinética dieron 34 aprobadas y 2 omitidas por falta de JAX. La suite completa dio 667 aprobadas, las mismas 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail. La comparación del árbol sintáctico no reemplaza la ejecución numérica pendiente con JAX.

En `hmfit_core.utils.errors` se retiraron una detección del tipo JAX sin llamadas productivas y una rama de compilación JAX inalcanzable mientras `USE_JAX` es falso; no se modificó el cálculo de Jacobianos. La prueba antigua del caché de tipos, específico de esa función retirada, se sustituyó por una prueba que ejecuta bootstrap one-step real e impide importaciones JAX; se conservan las pruebas de identidad bit a bit con y sin caché de concentraciones. Las pruebas dirigidas de incertidumbre dieron 138 aprobadas. La suite completa dio 668 aprobadas, las mismas 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail. La auditoría de otras referencias y de instalaciones con JAX sigue pendiente.

Los proyectos RMN nuevos y el reinicio de la pestaña seleccionan ponderación unitaria; las configuraciones antiguas sin selección conservan IRLS. La GUI guarda `weights_schema_version: 1` con el modo explícito. La GUI y el ejecutor RMN rechazan antes de mutar estado los modos desconocidos, las versiones no soportadas y los esquemas versionados sin modo. Un ajuste real de literatura confirmó igualdad exacta de constantes y pesos entre el caso antiguo y el IRLS versionado, y pesos unitarios en la selección unitaria versionada. La validación dirigida dio 42 aprobadas; la suite completa dio 678 aprobadas, las mismas 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail. Esto no valida la incertidumbre IRLS ni desbloquea su análisis o las campañas RMN.

Se corrigió además el campo de nivel superior `final_weights_per_signal`: todavía devolvía la propuesta siguiente de IRLS pese a que `export_data.weights_used_for_fit` ya contenía los pesos realmente utilizados. En el caso sintético de regresión, los valores anteriores eran `[253101.93610348302, 216101.5188580443]`, frente a `[253038.3577822667, 216151.3936238925]` realmente usados. Ahora coinciden con el ajuste y la incertidumbre condicional; la propuesta sigue disponible separadamente en `export_data.irls_weights_proposed_next`. Los resultados serializados antes de esta corrección pueden contener el campo superior mal etiquetado: no deben considerarse evidencia de pesos usados sin comprobar la procedencia y `export_data.weights_used_for_fit`, cuando exista. No se han auditado consumidores externos ni archivos históricos. Pasaron 40 pruebas dirigidas; la suite completa mantuvo 678 aprobadas, las mismas 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail. Esta corrección de metadatos no valida ni modifica el estimador IRLS.

## Etapa E — Convergencia del solver interior de absortividades

**Reproducción inicial; etapa incompleta.** La autorización actual permite corregir el algoritmo interior y sustituye la restricción histórica D-16, sin autorizar cambios silenciosos de objetivo o restricciones. En `30c708d`, Python 3.14.10, NumPy 2.4.2 y SciPy 1.17.1, con `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, se reprodujeron los tres casos usando el script previo sin sobrescribir su JSON. Además, `validation.stage_e_golden_reproduction` reconstruye de forma independiente el bucle histórico PGD y las cotas a partir de los datos golden y los parámetros históricos; `tests/test_stage_e_golden_reproduction.py` contrasta los resultados con el JSON de Fase 3. Esta implementación es una referencia histórica, no un solver nuevo ni una referencia óptima.

| Golden | Iteraciones | Norma gradiente proyectado | Δ absortividades frente a 300 | Objetivo interior | SSQ exterior |
|---|---:|---:|---:|---:|---:|
| 1 | 300 / 600 / 3000 | 0.464669 / 0.239113 / 0.0652385 | 0 / 294.289 / 1099.20 | 254.282 / 154.428 / 40.0956 | 1.33738 / 2.05052 / 5.25276 |
| 2 | 300 / 600 / 3000 | 0.464810 / 0.239146 / 0.0652550 | 0 / 294.379 / 1099.37 | 254.385 / 154.472 / 40.1165 | 1.33732 / 2.05017 / 5.25050 |
| 3 | 300 / 600 / 3000 | 0.463769 / 0.238838 / 0.0651717 | 0 / 293.738 / 1098.06 | 253.642 / 154.160 / 40.0172 | 1.33785 / 2.05132 / 5.25468 |

La norma anterior es Frobenius del gradiente proyectado **sin normalizar**, no un umbral de convergencia; Δ es norma Frobenius en unidades de absortividad. Para estos casos `legacy`, con pesos constantes por canal, el interior no pondera el residuo y usa `½||CE-Y||² + ½·0.01||min(E,0)||² + ½·0.02 tr(ELEᵀ)` sujeto a la cota inferior relativa por especie. `L=D₂ᵀD₂`. El exterior usa únicamente `||W⊙(CE-Y)||²` y los valores `W` son multiplicadores del residuo, no pesos estadísticos; por ello el descenso del objetivo interior no implica descenso del SSQ exterior. Esta discrepancia histórica no se ha cambiado. Las normas coinciden con el JSON histórico y no demuestran optimalidad. Quedan pendientes KKT normalizado, corrección, regresiones y CI; no se han alterado resultados productivos.

### Referencia convexa y diagnóstico de escala

Para los tres golden, `validation.stage_e_golden_reference` resuelve el mismo objetivo interior y las mismas cotas con SciPy L-BFGS-B independiente, variables escaladas por 1000 y gradiente analítico. No se acepta su mensaje de éxito como prueba: se evalúan factibilidad y gradiente proyectado por separado. También se contrasta el Newton semisuave ya existente, suministrando multiplicadores unitarios para preservar el objetivo interior `legacy`. Las pruebas `tests/test_stage_e_golden_reference.py` verifican las tres semillas.

| Golden | Φ PGD 300 | Φ SciPy | Φ Newton existente | máx. gradiente proyectado SciPy / Newton | norma de diferencia de predicción |
|---|---:|---:|---:|---:|---:|
| 1 | 254.2817 | 11.554455832 | 11.554455826 | 1.30e-7 / 2.24e-14 | 1.07e-4 |
| 2 | 254.3851 | 11.553405670 | 11.553405665 | 2.06e-7 / 1.10e-12 | 8.56e-5 |
| 3 | 253.6421 | 11.555827831 | 11.555827823 | 1.93e-7 / 4.11e-14 | 1.18e-4 |

Ambas soluciones fueron factibles; SciPy terminó por reducción relativa de objetivo, no por su criterio de gradiente. En estas ejecuciones SciPy tomó ~0.32–0.33 s por sistema frente a ~0.0017–0.0020 s para Newton; son mediciones locales puntuales, no tiempos de ajustes completos. El límite Lipschitz usado por PGD es ~0.3283 mientras que la menor curvatura del término de datos es ~3.3e-8; el cociente ~1e7 indica una escala global dominada por penalización y suavizado, con modos de variación muy lentos. Es una cota de escala, no el número de condición exacto del Hessiano activo. La inicialización no necesariamente satisface las cotas hasta el primer paso. La referencia encontrada tiene SSQ exterior ~9.36 frente a ~1.34 en 300 pasos: `legacy` optimiza dos expresiones distintas y no se debe presentar un interior mejor resuelto como mejora automática del ajuste exterior. Aún no se modifica producción ni se han validado todas las rutas ni los SE.

La primera versión de la referencia L-BFGS-B, aun con KKT pequeño, falló en Windows/Python 3.11 la comparación de objetivos (diferencia 1.1174e-7 frente al límite 1e-7). No se relajó la tolerancia: se añadió un pulido independiente con `scipy.optimize.lsq_linear` (BVLS) en la región de signos identificada, verificando de nuevo la KKT del objetivo original. Los valores de la tabla son las mediciones **anteriores al pulido**; después, en Linux, los máximos de gradiente proyectado de SciPy son 1.02e-13, 1.13e-13 y 1.43e-13 y los objetivos concuerdan con Newton a ~1e-11. El coste reportado arriba es orientativo y corresponde a la versión sin pulido. El fallo y la ejecución figuran en [CI de `0712de2`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43937780447); su resultado no debe considerarse verde.

En la ejecución posterior de Windows/Python 3.11 ([CI `1588cca`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43939600038)) la referencia pulida seguía fallando KKT: gradiente proyectado 1.9566e-6 frente al límite 1e-6. Una causa reproducida posible es fijar el signo del coeficiente a partir de una aproximación L-BFGS-B: un signo incorrecto puede atrapar el pulido en cero; el registro de CI no permite confirmar que ese fuera el coeficiente causante en Windows. Se añadió una prueba escalar que reproduce ese fallo y se corrigen iterativamente los signos en cero según el gradiente de la función original; no se relajaron tolerancias. Esta corrección solo afecta al código de validación. Las 11 pruebas dirigidas pasan en Linux; la CI posterior pasó como se indica abajo.

### Etapa E.2: comparación preliminar de formulaciones

La corrección de validación de `e93f3bc` pasó la [CI multiplataforma](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43964175952), incluidos ambos Windows y JAX aislado. El [piloto de objetivos E.2](STABILITY_E2_OBJECTIVE_PILOT.md) documenta 84 ajustes intentados con tres golden, controles de escala y casos adicionales 1:1 y 1:2; 13 fallaron explícitamente en el solver. La formulación `absolute` es coherente cuando el interior converge, pero no es fiable con las penalizaciones originales en estos casos y el control sin regularización falla en 1:2 con ruido. **Dictamen E2-B:** evidencia parcial; no se recomienda integrar ni cambiar objetivos o parámetros todavía. No se han modificado producción ni baselines golden; una advertencia de optimalidad no destructiva queda pendiente.

### Etapa E.3: advertencia de optimalidad interior

El procesador evalúa después del ajuste final el gradiente y las condiciones de factibilidad y complementariedad del objetivo que realmente resolvió cada ruta, sin modificar ni recalcular la solución. El resultado estructurado y la hoja XLSX `Inner_Optimality` incluyen `verified`, `not_converged` o `not_verified`; los dos últimos generan advertencia. `optimizer_result.success` continúa describiendo exclusivamente el optimizador exterior. La incertidumbre de estimadores restringidos o regularizados figura por separado como no validada; los SE históricos se conservan sin calificarlos como validados. `verified` solo significa que se superaron estas comprobaciones numéricas, no identifica constantes ni demuestra cobertura estadística.

El gradiente proyectado normalizado se calcula por coeficiente, dividiendo cada magnitud por el máximo de las magnitudes de sus términos de datos, penalización y suavizado; se informa el máximo. Esto evita que canales o especies grandes oculten otros pequeños y no es la normalización global del informe E.2. Los límites relativos de diagnóstico son 1e−6 para gradiente y complementariedad y 1e−10 para factibilidad; son criterios prácticos conservadores contrastados con sistemas de referencia y no cotas universales de error. Las matrices de diseño con rango insuficiente o condición superior a 1e12 se marcan `not_verified` si no hay un incumplimiento KKT claro; la ausencia de una cota solicitada, datos no finitos o un fallo del diagnóstico tampoco produce certificación positiva. El tratamiento distingue NNLS duro, penalización blanda exacta (incluida su normalización de μ por pesos positivos), PGD legado y Newton ponderado absoluto. Una cota se considera activa a una distancia relativa 1e−10 de la escala del coeficiente. La evaluación de rango del diseño es conservadora y puede marcar `not_verified` un problema que la regularización haga único.

| Caso | Interior | Estado | Gradiente proyectado normalizado | Violación máxima | log β anterior / actual | Δ numérica | Incertidumbre |
|---|---|---|---:|---:|---|---:|---|
| Golden 1 | legacy PGD 300 | not_converged | 1.48176 | 0 | 2.6887069411952402 / 2.6887069411952402 | 0 | no validada |
| Golden 2 | legacy PGD 300 | not_converged | 1.54087 | 0 | 2.67166713375592 / 2.67166713375592 | 0 | no validada |
| Golden 3 | legacy PGD 300 | not_converged | 1.49096 | 0 | 2.6896840102331567 / 2.6896840102331567 | 0 | no validada |

En la misma máquina, entorno y semillas se guardaron antes del cambio constantes, estadísticas, `A_solver`, `A` e `yfit` de los tres casos y se compararon tras la integración: igualdad exacta en todos esos campos, con diferencia máxima de matrices 0. Se probaron mínimos cuadrados, NNLS, pesos por canal y por punto, penalización con y sin suavizado, soluciones de referencia, diseño degenerado y fallo del diagnóstico. La suite local del checkpoint productivo dio 732 aprobadas, 3 omitidas, 5 deseleccionadas y 16 xfail. **No se ha corregido la convergencia del solver.**

La [investigación focalizada del 1:2](STABILITY_E3_IDENTIFIABILITY.md) usa perfiles con el otro log β reoptimizado y referencias independientes de equilibrio y BVLS. Para este diseño, el perfil de β₂ es muy plano y la matriz de concentraciones tiene condición aproximada 2.46×10⁸ en la verdad; una sola realización ruidosa favorece el extremo superior del perfil. Se reprodujeron por separado una búsqueda lineal fallida sin regularización y un agotamiento de 300 iteraciones con penalizaciones históricas; una referencia factible con KKT pequeño existe en cada sistema capturado. La débil identificabilidad y el mal condicionamiento no demuestran por sí solos la causa exacta de ambos fallos, que permanece abierta. Las sensibilidades perfiladas pueden ser inestables al cambiar el conjunto activo; no son intervalos de confianza ni validan SE.

La [CI del checkpoint productivo `ac3fcf3`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43982721274) pasó en Linux, Windows y JAX aislado. Tras añadir la investigación, la suite local completa dio 736 aprobadas, 3 omitidas, 5 deseleccionadas y 16 xfail; no sustituye la CI del checkpoint de investigación.

### Etapa E.4: continuación experimental

El [informe E.4](STABILITY_E4_SOLVER.md) conserva la reproducción de ambos sistemas y un nuevo candidato exclusivamente en `validation/`. El sistema A converge a una referencia independiente; el B se aproxima en objetivo y predicción, pero no satisface KKT normalizado y termina con fallo explícito. Una comprobación independiente de 60 dígitos confirma que el indicador de B sigue por encima del umbral. El parche heredado de procesador se ha preservado íntegro como diff revisable y no está integrado. **Dictamen E4-C:** no hay corrección productiva validada; no se han cambiado el solver, los objetivos, `legacy` ni los baselines.

### Candidato no integrado y límite de aceptación

Se probó temporalmente, sin cambiar el objetivo, la cota ni los pesos, sustituir los 300 pasos PGD `legacy` por el Newton existente con multiplicadores unitarios. El gradiente proyectado de los tres sistemas fijos satisfizo las pruebas de referencia; sin embargo, el ajuste Powell completo alcanzó la cota inferior de log β y las tres regresiones golden existentes fallaron. Para conservar una reproducción ejecutable sin instalar el candidato en producción se aisló la comparación en `validation.stage_e_candidate_probe`; el parche productivo experimental se retiró, no se modificaron las tolerancias ni se regeneraron baselines. Los dos primeros golden fallaron el límite RMS (`0.00100352 > 1.5 × 0.000238756` y `0.000998449 > 1.5 × 0.000244275`); el tercero falló `|Δ log β| < 0.6` con `3.231086`.

| Golden | log β histórico → candidato | SE histórico → candidato | RMS histórico → candidato | varianza histórica → candidata | tiempo histórico → candidato (s) |
|---|---|---|---|---|---|
| 1 | 2.68871 → ~0 | 0.01627 → 5.356 | 0.0001385 → 0.001004 | 2.75e-8 → 1.45e-6 | 0.112 → 0.288 |
| 2 | 2.67167 → 0 | 0.01675 → 5.331 | 0.0001468 → 0.0009984 | 3.09e-8 → 1.43e-6 | 0.090 → 0.296 |
| 3 | 2.68968 → 0 | 0.03179 → 5.702 | 0.0002692 → 0.001064 | 1.04e-7 → 1.62e-6 | 0.083 → 0.298 |

RMS, SE y varianza son los campos existentes del ajuste, cuyo cálculo de incertidumbre usa proyección no restringida; **no validan** la incertidumbre del estimador restringido/suavizado y los SE del candidato no son evidencia de precisión. Tiempos puntuales con hilos limitados. El candidato reduce el objetivo interior en los puntos fijos, pero el conflicto entre objetivos `legacy` impide afirmar que mejore el ajuste completo; no se ha demostrado cómo cumplir simultáneamente la convergencia interior, conservar el objetivo exterior histórico y las regresiones sin revisar el contrato estadístico. La ruta productiva antigua sigue pudiendo devolver PGD no convergido sin advertencia: **no se ha resuelto la falsa convergencia ni debe considerarse fiable en estos casos**.

El diagnóstico adicional normaliza `||g_proyectado||∞` por el máximo de las normas infinito de `CᵀY`, `CᵀCE` y los gradientes de penalización y suavizado, con suelo de máquina; permite comparar esta misma formulación bajo escalado uniforme, no sustituye un análisis de condicionamiento por parámetro. Valores PGD/SciPy/Newton: 0.9952/1.60e-5/2.75e-12, 0.9952/2.53e-5/1.36e-10 y 0.9952/2.37e-5/5.05e-12. Las soluciones comparadas respetan las cotas y su complementariedad calculada es cero; la proximidad de SciPy se juzga además por objetivo y predicción, no por su mensaje de parada.

La suite local, con el solver productivo original, dio 708 aprobadas, 3 omitidas, 5 deseleccionadas y 16 xfail. El banco de literatura terminó con dos casos reproducidos, cuatro parciales, tres no reproducidos y uno no soportado; no se cambiaron criterios ni referencias. El diagnóstico de las demás familias, la propagación de fallos, la comparación y validación completas y la corrección siguen pendientes. Dictamen de esta intervención: **E-C — etapa incompleta**.

## Retirada definitiva del optimizador externo `explicit_lm`

Se retiraron las ramas ejecutables y diagnósticos específicos de RMN y espectroscopía, tanto secuenciales como multistart. Las entradas directas y workers rechazan explícitamente la selección antigua antes de procesar datos; no se asigna otro optimizador. Los solvers internos Newton–Raphson y Levenberg–Marquardt de equilibrio no se modificaron. El optimizador experimental y la derivada de perfil se trasladaron a `validation/`; sus pruebas matemáticas continúan ejecutándose. Las pruebas de integración históricas que requerían las rutas retiradas permanecen en la historia Git (`20c6ca8`); sus ejecuciones comparativas antiguas no son reproducibles mediante los procesadores actuales. Los resultados y scripts históricos se conservan, pero los scripts que solicitan el optimizador retirado reciben el rechazo explícito.

Las pruebas dirigidas dieron 53 aprobadas y 1 xfail; la suite completa local dio 704 aprobadas, 3 omitidas, 5 deseleccionadas y 16 xfail. El cambio neto de recuento frente a 709 refleja nueve pruebas de integración históricas retiradas y cuatro pruebas nuevas de rechazo, no resultados científicos adicionales. No se cambiaron los baselines ni las tolerancias de literatura. La [CI de `a7947b4`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/43924668503) pasó en Linux, Windows y JAX aislado.

## Retirada parcial de `explicit_lm` de los selectores

Las pestañas RMN y espectroscopía ya no ofrecen `explicit_lm`. Al importar un proyecto que lo solicite, ambas rechazan la configuración antes de modificar el estado e indican Powell como alternativa que el usuario debe elegir explícitamente. Las API `run_nmr_fit` y `run_spectroscopy_fit` también rechazan la selección antes de ejecutar el procesamiento, tanto con diccionarios como con dataclasses. Los dos full-refit rechazan ese optimizador con `unsupported_optimizer`, sin reajuste ni alternativa automática, y se han eliminado sus ramas de ejecución LM; no se alteró el objetivo de los métodos conservados. Se conserva la prueba de persistencia de pesos RMN con Powell. Las entradas directas `run_nmr` y `run_spectroscopy` también rechazan el optimizador antes de modificar el callback global o leer datos; se probaron diccionarios, dataclasses y variantes de mayúsculas/espacios. Esto no constituye la retirada completa: ambos procesadores todavía admiten `explicit_lm`. Las pruebas espectroscópicas experimentales preservan sus aserciones y ejecutan el procesador directamente; deben aislarse fuera del núcleo productivo al retirarse esa rama. No se ha demostrado aún la equivalencia completa de resultados con los optimizadores conservados.

Tras añadir la validación en las API, la suite local dio 619 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 283 advertencias en 179,06 s. No se ha ejecutado CI multiplataforma.

Tras proteger además `run_nmr`, las pruebas dirigidas de API y consistencia RMN dieron 17 aprobadas. La suite completa dio 662 aprobadas, 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail: los seis fallos son los ya documentados de la campaña de cobertura y los cinco baselines históricos de SE.

Tras proteger también `run_spectroscopy`, las pruebas dirigidas de API, experimento histórico, consistencia y regresión espectroscópica dieron 21 aprobadas. La suite completa dio 665 aprobadas, las mismas 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail.

## Varianza residual y grados de libertad en cinética

La pestaña cinética ya no trunca los grados de libertad a uno. El resultado de ajuste reutiliza la varianza calculada por `fit_global` mediante `linearized_covariance`; Errors utiliza los grados de libertad del resultado y, cuando son insuficientes, no presenta una varianza estimable. En el caso sintético de dos tiempos con parámetros lineales y no lineales, antes llegaba a Errors `sigma2=1.9721522630525293e-31` pese a tener grados de libertad negativos; ahora queda no disponible. Las pruebas cubren además casos con parámetros libres, fijos y mixtos, y comprueban SSE/dof positivo. Esto no certifica aún todos los cálculos de incertidumbre ni los demás truncamientos del programa.

Suite local: 624 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail, 283 advertencias en 175,88 s. No es CI multiplataforma.

## Identificabilidad con Jacobianos anchos

`linearized_covariance` usaba SVD reducida incluso con menos observaciones que parámetros libres, omitiendo vectores del espacio nulo derecho. Para `J=[[1,0,1],[0,1,1]]`, antes informaba `[False, False, False]` como máscara de no identificabilidad; ahora devuelve `[True, True, True]`. Se conserva la SVD reducida en matrices altas para evitar un coste cuadrático en observaciones y se usa la base derecha completa solo en matrices anchas. También se verificó un caso con un parámetro identificable y dos no identificables bajo cambios de escala. La función auxiliar `sigma2_reduced`, sin usos internos encontrados, devuelve NaN para grados de libertad no positivos en lugar de truncarlos a uno. La auditoría estadística global sigue pendiente.

Suite local posterior: 627 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail, 283 advertencias en 179,26 s. No es CI multiplataforma.

## Corrección de `param_errors_cs`

La búsqueda adicional detectó otro truncamiento `max(m-p,1)` en la utilidad `param_errors_cs`, sin llamadas internas encontradas. Con dos residuos `[1,-1]` y dos parámetros, antes devolvía varianza 2; ahora devuelve NaN. También utilizaba una pseudoinversa que atribuía precisión finita a parámetros confundidos: para un Jacobiano con dos columnas idénticas devolvía errores estándar `0.32732684`, y ahora ambos se marcan no disponibles. La utilidad comparte `linearized_covariance` y requiere residuos compatibles con diferenciación por paso complejo. Una referencia lineal independiente de rango completo verifica varianza, covarianza y errores estándar; no se afirma que el método sea válido para residuos no holomorfos ni para estimadores con restricciones.

Suite local posterior: 630 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 283 advertencias en 179,28 s. CI multiplataforma pendiente.

## Sensibilidad de equilibrio 1:1

Se añadió una implementación experimental de diferenciación implícita para asociación 1:1, sin cambiar Jacobianos productivos. Se ha contrastado con una solución escalar independiente, una derivada analítica y diferencias finitas en tres escalas, además de un caso del solver existente y un rechazo por mal condicionamiento. Alcance, tolerancias y medición exploratoria de rendimiento en `DERIVATIVES_DESIGN.md`. Quedan pendientes la ampliación a otros modelos, la integración en producción y una validación más amplia.

Suite local: 636 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 284 advertencias en 177,16 s. No es CI multiplataforma.

## Sensibilidad cinética experimental

Se añadió la integración ampliada de sensibilidades directas para A → B de primer orden. Coincide en los casos probados con referencias analíticas y diferencias centradas usando el integrador BDF del modelo cinético existente; incluye una condición inicial que depende del parámetro. Las limitaciones, resultados y medición exploratoria de tiempo figuran en `DERIVATIVES_DESIGN.md`. No se ha integrado en producción ni validado para otros mecanismos o ajustes globales.

Suite local: 641 aprobadas, 3 omitidas, 5 deseleccionadas, 16 xfail y 283 advertencias en 181,52 s; CI multiplataforma pendiente.

## RMN: pesos realmente empleados en el último ciclo

En IRLS, el último ajuste usa `weights_used_for_fit`, pero tras ese ajuste se actualizaba `weights_per_signal` y se utilizaba para calcular errores y rotular los pesos finales, sin que el ajuste hubiera utilizado esos pesos nuevos. En el caso sintético reproducido, el ajuste usó `[253038.3577822667, 216151.3936238925]` y la versión anterior calculaba errores con `[253101.93610348302, 216101.5188580443]`. El cálculo analítico ahora usa los pesos efectivamente empleados y se identifica expresamente como condicional a ellos. La exportación `irls_weights_final` y la tabla muestran los pesos empleados; la antigua actualización posterior se conserva como `irls_weights_proposed_next`. Esto cambia deliberadamente los errores estándar y la semántica de ese campo, no las constantes ajustadas.

El banco de literatura se ejecutó sin alterar referencias ni tolerancias: los nueve casos soportados mantuvieron sus log β (diferencia máxima cero en esta ejecución); los errores estándar cambiaron, hasta un 24,72 % relativo en `r09a-r1-3sp`. Clasificaciones publicadas sin cambio. La suite completa ejecutada antes de añadir la nota textual al resultado terminó con 637 aprobadas, 5 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail: las cinco fallidas son `test_literature_baseline_regression` para `r09a-p2-058`, `r09a-p2-106`, `r09a-r1-3sp`, `r09a-r1-5sp` y `r09b-r-qx`, porque el test compara los SE corregidos con el baseline interno histórico. La prueba dirigida posterior a la nota aprobó; no se han actualizado los baselines ni cambiado criterios para ocultar esta diferencia. Es una regresión de la suite pendiente de resolver mediante una validación y política de baseline explícitas, no una etapa completada.

**Salvaguarda provisional:** la pestaña Errors de RMN calcula con pesos unitarios y el full-refit no repite IRLS. Hasta implementar y validar un tratamiento coherente, esas rutas rechazan el modo IRLS y cualquier modo de pesos desconocido; la interfaz explica la indisponibilidad y no inicia el cálculo automáticamente. Los pesos y el modo utilizados se propagan desde el resultado al contexto de Errors. El método analítico principal del ajuste es distinto y continúa disponible, condicionado a sus pesos finales. Los análisis con pesos unitarios permanecen habilitados. Esta salvaguarda no implementa incertidumbre IRLS ni demuestra su calibración.

Un ajuste real IRLS del caso `r09a-r1-5sp`, conectado al constructor de contexto y al widget Qt en modo offscreen, confirmó la propagación de pesos y el bloqueo de Errors; también se verificó el rechazo del full-refit directo y la continuidad de las pruebas con pesos unitarios. Las pruebas dirigidas dieron 133 aprobadas. La suite completa anterior a los últimos cambios limitados a pruebas dio 649 aprobadas, 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail: cinco fallos de baselines históricos de SE ya descritos y un fallo nuevo de `test_smoke_campaign_runs_every_technique_and_resumes`, que exige éxito para los métodos RMN de una campaña que ajusta con IRLS. La campaña ahora recibe una indisponibilidad explícita en lugar de incertidumbres con otro esquema de pesos; no se ha modificado su diseño ni su criterio de aceptación para hacerla pasar. Es necesario diseñar y validar una campaña coherente antes de recuperar ese requisito.

Las filas RMN históricas de `validation/coverage_campaign.py` producidas con ajuste IRLS y Errors de pesos unitarios no justifican conclusiones sobre la cobertura del estimador IRLS. El agregador y los informes principal y secundario rechazan ahora filas RMN con resultados numéricos, en lugar de presentarlos como evidencia. El ejecutor rechaza campañas nuevas o reanudadas que incluyan RMN antes de escribir el manifiesto o réplicas; se pueden seleccionar otras técnicas. Las celdas históricas no registradas sin técnica identificable se rechazan y las nuevas réplicas guardan explícitamente la técnica. Los archivos crudos existentes no se modifican. Esta medida conservadora también rechaza resultados RMN para los que el formato histórico no permite demostrar un tratamiento coherente; no valida ni repara esos resultados. Los informes ya generados y consumidores externos no quedan invalidados automáticamente y requieren auditoría individual.

Se verificaron diez pruebas de esta salvaguarda, incluidas las rutas de resumen, informes y reanudación sin escrituras, y un ajuste real UV-Vis con resumen y reanudación. La suite completa posterior obtuvo 659 aprobadas, 6 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail: permanecen los mismos cinco fallos de baselines y el smoke de todas las técnicas, ahora bloqueado antes de iniciar la campaña por la indisponibilidad RMN. No se cambiaron los criterios de aceptación de la campaña ni las referencias.

## Campaña RMN con pesos unitarios explícitos

Las nuevas réplicas RMN solo se permiten cuando la celda declara `weights_mode: unit`; el ajuste recibe además la versión de esquema 1, y se comprueban los pesos efectivos y el contexto de Errors antes de analizar. Analítico, bootstrap lineal, one-step y full-refit usan las rutas unitarias existentes; el smoke ejecuta los cuatro métodos, tres réplicas y reanudación sin reducir sus comprobaciones. Cada réplica guarda configuración, métodos y huella; la reanudación rechaza antes de escribir filas históricas sin procedencia, IRLS y configuraciones incompatibles. Los datos históricos no se convierten ni se alteran. Las mallas primarias históricas no se cambian implícitamente: requieren selección explícita para una campaña nueva.

En el checkpoint posterior se añadió un manifiesto versionado para todas las técnicas: compara commit, hash de diferencias rastreadas y fuentes Python productivas sin seguimiento, estado sucio, Python, plataforma, NumPy, SciPy, huella de configuración de compilación numérica, dependencias, hilos, semilla, configuración de celda y métodos. Antes de reanudar rechaza manifiestos históricos o corruptos y archivos sin contrato, sin modificar el directorio; también comprueba la procedencia antes de escribir cada réplica. Los ficheros históricos se preservan, pero requieren otro directorio para una campaña nueva. La huella no inspecciona arbitrariamente archivos no seguidos ni archivos ignorados, para no leer datos privados: estos no deben utilizarse como código o entradas modificables de una campaña. Las pruebas locales dieron 709 aprobadas, 3 omitidas, 5 deseleccionadas y 16 xfail. No se ejecutó una campaña confirmatoria extensa.

## Baselines RMN: errores condicionales validados

Los cinco casos se reprodujeron con Powell, Newton–Raphson, inicio histórico, máscara y modelo del banco, IRLS explícito, Python 3.14.10, NumPy 2.4.2 y SciPy 1.17.1. Todas las constantes reprodujeron los baselines con tolerancia absoluta 1e-4 sin cambiar estos valores ni las referencias publicadas. Se actualizó únicamente `se`; el resto del JSON, incluso `environment`, conserva su procedencia histórica y no describe la actualización de SE. Los valores anteriores permanecen en Git y se reproducen aquí.

Una prueba independiente calcula por diferencias centradas la sensibilidad de las concentraciones, construye el diseño conjunto de constantes y desplazamientos lineales, elimina estos últimos por proyección, aplica la raíz de los pesos realmente usados y compara la covarianza, SSE ponderado y grados de libertad con el resultado productivo. Coincide en los cinco casos dentro de 0,2 % relativo para covarianza. La prueba también verifica los pesos pasados a Errors y los parámetros fijos. Es una comprobación de la aproximación de covarianza linealizada condicional; no establece calibración ni incertidumbre del procedimiento IRLS completo. La prueba previa `test_nmr_irls_reports_and_uses_weights_of_the_last_fit` protege frente al uso de pesos propuestos.

| Caso | Parámetro | SE histórico | SE corregido |
|---|---|---:|---:|
| r09a-p2-058 | PQX | 0.01591714946 | 0.01589298529 |
| r09a-p2-058 | PX | 0.01000635182 | 0.01001012637 |
| r09a-p2-058 | QX | 0.0104092448 | 0.01037419932 |
| r09a-p2-058 | P2 | 0 | 0 |
| r09a-p2-058 | P2X | 0.02544386889 | 0.02540346517 |
| r09a-p2-058 | P2QX | 0.02693616942 | 0.02694661332 |
| r09a-p2-106 | PQX | 0.01925903392 | 0.01923777244 |
| r09a-p2-106 | PX | 0.01589853262 | 0.01589699698 |
| r09a-p2-106 | QX | 0.0081936315 | 0.008197561773 |
| r09a-p2-106 | P2 | 0 | 0 |
| r09a-p2-106 | P2X | 0.03148708592 | 0.03146257074 |
| r09a-p2-106 | P2QX | 0.03171320198 | 0.03166670004 |
| r09a-r1-3sp | RQX | 0.01248148971 | 0.01553998109 |
| r09a-r1-3sp | RX | 0.01070926613 | 0.01333995854 |
| r09a-r1-3sp | QX | 0.005646963871 | 0.007043102367 |
| r09a-r1-5sp | RQX | 0.01050894919 | 0.01044068035 |
| r09a-r1-5sp | RX | 0.008775491404 | 0.00872570368 |
| r09a-r1-5sp | R2 | 0.02498651628 | 0.02516062539 |
| r09a-r1-5sp | R2X | 0.04421716497 | 0.044586382 |
| r09a-r1-5sp | QX | 0.005193170873 | 0.005168446154 |
| r09b-r-qx | RQX | 0.01050894919 | 0.01044068035 |
| r09b-r-qx | RX | 0.008775491404 | 0.00872570368 |
| r09b-r-qx | R2 | 0.02498651628 | 0.02516062539 |
| r09b-r-qx | R2X | 0.04421716497 | 0.044586382 |
| r09b-r-qx | QX | 0.005193170873 | 0.005168446154 |

## Diagnóstico de parada IRLS

El resultado ahora registra ciclos, motivo de parada, cambio relativo máximo de pesos y éxito del último optimizador, sin presentar los criterios históricos de parada como prueba de convergencia IRLS. En modo unitario no hay actualización de pesos; si falla un ciclo posterior, el cambio de pesos de ese ciclo queda no disponible en vez de reutilizar el del ciclo anterior. Las pruebas dirigidas cubren pesos utilizados y propuestos, parada unitaria y fallo en el segundo ciclo. Esto no modifica los criterios históricos ni demuestra que IRLS haya convergido; la comparación RMS entre ciclos con pesos distintos y el comportamiento multistart siguen pendientes de revisión. La suite completa tras la corrección dio 681 aprobadas y los mismos seis fallos documentados, 3 omitidas, 5 deseleccionadas y 16 xfail; no es CI multiplataforma.

## Pendiente y límites

Faltan las etapas B–H, la verificación de las causas de los xfail clasificados provisionalmente, los análisis antes/después y las pruebas de CI en todas las plataformas. Aparte de la retirada parcial de JAX descrita arriba, no se han cambiado objetivos ni umbrales productivos. Los informes de fases anteriores son históricos: los resultados HC2/HC3 calculados mediante el leverage incorrecto quedan **invalidados** y no deben utilizarse como evidencia, aunque se conservan los datos. La campaña de incertidumbre rechaza resumir o reanudar filas históricas que contengan estos resultados, antes de agregar nuevas filas; los generadores que leen resúmenes históricos directamente siguen requiriendo cautela. No se ha implementado ni validado aún una alternativa HC2/HC3 ni se han repetido las campañas afectadas. El dictamen actual es **C — consolidación incompleta**; no se cumplen los criterios obligatorios para A.
