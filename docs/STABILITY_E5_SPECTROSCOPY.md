# E.5 — modalidades espectroscópicas y estadísticas

## Cierre de alcance E.5: transparencia, no calidad universal

La fuente única del resultado espectral es `final_fit`: sus coeficientes `A_solver` y `A_species_solver`, las concentraciones y `yfit` generan la predicción, los residuos y las gráficas. Ya no se recalcula el interior para obtener residuos. Las hojas XLSX y la gráfica interactiva usan los coeficientes del solver. Para no alterar silenciosamente el contrato histórico, `A` y `A_species` siguen siendo la proyección analítica sin restricciones y ahora tienen alias explícitos `A_analytic_unconstrained` y `A_species_analytic_unconstrained`; no representan necesariamente el estimador del ajuste. La fuente de la covarianza analítica permanece separada y sus SE no están validados para estimadores restringidos o suavizados. `residuals_weighted`, `SSE_weighted_fit` y `RMS_weighted_fit` usan los multiplicadores efectivos; los campos sin sufijo son no ponderados. El objetivo exterior puede añadir penalizaciones y conserva su propio campo.

### Comparación antes/después y controles acotados

`validation.stage_e5_consistency_probe` comparó `4967989` (antes de la corrección de presentación) y el árbol posterior basado en `5a77065`, con BLAS de un hilo, Python 3.14.10, NumPy 2.4.2 y SciPy 1.17.1; `validation/results/stage_e5_consistency_probe.json` guarda los 12 casos y el estado modificado del árbol. En los tres golden básicos y avanzados, y los seis controles de golden 1, las diferencias máximas de constantes, absortividades del solver y predicciones reconstruidas fueron exactamente cero en esta ejecución. No se cambiaron configuraciones, baselines ni solver.

| Golden | log β básico / avanzado | RMS anterior básico / avanzado | RMS real básico / avanzado | Optimalidad interior básica / avanzada |
|---|---|---|---|---|
| 1 | 3.23375 / 2.68871 | 0.000238756 / 0.000138542 | 0.00491776 / 0.152266 | verificado / no convergido |
| 2 | 3.23193 / 2.67167 | 0.000244275 / 0.000146848 | 0.00492641 / 0.156077 | verificado / no convergido |
| 3 | 3.23109 / 2.68968 | 0.000880648 / 0.000269222 | 0.00490098 / 0.152129 | verificado / no convergido |

Para golden 1, los controles de una opción a la vez dieron:

| Cambio respecto al caso nombrado | log β | RMS real | Interior |
|---|---:|---:|---|
| Básico con línea base | 3.02483 | 0.000183849 | verificado |
| Básico con pesos `std` | 3.01759 | 0.00511733 | verificado |
| Avanzado sin línea base | 6.00000 | 0.115080 | no convergido |
| Avanzado sin pesos | 3.15348 | 0.111825 | no convergido |
| Avanzado sin cota | 3.12383 | 0.111377 | no convergido |
| Avanzado sin suavizado | 3.02524 | 0.000409850 | no convergido |

Los controles no son un factorial completo ni prueban causalidad general. El RMS básico original es aproximadamente 25 veces la escala de ruido sintético `0.0002` y su log β difiere de la verdad `3`; la línea base del generador sin corregir es una explicación plausible y su corrección mejora este caso, no una validación general de calidad. Quitar suavizado reduce fuertemente el RMS en el avanzado ensayado, pero su diagnóstico interior sigue siendo `not_converged`. Ninguna modalidad se avala solo por obtener un RMS menor.

### Tres clases de criterio

1. **Regresión histórica del estimador:** conservar comparaciones de constantes, `A_solver`, restricciones, predicción y condiciones numéricas. La comparación anterior verifica igualdad para estos casos, no para todos los modelos.
2. **Integridad de presentación:** las pruebas dirigidas verifican `C·G·A_solver`, `yfit`, residuos, estadísticas, gráfica y XLSX y distinguen residuos ponderados de no ponderados.
3. **Aceptación científica:** la comparación histórica `RMS_enh <= 1.5*RMS_default` se mantiene intacta y falla los tres golden con el RMS real. Es una evidencia negativa sobre esa configuración, no un fallo que se pueda tapar con el RMS analítico.

**Separación autorizada por el autor:** la comparación `RMS_enh <= 1.5 * RMS_default` conserva datos, opciones y umbral, y se ejecuta en CI como trabajo separado `scientific acceptance / spectral fit quality`, cuyo fallo sigue siendo un fallo real; no se usa xfail. Ejecutar localmente con `python -m pytest -m scientific_acceptance tests/test_spectro_golden_regression.py`. Las regresiones ordinarias ejecutan los mismos ajustes y comprueban terminación, constantes, factibilidad, absortividades y predicciones frente al archivo `tests/data/spectroscopy_golden_4967989.json`, generado ejecutando el código anterior a E.5 en `4967989` con las configuraciones originales; no sustituye los baselines anteriores. Las pruebas separadas de integridad siguen verificando estadísticas y exportaciones. Una CI de regresión aprobada **no** implica aceptación científica: ésta falló en los tres casos en la ejecución local de separación. El cierre E.5 no significa que la modalidad avanzada cumpla el criterio ni que el solver E.4 esté resuelto.

## Alcance y convenciones

Clasificación provisional basada en el código y las investigaciones E.2–E.4; no es un estudio de cobertura ni una aprobación universal. No se han cambiado los objetivos, restricciones, pesos ni parámetros predeterminados. La compatibilidad significa que la configuración histórica no se migra silenciosamente; no garantiza que sus resultados sean óptimos. `R=CGA−Y`, después de EFA y línea base, `M` es el multiplicador residual (la raíz del peso estadístico por punto, combinada con el multiplicador por canal), `D₂` son segundas diferencias entre canales, y `b` es la cota calculada en cada punto exterior. El suavizado no está normalizado por la separación en nm.

| Modalidad | Objetivo efectivo y restricciones | Solver / condición | Interpretación y estado | Compatibilidad y recomendación |
|---|---|---|---|---|
| Básica sin suavizado ni penalización | Interior mínimos cuadrados, exterior `||M⊙R||²`; sin cotas | Columnas lineales; KKT es gradiente nulo, condicionado por rango | Mínimos cuadrados ponderados con constantes y coeficientes lineales estimados; revisar rango, pesos y residuales. Evidencia parcial 1:1; un caso 1:2 es débilmente identificable | Conservada. Opción de partida razonable si el diseño y ponderaciones están justificados; no garantía de recuperación |
| Penalización negativa blanda | Añade `μ||min(A,0)||²/2`, sin imponer positividad | Solver por columnas cuando no hay suavizado/cotas; KKT de la función con penalización | Estimador penalizado, no equivale a NNLS; μ depende de unidades y pesos. SE restringidos/penalizados no validados | Histórica conservada; avanzada/limitada, elegir μ con justificación externa |
| Cota inferior | `A≥b(k,Y)`; puede coexistir con penalización y suavizado | `legacy`: PGD; `absolute`: Newton ponderado; factibilidad, estacionariedad proyectada y complementariedad | El conjunto factible cambia con constantes; PGD puede no converger, Newton puede fallar. SE no validados | Conservada; limitada, revisar diagnóstico E.3 y no confundir éxito exterior con interior |
| NNLS | `A≥0`, sin penalización negativa | NNLS por columnas; `absolute` con suavizado no está soportado | Coeficientes no negativos; posible cambio de conjunto activo, incertidumbre no validada | Conservada; avanzada cuando la positividad tenga sentido físico y se inspeccione optimalidad |
| Suavizado | Añade `α||A D₂ᵀ||²/2`, junto a la modalidad de cotas/penalización elegida | PGD legacy o Newton absolute; KKT del objetivo real | Regularización puede sesgar espectros y constantes; E.2 mostró sesgos y fallos, sin generalizar a todos los sistemas | Conservado; experimental/limitado para inferencia cuantitativa, no elegir α solo por golden |
| `legacy` regularizado | Interior sin pesos por canal cuando no varían por punto; exterior RMS ponderado sin penalizaciones | PGD para rutas acopladas; las rutas exactas por columna son distintas | Objetivos interior/exterior pueden discrepar. Mejorar el interior no necesariamente mejora el ajuste global | Mantenido para reproducibilidad, no recomendado como solución de objetivo único; revisar advertencias |
| `absolute` regularizado | Interior y exterior usan la misma suma de cuadrados ponderada más penalizaciones, si converge el interior | Newton blando; NNLS suavizado no soportado | Formulación coherente en rutas estudiadas, no necesariamente estadísticamente superior; fallos en 1:2 y sensibilidad a escala | Selección explícita; avanzada/limitada; sin nuevos valores de μ o α |
| Pesos por canal y por punto | Exterior usa `M²` como pesos estadísticos; `legacy` puede tratar el interior de forma distinta | Según modalidad; matriz por punto se convierte a raíz de pesos | Las ponderaciones definen el estimador; `std` no es automáticamente precisión inversa; unidades/normalización importan | Conservados; usar pesos con fundamento experimental. XLSX aplana la matriz de multiplicadores y requiere conocer dimensiones para reconstruirla |

## Estadísticas y exportación

Se reprodujo en un caso sintético con cota y suavizado una discrepancia en la rama: `MAE` procedía del residuo de la solución espectral realmente ajustada, mientras `RMS` y `yfit` procedían de otra proyección analítica sin restricciones. Los residuos de `plot_data` y los espectros calculados exportados podían diferir en hasta `0.660837` unidades de señal en la prueba dirigida; no es posible aplicar MAE≤RMS a dos conjuntos distintos. La hoja de absortividades también mostraba la proyección analítica en lugar de la utilizada en el ajuste.

La corrección de presentación usa para `yfit`, residuos, MAE, RMS, SSE y hoja de absortividades la solución del solver final, sin volver a optimizar ni cambiar constantes o absorptividades usadas por el ajuste. Residuo es **calculado menos observado**, no ponderado, tras el preprocesamiento; `RMS=sqrt(SSE/N)` y `MAE=mean(abs(r))`, con `N` el número de entradas espectrales, también las de peso cero. `LOF` histórico es `100*SSE/sum((Y−mean(Y))²)`, sin raíz, en porcentaje; no equivale a todas las convenciones publicadas de lack-of-fit. Ninguna de estas métricas incluye penalizaciones. El objetivo exterior `absolute` sí las incluye; `optimizer_result.objective_rms` no debe confundirse con el RMS no ponderado.

Se mantiene por separado `RMS_analytic_unconstrained_weighted`: utiliza la proyección sin restricciones de la ruta analítica y los multiplicadores residuales, con denominador total de entradas. `covfit` y SE permanecen derivados de esa proyección y **no** se convierten en incertidumbres válidas para el estimador restringido. La matriz analítica se mantiene en `yfit_analytic_unconstrained`. El XLSX incorpora `Residuals`; las hojas calculada y de absortividades corresponden al solver real. Las hojas `Y_observed` y `Y_corrected` representan los datos tras corrección; `Y_raw` conserva la señal anterior. El RMS reportado cambia deliberadamente de semántica: los resultados históricos deben reevaluarse antes de compararlos con resultados nuevos.

Pruebas: `tests/test_phase2_weights.py` cubre la discrepancia reproducida, identidad residual/espectros/XLSX, MAE, RMS, SSE, LOF, y diferenciación de la proyección analítica con pesos por punto. Esto no valida los SE penalizados ni identifica causas de discrepancias en todos los proyectos del autor.

**Regresión abierta, no ocultada:** en la suite local los tres `test_spectro_golden_regression_soft_bound` fallaron su comparación histórica `RMS_enh <= 1.5*RMS_default` al utilizar ahora RMS del ajuste real; por ejemplo golden 1 da `0.1522662834` frente a `0.0049177594`. Antes se comparaban RMS de proyecciones analíticas sin restricciones, no el error espectral del ajuste penalizado. No se modificaron estos tests, sus umbrales ni baselines. No debe declararse cerrada E.5 ni verde la suite: hay que decidir científicamente cómo tratar este requisito histórico que ahora revela el comportamiento real. La prueba `campaign_smoke` de esa ejecución falló por cambio de procedencia durante la ejecución, al modificarse archivos mientras corría; se repitió con el árbol estable junto a las pruebas dirigidas: 24 aprobadas, 43 advertencias.

La [CI de `79974cc`](https://github.com/PJGV333/GUI_HM_fit/actions/runs/46716760272) falló las mismas tres pruebas golden en sus cinco trabajos: Linux 3.11 y 3.14, Linux 3.14 con JAX aislado y Windows 3.11 y 3.14. Linux 3.14 registró 743 aprobadas, 3 fallidas, 3 omitidas, 5 deseleccionadas y 16 xfail; Windows 3.11 registró 422 aprobadas, 3 fallidas, 1 omitida, 330 deseleccionadas y 14 xfail. La CI no está aprobada y el cambio permanece en evaluación.
