# Preregistro — campaña confirmatoria de full-refit IRLS en RMN

**Fijado antes de observar resultados confirmatorios.** El diseño, las semillas, los criterios y las reglas de decisión de este documento se publican en Git antes de lanzar la campaña. Cualquier cambio posterior se registrará como enmienda fechada y no se aplicará retroactivamente a resultados ya observados. Implementación: `validation/irls_refit_campaign.py` (`grid()`, `verdict()`, `summarize_cell()`); pruebas de infraestructura: `tests/test_irls_refit_campaign.py`.

## 1. Objetivo y alcance

Estimar, con precisión Monte Carlo declarada, la calibración de tres incertidumbres para el estimador RMN productivo (Powell, Newton–Raphson, `Free`, un arranque):

- **A** `unit`: ajuste con pesos unitarios e intervalo analítico t de Student con los grados de libertad productivos.
- **B** `irls`: ajuste IRLS productivo e intervalo analítico t condicionado a los pesos del último ciclo (la ruta productiva actual).
- **C** `fr_el` / `fr_row`: full-refit IRLS mediante bootstrap salvaje Rademacher; cada réplica reejecuta el estimador IRLS completo (`IRLSRefitter`), incluida la reestimación de pesos; intervalo percentil.

No se valida ningún otro optimizador, multistart, mapa estequiométrico, constante fija, modelo cooperativo ni conjunto de datos experimental. Una campaña con datos sintéticos no sustituye la validación experimental del autor.

## 2. Escenarios

Concentraciones: receptor H 1.0 mM constante; huésped G en 12 puntos `linspace` (1:1: 0–5 mM; 1:2: 0.2–5 mM). Señales: desplazamientos de H libre y complejos, ponderados por fracción molar del receptor. Dos señales en todos los escenarios. Máscara fija con dos observaciones ausentes, (punto 3, señal 1) y (punto 8, señal 2), índices desde 1. Arranque `verdad + 0.3` en cada log β; cotas [0, 10]. Unidades: mol/L y ppm.

| Celda | Papel | Modelo | log β verdaderos | Ruido (ppm) | Métodos | N externas | B internas |
|---|---|---|---|---|---|---:|---:|
| `p11-homo` | principal | 1:1 | 3.5 | normal independiente σ=(0.002, 0.002) | A, B, C-el, C-row | 400 | 199 |
| `p11-hetero` | principal | 1:1 | 3.5 | normal independiente σ=(0.001, 0.004) | A, B, C-el, C-row | 400 | 199 |
| `p12-homo` | principal | 1:2 | 3.5, 6.5 (K₂ escalonada 10³) | σ=(0.002, 0.002) | A, B, C-row | 200 | 199 |
| `p12-hetero` | principal | 1:2 | 3.5, 6.5 | σ=(0.001, 0.004) | A, B, C-row | 200 | 199 |
| `c11-common` | control de dependencia | 1:1 | 3.5 | σ=(0.001, 0.001) independiente + componente común por disolución σ=0.002 | A, B, C-el, C-row | 200 | 199 |
| `c12-weak` | control de identificación débil / cotas | 1:2 | 3.5, 5.0 (K₂ escalonada 31.6) | σ=(0.002, 0.002) | A, B, C-row | 100 | 199 |

Los controles se informan por separado y **no** intervienen en la decisión de integración.

**Por qué estos diseños y no otros.** El diseño 1:2 es el generador ya existente en las pruebas del repositorio (`tests/test_phase2_invariants_matrix._nmr_case`). Antes de fijar este preregistro se exploraron otros tres diseños 1:2 (`validation/stage_powell_12_survey.py`, sección 8): en uno Powell agotó sistemáticamente su presupuesto de 2000 evaluaciones y en otro informó éxito lejos del mínimo. Esos diseños miden fiabilidad del optimizador, no calibración de incertidumbre; se documentan como limitación y no se mezclan aquí. El escenario heterocedástico entre señales coincide con el supuesto del IRLS productivo (una varianza por señal); el homocedástico obliga a IRLS a estimar pesos innecesarios y el control de dependencia viola la independencia entre señales, de modo que el conjunto no favorece sistemáticamente al estimador. El arranque cercano a la verdad (+0.3 log) sí es favorable y se declara como limitación.

## 3. Semillas e identidad

Realización `r` de la celda `c`: `SeedSequence([20261202, crc32(c), r])`, dividida en datos, réplicas por elemento y réplicas por fila. Cada fila JSON guarda celda, réplica, configuración completa de la celda, hash SHA-256 de los datos simulados, hilos, estimaciones, diagnósticos y todas las muestras bootstrap.

## 4. Procedimientos

- Pesos unitarios explícitos (`weights_mode: unit`) para A; IRLS explícito (`weights_mode: irls`, esquema 1) para B y C. Estimador productivo sin cambios.
- C: residuos del ajuste IRLS externo, reescalado HC1 global `sqrt(n/(n−p))` con p = constantes libres + coeficientes lineales productivos (como la ruta Errors existente), multiplicadores Rademacher por elemento (`fr_el`, supone errores independientes entre señales y puntos) o por fila/disolución (`fr_row`, conserva dependencia entre señales de una misma disolución). Las observaciones ausentes se mantienen ausentes.
- Intervalo percentil por estadísticos de orden: con n_s réplicas válidas, rango inferior `max(1, floor((n_s+1)·0.025))` y superior `n_s+1−` ese rango. Con B = 199 y sin fallos: 5.º y 195.º.
- A y B: `estimación ± t(0.975, dof)·SE`, con el dof y SE de `compute_errors_nmr_varpro` productivo.
- Diagnóstico adicional sin efecto en las estimaciones: pulido Nelder–Mead del mismo objetivo productivo desde la solución Powell (comprobando antes que el objetivo reconstruido coincide con el informado). Se registra `premature_stop` si reduce el objetivo más de 1e−6 relativo con un desplazamiento > 1e−3 log.

## 5. Estados y tratamiento de fallos

Se distinguen: éxito del optimizador seleccionado; arranques descartados fallidos; éxito en todos los ciclos; estabilización de pesos (`stop_reason = weights_stable`); convergencia IRLS (el productivo **no** la verifica; nunca se declara); disponibilidad de una estimación utilizable.

- Ajuste externo fallido (excepción, `success=False` o fallo del optimizador en cualquier ciclo): intervalos de todos los métodos dependientes no disponibles.
- Parámetro externo marcado por proximidad a cota (`active_bound_mask`): intervalo no disponible para ese parámetro.
- Réplica interna fallida: se registra con su causa; si fallan más del 5 % (> 9 de 199), el intervalo C no está disponible. Si no, se usan las válidas.
- Réplicas internas en cotas o sin estabilización de pesos: se conservan (son lo que el estimador devuelve) y se cuentan.
- Nada se elimina: la cobertura **incondicional** cuenta todo intervalo no disponible como no cubierto; la condicional al éxito se informa aparte.

## 6. Precisión y tamaño

- Cobertura nominal 95 %. Error estándar Monte Carlo: 1.09 pp con N = 400 (1:1) y 1.54 pp con N = 200 (1:2). El 1:2 usa N = 200 por coste (sección 7).
- B = 199 hace entero `(B+1)·α/2 = 5`; según Hall (1986, *Ann. Statist.* 14, 1453–1462), con esa elección el error de cobertura atribuible a B finito es pequeño frente al de N, a costa de mayor variabilidad de los extremos (desviación aproximada de un extremo ≈ 0.19 veces la dispersión del estimador para una distribución normal). Por ello las **anchuras** se interpretan con cautela; cuatro réplicas, como en el piloto, no permiten estimar cuantiles del 2.5 %.

## 7. Presupuesto

Coste medido antes del lanzamiento (`validation/results/irls_campaign/perf.json`, 12 réplicas por caso, BLAS de un hilo, sin figuras; se comprobó que las figuras no cambian constantes ni pesos): réplica 1:1 media 0.22–0.26 s (mediana 0.20–0.26 s, 77–114 evaluaciones, 2–4 ciclos), prácticamente independiente del número de señales (2, 4 y 8: 0.22, 0.22 y 0.20 s); réplica 1:2 media 2.4–4.7 s (mediana 1.0–5.3 s, 800–1570 evaluaciones, hasta 5 ciclos) con 7/12 y 11/12 réplicas válidas en una realización de cada ruido; 1:2 débil 1.2 s. ≈ 2.3–3.0 ms por evaluación del objetivo; memoria Python asignada por réplica < 0.2 MB, RSS del proceso ≈ 165 MB. Estimación ≈ 110 horas-CPU para todas las celdas; con 14 procesos de un hilo, ≈ 8 h de reloj. Presupuesto máximo: 160 horas-CPU. Las tareas se intercalan por realización entre celdas para que un corte deje resultados equilibrados.

## 8. Criterios de aceptación (por celda principal, método C y cada constante libre)

Sobre la cobertura incondicional, con Wilson 95 %:

1. `fail_availability` si más del 5 % de las realizaciones no tienen intervalo;
2. `fail_undercoverage` si el límite superior de Wilson < 0.95;
3. `fail_practical_undercoverage` si la cobertura puntual < 0.92;
4. `pass_conservative_wide` si la cobertura puntual > 0.99;
5. `pass` en otro caso.

Se informan también sesgo, RMSE, SD empírica, SE medio y SE/SD, fallos, cotas, anchura mediana, asimetría de fallos y coste. A y B se evalúan con la misma regla como comparación, no como decisión de integración.

## 9. Regla de integración

El full-refit IRLS se habilitará en Errors **solo** para una clase de modelo (1:1 o 1:2), un esquema de remuestreo y la configuración validada (Powell, un arranque, IRLS esquema 1) si C obtiene `pass` o `pass_conservative_wide` para todas las constantes libres en ambos escenarios principales de esa clase. Si no, permanece experimental y bloqueado, se documentan las causas y no se inicia otra campaña buscando resultados favorables. Los pesos unitarios siguen siendo el valor predeterminado de proyectos nuevos y no se cambia el estimador IRLS.

## 10. Finalización

La campaña termina al alcanzar N en todas las celdas o al agotar el presupuesto. Los resultados parciales se conservan, se resumen con la misma regla y se etiquetan **no confirmatorios** si alguna celda principal no alcanza su N. Reanudación: misma orden desde el árbol congelado (sección 11); las realizaciones completas no se repiten.

## 11. Ejecución

Desde un `git worktree` congelado en el commit de este preregistro, con el entorno del repositorio:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m validation.irls_refit_campaign run validation/results/irls_campaign/raw --workers 14
python -m validation.irls_refit_campaign summarize validation/results/irls_campaign/raw --json validation/results/irls_campaign/summary.json
```

El manifiesto registra commit, hash de cambios, versiones, plataforma, configuración numérica, hilos y contratos de celda; si la procedencia cambia durante la ejecución, no se escribe la realización.

## 12. Enmienda 1 — presupuesto (2026-12-02 12:30 MST, sin observar resultados)

**Qué se sabía al decidir:** solo número de filas por celda y el campo `seconds` de cada fila (tiempo de pared por realización en su proceso). No se leyó ninguna estimación, intervalo, fallo, cobertura ni diagnóstico. Tras 140 realizaciones (20.6 h-CPU sumando `seconds`), el coste medio por realización fue: p11-homo 201 s, p11-hetero 250 s, c11-common 180 s, c12-weak 595 s, p12-homo 692 s, p12-hetero 1394 s. Esto proyecta ≈ 192 h-CPU para completar N, frente a la estimación previa de 110 y el máximo de 160. La §7 subestimó el coste 1:2 por realización (tres métodos más dos refits de 199 réplicas, con hasta cinco ciclos IRLS cada uno). Además, la máquina tiene otra carga ajena que infla los tiempos de pared.

**Consecuencia sin enmienda:** con el orden por realización, el tope de 160 h-CPU llegaría hacia la realización ≈ 190, antes de completar N en **todas** las celdas principales. Todo el resultado sería no confirmatorio por una razón de coste, sin relación con los resultados.

**Cambio:** el máximo pasa a **220 h-CPU**, contadas como la suma de `seconds` de todas las filas escritas. Nada más cambia: diseño, semillas, N, métodos, B, criterios, regla de integración y tratamiento de fallos quedan como en §§1–10. La regla de parada sigue sin depender de los resultados. Si se alcanzan 220 h-CPU antes de N, se aplica la §10 sin otra ampliación.
