# HM Fit: auditoría comparativa de resolvedores, optimizadores y estrategias de búsqueda

Rama `validation/solver-optimizer-comparative-audit`, desde `validation/unprocessed-spectroscopy`
(5200b1f). Motor productivo sin cambios desde b613159.

Campaña **diagnóstica**: no se modificaron el motor, la GUI, los valores predeterminados, las
referencias golden ni los criterios de aceptación. Todo el código nuevo está en `validation/`,
`tests/` y `docs/`.

Documentos asociados:
- `docs/OPTIMIZATION_ARCHITECTURE.md`: arquitectura real (Fase 1);
- `docs/OPTIMIZATION_SIMPLIFICATION_PROPOSAL.md`: tabla de decisiones, estados, modo Auto e
  interfaz (Fases 12–14);
- `docs/SOLVER_OPTIMIZER_SELECTION_GUIDE.md`: guía práctica con el código actual.

Datos: `validation/results/solver_optimizer_audit/`
- `summary.xlsx`, con las 10 hojas pedidas;
- `summary.json`, `*.csv`, `figures/`;
- los registros crudos en `raw/*.jsonl.gz`.

> No hay `AGENTS.md` en el repositorio. Las reglas aplicadas son las del encargo.

---

## 0. Resumen ejecutivo

1. **NR y LM son el mismo algoritmo.** Ambos llaman a `speciation_core.newton_log`. LM solo añade
   un amortiguamiento de Marquardt y pierde la ruta rápida y la caché.
   - En 6 480 problemas de especiación, contrastados con una referencia de 50 dígitos, los dos
     son correctos en el 100 %.
   - Sus soluciones difieren ≤3,6e-10 en términos relativos.
   - LM es más lento (mediana ×1,53) y nunca resolvió un caso que NR no resolviera.
   - **La elección es redundante (respuesta C de la Fase 3.5).** El investigador no necesita
     elegirla.
2. **Todos los optimizadores minimizan exactamente la misma función.** Los puntos visitados se
   reevalúan bit a bit y el RMS informado es el objetivo en θ.
   - Las diferencias entre optimizadores se deben **solo** a su algoritmo, sus tolerancias por
     omisión y su manejo de límites.
3. **El factor dominante es la búsqueda, no el optimizador local.**
   - Desde arranques químicamente plausibles (manual o guiado por concentraciones), los
     optimizadores locales recuperan el mínimo global en ≈85 % de los casos identificables.
   - Desde arranques aleatorios en la caja, en ≈40 %.
   - Con DE o `global_local`, en 94–100 %.
4. **Falsos éxitos, en todos los optimizadores locales.** Un resultado peor que el mejor mínimo
   conocido se marca como `valid`:
   - en el 20–70 % de los ajustes desde arranques aleatorios;
   - en hasta el 99 % con SLSQP.
   - HM Fit no comprueba la mejora sobre el arranque, la optimalidad local, las alternativas
     ni el respeto de los límites (CG y BFGS los descartan).
5. **Powell con límites amplios** es el caso más grave en una constante: [−1, 9] da 2/300
   frente a 300/300 en [0, 6]. Ningún otro optimizador tiene ese defecto concreto, pero todos los
   locales comparten la dependencia del arranque.
   - La exploración del perfil (S4) lo resuelve con ≈60–120 evaluaciones.
6. **Defectos nuevos** (pruebas `xfail` estrictas en `tests/test_solver_optimizer_audit.py`):
   - CG y BFGS ignoran los límites;
   - SLSQP se detiene en el arranque con éxito;
   - las tolerancias absolutas de los métodos de gradiente hacen que el resultado dependa de la
     escala de la absorbancia.
7. **Hallazgo arquitectónico preliminar.** Un ajuste local por mínimos cuadrados (TRF sobre el
   vector de residuos VarPro, jacobiano analítico) desde un arranque aleatorio recupera 456 de 480,
   frente a 154–295 de 480 con los optimizadores escalares que usa HM Fit. Refinar con él el
   resultado de Powell da 480 de 480 (§7.2). Antes de adoptarlo hace falta una confirmación propia.
8. **Recomendación** (detallada en la propuesta):
   - un solo resolvedor visible;
   - estrategias en lugar de optimizadores (Auto, Single, Multi-start, Global);
   - Powell corregido, o Nelder–Mead/trust-constr, como optimizador local;
   - DE con semilla como estrategia global;
   - nuevos campos de estado;
   - retirar del menú CG, BFGS, SLSQP y basinhopping.

---

## 1. Condiciones de cálculo (ficha común)

| Elemento | Valor |
|---|---|
| Código auditado | `hmfit_core` en b613159, sin cambios (los hashes de cada campaña están en `provenance`) |
| Entorno | Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, Linux 7.3.8 (CachyOS), AMD Ryzen 9 7950X (32 hilos) |
| BLAS | 1 hilo (`OPENBLAS/OMP/MKL_NUM_THREADS=1`) en cada proceso; campañas con 26–28 procesos |
| Semillas | `SEED_BASE = 7 212 614`; `seed_of(*tags)` = SeedSequence(SEED_BASE, tags). La Fase 5 reutiliza las semillas de la auditoría anterior para comparar |
| Función objetivo | la productiva (`_evaluate_spectro_objective`), invocada por `_run_spectro_single_start` o por `run_spectroscopy` desde XLSX |
| Configuración OLS fija (Fase 4) | `soft_penalty`, `eps_mu = 0`, Δ desactivado, α = 0, modo `legacy`, sin línea base, sin EFA, sin ponderación, sin restricciones de absortividad, Model settings = Free |
| Qué cambia | optimizador, resolvedor NR/LM, caja, arranque, semilla, realización de ruido, modelo y diseño |
| Qué no cambia | opciones de SciPy (las de omisión de HM Fit, salvo en la Fase 8B), datos de cada realización y reglas de clasificación |
| Instrumentación | envoltorios en proceso que registran cada evaluación y el resultado crudo de SciPy y devuelven los valores sin cambio. Se verificó que el resultado sea bit a bit idéntico con y sin ellos |

### Reglas de clasificación (definidas antes de ver resultados)

* **Δχ²** = (SSR − SSR_ref) / σ², con SSR_ref el mejor mínimo conocido. Ese mínimo se toma como el
  menor entre:
  - VarPro TRF independiente con 32 arranques Sobol (16 en las fases de rendimiento y superficies; corrección posterior: el texto original decía 64, el código usó 32 — véase docs/ANALYTICAL_VARPRO_OPTIMIZATION.md §2);
  - todos los optimizadores de la misma realización.
* Clases:
  - `same`: Δχ² ≤ 1e-3·N;
  - `close`: Δχ² ≤ 1;
  - `worse`: el resto.
* Sin ruido, se compara con la verdad: `same` cuando ‖θ − θ*‖∞ ≤ 1e-3 y RMS ≤ 1e-8.
* **Falso éxito**: la clase es `worse` y el estado productivo derivado es `valid`. Ese estado se
  deriva del indicador del optimizador, la validez química y la optimalidad interna.
* **Una constante (Fase 5):**
  - `recovered`: |θ − θ_ref| ≤ 0,01;
  - `local_min`: ‖θ − mínimo local de referencia‖ ≤ 0,01;
  - `returned_start`;
  - `raw_worse_than_start`;
  - `other`.

---

## 2. Fase 1: inventario

La descripción completa está en `docs/OPTIMIZATION_ARCHITECTURE.md`, y la tabla de los 13
optimizadores con sus opciones de SciPy por omisión en `inventory.json`. Puntos clave:

* **Resolvedores**: NR (`nr_conc.NewtonRaphson`) y LM (`lm_conc.LevenbergMarquardt`).
  - Los dos son envoltorios de `speciation_core.solve_point`, con algoritmo
    `log_balance_newton_trust_v1`: Newton en log-concentraciones con región de confianza,
    búsqueda lineal y barridos coordenados.
  - LM añade `lam·diag(H)`, con lam0 = 1e-2, multiplicado por 0,2 tras un paso completo y por 10
    en caso contrario.
  - Solo NR tiene la ruta LAPACK `solve1`, bit a bit idéntica, y la caché de soluciones.
* **Optimizadores**: 13 nombres en la GUI, despachados por `_run_spectro_single_start`, con dos
  copias distintas en los refits de la GUI. Todos minimizan el mismo escalar,
  RMS = sqrt(SSR/N).
  - Locales: powell, nelder-mead, trust-constr, cg, bfgs, l-bfgs-b, tnc, cobyla, slsqp.
  - Globales: differential_evolution, dual_annealing, basinhopping y global_local
    (DE corto + L-BFGS-B).
  - Opciones de SciPy por omisión, no configurables desde la GUI. Las más relevantes:
    - Powell: xtol = ftol = 1e-4;
    - CG/BFGS/L-BFGS-B: gtol = 1e-5, **absoluto**;
    - SLSQP: ftol = 1e-6, **absoluto**;
    - DE: polish = True.
* **Estrategias**:
  - un arranque;
  - Multi-start: la ejecución 0 usa la estimación del usuario; las demás, puntos uniformes en la
    caja finita o x0 ± U(−1, 1), con semillas `None` salvo que se dé un rango;
  - selección del menor RMS.
* **Otros módulos**:
  - cinética, ácido–base y potenciometría usan `least_squares` TRF;
  - RMN usa el mismo despachador, con DE solo en el primer ciclo IRLS.

## 3. Fase 2: equivalencia de la función objetivo

`objective.json`. Comparación pieza a pieza con una implementación independiente (VarPro con
especiación propia):

| Pieza | Diferencia relativa máxima |
|---|---|
| C (NR frente a referencia) | 3e-11 |
| A (absortividades OLS) | 4e-10 |
| Y ajustada | 2e-11 |
| SSR | 1,4e-9 |
| SSR NR frente a LM | 1,3e-9 |

Además:
- RMS = sqrt(SSR/N) exactamente.
- Los puntos visitados por los 13 optimizadores, reevaluados, dan el mismo valor bit a bit.
- Ninguna evaluación cayó fuera de la caja; solo CG y BFGS salen de ella, en la prueba de
  límites.
- El RMS informado coincide con el objetivo en θ (≤5e-13).
- El suelo de ruido numérico del objetivo es ≈1,5e-17 en RMS: las diferencias finitas son
  fiables.

**Prueba de límites.** La verdad, log β = 4, queda fuera de la caja [0, 3,5]:

| Resultado | Optimizadores |
|---|---|
| Límite superior 3,5 (correcto) | TNC, DE, dual annealing, basinhopping, global_local |
| Mínimo local interior 2,125 | Nelder–Mead, trust-constr, L-BFGS-B, COBYLA |
| 2,125 con los límites descartados | CG, BFGS (ver §11) |
| 3,25 | Powell |
| Su arranque, 1,0, con éxito | SLSQP |

**Conclusión**: no hay diferencias de función objetivo que expliquen diferencias de resultado.

## 4. Fase 3: NR frente a LM

**Diseño.**
- 2 160 problemas estratificados en 9 familias: 1:1, 1:2, 2:1, 2:2, HG+HG2+H2G, competencia,
  autoasociación, tres componentes y protonación.
- Regímenes de β débil, moderado, fuerte y mixto.
- Totales de 1e-9 a 1e-1 M, con 1 a 20 puntos por problema.
- Tres unidades (M, mM, µM), en total 6 480 casos.
- Referencia: `speciation_campaign.reference`, a 50 dígitos.
- Controles independientes:
  - un Newton amortiguado propio (`INDEP-newton`), aplicable solo a balances positivos;
  - `scipy.optimize.root(hybr)` como control ingenuo (`ALT-hybrd`).

| Resolvedor | Correctos | Error relativo máx. en especies | Balance máx. | Iteraciones por punto (mediana / p95) | Tiempo por problema (p50) |
|---|---|---|---|---|---|
| NR | 6 480/6 480 | 3,4e-10 | 9,9e-11 | 2,5 / 13,2 | 1,23 ms |
| NR, ruta de referencia | 6 480/6 480 | idéntico bit a bit | — | igual | 1,34 ms |
| LM | 6 480/6 480 | 2,7e-10 | 1,0e-10 | 3,8 / 13,2 | 1,92 ms |
| INDEP-newton | 5 760/5 760 aplicables | 8,4e-13 | 1,7e-14 | — | 0,43 ms |
| ALT-hybrd | 2 989/6 480 | — | hasta 2,0 | — | 1,17 ms |

Comparación directa NR–LM:
- Diferencia NR–LM: 3,6e-10 como máximo. La fracción de especies bit a bit iguales tiene una
  mediana de 0,17.
- Iteraciones: LM necesita más en el 85,5 % de los problemas, las mismas en el 11,7 % y menos en
  el 2,8 %.
- Tiempo LM/NR: mediana 1,53.
- Memoria pico: mediana 9,9 kB con NR frente a 11,8 kB con LM.
- Caché (solo NR): 1,7e-5 s por acierto. Es la contribución de la caché, separada del
  rendimiento intrínseco del algoritmo. Los tiempos de la tabla son en frío y sin caché.
- Unidades: ningún fallo en M, mM ni µM.
- Sensibilidad al arranque: diferencia máxima de 3,4e-10 en 43 056 arranques perturbados.

**Respuesta a la pregunta principal (3.5): C.** Los dos comparten el mismo núcleo y la elección es
redundante.
- No hay base para A, ventajas distintas: ninguna familia, régimen ni unidad favorece a LM.
- B, que uno domine al otro, también se cumple, pero es consecuencia de C.
- D, usar uno como respaldo interno, no tiene evidencia: LM no rescató ningún caso.
- E, elegir la ruta según la estructura, no tiene evidencia de beneficio.

## 5. Fase 5: el problema de Powell con todos los optimizadores

**Datos.**
- 1:1, diseño A de la auditoría anterior, verdad log β = 4.
- Referencia sin ruido:
  - mínimo global 4,0, con RMS 1,3e-13;
  - mínimo local 2,12538, con RMS 4,8e-3.
- Se usaron dos rutas, que se verificaron idénticas: la ruta e2e (XLSX → `run_spectroscopy`) y la
  ruta directa.

### 5.1 Sin ruido: recuperados de 8 arranques (NR)

| Optimizador | [−1,9] | [0,6] | [0,9] | [−1,7] | [2,6] | sin límites |
|---|---|---|---|---|---|---|
| powell | **0** | 8 | 8 | 8 | 8 | 7 |
| nelder-mead | 6 | 4 | 6 | 4 | 6 | 6 |
| trust-constr | 4 | 4 | 6 | 5 | 6 | 4 |
| cg | 4 | 5 | 5 | 3 | 6 | 4 |
| bfgs | 4 | 5 | 5 | 3 | 6 | 4 |
| l-bfgs-b | 4 | 4 | 6 | 3 | 5 | 2 |
| tnc | 5 | 7 | 8 | 5 | 6 | 6 |
| cobyla | 8 | 6 | 7 | 7 | 8 | 8 |
| slsqp | 2 | 4 | 1 | 3 | 6 | 2 |
| differential_evolution | 8 | 8 | 8 | 8 | 8 | ValueError |
| dual_annealing | 8 | 8 | 8 | 8 | 8 | ValueError |
| basinhopping | 7 | 8 | 8 | 7 | 5 | 2 |
| global_local | 8 | 8 | 8 | 8 | 8 | ValueError |

Con LM los resultados son prácticamente iguales: la tabla completa está en `p5_noise_free_runs.csv`.

### 5.2 Con ruido: 300 realizaciones, σ = 2e-4

Recuperado = a ≤ 0,01 de la referencia.

| Optimizador | [−1,9] | [0,6] | Evaluaciones p50, [−1,9] | Comentario |
|---|---|---|---|---|
| powell | **2** | 300 | 48 | [−1,9]: 205 en el mínimo local, 51 devuelven el arranque, 52 con resultado crudo peor que el arranque; 298 marcados `valid` |
| nelder-mead | 211 | 174 | 34 | |
| trust-constr | 170 | 178 | 40 | |
| cg | 146 | 173 | 32 | |
| bfgs | 138 | 174 | 26 | |
| l-bfgs-b | 133 | 180 | 24 | |
| tnc | 215 | 262 | 46 | |
| cobyla | 245 | 236 | 28 | |
| slsqp | 92 | 152 | 2 | 108 devuelven el arranque |
| differential_evolution | 300 | 300 | 171 | 0,42 s |
| dual_annealing | 300 | 300 | 2 031 | 5,0 s |
| basinhopping | 296 | 298 | 2 008 | 4,7 s |
| global_local | 299 | 300 | 108 | 0,27 s |

Notas:
- Las 300 realizaciones tienen un mínimo local interior.
- La referencia coincide en las dos cajas en 300 de 300.
- Desviación estándar de (referencia − verdad): 0,0014.
- **Todos los fallos de los optimizadores locales se marcan `valid`.**

**¿El problema de Powell afecta a otros algoritmos?**
- **El mecanismo, no.** Solo Powell con límites recorre la caja entera en la búsqueda lineal y
  salta al mínimo local. Por eso empeora al *ampliar* la caja (0/8) y es perfecto en [0, 6].
- **La consecuencia, sí.** Todos los locales dependen del arranque: recuperan entre el 44 % y el
  88 % en las cajas amplias, sin aviso. Los globales no tienen el problema.
- Detalle (Fase 9, `figures/p9_profile_trajectories_1d.png`): en [−1, 9] la primera búsqueda lineal de
  Powell evalúa los extremos de la caja y la sección áurea converge al valle de 2,1. Sin límites
  o en [0, 6], el primer paso cae en la cuenca de 4,0.

## 6. Fase 6: modelos químicos M1–M7

**Escenarios.** 18 combinaciones de modelo, diseño y espectros:
- M1: 1:1, con log β = 3 y 4;
- M2: 1:2 positivo, negativo, estadístico y distinto, con espectros superpuestos y correlacionados,
  y diseño pobre;
- M3: 2:1;
- M4: 1:1 + 1:2 + 2:1;
- M5: 2:2, con diseño favorable y pobre;
- M6: competencia, con especie no absorbente, diseño favorable y pobre;
- M7a: cuatro especies;
- M7b: protonación y complejación.

**Diseños.** Los datos se generan con la especiación independiente, que coincide con la referencia
de 50 dígitos a ≤4e-14. La identificabilidad se calcula con el jacobiano VarPro
(`identifiability` en `summary.json`):
- diseños favorables: error estándar predicho ≤ 0,005 log a σ = 2e-4;
- diseños pobres: M2-pos-poor 5–20, M4-poor 1,5–43, M6-poor 300–6 000, M5-poor 0,01–0,3, con
  hasta 21 soluciones de referencia distintas.

### 6.1 Piloto (`models_pilot`)

- 18 escenarios × 3 niveles de ruido (0, 2e-4, 2e-3) × 13 optimizadores × 12 arranques:
  manual, guiado por concentraciones, 5 aleatorios, cerca de los límites inferior y superior,
  lejos por abajo y por arriba, y desfavorable.
- 6 480 ajustes en total, sin errores.
- Fracción `same` + `close` por escenario: `pilot_rates.csv`, figuras `figures/p6_models_pilot_{none,low,moderate}.png`; efecto del arranque en `pilot_start_effect.csv`.

**Efecto del arranque.** Optimizadores locales, escenarios identificables, ruido bajo:

| Arranque | Recuperado |
|---|---|
| manual (químico) | 0,85 |
| guiado por concentraciones | 0,84 |
| aleatorios (5) | 0,38–0,52 |
| desfavorable | 0,49 |
| lejos (bajo/alto) | 0,31 |
| cerca de los límites | 0,22 |

- Global: 3 375 de 6 480 ajustes fueron `worse`.
- De ellos, 2 962 se marcaron `valid` (**falso éxito**).
- Patrón típico de fallo (M4, M7a, M7b): una constante queda en el límite (−1 o 9) o en una meseta
  donde su especie no contribuye. El optimizador declara convergencia (`success = True`) con un
  Δχ² de 5e5 a 2e7.

### 6.2 Confirmación (`models_confirm`)

**Diseño.**
- 8 escenarios principales: M2-neg, M2-stat-corr, M3, M4, M5, M6, M7a y M7b.
- Con ruido bajo:
  - 100 realizaciones por optimizador, cada una con un arranque uniforme independiente en la caja;
  - 30 realizaciones para dual annealing y basinhopping, por su coste.
- Sin ruido: 20 arranques por optimizador local y 10 semillas por optimizador estocástico.
- Total: 9 928 tareas, sin errores.

**Ruido bajo** (σ = 2e-4). Recuperados (`same` + `close`) / n, y falsos éxitos:

| Optimizador | M2-neg | M2-stat-corr | M3 | M4 | M5 | M6 | M7a | M7b |
|---|---|---|---|---|---|---|---|---|
| powell | 71 (28) | 61 (39) | 66 (33) | 44 (56) | 94 (6) | 75 (25) | 29 (71) | 67 (33) |
| nelder-mead | 72 (27) | 61 (39) | 93 (7) | 39 (61) | 96 (4) | 88 (12) | 14 (79) | 27 (66) |
| trust-constr | 92 (8) | 55 (45) | 87 (13) | 77 (23) | 87 (11) | 100 (0) | 60 (39) | 70 (30) |
| l-bfgs-b | 31 (69) | 34 (66) | 37 (63) | 18 (82) | 69 (30) | 58 (42) | 8 (92) | 30 (70) |
| tnc | 27 (65) | 9 (84) | 22 (69) | 0 (83) | 31 (56) | 51 (42) | 0 (83) | 0 (67) |
| cobyla | 64 (16) | 43 (31) | 61 (33) | 27 (41) | 90 (0) | 77 (12) | 1 (61) | 0 (29) |
| slsqp | 7 (93) | 9 (91) | 8 (92) | 1 (99) | 13 (87) | 8 (92) | 0 (100) | 1 (99) |
| differential_evolution | **100** (0) | **100** (0) | **100** (0) | 99 (1) | **100** (0) | **100** (0) | 94 (6) | **100** (0) |
| global_local | 98 (2) | 99 (1) | **100** (0) | 99 (1) | **100** (0) | **100** (0) | 89 (11) | **100** (0) |
| dual_annealing (n = 30) | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| basinhopping (n = 30) | 20 (10) | 20 (10) | 19 (11) | 14 (16) | 29 (1) | 29 (1) | 7 (23) | 18 (12) |

Tiempo mediano por ajuste en segundos, con ruido bajo. Las cifras se tomaron con 27 procesos en
paralelo; los tiempos limpios están en la Fase 8.

| Optimizador | M2-neg | M4 | M7a | M7b |
|---|---|---|---|---|
| powell | 0,77 | 1,18 | 2,50 | 3,58 |
| nelder-mead | 0,60 | 1,08 | 1,83 | 2,63 |
| trust-constr | 0,88 | 2,12 | 3,00 | 4,79 |
| l-bfgs-b | 0,13 | 0,31 | 0,29 | 1,30 |
| differential_evolution | 2,54 | 9,22 | 22,8 | 38,3 |
| global_local | 1,45 | 5,58 | 14,0 | 23,2 |
| dual_annealing | 21,9 | 37,0 | 52,5 | 69,5 |
| basinhopping | 12,2 | 18,5 | 29,9 | 87,3 |

**Sin ruido** (20 arranques; 10 semillas en los estocásticos): mismo orden.
- DE y dual annealing: 10/10 en los 8 escenarios.
- global_local: 10/10 salvo M7a (8/10).
- Locales: 0–20 de 20. Los mejores son trust-constr y Powell.

**Precisión.** Error que introduce el optimizador: desviación absoluta respecto del mejor mínimo
conocido, solo en los ajustes recuperados.

| Optimizadores | Mediana | p95 |
|---|---|---|
| trust-constr, Powell, L-BFGS-B, dual annealing, basinhopping | ≤ 1e-5 log | ≤ 1,6e-4 |
| Nelder–Mead, DE, global_local | ≤ 1,1e-4 | ≤ 9e-4 |
| COBYLA, TNC, SLSQP | hasta 6,7e-4 | hasta 3,8e-3 (COBYLA en M7a) |

- El error estándar estadístico predicho es ≈1e-3 log.
- En los métodos de la última fila, la tolerancia por omisión introduce, pues, un sesgo
  comparable a la incertidumbre estadística.
- En los demás es despreciable: menos de una décima parte de esa incertidumbre (`precision.csv`).
- La diferencia práctica entre optimizadores no es la precisión, sino la **probabilidad de
  llegar** al mínimo correcto.

**Conclusiones de la Fase 6** (evidencia suficiente: ≥100 realizaciones e intervalos de Clopper–Pearson del
95 % en `confirm_rates.csv`):
1. Ningún optimizador local es fiable desde un arranque arbitrario en modelos con ≥2 constantes.
2. trust-constr es el local más robusto, seguido de Powell y Nelder–Mead, que son parecidos.
3. L-BFGS-B, TNC, COBYLA (≥4 constantes) y SLSQP son claramente inferiores.
4. DE y global_local son los únicos que recuperan el mínimo en ≥94 % sin depender del arranque.
5. Dual annealing también lo hace, pero cuesta ≈5–10 veces más que DE.
6. Basinhopping no es fiable (23–97 %) y es el más caro.

## 7. Fase 7: estrategias S0–S6 y Auto

Implementación de las estrategias: `validation/solver_optimizer_audit.py`, funciones `strat_*`,
`profile_scan`, `de_then_local`, `local_optimality_check` y `auto_prototype`. Todas usan la
**función objetivo productiva** y cuentan sus evaluaciones con un presupuesto común (`Budget`).

**Diseño.**
- 1 constante, log β = 4 (el caso de Powell):
  - 300 realizaciones con ruido en cada caja, [−1, 9] y [0, 6];
  - 8 arranques sin ruido por caja.
- 1 constante, log β = 3: 100 realizaciones en [−1, 9].
- Varias constantes: 8 escenarios × 2 niveles de ruido (2e-4 y 2e-3) × 30 realizaciones.
  - Cada realización tiene su propio arranque aleatorio para S0, el mismo para todas las
    estrategias.
  - Cada una tiene además una referencia VarPro independiente.
- Éxito:
  - 1 constante: |θ − θ_ref| ≤ 0,01 (1e-4 sin ruido);
  - varias constantes: Δχ² < 1 con σ² estimada.
- Archivo: `strategies.csv`, hoja *Search strategies*.

### 7.1 Una constante libre: log β = 4

Recuperados por estrategia y caja, con la mediana de evaluaciones.

| Estrategia | [−1,9] con ruido (300) | [0,6] con ruido (300) | [−1,9] sin ruido (8) | evals [−1,9] |
|---|---|---|---|---|
| S0 Powell (un arranque) | **2** | 300 | 0 | 47 |
| S0 Nelder–Mead | 211 | 174 | 6 | 34 |
| S0 L-BFGS-B | 139 | 178 | 4 | 24 |
| S1 aleatorio ×10 + Powell | **14** | 300 | 0 | 423 |
| S2 Sobol ×10 + Powell | **14** | 300 | 0 | 421 |
| S2 Sobol ×10 + Nelder–Mead | 300 | 300 | 8 | 344 |
| S2 Sobol ×10 + L-BFGS-B | 300 | 300 | 8 | 208 |
| S3 guiado, un arranque + Powell | **0** | 300 | 0 | 26 |
| S4 perfil, paso 0,50 | 300 | 300 | 8 | 49 |
| S4 perfil, paso 0,25 | 300 | 300 | 8 | 68 |
| S4 perfil, paso 0,10 | 300 | 300 | 8 | 125 |
| S4 perfil, paso 0,05 | 300 | 300 | 8 | 225 |
| S4 adaptativo 0,5→0,05 | 300 | 300 | 8 | 89 |
| S5 DE + Powell / NM / L-BFGS-B | 300 | 300 | 8 | 106–124 |
| S6 Powell → NM / L-BFGS-B / TRF | 95 | 300 | 3 | 49–71 |
| AUTO (prototipo) | 300 | 300 | 8 | 186 |

Lectura:
* **Multi-start con Powell no repara el defecto de Powell con límites**: 14 de 300 con 10
  arranques. La primera búsqueda lineal recorre toda la caja *sea cual sea el arranque*; por eso
  el arranque guiado también falla (0 de 300).
  - El defecto es del algoritmo, no del arranque.
  - Multi-start solo ayuda con un optimizador local sano: Nelder–Mead o L-BFGS-B, con 300 de 300.
* **La exploración del perfil (S4) resuelve todos los casos** con cualquier paso entre 0,05 y 0,5.
  - El paso 0,5 basta: 49 evaluaciones, es decir, ≈1× un ajuste de Powell.
  - Pasos más finos solo suman coste, porque el refinamiento local hace el resto.
  - **Respuesta a la pregunta 15: sí, significativamente**, de 2 a 300 de 300 al coste de un ajuste.
* S6, la validación cruzada que encadena dos locales, no basta cuando el primero termina en un
  mínimo local verdadero (2,125): el segundo se queda en él (95 de 300).
* Con log β = 3 en [−1, 9] no hay mínimo falso: Powell y Nelder–Mead aciertan en 100 de 100.
  - L-BFGS-B cumple el criterio estricto de RMS (≤ mejor·(1 + 1e-6)) solo en 13 de 100, y
    DE + L-BFGS-B en 14 de 100.
  - Es una parada prematura por tolerancia: está en la cuenca correcta pero sin terminar.

### 7.2 Varias constantes

Éxitos sobre 30 por escenario, ruido bajo (σ = 2e-4). El ruido moderado da el mismo patrón
(`strategies.csv`).

| Estrategia | M2-neg | M2-stat-corr | M3 | M4 | M5 | M6 | M7a | M7b | evals (M4 / M7b) |
|---|---|---|---|---|---|---|---|---|---|
| S0 Powell | 20 | 21 | 17 | 15 | 30 | 21 | 6 | 19 | 254 / 694 |
| S0 Nelder–Mead | 25 | 20 | 28 | 9 | 29 | 26 | 5 | 8 | 196 / 416 |
| S0 L-BFGS-B | 14 | 11 | 9 | 4 | 20 | 17 | 1 | 5 | 68 / 192 |
| S2 Sobol ×10 + Powell | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 2 592 / 6 374 |
| S2 Sobol ×10 + L-BFGS-B | 28 | 30 | 30 | 30 | 30 | 30 | 15 | 30 | 706 / 2 205 |
| S2 Sobol ×10 + NM | 30 | 30 | 30 | 30 | 30 | 30 | 25 | 30 | 2 259 / 3 967 |
| **S3 guiado, un arranque + Powell** | **30** | **30** | **30** | **30** | **30** | **30** | **30** | **30** | **385 / 641** |
| S3 guiado ×5 + Powell | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 1 856 / 3 536 |
| S5 DE + Powell | 29 | 30 | 30 | 29 | 30 | 30 | 28 | 20 | 1 261 / 3 197 |
| S6 Powell → Nelder–Mead | 30 | 30 | 30 | 27 | 30 | 30 | 22 | 27 | 421 / 830 |
| **S6 Powell → TRF (VarPro)** | **30** | **30** | **30** | **30** | **30** | **30** | **30** | **30** | **260 / 699** |
| AUTO (prototipo) | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 2 658 / 7 294 |

Lectura:
* **El arranque guiado por concentraciones**, log β ≈ (p + q − 1)·(−log10 C_ref), recuperó el
  mínimo en 480 de 480 ajustes con varias constantes, con un solo ajuste local.
  - No es trivial: ese arranque está a 1–3,5 unidades log de la verdad (por ejemplo, M7b: 3,2,
    6,5, 3,1, 6,2 frente a 6, 10, 4,5, 9,5).
  - Funciona porque empieza en la región donde todas las especies contribuyen, lejos de las
    mesetas y de los límites.
  - **Respuesta a la pregunta 14: sí**, en problemas con varias constantes.
  - Falla con una constante en la caja amplia, pero solo por el defecto de Powell.
* **Validación cruzada (S6).** La mayoría de los "fallos" locales con varias constantes no son
  mínimos locales verdaderos, sino paradas en mesetas o límites: un refinamiento por mínimos
  cuadrados (TRF sobre el vector de residuos) desde el punto de Powell recupera 480 de 480.
* **Sondeo adicional** (`trf_probe.json`, `validation/solver_optimizer_audit_trf_probe.py`): TRF
  sobre el vector de residuos VarPro **con un solo arranque**, el mismo arranque aleatorio de S0.
  Éxitos sobre 60 (30 con ruido bajo + 30 con ruido moderado):

  | Escenario | Powell | Nelder–Mead | L-BFGS-B | TRF, jacobiano analítico | TRF, jacobiano por diferencias | evals TRF-dif. |
  |---|---|---|---|---|---|---|
  | M2-neg | 37 | 49 | 25 | 60 | 54 | 25 |
  | M2-stat-corr | 42 | 40 | 20 | 54 | 42 | 28 |
  | M3 | 34 | 56 | 18 | 56 | 44 | 24 |
  | M4 | 30 | 18 | 8 | 50 | 45 | 42 |
  | M5 | 59 | 58 | 41 | 58 | 54 | 22 |
  | M6 | 43 | 52 | 31 | 60 | 60 | 27 |
  | M7a | 12 | 7 | 2 | 58 | 27 | 116 |
  | M7b | 38 | 13 | 9 | 60 | 55 | 64 |

  - Aprovechar la estructura de mínimos cuadrados con el jacobiano VarPro analítico
    (Golub–Pereyra) es el **mejor optimizador local** medido: 456 de 480, con 25–120
    evaluaciones.
  - Con jacobiano por diferencias finitas mejora menos (381 de 480).
  - Hoy HM Fit minimiza un escalar (RMS) y no usa esta estructura en espectroscopía ni en RMN.
    Cinética, ácido–base y potenciometría sí la usan, con `least_squares`.
  - Es una **recomendación con evidencia preliminar**: un solo diseño de prueba (30 + 30
    realizaciones por escenario). Antes de adoptarla hay que hacer una campaña confirmatoria
    propia, que incluya RMN, ponderaciones y regularización.
* **AUTO** (prototipo: un arranque, comprobación de optimalidad, Sobol 2p+2 o perfil) acertó 300
  de 300 en una constante y 480 de 480 con varias.
  - Mejoró el resultado del arranque único en 10 a 25 de 30 realizaciones por escenario y nunca
    encontró alternativas comparables. Coherente con §9: no las hay en diseños identificables.
  - Su coste, 4–10 veces el de S0, es **mayor de lo necesario**. S3 (arranque guiado) más un
    refinamiento TRF consigue lo mismo con 1–2 ajustes locales.
  - El diseño recomendado de Auto (propuesta, §5) es por eso más barato que el prototipo:
    arranque guiado → ajuste local → refinamiento por mínimos cuadrados → comprobación de
    optimalidad → exploración (perfil o Sobol) solo con 1 parámetro o si hay indicios.


## 8. Fase 8: rendimiento

`performance.json`, hojas *Performance* y *Performance per eval*. Se ejecutó **en solitario**:
un proceso, BLAS de 1 hilo y la máquina sin otra carga. Ficha de condiciones:
- se mantienen fijos los datos (realización 0, ruido bajo), los arranques (manual, guiado y
  aleatorio) y la caja;
- cambian el optimizador y sus opciones;
- motivo: separar el algoritmo de sus tolerancias por omisión.

**8.0 Coste de una evaluación** (ms; NR frente a LM):

| Escenario (puntos) | Especiación NR | Especiación LM | Problema lineal interno | Acierto de caché NR |
|---|---|---|---|---|
| M1-lb3 (10) | 0,76 | 1,17 | 0,15 | 0,004 |
| M2-neg (28) | 1,97 | 3,49 | 0,20 | 0,004 |
| M4 (28) | 1,98 | 3,44 | 0,24 | 0,004 |
| M7a (28) | 1,97 | 3,43 | 0,28 | 0,004 |

- La especiación es el 85–88 % del coste de cada evaluación.
- Con LM, cada evaluación cuesta 1,5–1,75 veces más.
- La caché, que solo usa el bootstrap, reduce el coste unas 500 veces cuando acierta. Los tiempos
  de las demás fases son en frío y sin caché.

**8A. Experiencia real del usuario** (opciones por omisión). Ver §6.2 y §7: allí están las
evaluaciones y los tiempos medianos por escenario.

**8B. Condiciones equivalentes.** Mismos tres arranques; tres configuraciones: por omisión,
tolerancias estrictas (`TIGHT`) y presupuesto fijo. Se mide si cada ajuste alcanzó una brecha
relativa de objetivo ≤1e-6 respecto de la referencia, en ajustes logrados sobre 3.

| Optimizador | M2-neg por omisión | M2-neg estricto | M4 por omisión | M4 estricto | M7a por omisión | M7a estricto | evals M4 (omisión / estricto) |
|---|---|---|---|---|---|---|---|
| powell | 2 | 3 | 0 | 3 | 1 | 2 | 386 / 948 |
| nelder-mead | 0 | 2 | 0 | 3 | 0 | 2 | 161 / 319 |
| trust-constr | 3 | 3 | 3 | 3 | 2 | 3 | 352 / 404 |
| l-bfgs-b | 2 | 3 | 1 | 2 | 0 | 2 | 96 / 212 |
| tnc | 0 | 2 | 0 | 0 | 0 | 0 | 352 / 404 |
| cobyla | 0 | 3 | 0 | 2 | 0 | 2 | 183 / 257 |
| slsqp | 0 | 2 | 0 | 2 | 0 | 2 | 133 / 155 |
| cg | 1 | 3 | 1 | 2 | 0 | 2 | 260 / 433 |
| bfgs | 2 | 2 | 2 | 2 | 0 | 1 | 152 / 324 |

Lectura:
* Gran parte de la diferencia "entre optimizadores" con las opciones por omisión es diferencia
  **de tolerancias**. Con tolerancias estrictas casi todos alcanzan el mínimo desde arranques
  plausibles, al coste de 1,2–3,5 veces más evaluaciones.
* trust-constr es el único que alcanza la precisión de referencia con sus tolerancias por omisión
  (8 de 9).
* TNC no la alcanza ni con tolerancias estrictas.
* **No se recomienda eliminar ningún algoritmo por su tiempo medio.** La clasificación de la
  Fase 12 se basa en la robustez y en los defectos, no en la velocidad.
* Frontera de Pareto (coste frente a fiabilidad, `figures/p7_strategies_pareto.png`):
  - en una constante, S4 con paso 0,5 y S0 Powell en caja razonable;
  - con varias, S3 guiado, S6 Powell → TRF, Sobol ×10 + L-BFGS-B y DE.
  - El resto queda dominado.


## 9. Fase 9: superficies, perfiles frente a cortes y agrupación de mínimos

`surfaces.json`, `minima_clusters.csv` y `figures/p9_surfaces_2d.png`, `figures/p9_slices_vs_profiles.png`.

* **1 constante** (Powell): perfil completo de RMS en [−1, 9] (`figures/p9_profile_trajectories_1d.png`).
  - Hay dos mínimos: 2,125, con RMS 4,8e-3, y 4,0, el global.
  - Los dos están separados por una barrera en ≈2,9.
  - Por encima de ≈7 hay una meseta: el complejo está saturado y el RMS es casi constante.
  - Ahí los gradientes por diferencias son casi nulos, lo que explica las paradas de L-BFGS-B y
    SLSQP con éxito.
* **2 constantes** (M2-neg, M2-stat-corr, M2-pos-poor, M5-poor, M6-poor): superficies en malla 81×81.
  - En los diseños favorables hay un valle elongado y un solo mínimo.
  - En los diseños pobres hay valles planos y largos (M6-poor: Δχ² < 1 a lo largo de varias
    unidades log) y mínimos múltiples equivalentes.
  - Ningún optimizador "arregla" esto: es falta de información (identificabilidad).
* **≥3 constantes** (M4, M7a): **perfiles frente a cortes**. Un corte, que fija las demás
  constantes en el óptimo, sobrestima la curvatura cuando hay correlación.
  - En M4, con correlación log β11–log β12 de 0,82, el corte a +0,8 log da F/F0 = 8 742, frente a
    687 del perfil: un factor de 13.
  - Los cortes subestiman la incertidumbre. Los perfiles son los que deben usarse.
* **Agrupación** (`minima_clusters.csv`). Para cada realización se agrupan los puntos finales de
  todos los optimizadores (‖Δθ‖∞ ≤ 0,05).
  - Confirmatoria, 8 escenarios favorables × 100 realizaciones:
    - **ninguna** de las 800 realizaciones tiene una segunda agrupación con Δχ² < 4;
    - hay 2,6–6,7 agrupaciones por realización y casi todas las demás tienen Δχ² > 1e3: son
      mesetas y límites, no mínimos alternativos.
  - Piloto, diseños pobres (M2-pos-poor, M4-poor, M5-poor, M6-poor): sí aparecen agrupaciones
    alternativas con Δχ² < 4. Eso significa *no identificable*, no *mal optimizado*.

## 10. Fase 10: diagnóstico de los falsos éxitos

Causas observadas, por frecuencia:

1. **Arranque en otra cuenca o en una meseta**: es la causa dominante en todos los locales.
   - `success = True` es correcto desde el punto de vista del optimizador: es un mínimo local o un
     punto estacionario en una meseta.
   - El estado `valid` es engañoso: HM Fit no distingue un mínimo local de uno global, ni ofrece
     una forma barata de sospecharlo.
2. **Parada por tolerancia absoluta** (SLSQP con ftol = 1e-6; CG, BFGS y L-BFGS-B con
   gtol = 1e-5 sobre un RMS de ≈1e-3 a 1e-4).
   - El optimizador se detiene en el arranque o tras 2–3 evaluaciones.
   - En la Fase 8 (`scaling.json`), multiplicar la absorbancia por 1e-3 o 1e3 cambia la constante
     final hasta 8,9 log con L-BFGS-B, 12,9 con SLSQP y 7,4 con trust-constr.
   - Powell, Nelder–Mead y DE son invariantes (≤4e-4).
3. **Powell con límites**: búsqueda lineal sobre todo el segmento factible (§5).
4. **Selección de lo mejor evaluado**: HM Fit devuelve el mejor punto evaluado.
   - En 52 de 300 casos de Powell en [−1, 9], ese punto era el arranque, porque el resultado del
     optimizador era peor. Se informa el arranque como resultado `valid`, sin aviso.
   - Al revés, en CG sin ruido el resultado crudo era x0 con `success = False`, pero el mejor
     evaluado era 4,0. HM Fit acierta mientras el optimizador declara fallo.
5. **Límites ignorados** (CG, BFGS): resultado fuera de [Min, Max] sin aviso visible.

**Campos de estado propuestos.** Están definidos en la propuesta, §4:
- `optimizer_success`, `speciation_valid` y `uncertainty_status` (existentes);
- `objective_improved`, `returned_start` e `inside_user_bounds` (nuevos);
- `local_optimality_verified`, `alternative_solution_found`, `search_strategy`,
  `global_search_performed` e `identifiability_status` (nuevos).

Qué detectaría cada campo, sobre los datos de esta campaña:
- `returned_start` e `inside_user_bounds` detectan **por definición** todos los casos de su tipo:
  - Powell y SLSQP devuelven el arranque en 51 y 108 de los 300 casos de [−1, 9];
  - CG y BFGS dan resultados fuera de la caja en la prueba de límites.
  - Son comprobaciones baratas y deterministas.
- `local_optimality_verified` (pulido Nelder–Mead) detectó la mejora en el 100 % de los fallos de
  RMN (§11). Es un criterio necesario, no suficiente.
- Un mínimo local verdadero (2,125 en el caso de Powell) solo se detecta con una búsqueda: perfil,
  Multi-start o global. Por eso `alternative_solution_found` y `global_search_performed` van
  ligados a la estrategia.

## 11. Fase 11: otros módulos

`modules.jsonl`; comparaciones en la hoja *False convergence*.

| Módulo | Optimización | Prueba | Resultado |
|---|---|---|---|
| RMN (`process_nmr_data`, pesos unidad) | mismo despachador de 13 optimizadores; DE solo en el primer ciclo IRLS; Nelder–Mead de diagnóstico | 1:1, log β = 4, dos señales, cajas [−1,9] y [0,6]: 8 arranques sin ruido, 50 realizaciones con ruido | **El mínimo falso de 2,13 no existe en RMN**, porque la observable (desplazamiento promedio) da otra superficie. Powell: 8/8 y 50/50 en ambas cajas. Fallan CG, BFGS, SLSQP (devuelve el arranque en 4 de 8) y L-BFGS-B en [−1,9] (38/50, con 10 `valid` falsos). **La comprobación Nelder–Mead de RMN detectó la mejora en todos esos fallos**: es el modelo a seguir |
| Ácido–base (pKa, `ph_experiment`) | `least_squares` TRF (xtol = ftol = gtol = 1e-10) | configuraciones `ph_nmr_2pka`, `ph_nmr_close` y `ph_pot_2pka`, 40 arranques cada una | 35/40, 40/40 y 36/40 en el mejor SSR; **9 ajustes peores declarados exitosos** desde arranques lejanos. Sin Multi-start ni comprobación |
| Cinética A→B→C (`kin_consec`) | `least_squares` TRF + Multi-start opcional | 80 arranques | 80/80 en el mejor SSR. **Etiquetas k1/k2 intercambiadas en 41 de 80**, con SSR idéntico (exceso relativo ≤ 3,9e-9): es la simetría conocida del modelo. Hay que informarla como "solución alternativa equivalente", no como fallo del optimizador |
| Potenciometría | `least_squares` TRF; pH con `brentq` | cubierta por `ph_pot_2pka` | como ácido–base |

**Generalización.** El falso éxito (mínimo peor marcado como válido) aparece en todos los módulos
que usan un solo arranque sin comprobación. El remedio es transversal: campos de estado,
comprobación de optimalidad y, cuando corresponda, exploración. La comprobación Nelder–Mead que ya
tiene RMN funciona y se puede reutilizar.


## 12. Fase 12: clasificación

La tabla de decisiones completa está en `docs/OPTIMIZATION_SIMPLIFICATION_PROPOSAL.md` §3 y en la
hoja *Recommendations*. Resumen:

| Categoría | Algoritmos |
|---|---|
| A, Recommended | NR, el núcleo log-Newton; Powell, **condicionado a corregir la búsqueda con límites**; DE con refinamiento local (= global_local) como estrategia Global; exploración del perfil y arranque guiado por concentraciones dentro de Auto |
| B, Advanced | Nelder–Mead, trust-constr, L-BFGS-B; Multi-start con Sobol |
| C, Internal | Amortiguamiento LM dentro del núcleo; Nelder–Mead como comprobación de optimalidad; TRF de referencia como validación cruzada (S6) |
| D, Redundant | LM como opción visible; TNC (dominado por trust-constr y L-BFGS-B); COBYLA (dominado por Nelder–Mead y Powell); dual annealing (igual de fiable que DE, ×5–10 de coste, ignora el arranque) |
| E, Deprecated candidate | CG y BFGS (ignoran los límites); SLSQP (se detiene en el arranque); basinhopping (menos fiable que DE y el más caro) |

Evidencia insuficiente para **eliminar el código** de cualquiera de ellos. La recomendación se
limita a la visibilidad. Se mantiene la compatibilidad: los proyectos antiguos siguen ejecutando el
optimizador guardado.

## 13. Fases 13–14: modo Auto e interfaz

Están descritos en la propuesta, §§5–6. El prototipo `auto_prototype` y sus resultados están en §7.

## 14. Respuestas a las 25 preguntas

Cada respuesta indica su evidencia y su grado de certeza.

**1. ¿NR y LM son realmente diferentes en la implementación actual?**
No en lo esencial. Los dos llaman a `speciation_core.newton_log`, con el mismo arranque, la misma
región de confianza, las mismas búsquedas lineales y barridos y el mismo criterio de convergencia.
LM solo añade el término `lam·diag(H)`, y además no usa la ruta rápida ni la caché. Sus soluciones
difieren ≤3,6e-10 (§4).

**2. ¿En qué circunstancias uno supera al otro?**
- NR es más rápido en el 85,5 % de los problemas (mediana LM/NR = 1,53), en todas las familias y
  unidades.
- LM nunca resolvió un caso que NR no resolviera. Los dos acertaron 6 480 de 6 480.
- No se encontró ninguna circunstancia en la que LM sea mejor.

**3. ¿Debemos conservar ambos como opciones visibles?**
No. Se recomienda un único resolvedor visible (o ninguno) y que los proyectos que guardaron "LM"
se sigan leyendo y ejecutando sin cambios de resultado.

**4. ¿Existe algún motivo para que el investigador necesite elegir el resolvedor de
concentraciones?**
No se encontró ninguno en 6 480 problemas, con 9 familias, 4 regímenes, 3 unidades y 43 056
arranques perturbados. Respuesta C de la Fase 3.5.

**5. ¿Qué optimizadores producen resultados equivalentes?**
- Cuando llegan al mismo mínimo, todos son equivalentes dentro de la incertidumbre estadística.
  La desviación respecto del mejor mínimo es ≤1e-5 log en Powell, trust-constr y L-BFGS-B y
  ≤1e-4 en Nelder–Mead y DE, frente a un error estándar de ≈1e-3.
- COBYLA, TNC y SLSQP introducen hasta 4e-3 por sus tolerancias.
- Por fiabilidad forman tres grupos:
  - DE ≈ global_local ≈ dual annealing (94–100 %);
  - trust-constr ≳ Powell ≈ Nelder–Mead (40–100 %, según el escenario);
  - L-BFGS-B, TNC, COBYLA y SLSQP (0–90 %).

**6. ¿Qué optimizador es más rápido en cada tipo de problema?**
- En evaluaciones por ajuste: SLSQP y L-BFGS-B. Pero son rápidos porque se detienen pronto.
- Entre los fiables:
  - con 1 constante, Powell en una caja razonable (≈30 evaluaciones) o el perfil con paso 0,5
    (≈50) en una caja amplia;
  - con 2–4 constantes, el arranque guiado + Powell (140–640) o TRF (25–120 evaluaciones, sondeo
    preliminar);
  - como global, global_local, que cuesta ≈60 % de DE.
- Tiempos limpios en §8.

**7. ¿Qué optimizador es más robusto?**
- DE (con refinamiento local) y global_local, con independencia del arranque.
- Entre los locales: trust-constr y, en el sondeo, TRF sobre el vector de residuos.

**8. ¿Qué optimizadores presentan falsos éxitos?**
- Todos los locales, desde arranques arbitrarios.
- SLSQP en el 87–100 % de los casos de la confirmatoria.
- L-BFGS-B en el 30–92 %.
- Powell y Nelder–Mead en el 4–79 %.
- Basinhopping en hasta el 77 %.
- DE y global_local en 0–11 % (M7a).
- El estado `valid` no lo detecta (§10).

**9. ¿El problema de Powell también afecta a otros algoritmos?**
- El mecanismo (búsqueda lineal sobre toda la caja) es exclusivo de Powell con límites.
- La consecuencia (mínimo incorrecto marcado como válido) afecta a todos los locales.
- No afecta a RMN en el caso 1:1, porque allí la superficie no tiene ese mínimo.

**10. ¿Qué tanto influye la elección del optimizador frente a la estrategia de búsqueda?**
La estrategia de búsqueda pesa más.
- Con varias constantes, cambiar de optimizador local mueve la tasa de éxito unos ±30 puntos
  (p. ej., M4: Powell 44 %, trust-constr 77 %, L-BFGS-B 18 %).
- Cambiar de estrategia la lleva de 20–70 % a 100 %: arranque guiado, Sobol×10 o refinamiento
  TRF.
- La excepción es un optimizador defectuoso: Powell con límites no se arregla con Multi-start
  (14 de 300).

**11. ¿Cuándo es suficiente un único arranque?**
- Cuando el arranque es químicamente plausible (el manual o el guiado por concentraciones) **y**
  el optimizador local es sano.
  - Con varias constantes, el arranque guiado + Powell acertó en 480 de 480 casos.
  - Con una constante, basta Powell en una caja razonable.
- Nunca basta desde un arranque arbitrario o cercano a los límites: 22–52 % de éxito.

**12. ¿Cuándo se justifica Multi-start?**
- Cuando no hay un arranque plausible.
- Cuando la comprobación de optimalidad encuentra mejora o el resultado está en un límite o
  meseta.
- Para buscar soluciones alternativas en diseños poco informativos.
- Conviene usar Sobol (reproducible) y no arranques uniformes sin semilla.
- Con 10 arranques recupera casi el 100 % en modelos de 2 a 4 constantes, con 5–10 veces el coste.

**13. ¿Cuándo se justifica un optimizador global?**
- Cuando la caja es finita y amplia y no hay un arranque plausible.
- Cuando hay ≥4 constantes y el ajuste local da resultados en límites o mesetas.
- Como verificación final de un resultado importante.
- DE con semilla fija cuesta 5–50 veces un ajuste local.

**14. ¿La inicialización guiada por concentraciones ofrece ventajas?**
- Sí, con varias constantes. Recupera el ≈85 % en el piloto, igual que un arranque manual de
  químico, frente al ≈40 % de los aleatorios.
- En la Fase 7 acertó en 480 de 480 casos con un solo ajuste.
- Es una heurística de escala, no termodinámica. Debe ofrecerse como sugerencia, nunca como
  restricción.

**15. ¿La exploración del perfil mejora significativamente los problemas con una constante
libre?**
- Sí. Pasa de 2 a 300 de 300 en el caso de Powell y de 0 a 8 de 8 sin ruido.
- Cuesta ≈50 evaluaciones con paso 0,5, aproximadamente lo mismo que un ajuste de Powell.
- El paso fino no aporta nada.

**16. ¿Qué ventajas proporciona la validación cruzada entre optimizadores?**
- Detecta y corrige las paradas en mesetas y límites con el coste de un ajuste local. Encadenar
  Powell y TRF pasó de 20–70 % a 480 de 480.
- No detecta un mínimo local verdadero en el que caigan los dos optimizadores: con una constante
  se quedó en 95 de 300.
- Por eso debe complementar a la exploración, no sustituirla.

**17. ¿Qué algoritmos debemos conservar?**
- El núcleo de especiación log-Newton (NR).
- Powell, tras corregirlo.
- Nelder–Mead.
- trust-constr.
- L-BFGS-B, como refinamiento.
- DE (o global_local).
- Las nuevas estrategias: perfil, arranque guiado y Sobol.
- TRF sobre el vector de residuos es candidato, pendiente de confirmación.

**18. ¿Qué algoritmos debemos ocultar bajo opciones avanzadas?**
Nelder–Mead, trust-constr, L-BFGS-B, y la elección de arranques, semilla y tolerancias.

**19. ¿Qué algoritmos podemos utilizar únicamente como respaldo interno?**
- El amortiguamiento LM (ya es interno al núcleo).
- Nelder–Mead como comprobación de optimalidad (como en RMN).
- El refinamiento por mínimos cuadrados (TRF) como validación cruzada.
- L-BFGS-B como pulido dentro de DE.

**20. ¿Qué algoritmos son candidatos a eliminación?**
- Del menú: CG y BFGS (ignoran los límites), SLSQP (se detiene en el arranque) y basinhopping
  (menos fiable que DE y el más caro).
- Redundantes, que conviene ocultar: TNC, COBYLA, dual annealing y LM como opción visible.
- Hay **evidencia insuficiente para borrar su código**. Debe conservarse para los proyectos
  antiguos.

**21. ¿Cuál sería la configuración predeterminada más sencilla, robusta y científicamente
defendible?**
- *Auto*, con estos pasos:
  - el resolvedor log-Newton;
  - el arranque del usuario, o el guiado si falta;
  - un ajuste local con Powell corregido (o TRF, si se confirma);
  - un refinamiento y una comprobación de optimalidad;
  - una exploración barata: perfil si hay 1 constante, Sobol 2p+2 si hay más;
  - informar de todo lo anterior.
- Mientras no se implemente: Powell con caja razonable y arranque plausible, confirmado con
  global_local con semilla (guía práctica).

**22. ¿Cómo debería funcionar un modo Auto?**
Ver la propuesta, §5. Es una secuencia determinista, con semillas registradas y coste acotado. Nunca
toca el modelo, los fijos, los límites ni el procesamiento. Informa de la estrategia, del coste y de
las alternativas encontradas.
- El prototipo acertó en el 100 % de los casos de esta campaña, pero cuesta 4–10 veces un ajuste
  simple.
- Un diseño más barato es suficiente según §7: arranque guiado + refinamiento por mínimos
  cuadrados + exploración condicional.

**23. ¿Qué información debe recibir el investigador para conocer la fiabilidad del resultado?**
- Los campos de la propuesta, §4:
  - si el objetivo mejoró respecto del arranque;
  - si el resultado es el arranque;
  - si está dentro de los límites;
  - si se verificó la optimalidad local;
  - si existen soluciones alternativas y con qué Δχ²;
  - qué estrategia se usó y si hubo búsqueda global;
  - la identificabilidad: errores estándar y correlaciones;
  - la incertidumbre.
- Además, mensajes concretos, en vez de un único `valid`.

**24. ¿Qué modificaciones concretas al código están justificadas?**
- Con evidencia suficiente:
  - **(a)** campos de estado nuevos y la comprobación de optimalidad. No cambian ningún número.
  - **(b)** rechazar o marcar los resultados fuera de los límites (CG, BFGS) y los que devuelven
    el arranque (SLSQP, Powell).
  - **(c)** corregir Powell con límites.
  - **(d)** semillas por omisión registradas.
  - **(e)** perfil para 1 constante.
  - **(f)** arranque guiado y Multi-start Sobol.
  - **(g)** retirar opciones del menú (la lista de la pregunta 20).
  - **(h)** unificar el refit de la GUI con el despachador principal.
- Con evidencia preliminar, que necesita confirmación:
  - **(i)** optimizador local de mínimos cuadrados (TRF) sobre el vector de residuos VarPro;
  - **(j)** modo Auto como valor predeterminado.

**25. ¿En qué orden deben implementarse esas modificaciones?**
1. (a) y (b), solo información, sin cambiar resultados.
2. (c) y (d), que cambian resultados en casos defectuosos y necesitan una decisión sobre las
   referencias.
3. (g) y (h), en la GUI, con compatibilidad.
4. (e) y (f), estrategias.
5. Campaña confirmatoria de (i).
6. (j), Auto como opción y luego como valor predeterminado, tras su propia confirmación.

El orden coincide con la propuesta, §7.


## 15. Reproducción

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m validation.solver_optimizer_audit inventory objective           # Fases 1-2 (segundos)
python -m validation.solver_optimizer_audit speciation  --workers 28      # Fase 3   (≈25 min)
python -m validation.solver_optimizer_audit powell1d    --workers 28      # Fase 5   (≈20 min)
python -m validation.solver_optimizer_audit models_pilot   --workers 26   # Fase 6   (≈1 h)
python -m validation.solver_optimizer_audit models_confirm --workers 27   # Fase 6   (≈35 min)
python -m validation.solver_optimizer_audit strategies  --workers 27      # Fase 7
python -m validation.solver_optimizer_audit modules     --workers 27      # Fase 11
python -m validation.solver_optimizer_audit surfaces scaling              # Fases 9-10
python -m validation.solver_optimizer_audit performance                   # Fase 8 (en solitario)
python -m validation.solver_optimizer_audit_trf_probe 28                  # Fase 7, sondeo TRF (≈1 min)
python -m validation.solver_optimizer_audit_report                        # summary.json / summary.xlsx / figuras
pytest tests/test_solver_optimizer_audit.py
```

Las campañas se pueden reanudar: cada tarea se escribe en `raw/<fase>.jsonl` al terminar y se omite
al relanzar. Los JSONL versionados están comprimidos (`.jsonl.gz`); el informe acepta ambos formatos.
