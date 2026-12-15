# HM Fit: propuesta de simplificación de la optimización (Fases 12-14)

Propuesta para revisión del propietario. **No está implementada.** El motor productivo,
la GUI, los valores predeterminados y las referencias no se modificaron. La evidencia está
en `docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md`, y las cifras proceden de
`validation/results/solver_optimizer_audit/`.

## 1. Principios

1. Hay que separar cinco decisiones que la GUI hoy mezcla:
   - el resolvedor de especiación;
   - el optimizador local;
   - la estrategia de búsqueda;
   - la selección de la solución;
   - la validación.
2. El investigador decide la química y la estadística: modelo, constantes fijas, límites,
   línea base, ponderación, regularización, EFA y restricciones. HM Fit decide la numérica,
   explica qué hizo y permite anularla desde *Advanced*.
3. Ninguna opción visible debe:
   - carecer de efecto (por ejemplo, NR frente a LM);
   - contradecir lo que muestra (CG y BFGS ignoran los límites);
   - devolver un resultado sin mejora con estado de éxito (SLSQP, Powell con límites).

## 2. Arquitectura propuesta

```
FitRequest (decisiones del investigador: modelo, fijos, límites, procesamiento)
   |
   v
SpeciationSolver ........ un solo resolvedor visible ("log-Newton", núcleo actual);
                          el amortiguamiento LM queda como mecanismo interno del núcleo
   |
   v
Objective ............... la función actual (RMS del VarPro), con su número de evaluaciones
   |
   v
SearchStrategy .......... Single start | Multi-start (Sobol + inicio guiado por concentraciones)
                          | Profile scan (1 parámetro) | Global (DE) ; Auto las combina
   |        usa
   v
LocalOptimizer .......... Powell (con búsqueda lineal corregida) por omisión;
                          Nelder-Mead, trust-constr, L-BFGS-B en Advanced
   |
   v
SolutionSelector ........ mejor objetivo evaluado + agrupación de mínimos (Δχ²) +
                          lista de alternativas
   |
   v
Validator ............... estado separado (sección 4), incertidumbre, química
```

## 3. Tabla de decisiones

La tabla tiene la misma forma que pide el encargo (Fase 12) y se repite en la hoja
*Recommendations* de `summary.xlsx`. La categoría se asigna por la evidencia de esta campaña,
y "evidencia insuficiente" se indica donde corresponde.

| Algoritmo | Ventajas | Limitaciones | Caso de uso | Categoría | Recomendación |
|---|---|---|---|---|---|
| NR (especiación) | 6 480/6 480 problemas correctos; el más rápido; ruta rápida bit-idéntica; caché | — | siempre | **A** (único visible) | Mantener como el resolvedor; renombrar en la GUI a "Speciation solver: log-Newton (automatic)" |
| LM (especiación) | Mismo núcleo con amortiguamiento; 6 480/6 480 correctos | ≈1,5× más lento, más iteraciones en el 85 % de los problemas, sin ruta rápida ni caché, ningún caso en que resuelva lo que NR no resuelve | compatibilidad de proyectos | **D** visible / **C** interno | Retirar del menú principal y leer los proyectos antiguos sin cambiar resultados. Evidencia insuficiente para borrar el código |
| Powell | Sin derivadas; robusto en el interior; óptimo en la caja [0, 6] (300/300) | Con límites, la búsqueda lineal recorre la caja entera: 0/8 sin ruido y 2/300 con ruido en [−1, 9], devolviendo el arranque como `valid`; tolerancias de 1e-4 no configurables | optimizador local por omisión, **tras corregirlo** | **A** (condicionado a la corrección) | Corregir antes de recomendarlo: búsqueda lineal acotada al entorno del punto, o transformación sin límites, y no aceptar nunca un resultado peor que el arranque |
| Nelder–Mead | Sin derivadas, simple, buen local en 1–3 parámetros | Pierde eficacia con ≥4 parámetros (M7a); depende del arranque | refinamiento y validación cruzada | **B** | Advanced; uso interno en la comprobación de optimalidad |
| trust-constr | El mejor local por gradiente en el piloto; respeta límites | Más evaluaciones y tiempo | problemas suaves con ≥3 parámetros | **B** | Advanced |
| L-BFGS-B | Rápido; respeta límites | `gtol` absoluto sobre un RMS: se detiene pronto o en mesetas; sensible a la escala de la absorbancia | refinamiento rápido desde un buen punto | **B** | Advanced; uso interno en DE |
| TNC | Respeta límites | Dominado por L-BFGS-B y trust-constr en exactitud y coste | ninguno demostrado | **D** | Ocultar |
| COBYLA | Sin derivadas; buen resultado en 1–2 parámetros | Falla con ≥4 parámetros (M7a, M7b ≈0 %) | ninguno que NM o Powell no cubran | **D** | Ocultar |
| CG | — | **Descarta los límites del usuario** (devuelve log β fuera de la caja) | ninguno | **E** | Retirar del menú |
| BFGS | — | **Descarta los límites**; además declara éxito fuera de la caja | ninguno | **E** | Retirar del menú |
| SLSQP | — | `ftol` absoluto de 1e-6 sobre el RMS: se detiene en el arranque con éxito (2 evaluaciones) | ninguno | **E** | Retirar del menú |
| differential_evolution | Recupera el mínimo global en ≈100 % de los escenarios identificables; reproducible con semilla | Coste 5–50× un ajuste local; necesita límites finitos; semilla `None` por omisión | búsqueda global | **A** (como estrategia "Global") | Estrategia *Global search*, con semilla fija y registrada |
| global_local | DE corto + L-BFGS-B: casi la fiabilidad de DE con menor coste | Necesita límites finitos | búsqueda global económica | **A** (implementación de "Global") | Fusionar con DE como una única estrategia Global (DE + refinamiento local) |
| dual_annealing | Muy fiable | Ignora el arranque; coste ≈10× DE; semilla `None` | ninguno que DE no cubra | **D** | Ocultar o retirar del menú |
| basinhopping | — | Menos fiable que DE con coste ≈10×; los saltos no respetan la caja | ninguno | **E** | Retirar del menú |
| Multi-start uniforme actual | Mejora la probabilidad de éxito | Arranques uniformes sin semilla por omisión (no reproducible); no informa de los mínimos alternativos | — | **B**, sustituido | Sustituir por Sobol con semilla + inicio guiado por concentraciones |
| Exploración del perfil (S4) | 1 parámetro: recupera todos los casos problemáticos con 60–120 evaluaciones | Solo para un parámetro libre | 1 constante libre | **A** (en Auto) | Implementar (prototipo validado) |
| Inicio guiado por concentraciones (S3) | Tan bueno como un arranque "manual" de químico (≈85 % frente a 40 % de los aleatorios) | Heurística de escala, no termodinámica | arranque por omisión y semilla de multi-start | **A** (en Auto) | Implementar como arranque sugerido, nunca como restricción |
| TRF sobre el vector de residuos VarPro (sondeo) | Un solo arranque: 456/480 con jacobiano analítico, frente a 154–295 de los locales escalares, con 25–120 evaluaciones; refinar con él el punto de Powell da 480/480 | Evidencia preliminar (un diseño, 60 realizaciones por escenario); requiere derivadas de la especiación para el jacobiano analítico; no evaluado con ponderaciones ni regularización | optimizador local por omisión **si se confirma** | **B → A candidato** | Campaña confirmatoria propia antes de adoptarlo |
| Validación cruzada (S6) | Detecta paradas prematuras y mínimos falsos con coste ≈1 ajuste local | No detecta un mínimo local aislado si el segundo optimizador cae en el mismo | comprobación de optimalidad | **C** | Interno (Auto y estado) |

## 4. Estados del resultado (Fase 10)

Campos propuestos, que se añadirían a `scientific_status` sin quitar los actuales:

| campo | definición | ejemplo de mensaje |
|---|---|---|
| `optimizer_success` | lo que declara el optimizador (sin cambio) | — |
| `speciation_valid` | balance de masa independiente (sin cambio) | — |
| `objective_improved` | f(final) < f(arranque) · (1 − 1e-9) | "The optimizer did not improve on the initial estimate." |
| `returned_start` | el resultado es el arranque bit a bit | "The reported constants are the initial estimates." |
| `local_optimality_verified` | gradiente por diferencias pequeño, curvatura positiva y pulido Nelder–Mead sin mejora | "A short local refinement lowered the objective by X; the optimizer stopped early." |
| `alternative_solution_found` | otro mínimo con Δχ² < 4 a distancia > 0,05 log | "Another solution fits almost as well (log β = …, Δχ² = …)." |
| `search_strategy` | single / multi-start (n) / profile / global | "Search: profile scan (41 points) + local refinement." |
| `global_search_performed` | sí/no | — |
| `inside_user_bounds` | cada constante dentro de [Min, Max] | "The optimizer ignored the bounds: log β1 = 4.0 > Max 3.5." |
| `identifiability_status` | condición del jacobiano / SE / correlaciones | "log β2 and log β3 are strongly correlated (r = 0.98)." |
| `uncertainty_status` | sin cambio | — |

Reglas:
- Un mínimo local verificado no se marca inválido por no haberse demostrado que sea global.
- Se marca `valid_with_warnings` cuando falte `objective_improved`, `inside_user_bounds` o
  `local_optimality_verified`, o cuando haya una alternativa comparable.
- Se marca `invalid` solo por las razones químicas actuales o si el resultado está fuera de
  los límites del usuario.

## 5. Modo Auto (Fase 13)

Se evaluó con un prototipo (`auto_prototype`). Los resultados están en la sección 7 del informe.

El prototipo acertó en el 100 % de los casos, pero cuesta 4–10 veces un ajuste simple. La Fase 7
muestra que basta una versión más barata:

1. Resolvedor: el núcleo log-Newton, sin elección.
2. Arranque: el del usuario. Si no lo hay, el guiado por concentraciones; en la campaña acertó 480
   de 480 con varias constantes.
3. Ajuste local: Powell (corregido) desde el arranque.
4. Refinamiento por mínimos cuadrados (TRF sobre el vector de residuos) desde ese punto. Con él,
   Powell → TRF acertó 480 de 480. Al confirmarse, puede sustituir al paso 3.
5. Validez química: balance independiente (actual).
6. Optimalidad local: gradiente y curvatura por diferencias, más un pulido Nelder–Mead (como en
   RMN).
7. Exploración, siempre barata y dimensionada por el problema:
   - con 1 parámetro libre y caja finita: exploración del perfil (paso 0,25 desplazado) y Brent
     en cada candidato;
   - con 2 o más parámetros: Sobol con 2p+2 arranques, más el arranque guiado;
   - si hay alternativas o indicios (arranque devuelto, mejora en el pulido, frontera): ampliar a
     DE con semilla registrada.
8. Refinar la mejor solución.
9. Informar qué se hizo, por qué, el coste y las alternativas.

Lo que Auto no toca:
- el modelo;
- las constantes fijas;
- los límites;
- la línea base;
- la ponderación;
- la regularización;
- EFA;
- las restricciones de absortividad.

## 6. Interfaz propuesta (Fase 14)

La propuesta es más simple que la orientativa del encargo, porque la evidencia lo permite:

```
Optimization
  Strategy:   ( ) Auto (recommended)   ( ) Single start   ( ) Multi-start [n]   ( ) Global search
  [Advanced settings ▸]
      Local optimizer:      Powell | Nelder-Mead | trust-constr | L-BFGS-B
      Starts:               user estimate | concentration-guided | Sobol (n, seed)
      Global optimizer:     Differential evolution (seed)            [Global search only]
      Tolerances / max evaluations
      Optimality checks:    on/off
      Speciation solver:    log-Newton (automatic)  [read-only; LM accepted from old projects]
```

Textos de ayuda (en inglés, para la GUI):

* **Auto (recommended).** "HM Fit fits from your estimate, checks that the result is a true local
  minimum, and explores the parameter range at a cost sized to the problem (a profile scan for
  one constant, a few quasi-random starts for several). It reports what it did and any other
  solution that fits almost as well. Use it unless you need a specific algorithm. Typical cost:
  2–6× a single fit."
* **Single start.** "One local fit from your initial estimates. Fastest. Use it when you already
  know the answer approximately (refits, bootstraps). It can stop in a local minimum or on a
  plateau far from the best solution without noticing."
* **Multi-start.** "Several local fits from quasi-random starts (Sobol, reproducible seed) plus
  a concentration-guided start; the best is kept and distinct solutions are listed. Use it for
  models with several constants. Cost: n local fits."
* **Global search.** "Differential evolution over the Min–Max box, then local refinement.
  Requires finite bounds. Most reliable for difficult surfaces; 5–50× the cost of a single fit.
  The seed is recorded for reproducibility."
* **Local optimizer (Advanced).**
  - "Powell: derivative-free, default."
  - "Nelder–Mead: derivative-free simplex, good for refinement with ≤3 constants."
  - "trust-constr: gradient-based, efficient for smooth problems with several constants."
  - "L-BFGS-B: fast gradient-based refinement from a good estimate; may stop early on flat
    regions."
* **Starts (Advanced).** "Concentration-guided starts use log β ≈ −(p+q−1)·log10(C_ref), a
  scale estimate from the total concentrations. It is a suggestion, never a constraint, and is
  not a thermodynamic prediction."
* **Speciation solver.** "Equilibrium concentrations are computed by a globally convergent
  Newton method in log-concentrations with independent mass-balance verification. The former
  'Levenberg–Marquardt' option is the same method with damping; projects that used it are
  reproduced exactly."

Mensajes de ejemplo de las decisiones automáticas:

* "Auto: one free constant and finite bounds → profile scan (41 points, 2 candidate minima) +
  Brent refinement. The best solution (log β = 4.000) improves the single-start result
  (log β = 3.261, returned unchanged by the optimizer) by Δχ² = 1.2e5."
* "Auto: 3 free constants → 8 Sobol starts + concentration-guided start. 7 of 9 converged to the
  same solution; 2 stopped at log β3 = −1 (lower bound, plateau). No comparable alternative."
* "Warning: the optimizer did not improve on the initial estimates. The reported constants are
  your initial values."
* "Warning: another solution fits almost as well: log β = (5.01, 7.49) vs (4.98, 7.52),
  Δχ² = 0.6. The data do not distinguish them."

## 7. Orden de implementación propuesto

1. **Estados** (sección 4). Solo cambia la información al usuario, no ningún número:
   `objective_improved`, `returned_start`, `inside_user_bounds`, comprobación de optimalidad.
2. **Corrección de Powell con límites** y la regla "nunca peor que el arranque". Requiere
   regenerar solo las referencias que cambien, justificándolo, y una decisión del propietario.
3. **Retirar del menú** CG, BFGS, SLSQP y basinhopping. Los proyectos antiguos que los usen se
   abren con un aviso y siguen ejecutándose.
4. **Semillas por omisión registradas** en DE, dual annealing y multi-start.
5. **Estrategias**: perfil para 1 parámetro, Sobol + inicio guiado, Global = DE + refinamiento.
5b. **Campaña confirmatoria del optimizador por mínimos cuadrados** (TRF sobre el vector de residuos VarPro), incluyendo RMN, ponderaciones y regularización.
6. **Modo Auto** como opción y, tras una campaña de confirmación, como valor predeterminado.
7. **GUI**: Strategy + Advanced; ocultar LM, TNC, COBYLA y dual annealing.
8. Unificar el refit de bootstrap de la GUI con el despachador principal: misma configuración
   de DE y ningún cambio silencioso a Nelder–Mead sin registrarlo.
