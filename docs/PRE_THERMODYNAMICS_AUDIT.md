# HM fit — Auditoría previa al desarrollo termodinámico

**Rama:** `fix/pre-thermodynamics-scientific-validation`, creada desde `feat/acid-base-workspace` en `f4dde79`. **Nada publicado:** sin push, sin fusiones, sin versión nueva.

**Resumen.** Los tres fallos de `test_spectro_golden_scientific_fit_quality` son un resultado negativo **verdadero**, no un defecto de la prueba. La causa es `alpha_smooth = 0.02`, un número absoluto aplicado a un problema de absortividades cuya curvatura de datos es `λmax(CᵀC) ≈ 1.3·10⁻⁵` (especies milimolares escritas en M): la penalización de suavidad es **≈2·10⁴ veces** más fuerte que la dirección mejor determinada por los datos. En el factorial completo, **ninguna** de las 96 configuraciones con α = 0.02 cumple el criterio y 78 de las 96 con α = 0 lo cumplen; el resto de componentes (línea base, pesos, cota blanda, cota relativa, μ, δ) no explica el fallo. Hacer converger el resolvedor interior **empeora** el ajuste (RMS 0.257 en la constante verdadera), lo que descarta la no convergencia del PGD como causa primaria. No se relajó la prueba ni se regeneraron referencias.

La auditoría de dependencia con las unidades encontró además dos defectos del motor, independientes de la regularización: el Newton–Raphson de especiación no converge con concentraciones en µM (corregido) y falla en el punto sin huésped cuando `K·[H]tot ≳ 10⁴` (documentado; no corregido). También se corrigió que espectroscopía no marcaba constantes detenidas en un límite.

## 1. Estado del repositorio

Verificado el 2026-12-14 tras `git fetch --all --prune`:

| Referencia | Valor verificado | Coincide con el encargo |
|---|---|---|
| `origin/main` | `5077e2e` (Create IDEA.md) | Sí |
| `origin/feat/acid-base-workspace` | `f4dde79` | Sí |
| Divergencia main…feat | 0 detrás / **227 por delante** | Sí |
| Ascendencia | `main` es ancestro de `feat/acid-base-workspace` (fusión sería fast-forward) | — |
| Rama activa al inicio | `feat/acid-base-workspace`, al día con su remota | — |
| Árbol de trabajo | Limpio; sin cambios sin commit; sin commits locales sin publicar en esa rama | — |

Otras observaciones, sin modificar nada:

- `fix/v0.2.1` (`8b365fb`) y `wip/kinetics-workflow-prototype` (`bc72b39`) existen solo en local (ya conocido).
- `feat/phase4-kinetics-workflow` sigue a `origin/feat/phase4-ui`; el resto de ramas locales está al día con su remota.
- Cuatro *stash* antiguos de GitHub Desktop (`HMfit_experimental`, `chore/cleanup-pyside-only`, `fix/appimage-spectroscopy-import`) y un worktree `/mnt/HDD_4TB/wt_dc88860` marcado como *prunable*. No se tocaron.
- Entorno: `.venv` con Python 3.14, NumPy 2.4.2, SciPy 1.17.1, PySide6 6.10.2 (coincide con `constraints.txt`/CI).
- CI `48851961730` (`f4dde79`): cinco trabajos de regresión aprobados (Linux/Windows 3.11 y 3.14, JAX aislado); el trabajo separado `scientific acceptance / spectral fit quality` falla en los tres golden.
- Modelos locales (puertos 8091/8092): no estaban en ejecución; no se usaron (§11).

## 2. Diagnóstico reproducible

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen \
  .venv/bin/python -m pytest -m scientific_acceptance tests/test_spectro_golden_regression.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen \
  .venv/bin/python -m validation.pre_thermo_spectro_ablation
```

El script (`validation/pre_thermo_spectro_ablation.py`) copia el generador de la prueba con dos parámetros extra (unidad de concentración y número de canales) y comprueba en cada ejecución que, con los valores por defecto, los datos son **idénticos bit a bit** a los de la prueba tras el mismo paso por XLSX. Resultados antes de las correcciones: `validation/results/pre_thermo_spectro_ablation_before_fixes.json`; después: `validation/results/pre_thermo_spectro_ablation.json`. Ambos guardan el SHA-256 del script y las versiones. 450 ajustes, ~43 s.

Reproducción local (idéntica a CI hasta la 4.ª cifra):

| Golden | log β básico / avanzado (verdad 3) | RMS básico | RMS avanzado | RMS avanzado ponderado | Interior avanzado |
|---|---|---:|---:|---:|---|
| 1 | 3.2338 / 2.6887 | 0.004918 | 0.152266 | 0.06337 | `not_converged` |
| 2 | 3.2319 / 2.6717 | 0.004926 | 0.156077 | 0.06333 | `not_converged` |
| 3 | 3.2311 / 2.6897 | 0.004901 | 0.152129 | 0.06337 | `not_converged` |

## 3. Formulación y referencias exactas

Notación: `Y` (puntos × canales) tras línea base, `C(β)` concentraciones de especies, `A` absortividades, `R = CA − Y`, `w` multiplicadores por canal, `L = D₂ᵀD₂` (segundas diferencias, sin normalizar por nm).

**Tres objetivos distintos en la ruta `legacy` regularizada** (ya descrito en E.2/E.5, reconfirmado):

1. Interior (PGD de 300 pasos): `Φ = ½‖R‖² + ½μ‖min(A,0)‖² + ½α tr(ALAᵀ)`, sujeto a `A ≥ b(β,Y)`; **sin** los pesos por canal. En golden 1: datos 3.59, μ 2.7, **α 720**: la suavidad es el 99.1 % de Φ.
2. Exterior (Powell): `RMS_w = sqrt(‖w⊙R‖²/N)` = `optimizer_result.objective_rms` = `RMS_weighted_fit` = 0.0634, sin penalizaciones.
3. Mostrado al usuario y usado por la prueba: `RMS = sqrt(‖R‖²/N)` = 0.152, sin pesos ni penalizaciones.

Las tres cantidades están bien etiquetadas en la salida (E.5); no se encontró ninguna discrepancia entre predicciones, residuos, XLSX y estadísticas.

**Comparabilidad de los RMS de la prueba.** La prueba compara el RMS del básico sobre datos crudos con el del avanzado sobre datos corregidos. Con la línea base `bᵢ` como parte de la predicción del dato crudo, `Y_raw − (Ŷ + b1ᵀ) = Y_corr − Ŷ`: los dos residuos son idénticos. Verificado numéricamente (diferencia < 3·10⁻¹⁷). La comparación es, por tanto, entre predicciones del **mismo** dato crudo.

**Referencias exactas del generador.** La deriva añadida es `dᵢ = 0.02 − 15·G_tot,i` (M) y `H_tot = 10⁻³` es constante. Como `H_tot = [H] + [HG]` y `G_tot = [G] + [HG]`,

`dᵢ = 20([H] + [HG]) − 15([G] + [HG])`,

que está en el espacio columna de `C(β)` para **cualquier** β. Sin corrección, el dato sin ruido es exactamente `C(ε + (20, −15, 5)ᵀ1ᵀ)`; con la línea base de cola `T` (450–600 nm), `Y_corr = C(ε − media_T(ε)) + ruido − media_T(ruido)`. Ambos modelos son exactos para este generador, de modo que **ni la deriva ni la línea base sesgan β por sí mismas**: un estimador sin penalizaciones debe recuperar `log β = 3` hasta el ruido. Esas referencias se usan para medir la recuperación espectral (`spectral_rel_rmse`).

**Leyes de escala.**

- *Unidades.* Si `C → sC` (p. ej. s = 10³ para mM) y `A → A/s`, el término de datos es invariante y `μ‖min(A,0)‖²`, `α tr(ALAᵀ)` se dividen por `s²`. La fuerza relativa de μ y α depende de la unidad como `1/unidad²`.
- *Canales.* `γ_q`, el autovalor de `L` del modo q, es `≈ (qπ/n)⁴` para q pequeño. Para una forma espectral fija, la curvatura que ve la penalización decrece como `n⁻⁴` mientras que los datos crecen como `n`. α es más débil con más canales; μ, que actúa por elemento, no cambia.
- *Contracción.* Sin cotas activas, `CᵀC A + α A L = CᵀY`; en las bases propias de `CᵀC` (λ_p) y `L` (γ_q), cada componente se multiplica por `λ_p/(λ_p + αγ_q)`. Con `λ(CᵀC) ∈ {4.8·10⁻⁹, 1.9·10⁻⁶, 1.3·10⁻⁵}` y `α·λmax(L) = 0.318`, todo modo espectral con curvatura queda anulado y solo sobrevive el núcleo de `D₂` (rectas en λ). Unos picos gaussianos de σ ≈ 22–30 nm, muestreados cada 12 nm, no son representables.

Índices adimensionales: `ρ_μ = μ/λmax(CᵀC)` y `ρ_α = α·λmax(L)/λmax(CᵀC)`. Para golden: `ρ_μ ≈ 8·10²`, `ρ_α ≈ 2.5·10⁴`.

## 4. Resultados de ablación

### 4.1 Factorial completo (2⁶ × 3 semillas = 192 ajustes)

Factores: línea base {off, range}, pesos {none, std}, resolvedor {soft_penalty, soft_bound}, cota relativa {off, relative}, μ {0, 0.01}, α {0, 0.02}. Por cada ajuste se registran RMS no ponderado y ponderado, RMS contra el dato crudo y contra la señal sin ruido, Φ completa y cada término, log β y su error, recuperación espectral, residuo máximo y autocorrelación lag-1, estado del optimizador y del interior, gradiente proyectado normalizado, restricciones activas e índices ρ (JSON, clave `factorial`).

| Subconjunto | n | RMS (rango) | \|error log β\| mediana (máx.) | Error espectral relativo, mediana | Interior | En un límite de β |
|---|---:|---|---|---:|---|---:|
| α = 0.02 | 96 | 0.105–0.158 | 1.53 (3.00) | 0.54 | 96 `not_converged` | 30 |
| α = 0 | 96 | 1.5·10⁻⁴–8.6·10⁻³ | 0.033 (0.234) | 0.037 | 60 verificados, 36 no | 0 |
| α = 0, línea base, μ = 0 | 24 | 1.5·10⁻⁴–8.9·10⁻⁴ | 0.024 | 0.027 | 24 verificados | 0 |
| α = 0, sin línea base, μ = 0.01, sin cota (= básico) | 6 | 4.9·10⁻³–5.1·10⁻³ | 0.125 (0.234) | 0.111 | 6 verificados | 0 |

Criterio de la prueba (RMS ≤ 1.5 × RMS del básico de la misma semilla): cumplen **78/96 con α = 0** y **0/96 con α = 0.02**.

Lectura por componente (α = 0 salvo indicación):

- **Suavizado α:** condición suficiente de fallo en todas las combinaciones. Además desplaza β en direcciones opuestas según los demás factores (0, 2.67, 3.15, 4.58, 6), síntoma de un estimador dominado por la penalización y no por los datos.
- **Línea base:** exacta para este generador (§3); no causa fallo. Sin ella, el básico necesita `ε_G = −15` donde G no absorbe, y es μ quien lo impide.
- **μ = 0.01 (`ρ_μ ≈ 10³`):** origen del sesgo +0.23 y del RMS ≈ 25σ del **básico**. Barrido del básico: μ ≤ 10⁻⁸ (`ρ_μ ≤ 10⁻³`) da log β 3.02–3.03 y RMS ≈ σ; μ ≥ 10⁻⁴ (`ρ_μ ≥ 10`) da +0.22–0.23. Es la positividad funcionando contra una deriva no modelada; con línea base, μ casi no importa.
- **Cota relativa / `soft_bound`:** `soft_bound` fuerza la cota relativa (filas idénticas a `soft_penalty`+`relative`). Con μ > 0 desvía la ruta al PGD, que no converge (18/18 `not_converged`) porque su paso `1/(λmax+μ)` es ~10⁶ veces menor que la escala lenta de `CᵀC`. Efecto pequeño (RMS 4·10⁻⁴ frente a 2·10⁻⁴ con línea base).
- **δ_rel ∈ [0.001, 0.1]:** sin efecto relevante (log β 2.67–2.73, RMS 0.141–0.156, siempre con α = 0.02).
- **Pesos `std`:** efecto menor con α = 0; con α > 0 cambian qué mínimo dominado por la penalización se alcanza.

### 4.2 Barridos sobre la configuración avanzada (semilla 1)

| α | ρ_α | log β | RMS | Error espectral |
|---:|---:|---:|---:|---:|
| 0 – 10⁻⁸ | ≤ 0.02 | 3.025 | 4.1·10⁻⁴ | 0.028 |
| 10⁻⁶ | 2 | 2.998 | 1.4·10⁻³ | 0.004 |
| 10⁻⁴ | 2·10² | 3.000 | 0.055 | 0.14 |
| 10⁻³ | 10³ | 2.746 | 0.122 | 0.34 |
| 2·10⁻² (prueba) | 2·10⁴ | 2.689 | 0.152 | 0.42 |
| 10⁻¹ | 10⁵ | 2.671 | 0.158 | 0.45 |

La transición ocurre alrededor de `ρ_α ≈ 1`; con `ρ_α ≥ 10²` el ajuste deja de describir los datos. Con α = 0.02, ningún valor de μ (0–0.1) ni de δ_rel lo rescata; sin α, μ entre 0 y 0.1 da log β 3.024–3.025 (semillas 2–3 en el JSON).

### 4.3 Control de convergencia interior (β fijo)

Con β fijo se resolvió el mismo Φ legacy con el PGD de 300 pasos, con Newton convergido (multiplicadores unitarios, mismo objetivo) y sin penalizaciones (con la misma cota):

| log β | RMS PGD 300 | RMS Φ convergido | RMS sin penalizaciones | Φ PGD / Φ convergido |
|---:|---:|---:|---:|---:|
| 2.6887 | 0.1523 | 0.2542 | 0.0123 | 724 / 11.3 |
| 3 (verdad) | 0.1172 | 0.2575 | **1.5·10⁻⁴** | 333 / 11.5 |

(Semilla 1; semillas 2 y 3 iguales a la 3.ª cifra.) **Hacer converger el interior empeora el ajuste**: el óptimo de Φ con α = 0.02 está lejos de los datos, y el PGD truncado solo se le parece menos porque arranca en la pseudo-inversa. Esto confirma, con otra ruta, el resultado E.2 (variante B, log β ≈ 0) y descarta la convergencia interior como causa primaria. Corregir el PGD sin cambiar la escala de α empeoraría la aceptación.

### 4.4 Dependencia con unidades y canales

Unidades (misma química y mismos datos `Y`; concentraciones × 10ᵖ, verdad `3 − p`), semilla 1, **antes** de las correcciones:

| Unidad | Variante | log β − verdad | RMS | ρ_α | Interior |
|---|---|---:|---:|---:|---|
| M | básico | +0.234 | 4.9·10⁻³ | — | verificado |
| M | avanzado legacy | −0.311 | 0.152 | 2.5·10⁴ | no conv. |
| M | avanzado `absolute` | +1.303 | 0.740 | 4.2·10⁴ | no conv. |
| mM | básico | +0.031 | 1.8·10⁻⁴ | — | verificado |
| mM | avanzado legacy | +0.149 | 7.6·10⁻⁴ | 0.033 | no conv. |
| mM | avanzado `absolute` | +0.420 | 0.015 | 0.038 | no conv. |
| µM | **todas** | **−0.642** | 6.7·10⁻⁴–0.028 | — | — |
| µM, tras `e785824` | básico / avanzado legacy / `absolute` | +0.022 / +0.024 / +0.024 | 1.5·10⁻⁴–1.8·10⁻⁴ | 2·10⁻⁸ | — |

- En mM, los mismos μ y α son ~10⁶ veces más débiles; el básico ya no sufre el sesgo de μ y el avanzado queda cerca del ruido. El sesgo residual +0.15 se debe al PGD truncado (no converge), no a α.
- `absolute` con los parámetros de la prueba es peor que `legacy`, como en E.2 (variante C, +1.303; mismo valor).
- En µM las tres variantes dan la misma respuesta errónea, señal de un defecto ajeno a la regularización: §5.2. Tras la corrección, las tres semillas en µM dan errores de −0.011 a +0.090, la misma calidad que en M y mM, y el avanzado (α despreciable en µM, `ρ_α ≈ 2·10⁻⁸`) recupera β.

Canales (misma forma espectral, 240–600 nm), avanzado legacy, tres semillas:

| n canales | 16 | 31 | 61 | 121 |
|---|---:|---:|---:|---:|
| log β − verdad | −0.69 | −0.31…−0.33 | −0.03 | 0.00…+0.01 |
| RMS | 0.356 | 0.152–0.156 | 0.039 | 0.0045 |

Sin suavizado, los cuatro tamaños recuperan β (|error| ≤ 0.05). El mismo α se debilita al aumentar n, como predice `γ ∝ (q/n)⁴`. `ρ_α` usa `λmax(L) = 16`, independiente de n, y es por tanto un **indicador conservador**: a 121 canales vale 3·10⁴ y el RMS sigue siendo 22σ, aunque β ya se recupere.

## 5. Causa raíz

### 5.1 Fallo de aceptación

1. **Primaria:** `alpha_smooth = 0.02` está fijado como número absoluto, sin referencia a la escala de `CᵀC`. Con concentraciones en M y 31 canales, `ρ_α ≈ 2·10⁴`: el estimador regularizado es esencialmente una recta por especie y no puede describir los espectros. El factorial (0/96 frente a 78/96), el barrido (umbral `ρ_α ≈ 1`), la prueba de unidades (mM pasa a ruido) y el control interior (converger empeora) son coherentes con esta causa y la aíslan de los demás componentes.
2. **Secundaria:** con μ > 0 y cota relativa, el PGD legacy de 300 pasos no converge (mal condicionamiento ~10⁷, ya documentado en E.3). Visible solo cuando α ya no domina (mM, o α = 0 con μ > 0).
3. **La referencia del criterio también está sesgada:** el básico usa μ = 0.01 por defecto (`ρ_μ ≈ 10³`) y no puede absorber la deriva: RMS ≈ 25σ y log β +0.23. El umbral `1.5 × RMS_básico` es, por tanto, generoso.

**Por qué la prueba «pasaba» antes:** hasta E.5 (`6b00589`) el RMS informado procedía de la proyección analítica **sin** restricciones ni suavizado, no del ajuste real. El criterio comparaba un estimador que no era el que se devolvía. La prueba nació en `036988b` (2026-02-25) con α = 0.02 y μ = 0.01, sin justificación registrada de esos valores.

### 5.2 Defecto del motor hallado: Newton–Raphson dependiente de la unidad (corregido)

`NewtonRaphson` usaba `tol = 1e-10` (norma del residuo de balance de masa) y `max_step = 2.0` (norma del paso de Newton) como números absolutos en la unidad de concentración del usuario. Con los totales en µM (~10³), 200 iteraciones de como máximo 2 unidades no alcanzan la solución, y el golden 1:1 lanza `Non-convergent model` **en la constante verdadera**. El objetivo espectral lo convierte en 1·10⁵⁰, Powell evita la región y declara éxito en −3.64 (error −0.64) sin ninguna advertencia. La interfaz no fija la unidad de concentración, así que el caso es realista. `LevenbergMarquardt` trabaja en log-concentraciones y ya era invariante.

### 5.3 Defecto del motor hallado: punto sin huésped con unión fuerte (no corregido)

Las concentraciones libres tienen un suelo absoluto de `1e-14`. Si un componente tiene total exactamente 0 (el primer punto típico de una titulación), su especie compleja vale `K·[H]·1e-14`, y el residuo de balance supera `tol` cuando `K·[H]tot ≳ 10⁴`. Por ejemplo, `log K > 7` con anfitrión 1 mM: ese punto falla, el ajuste no puede explorar la región de unión fuerte y no se avisa. En 300 problemas molares aleatorios (1:1, 1:2, 2:1; log K 0–8), los 65 fallos se deben todos a ese punto y desaparecen al quitarlo; el umbral observado es `log₁₀(K·H_tot)` entre 3.9 y 7.2. **No se corrige aquí:** cualquier corrección (anular exactamente las especies de un componente con total cero, o un suelo relativo) cambia los valores `1e-14` que hoy llevan **todos** los conjuntos con un punto sin huésped. Requiere decisión y regeneración justificada de referencias. Es prioritario antes de la etapa termodinámica (unión fuerte, ITC, competencia).

### 5.4 Defecto de diagnóstico: límites no marcados en espectroscopía (corregido)

`active_bound_mask` procedía únicamente del conjunto activo del optimizador, y solo lo proporciona el LM propio. Con Powell (por defecto), 30 de los 192 ajustes del factorial terminaron exactamente en log β = 0 o 6 sin ninguna marca y con SE simétrico. RMN ya aplicaba una regla de proximidad (`17056b8`).

## 6. Validez científica de la prueba de aceptación

- **Comparabilidad:** válida (identidad de §3). Las dos cifras predicen el mismo dato crudo y la línea base de cola no añade capacidad que el básico no tenga (la deriva ya está en el espacio columna).
- **Criterio:** es una condición necesaria razonable (un preprocesado «mejorado» no debería describir el dato crudo 30 veces peor), pero no suficiente: no mide la recuperación de β ni de los espectros, que son el objetivo científico y que el generador conoce exactamente (§3). Su ancla, el básico, está sesgada por μ.
- **Conclusión:** la prueba **no** está mal planteada para lo que afirma, y su fallo es verdadero. No hay justificación matemática para relajarla ni para eliminarla. Lo que carece de justificación es la configuración avanzada (α = 0.02 en M), que la prueba presenta como «mejorada».
- **Mejora posible (no implementada; requiere autorización):** añadir a la aceptación la recuperación frente a la verdad, `|log β − 3| ≤ tolerancia` y error espectral frente a `ε − media_T(ε)`, con tolerancias prerregistradas. Con la configuración actual también fallaría.

## 7. Historial de decisiones sobre regularización absoluta

| Commit / doc | Decisión |
|---|---|
| `036988b` (2026-02-25) | Se crean línea base, pesos, resolvedor suavizado y la prueba golden con α = 0.02, μ = 0.01. El RMS informado era el analítico sin restricciones. |
| `b631fd5` (2026-11-01), Fase 2 etapa H | `weight_regularization_mode="absolute"` como opción explícita; `legacy` por defecto para no alterar proyectos. Equivalencias `legacy(μ) ≡ absolute(μ/w²)` verificadas (`729944d`). |
| `STABILITY_E2_OBJECTIVE_PILOT.md` | Dictamen E2-B: `absolute` coherente pero no fiable con μ = 0.01, α = 0.02 (+1.30); sin regularización recupera 1:1 y falla 1:2 con ruido; la heurística escalada D sesga +0.33. Decisión: no cambiar `legacy` ni los parámetros. |
| Fase 3, D-16 | El autor prohibió cambiar el resolvedor interior sin autorización. La autorización posterior (recogida en `STABILITY_CONSOLIDATION_REPORT.md`, sección «Reproducción inicial») permite corregir el algoritmo interior, pero no cambiar en silencio objetivo ni restricciones. |
| E.5, `6b00589` / `0049b0b` | Las estadísticas usan el ajuste real y aflora el fallo. El autor autoriza separar la aceptación científica en un trabajo de CI propio, sin xfail ni cambios de umbral. |

Esta auditoría **no revierte** ninguna de esas decisiones. Aporta la evidencia que E.2 pedía como requisito previo («comparar escalamiento de señal y concentración, aislar μ y α»): la escala de α es la causa del fallo, y la convergencia interior no lo es.

## 8. Correcciones

### 8.1 Implementadas (commits independientes)

| Commit | Cambio | Justificación | ¿Cambia estimaciones? |
|---|---|---|---|
| `2ed94ad` | Arnés de ablación y resultados previos | Evidencia reproducible | No |
| `e785824` | NR: `tol` y `max_step` × `max(1, max\|total\|)` del punto, en las rutas rápida y de referencia | §5.2; prueba `tests/test_nr_concentration_units.py` (falla antes, pasa después) | **Solo si algún total > 1.** Con datos molares el factor es exactamente 1.0: 300 problemas molares aleatorios dieron especiación idéntica bit a bit (o el mismo fallo) antes y después |
| `c1a9cb4` | Espectroscopía: regla de proximidad a límites de RMN (1e-4); SE y % de error retenidos; aviso | §5.4; `tests/test_spectro_bound_proximity.py` (falla antes, pasa después) | No cambia β, A ni predicción; retira el SE simétrico de β en un límite |
| `74cc4de` | `export_data.regularization_scale` (`ρ_μ`, `ρ_α`, curvatura de datos del problema interior efectivamente resuelto) y aviso si `ρ_α > 1` | §3–§5.1: hace visible la dependencia de unidades y canales | No (solo diagnóstico); `tests/test_spectro_regularization_scale.py` |
| este informe | `docs/PRE_THERMODYNAMICS_AUDIT.md` y resultados posteriores | — | — |

No se cambió ningún valor por defecto, ni α/μ de la prueba, ni el umbral, ni las referencias de regresión.

### 8.2 Propuestas que requieren decisión del autor

1. **Convención adimensional explícita y versionada para el suavizado**, p. ej. `alpha_smooth_rel` con `α = alpha_smooth_rel · λmax(CᵀC(β₀)) / λmax(L)`, opcional y sin migrar proyectos. El rango útil observado es `ρ_α ≲ 1`. Debe validarse en 1:1 y 1:2, varias formas espectrales y semillas, y no elegirse con los golden: E.2 mostró que una heurística escalada puede sesgar +0.33.
2. **Reespecificar la configuración avanzada de la prueba** en esos términos (o con α = 0). Las referencias de regresión «advanced» deberían regenerarse en un commit dedicado con esta justificación. Hasta entonces, el fallo de aceptación debe seguir visible.
3. **Convergencia del PGD legacy** (ya autorizada en principio): abordarla **después** de 1–2. Con α dominante, converger empeora el ajuste (§4.3).
4. **Punto sin huésped con unión fuerte** (§5.3): elegir el tratamiento de totales nulos y regenerar las referencias afectadas.
5. **Aceptación por recuperación frente a la verdad** (§6).

## 9. Impacto sobre resultados históricos

- **Datos en M (todos los golden, benchmark de literatura, ejemplos):** sin cambio numérico. La corrección NR es la identidad cuando los totales son ≤ 1, y los diagnósticos no alteran estimaciones. Las referencias `tests/data/spectroscopy_golden_4967989.json` se siguen cumpliendo sin regenerarlas.
- **Proyectos con totales > 1 (mM con valores > 1, µM):** la especiación puede cambiar, por diseño. Si el NR ya convergía, el cambio es del orden de la tolerancia: en los golden en mM (totales 1–2), log β cambió ≤ 1.5·10⁻⁷ y el RMS ≤ 1.6·10⁻⁷ relativo. Antes podía fallar o no converger en regiones enteras de β, y el ajuste devolvía un máximo de la región accesible. Conviene reajustar esos proyectos.
- **Espectroscopía con β en un límite:** el SE y el % de error, antes simétricos y sin significado, aparecen vacíos y con aviso; la constante no cambia.
- **Ajustes con `alpha_smooth > 0`:** el resultado es idéntico, pero ahora se advierte cuando α domina. Con concentraciones en M esto ocurrirá con cualquier α ≳ 10⁻⁶, así que los usuarios de suavizado deberían revisar esos ajustes. La GUI usa α = 0 por defecto, por lo que los ajustes por defecto no se ven afectados.

## 10. Pruebas

Local, Linux, `.venv` (Python 3.14, NumPy 2.4.2, SciPy 1.17.1), `QT_QPA_PLATFORM=offscreen`:

| Ejecución | Commit | Resultado |
|---|---|---|
| Suite completa (sin `slow` ni `scientific_acceptance`), base | `f4dde79` | 950 aprobadas, **1 fallida**, 3 omitidas, 8 deseleccionadas, 16 xfail (3 min 30 s) |
| Suite completa, tras las correcciones | `74cc4de` | **962 aprobadas** (+12 nuevas), **1 fallida**, 3 omitidas, 8 deseleccionadas, 16 xfail (3 min 27 s) |
| `-m scientific_acceptance` | ambos | 3 fallidas, sin cambios: RMS avanzado 0.152266 / 0.156077 / 0.152129 |
| Regresión golden (`test_spectro_golden_regression_soft_bound`) | `74cc4de` | 3 aprobadas contra `tests/data/spectroscopy_golden_4967989.json` sin regenerar |

- La única fallida en ambos es `tests/test_coverage_campaign_smoke.py::test_smoke_campaign_runs_every_technique_and_resumes`, con «Campaign provenance changed during execution». Es preexistente y está documentada como fallo también con el árbol rastreado limpio. Se reprodujo de forma aislada con el mismo mensaje.
- Pruebas nuevas: `tests/test_nr_concentration_units.py` (6), `tests/test_spectro_bound_proximity.py` (2), `tests/test_spectro_regularization_scale.py` (4). En el código anterior (restaurado temporalmente) fallan los casos del defecto: NR en µM, totales grandes y la constante detenida en un límite. LM pasa en ambos, como corresponde a un resolvedor ya invariante.
- No se añadieron xfail, no se cambiaron umbrales ni tolerancias y no se regeneraron referencias.
- **CI de esta rama: no ejecutada.** Requiere publicar la rama, lo que el encargo reserva al autor. Pendiente: Windows 3.11/3.14 y JAX aislado.
- Ablación posterior a las correcciones (`validation/results/pre_thermo_spectro_ablation.json`): los 306 ajustes del factorial y de los barridos dan log β, RMS y espectros idénticos a los previos. Las 30 constantes en un límite aparecen ahora marcadas. Solo cambian las filas en mM (≤ 1.6·10⁻⁷) y en µM (corregidas).

## 11. Recursos de IA locales

Los puntos 8091/8092 no respondían a `/v1/models`. No se usaron, y no hay ninguna dependencia de IA en el código. Usos razonables, si se inician: (a) revisión independiente de la derivación de §3 (contracción y leyes de escala) con instrucciones cerradas; (b) generación de casos 1:2 y 2:1 con distintas formas espectrales para la validación de la propuesta 8.2-1, que se revisarían y ejecutarían aquí. Sus conclusiones no sustituirían a la verificación numérica.

## 12. Recomendación sobre la integración en `main`

**Recomendación: integrar mediante PR, no directamente, y solo cuando se cumplan tres condiciones; esta auditoría no encuentra motivos científicos para bloquear el resto del contenido.**

1. **CI de esta rama** con los cinco trabajos de regresión en verde (necesita autorización para publicar la rama). Conviene integrar `feat/acid-base-workspace` junto con estos cuatro commits, porque la corrección NR afecta a todos los módulos.
2. **Pruebas del autor pendientes** en la propia rama: los recorridos UV-Vis/RMN de ácido-base (`38e0280` y las correcciones de entrega `64bf0a4`, `d86057e`, `f4dde79`) siguen esperando su revisión.
3. **Decisión explícita sobre la aceptación científica.** Opciones: (a) adoptar 8.2-1/8.2-2 antes de fusionar, de modo que la aceptación pase por una razón demostrada; o (b) fusionar con el trabajo de aceptación en rojo, registrando que el fallo pertenece a la configuración avanzada de la prueba (α absoluto en M) y no a una regresión, y que el suavizado sigue siendo experimental. Recomiendo (b) para no retrasar la integración y (a) como primera tarea de la etapa termodinámica. No recomiendo ocultar el fallo de ninguna forma.

Contexto que favorece la integración: `main` (`5077e2e`, 2026-09-11) contiene el mismo criterio `RMS_enh ≤ 1.5·RMS_default` dentro de la prueba ordinaria. Allí «pasa» solo porque `main` aún informa el RMS de la proyección analítica sin restricciones, el defecto de presentación que corrigió E.5. `main` también tiene el NR dependiente de la unidad. Integrar hace más honesto a `main`; no introduce una regresión.

**Antes de iniciar el desarrollo termodinámico** recomiendo resolver §5.3 (punto sin huésped con unión fuerte). Constantes grandes, competencia y desplazamiento son justo el régimen termodinámico de interés, y hoy esa región es inaccesible sin aviso cuando `K·[H]tot ≳ 10⁴`.
