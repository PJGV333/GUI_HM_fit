# HM Fit — Auditoría del estimador espectroscópico fundamental (sin procesamiento)

**Rama:** `validation/unprocessed-spectroscopy`, creada desde
`fix/final-scientific-consolidation` @ `b613159` (verificado: árbol limpio,
igual a `origin`).

**Alcance.** Auditoría exclusivamente experimental y diagnóstica. No se
modificó ningún archivo del motor (`hmfit_core/`, `hmfit_gui_qt/`), ni
tolerancias, valores predeterminados, referencias golden o pruebas
existentes. Todos los resultados se calcularon con el código de `b613159`
(registrado en cada JSON). Se usaron solo recursos locales, sin ACARUS.

**Archivos.**

| ruta | contenido |
|---|---|
| `validation/unprocessed_spectroscopy.py` | simulador independiente, estimador de referencia, arnés de HM Fit, campañas con checkpoints |
| `validation/unprocessed_spectroscopy_report.py` | estadística, tablas, figuras, fichas de condiciones |
| `validation/results/unprocessed_spectroscopy/` | resultados |
| `tests/test_unprocessed_spectroscopy_audit.py` | 10 pruebas y 1 xfail estricto que documenta el defecto de §6.3 |

Contenido de `validation/results/unprocessed_spectroscopy/`:

| archivo | contenido |
|---|---|
| `audit.json` | auditoría de la Fase 1 |
| `e0.json` | E0 y estudio de precisión |
| `bounds_probe.json` | reproducción del defecto de §6.3 |
| `raw/*.jsonl.gz` | cada ajuste |
| `summary.json`, `summary.xlsx` | resúmenes |
| `*.csv[.gz]` | tablas por fase |
| `experiment_cards.json` | fichas de condiciones (Fase 8) |
| `figures/` | figuras |
| `gui_examples/` | libros XLSX para la GUI |

Reproducción:

```
.venv/bin/python -m validation.unprocessed_spectroscopy all --workers 28
```

Unos 6 minutos con 28 procesos y BLAS a 1 hilo. Las fases se reanudan desde
`raw/`.

En total se hicieron 11 652 tareas de campaña, más E0 y la sonda de límites:
32 005 ajustes completos de HM Fit (los 20 100 del bootstrap incluidos) y otros
tantos de la referencia independiente. No hubo excepciones de HM Fit. Ningún
ajuste fallido se excluyó en silencio: las tablas separan "convergidos" de
"todos los intentos".

---

## 1. Fase 1 — Condiciones efectivas de cálculo

### 1.1 Ruta de mínimos cuadrados ordinarios en HM Fit

Existe una ruta OLS completa, accesible desde la API y desde la GUI:

| opción (API / GUI) | valor | efecto verificado en el código y en `export_data` |
|---|---|---|
| `baseline_mode` / Baseline | `off` | `baseline_correct` devuelve una copia de Y; `baseline_vals` = 0 |
| `weighting_mode` / Weighting | `none` | todos los pesos son 1 (`weights` min = max = 1) |
| `efa_enabled` / EFA | `False` | `A_exp_used == A_exp_raw` bit a bit |
| `eps_solver_mode` / ε solver | `soft_penalty` | con `delta_mode=off` y `alpha=0` usa `_exact_soft_penalty_columns` |
| `mu` | `0` | penalización `0·Σmin(A,0)² = 0`; `mu_effective = 0` |
| `delta_mode` | `off` (derivado de soft_penalty en la GUI) | `lower_bound = None`: sin cotas |
| `alpha_smooth` | `0` | `alpha_effective = 0`; sin operador de suavizado |
| `weight_regularization_mode` | `legacy` (la GUI envía `None`, que equivale) | sin escalado de penalizaciones |
| canales | `All` | 31/31 canales; `nm` idéntico |
| multistart | 1 | un solo arranque: `initial_k` |
| modelo / algoritmo / optimizador | Free / Newton-Raphson / Powell | — |

**Advertencias sobre la ruta.**

* **`mu = 0` no es por sí solo garantía de OLS.**
  * Con `soft_bound` se impone una cota inferior relativa, aunque `mu = 0`.
  * `nnls_hard` impone no negatividad.
  * Solo `soft_penalty` sin delta ni suavizado da OLS.
* **Rama de ecuaciones normales.** Con `mu = 0`, `_exact_soft_penalty_columns`
  resuelve primero con `lstsq` (SVD). En las columnas con algún coeficiente
  negativo vuelve a resolver con `solve(CᵀC, CᵀY)`, porque
  `CᵀC + 0·diag = CᵀC`.
  * El resultado es matemáticamente el mismo, pero usa ecuaciones normales.
  * Aquí es inocuo: cond(C) = 22.9 y cond(CᵀC) = 526. La diferencia máxima
    con `lstsq` es de 5e-16 relativo, con 16 columnas afectadas con ruido de
    2e-4.
  * En un diseño mal condicionado perdería el doble de cifras que `lstsq`.
* **Sin cotas ni recorte.** Las absortividades negativas se conservan: hubo 20
  entradas negativas en el ajuste con ruido. No hay recorte posterior.
  * `eps_constraint_active = 20` cuenta esas entradas negativas, aunque no
    haya ninguna restricción activa. La etiqueta es engañosa, pero el valor
    no afecta al ajuste.
* **RMS.** El RMS informado coincide con el recalculado sobre la matriz
  ajustada (diferencia 0 a 3e-20).
* **Estado de incertidumbre.** Es `not_assessed`, sin la etiqueta de
  estimador restringido; la optimalidad interior queda `verified`.
* **La GUI produce exactamente esta configuración.** Se cargó la configuración
  en `SpectroscopyTab` y se recogió con `_collect_config()`. El ajuste
  resultante es idéntico al de la API: log β = 3.026911898783534 en los dos,
  con el mismo SE (prueba `test_gui_ols_settings_reproduce_the_api_fit`).

### 1.2 Matriz experimental recibida

* HM Fit lee la matriz del XLSX sin transformarla: `Y` = `Y_raw` bit a bit.
* La escritura del XLSX (openpyxl 3.1.5) guarda 16 cifras significativas, no
  las 17 necesarias. Entre el 37 % y el 40 % de las absorbancias vuelven con
  1 ulp de diferencia (máximo 5e-16 relativo).
* Es una propiedad del escritor, no de HM Fit. Es inapreciable: está 12
  órdenes de magnitud por debajo del menor ruido estudiado.

### 1.3 Requisitos de la Fase 1: comprobaciones

`audit.json` y `test_ols_configuration_is_effectively_unprocessed`:

| requisito | resultado |
|---|---|
| matriz idéntica | sí, salvo ≤ 1 ulp de la escritura (§1.2) |
| sin línea base | sí |
| pesos unitarios | sí |
| todos los canales | sí |
| sin EFA | sí |
| sin cotas | sí |
| sin recorte | sí |
| penalizaciones nulas | sí |
| sin regularización numérica apreciable | sí: `lstsq` sin rcond; pinv con rcond = 1e-10 solo en el cálculo del SE, con cond(C) ≈ 23 |
| RMS del ajuste realizado | sí |

---

## 2. Fase 2 — Sistema sintético e independencia del simulador

* **Sistema.**
  * H + G ⇌ HG con log β = 3, Htot = 1e-3 M y Gtot de 0 a 2e-3 M (10
    puntos), 1 cm.
  * 31 canales de 240 a 600 nm cada 12 nm; espectros gaussianos según el
    enunciado.
* **Simulador (`conc_1to1`).**
  * HG se calcula con la fórmula estable del enunciado.
  * H y G libres salen de su propia cuadrática con la raíz de signo adecuado,
    en lugar de Htot − HG cuando HG ≈ Htot. Ningún paso tiene cancelación.
  * No usa ningún código de HM Fit.
  * Contra aritmética decimal de 50 dígitos (biblioteca estándar `decimal`,
    sin dependencias nuevas), el error relativo máximo es de 3.1e-16 a
    3.1e-15 para log β de −1 a 12 en los diseños A y B. El balance de masa es
    ≤ 3.3e-15.
* **Matrices verdaderas.** Concentraciones totales y de equilibrio, ε, A,
  ruido, deriva, β y λ se guardan en las hojas `TRUE_*` de
  `gui_examples/*.xlsx` y se regeneran de forma determinista desde cada
  `data_spec` de `raw/`.

---

## 3. Fase 3 — E0: recuperación exacta sin ruido

12 arranques (0.10 … 5.90; nunca 3.0), límites [0, 6]. Datos `e0.json`;
figura `e0_error_vs_start.png`.

| x0 | log β recuperado | error | RMS | máx. residuo | err. rel. C | err. rel. E | nfev | iter. |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 3.000007899687035 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 0.50 | 3.0000078996856265 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 1.00 | 3.0000078996869988 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 1.50 | 3.0000078996872612 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 2.00 | 3.000007899687535 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 2.50 | 3.000007899687609 | +7.90e-6 | 5.1e-9 | 1.5e-8 | 4.5e-6 | 9.2e-6 | 40 | 2 |
| 3.50 | 3.000000000466531 | +4.67e-10 | 2.0e-12 | 1.7e-11 | 2.6e-10 | 5.4e-10 | 285 | 4 |
| 4.00 | 3.0000000004615126 | +4.62e-10 | 2.0e-12 | 1.7e-11 | 2.6e-10 | 5.3e-10 | 277 | 4 |
| 4.50 | 3.0000000004202185 | +4.20e-10 | 2.0e-12 | 1.7e-11 | 2.4e-10 | 4.8e-10 | 109 | 3 |
| 5.00 | 3.000000000446424 | +4.46e-10 | 2.0e-12 | 1.7e-11 | 2.5e-10 | 5.1e-10 | 208 | 4 |
| 5.50 | 3.0000000004746044 | +4.75e-10 | 2.0e-12 | 1.7e-11 | 2.7e-10 | 5.5e-10 | 207 | 4 |
| 5.90 | 3.0000000004631358 | +4.63e-10 | 2.0e-12 | 1.7e-11 | 2.6e-10 | 5.3e-10 | 205 | 4 |

En todos los arranques:
* el balance de masa máximo es de 1.1e-11 relativo;
* el estado es `success`, sin parámetros en límites;
* C tiene rango 3 y cond(C) = 22.9;
* el tiempo es de 0.04 a 0.24 s.

**Objetivos diagnósticos.** Solo los 6 arranques superiores a 3 cumplen los
cuatro objetivos (|Δlog β| ≤ 1e-8, RMS ≤ 1e-10, E ≤ 1e-7, C ≤ 1e-8). Los 6
inferiores se quedan en 7.9e-6.

**Qué limita la precisión.** Experimentos separados, con la misma función
objetivo de producción y sin cambiar el motor:

| variante | error de log β |
|---|---|
| Powell con tolerancias por defecto (= HM Fit) | 7.9e-6 (x0 < 3) / 4.6e-10 (x0 > 3) |
| misma función, Powell xtol = 1e-12, ftol = 1e-15 | 4.2e-10 … 4.9e-10 en los 12 arranques |
| C en forma cerrada en el mismo resolvedor lineal, Powell estricto | 3.6e-15 … 3.9e-13 |
| referencia independiente (§4) | 7.1e-15 |

1. **Tolerancia del optimizador exterior** (dominante).
   * Powell usa las opciones por defecto de SciPy (xtol = ftol = 1e-4), que
     HM Fit no expone.
   * El criterio de parada de ftol es relativo sobre el RMS. Desde abajo,
     Powell se detiene tras 2 iteraciones con RMS = 5e-9; desde arriba llega
     a 2e-12.
2. **Tolerancia de la especiación** (rtol = 1e-10). C de producción difiere de
   la forma cerrada entre 5e-13 y 7e-11 relativo.
   * Eso fija un suelo de F = 1.3e-21 en log β = 3, frente a 2.6e-29 en la
     referencia.
   * El resultado es un desplazamiento sistemático de +4.6e-10. El límite de
     resolución √(F_suelo/κ) es 3.2e-9.
3. **Sin efecto apreciable.**
   * Importación (§1.2): ±1 ulp.
   * Resolución lineal: ≤ 4e-16 frente a SVD.
   * Condicionamiento: cond(C) = 23; el jacobiano conjunto de 310 × 94 tiene
     rango completo.
   * Identificabilidad: un único mínimo en [0, 6].
   * Mínimos locales: ninguno en este sistema.

---

## 4. Fase 4 — Referencia matemática independiente

**Método.** Para cada log β, C en forma cerrada; Ê = `lstsq(C, A)` (SVD, sin
ecuaciones normales); F = ‖A − CÊ‖²_F. La minimización 1-D sigue tres pasos:
1. Rejilla de paso 0.01 en el intervalo de búsqueda (nunca a partir de la
   verdad); se cuentan los mínimos locales interiores.
2. Brent acotado entre los vecinos del mejor punto de la rejilla.
3. Pulido Gauss-Newton con el jacobiano exacto de Golub–Pereyra: dC por paso
   complejo de la forma cerrada.

**Resultados sin ruido.**
* log β = 3.000000000000007 (error 7.1e-15) y F = 1.1e-29.
* Error relativo de E: 7.3e-15; de C: 4.0e-15.
* Un único mínimo interior en la rejilla [0, 6].
* F(0) = 1.08e-3 y F(6) = 6.7e-3, sin regiones planas.

**HM Fit frente a la referencia.**
* La función objetivo de HM Fit coincide con la de referencia (F = RMS²·N)
  con un error relativo ≤ 1.2e-8 a más de 0.2 unidades del mínimo; en el mínimo, donde domina el
  suelo de especiación (`audit.json`, `production_vs_reference_profile`;
  figura `objective_profile_e0.png`).
* Con ruido, en los 2 500 ajustes de la campaña de la Fase 5 con σ ≤ 1e-3:

| magnitud | HM Fit − referencia |
|---|---|
| log β | ≤ 2.3e-5 (mediana 1e-7–5e-7); es la tolerancia de Powell |
| SE | mismo valor ± 4e-5 relativo para σ ≤ 2e-4; ± 2.5e-4 para σ = 1e-3 |
| absortividades | mismo `lstsq` en el log β respectivo |

**Grados de libertad.** 10 × 31 = 310 observaciones, 3 × 31 = 93
absortividades y 1 constante dan 216. El jacobiano conjunto de vec(CE)
respecto a (log β, E), de 310 × 94, tiene rango 94 en todos los conjuntos
de la campaña de ruido, con condición 1.7e6 sin escalar. La cuenta de 216
es válida.

---

## 5. Fase 5 — Ruido gaussiano homocedástico

Semillas propias de la auditoría: `SeedSequence([7202612, 1, nivel, rep])`
para el ruido y `[…, 2, nivel, rep]` para el arranque, uniforme en [0, 6].
Son independientes de la verdad y de las campañas anteriores.

**Coberturas.** Los intervalos son log β ± t₀.₅₊ₚ/₂,₂₁₆ · SE, con
multiplicadores 0.997 / 1.652 / 1.971 / 2.601; también se da ±2 SE (nominal
95.3 % con 216 g.l.). Los intervalos de las coberturas son de
Clopper–Pearson al 95 %.

**Cobertura sobre todos los intentos.** Cuenta los fallos como no cubiertos.
Coincide con la de convergidos: no hubo ningún fallo, ningún límite ni ningún
SE no finito en los 2 800 ajustes.

| σ (UA) | n | sesgo [IC95] | SD [IC95] | RMSE | SE medio / mediana | SE/SD | cob. 68 | 90 | 95 [IC] | 99 | ±2SE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-5 | 300 | −3.4e-5 [−1.3e-4, 6.1e-5] | 8.3e-4 [7.7, 9.1]e-4 | 8.3e-4 | 8.8e-4 / 8.8e-4 | 1.05 | .710 | .907 | .950 [.919, .972] | .990 | .950 |
| 5e-5 | 300 | −5.9e-4 [−1.1e-3, −8.6e-5] | 4.5e-3 | 4.5e-3 | 4.4e-3 / 4.4e-3 | 0.98 | .687 | .883 | .933 [.899, .959] | .987 | .937 |
| 1e-4 | 300 | +6.2e-4 [−3.7e-4, 1.6e-3] | 8.8e-3 | 8.8e-3 | 8.7e-3 / 8.7e-3 | 1.00 | .670 | .890 | .947 [.915, .969] | .993 | .953 |
| **2e-4** | **1000** | **+5.9e-5 [−1.0e-3, 1.1e-3]** | **0.0173 [.0166, .0181]** | 0.0173 | 0.0175 / 0.0175 | **1.01** | .689 | .896 | **.950 [.935, .963]** | .989 | .954 |
| 5e-4 | 300 | +1.7e-4 [−4.7e-3, 5.1e-3] | 0.0431 | 0.0431 | 0.0428 / 0.0429 | 0.99 | .670 | .887 | .950 [.919, .972] | .980 | .953 |
| 1e-3 | 300 | −3.3e-3 [−0.013, 0.006] | 0.0856 | 0.0855 | 0.0811 / 0.0829 | 0.95 | .643 | .820 | .900 [.860, .932] | .967 | .903 |
| 2e-3 | 300 | −0.027 [−0.044, −0.010] | 0.148 | 0.150 | 0.149 / 0.154 | 1.01 | .613 | .813 | .867 [.823, .903] | .923 | .873 |

* **Exactitud.** No hay sesgo apreciable para σ ≤ 1e-3.
  * Un IC del sesgo (σ = 5e-5) excluye el 0, con una magnitud de 0.13 SD.
    Con 7 niveles, que eso ocurra por azar es plausible (p ≈ 0.3).
  * Con σ = 2e-3 hay un sesgo de −0.027 (0.18 SD).
  * Fracciones por encima y por debajo de la verdad: 0.44–0.52.
* **Precisión e incertidumbre.**
  * El SE analítico de HM Fit (jacobiano de Kaufman) coincide con la SD
    empírica para σ ≤ 5e-4: SE/SD entre 0.98 y 1.05.
  * El SE con el jacobiano completo de Golub–Pereyra es idéntico (± 4e-5 para σ ≤ 2e-4; ± 2.5e-4 para σ = 1e-3).
  * Errores estandarizados con σ = 2e-4: media 0.02, SD 1.006, asimetría 0.12,
    curtosis en exceso 0.16; prueba KS frente a t(216), p = 0.67.
  * RMS/σ = 0.835, igual al valor esperado √(216/310) = 0.8347.
* **Linealización a bajo SNR.** Para σ ≥ 1e-3 (SE ≥ 0.08 unidades de
  log β):
  * z tiene colas pesadas (SD 1.23–1.30) y la cobertura cae al 90 % y al
    87 %;
  * con σ = 2e-3, 6 de 300 perfiles tienen dos mínimos, y Powell, con un
    solo arranque, se quedó en el no global en 4 de ellos.
  * Es la limitación esperada de un intervalo de Wald en un modelo no lineal
    a bajo SNR, no un error de cálculo.
* **Arranques múltiples** (`multistart`): 50 conjuntos con σ = 2e-4 y 20 en
  cada otro nivel, × 12 arranques; 2 040 ajustes, todos convergidos.
  * La dispersión máxima entre arranques es ≤ 1.6e-5 en todos los niveles, y
    la desviación respecto a la referencia es ≤ 1.6e-5. Es la tolerancia de
    Powell.
  * En esta submuestra no hay sensibilidad apreciable a la inicialización ni
    fallos de optimización. La variabilidad es experimental.
* **Bootstrap de residuos con reajuste completo** de HM Fit: 100 conjuntos
  con σ = 2e-4, B = 200, residuos centrados y reescalados por √(310/216),
  mismo arranque que el ajuste original. Ninguno de los 20 000 reajustes
  falló.

| magnitud | valor |
|---|---|
| SD bootstrap mediana | 0.01757 |
| SE analítico mediano | 0.01760 (SD_boot/SE = 1.01) |
| referencia | SD bootstrap idéntica (± 1e-4 rel.) |
| cobertura percentil 95 % | 0.92 [0.85, 0.96] |
| cobertura 68 % | 0.69 |
| cobertura 99 % | 0.98 |
| t con SD bootstrap | 0.94 |

* **Sin correcciones empíricas.** No se aplicó ninguna corrección empírica
  a los SE.

---

## 6. Fase 6 — Dependencia del valor verdadero

* **Constantes:** log β de 1 a 7. Límites comunes [−1, 9]; arranques
  uniformes en [−1, 9]; 8 arranques sin ruido y 300 realizaciones con ruido
  por sistema.
* **Diseño A:** Htot = 1e-3 M y Gtot de 0 a 2e-3 M; σ = 2e-4.
* **Diseño B:** Htot = 1/K y Gtot de 0 a 2·Htot; σ = 2e-4.
* **B-SNR:** las concentraciones de B con σ = 2e-4·(Htot/1e-3), de modo que la
  relación señal/ruido es constante.

**Qué es físicamente representativo.**
* El diseño A es físicamente realista para todas las K (A_máx ≈ 1.7–2.1).
* En el diseño B, log β = 1–2 da absorbancias de 178 y 18, imposibles con
  1 cm: son controles matemáticos. Con log β ≥ 5 (A_máx ≤ 0.018), la señal
  queda por debajo de lo útil frente a σ = 2e-4.
* B-SNR es un control puramente matemático.

### 6.1 Resultados

Figuras `dependence_on_log_beta.png` y `dependence_profiles.png`.

| sistema | A_máx | sensibilidad ‖∂r/∂logβ‖ | SE previsto | sin ruido: máx \|err\| HM | con ruido: convergidos / en límite | sesgo | SD | SE medio | cob. 95 | cob. 95 (todos) |
|---|---|---|---|---|---|---|---|---|---|---|
| A/1 | 1.65 | 4.1e-6 | 49 | 4.5e-6 | 137 / 163 | (2.5) | 1.4 | 163 | — | .377 |
| A/2 | 1.66 | 1.5e-3 | 0.137 | 2.6e-6 | 300 / 0 | −0.020 | 0.142 | 0.145 | .977 | .977 |
| A/3 | 1.78 | 0.0114 | 0.0175 | 2.4e-5 | 300 / 0 | −3e-4 | 0.0178 | 0.0174 | .957 | .957 |
| **A/4** | 2.03 | 0.135 | 0.0015 | **1.9** | 300 / 0 | **−1.28** | **0.90** | 0.064 | **.003** | **.003** |
| A/5 | 2.09 | 0.125 | 0.0016 | 1.6e-5 | 300 / 0 | +1e-4 | 0.0015 | 0.0016 | .967 | .967 |
| A/6 | 2.10 | 0.032 | 0.0062 | 2.5e-6 | 300 / 0 | +4e-4 | 0.0064 | 0.0062 | .943 | .943 |
| A/7 | 2.10 | 0.0039 | 0.052 | 6.8e-7 | 300 / 0 | +0.006 | 0.054 | 0.053 | .957 | .957 |
| B/1 | 178 | 1.14 | 1.7e-4 | 1.3e-5 | 300 / 0 | +1e-5 | 1.7e-4 | 1.7e-4 | .947 | .947 |
| B/2 | 17.8 | 0.114 | 0.0018 | 2.6e-5 | 300 / 0 | +3e-5 | 0.0019 | 0.0018 | .937 | .937 |
| B/3 | 1.78 | 0.0114 | 0.0175 | 2.4e-5 | 300 / 0 | −9e-5 | 0.0179 | 0.0175 | .953 | .953 |
| B/4 | 0.18 | 1.1e-3 | 0.175 | 1.8e-5 | 300 / 0 | −0.023 | 0.148 | 0.147 | .860 | .860 |
| B/5 | 0.018 | 1.1e-4 | 1.75 | 1.9e-6 | 300 / 0 | −0.39 | 1.44 | (2e7) | — | — |
| B/6 | 0.0018 | 1.1e-5 | 17.5 | 2.6e-6 | 258 / 42 | −3.2 | 3.0 | (6e9) | — | — |
| B/7 | 1.8e-4 | 1.1e-6 | 175 | 1.5e-5 | 258 / 42 | −2.8 | 3.0 | (3e10) | — | — |
| B-SNR/1…7 | 178 … 1.8e-4 | (∝ Htot) | 0.0175 | — | 300 / 0 en todos | ≤ 2.2e-3 | 0.016–0.0185 | 0.0174–0.0175 | .923–.960 | .923–.960 |

### 6.2 Diseño frente a algoritmo

* **B-SNR.** Con relación señal/ruido constante, el estimador es exacto y bien
  calibrado en todo el intervalo de log β = 1 a 7:
  * SE de 0.0175 constante y SD de 0.016–0.0185;
  * cobertura del 92–96 %;
  * sesgo ≤ 2e-3.

  La pérdida de identificabilidad del diseño B es solo pérdida de señal:
  A_máx ∝ Htot = 1/K.
* **Diseño A, log β = 1** (K·Htot = 0.01). La columna de HG es casi
  proporcional a la de G, porque HG ≈ K·Htot·G con Htot constante.
  * cond(C) = 4.3e4 y condición del jacobiano conjunto de 1e9.
  * Sensibilidad de 4e-6, con un SE previsto de 49 unidades de log β.
  * La constante no es identificable con este diseño: 163/300 ajustes acaban
    en el límite, y la referencia en 185/300.
* **Diseño A, log β = 2.** Débil: SE = 0.14, bien calibrado.
* **Diseño A, log β = 7.** El perfil se aplana hacia el límite
  estequiométrico (SE = 0.05).
* **Mejor información en el diseño A.** Está en log β = 4–5 (SE ≈ 0.0015).
* **Sin ruido.** HM Fit recupera la constante en todos los sistemas y
  arranques (≤ 2.4e-5) excepto en A/4.

### 6.3 Defecto: Powell acotado en un mínimo local con estado `valid`

* **Observación.** En el diseño A con log β = 4, sin ruido, los 8 arranques
  terminan lejos de 4, en 2.13, 3.26, 4.195 y otros valores.
  * Todos informan "Optimization terminated successfully" y
    `scientific_status = valid`.
  * Su RMS es de 1.5e-3 a 4.8e-3, frente a 1.4e-16 de la referencia.
  * Con ruido, 299/300 ajustes acaban con una F peor que la de la
    referencia, todos `valid`; en 52 casos se devuelve el arranque sin
    cambios. La referencia, en cambio, tiene sesgo −1e-4 y SD 0.0014, igual
    al SE previsto.
* **Reproducción** (`bounds_probe.json` y `test_bounded_powell_recovers_noise_free_log_beta_4`,
  xfail estricto).
  * Recuperaciones (|err| ≤ 1e-4) de 8 arranques sin ruido según la caja;
    "v" cuenta los ajustes no recuperados pero declarados válidos:

| log β | [−1, 9] | [0, 6] | [0, 9] | [−1, 7] | sin límites |
|---|---|---|---|---|---|
| 3 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| 4 | **0/8 (8 v)** | 8/8 | 8/8 | 8/8 | 7/8 (1 v) |
| 5 | 8/8 | 8/8 | 8/8 | 8/8 | 5/8 (3 v) |
| 6 | 8/8 | 8/8 | 8/8 | 8/8 | 7/8 (1 v) |

  * Las cajas que excluyen la verdad o la tienen en el borde no son fallos:
    log β = 7 con [0, 6], y log β = 1–2 con [2, 6].
* **Mecanismo.** Traza de SciPy en `bounds_probe.json`:
  1. Con límites finitos, la búsqueda lineal de Powell (SciPy 1.17) opera
     sobre todo el segmento factible. Empieza en los puntos de sección áurea
     de [−1, 9] (2.82 y 5.18), no en un entorno de x0.
  2. El perfil exacto, sin ruido, tiene un mínimo local falso en 2.13
     (F = 7.2e-3) y un mínimo global estrecho en 4.0. F crece de 0 a 1.8e-6
     en ±0.01 y a 7e-4 en ±0.2.
  3. Brent converge a 2.13 aunque F(x0 = 3.26) = 4.65e-3 sea menor que
     F(2.13) = 4.81e-3. Powell devuelve un punto peor que el inicial.
  4. El registro del mejor punto de HM Fit devuelve entonces x0 sin cambios.
  5. Sin límites, el paso inicial unitario lleva a 4 con 133 evaluaciones;
     con [0, 6], a 4.00002 con 36.
* **Alcance.**
  * Depende de la geometría del perfil, de la caja y del arranque.
  * En el sistema 1:1 de referencia (log β = 3, [0, 6]) no apareció en
    ninguno de los 4 840 ajustes de la campaña de ruido y el multistart.
  * Sí está en todas las cajas anchas probadas para log β = 4.
  * Hay variantes sin límites en log β = 5–6.
  * El estado científico de P0.3 no puede detectarlo: no comprueba si el
    mínimo es global ni si se mejoró respecto al arranque.
* **Corrección.** No se corrigió. Es un hallazgo del motor que espera
  decisión (§9).

---

## 7. Fase 7 — Comparación emparejada con la campaña confirmatoria

* **Semillas y datos.** Semillas 1001–1060, con los mismos sorteos y en el
  mismo orden que el generador golden:
  * ruido base de 2e-4;
  * ruido de cola de 1.5e-3 en λ ≥ 450 nm en las semillas impares;
  * deriva linspace(0.020, −0.010).
  * Las unidades varían por semilla (M, mM, µM según semilla mod 3).
  * La especiación es en forma cerrada.
* **Arranques.** Mismos arranques independientes de la verdad para C0–C4r:
  uniforme en [0, 6] − p, con la semilla `[…, 7, semilla]`.
* **C4.** Son los resultados almacenados, sin modificar. Aquellos ajustes
  arrancaron en la constante verdadera.
* **C4r.** Es la configuración histórica (línea base 450–600 nm, pesos std,
  soft_bound, delta relativo 0.005, dimensionless_v1 con μ̃ = 1e-2 y α̃ = 0)
  sobre los datos C3, con los arranques independientes.

| grupo | sesgo [IC95] | SD | RMSE | SE medio | SE/SD | cob. ±2SE [IC] | cob. t95 | \|err\| ≤ 0.05 | err. rel. E (físico) | err. rel. E equivalente |
|---|---|---|---|---|---|---|---|---|---|---|
| C0 ideal | 0 (\|err\| ≤ 7.9e-6; 35/60 > 1e-8 por la parada de Powell, §3) | — | 6.0e-6 | — | — | (sin sentido sin ruido) | — | 1.000 | 9e-6 | 9e-6 |
| C1 ruido homogéneo | −0.0006 [−0.0060, 0.0048] | 0.0208 | 0.0207 | 0.0174 | 0.84 | 0.917 [0.816, 0.972] | 0.917 | 0.967 | 0.015 | 0.015 |
| C2 + ruido de cola | −0.0001 [−0.0055, 0.0053] | 0.0209 | 0.0207 | 0.0528 | 2.53 | 0.950 [0.861, 0.990] | 0.950 | 0.967 | 0.018 | 0.018 |
| C3 + deriva (bruto) | −0.0001 [−0.0055, 0.0053] | 0.0209 | 0.0207 | 0.0528 | 2.53 | 0.950 [0.861, 0.990] | 0.950 | 0.967 | **0.037** | 0.018 |
| C4r procesamiento histórico | **+0.0154 [0.0084, 0.0223]** | 0.0270 | 0.0309 | 0.0211 | 0.78 | **0.733 [0.603, 0.839]** | 0.733 | 0.883 | 0.0076 | 0.034 |
| C4 histórico almacenado | +0.0154 [0.0084, 0.0223] | 0.0270 | 0.0309 | 0.0211 | 0.78 | 0.733 | 0.733 | 0.883 | — | — |

Diferencias emparejadas de log β (n = 60):

| comparación | factor cambiado | diferencia media | SD | máx. \|·\| | causal |
|---|---|---|---|---|---|
| C1 − C0 | ruido homogéneo | −0.0006 | 0.0208 | 0.068 | sí (un factor) |
| C2 − C1 | ruido de cola | +0.0005 | 0.0013 | 0.0065 | sí |
| C3 − C2 | deriva | −4e-9 | 4e-8 | 1.8e-7 | sí |
| C4r − C3 | procesamiento completo | +0.0155 | 0.025 | 0.079 | sí para el conjunto del procesamiento; no separa sus componentes |
| C4 − C4r | arranque en la verdad frente a independiente | +1e-6 | 7e-6 | 3e-5 | sí |

* **Deriva.** Es exactamente CΔε con Δε = (20, −15, 5) M⁻¹cm⁻¹. Sin
  restricciones, los espectros la absorben por completo:
  * log β no cambia (≤ 1.8e-7);
  * el ajuste de los datos brutos es igual;
  * las absortividades recuperadas son las equivalentes: un error del 1.8 %
    frente a ε + Δε, pero del 3.7 % frente a las físicas.
  * Un RMS excelente no garantiza aquí espectros físicos correctos.
* **Ruido heterogéneo.** Apenas cambia log β, porque la cola casi no absorbe.
  Pero el SE de OLS usa un s² combinado, que supone homocedasticidad:
  * en los conjuntos con cola el SE es de 0.088 frente a una SD de 0.021
    (cinco veces mayor, cobertura del 100 %: conservador);
  * en los conjuntos sin cola, SE 0.0173 frente a SD 0.0209, con cobertura
    del 90 %.
* **El 73 % no persiste sin procesamiento.**
  * Sin procesamiento, la cobertura de ±2 SE es del 95 % en C2/C3 (n = 60) y
    del 95.4 % en la campaña de 1 000 realizaciones.
  * El procesamiento histórico (C4r) reproduce exactamente el 73.3 % y un
    sesgo de +0.015, con los mismos datos y arranques.
  * El arranque en la verdad de la campaña histórica no influyó: C4 = C4r
    hasta 3e-5.

---

## 8. Fase 8 — Fichas de condiciones y ejemplos para la GUI

Hay una ficha por experimento con los 25 campos pedidos, en
`experiment_cards.json` y en la hoja `experiment_cards` de `summary.xlsx`.
Campos comunes a todos los experimentos OLS:

| campo | valor |
|---|---|
| 1 modelo | H + G ⇌ HG, β = [HG]/([H][G]); las tres especies absorben |
| 4 límites | [0, 6] (E0, ruido, C0–C4r: [0, 6] − p); [−1, 9] en la Fase 6 |
| 6 unidades | M (C0–C4: M/mM/µM por semilla mod 3, como la campaña confirmatoria) |
| 8 λ | 240–600 nm, 12 nm, 31 canales |
| 9 ε simuladas | gaussianas H 265/1200/22, G 320/800/26, HG 350/1600/30 |
| 12 línea base | solicitada off; efectiva off |
| 13 pesos | solicitados none; efectivos 1 |
| 14 EFA | desactivado; A_exp_used = A_exp_raw |
| 15 restricciones | ninguna (soft_penalty con mu = 0 = OLS exacto) |
| 16 penalizaciones | mu = 0, alpha = 0, delta off (efectivos) |
| 17 regularización | legacy; mu_eff = alpha_eff = 0 |
| 18 algoritmos | especiación Newton-Raphson (núcleo HM Fit); Powell (SciPy, opciones por defecto); lstsq |
| 19 tolerancias | especiación rtol 1e-10; Powell xtol = ftol = 1e-4 (no configurables) |
| 20 parámetros | refinado: log β; lineales (perfilados): 3 × 31 ε; fijos: totales |
| 23 código | `b613159` (motor), Python 3.14.10, numpy 2.4.2, scipy 1.17.1 |

### Ejemplos para la GUI

Están en `validation/results/unprocessed_spectroscopy/gui_examples/`. Las hojas
`Spectra` y `Conc` son las de datos. Las hojas `TRUE_*` (ε verdaderas y
equivalentes, C de equilibrio, absorbancia sin ruido, ruido, deriva y
parámetros) son solo para evaluar: HM Fit lee únicamente las hojas que se
seleccionan.

| archivo | datos | resultado de HM Fit desde x0 = 1.0 |
|---|---|---|
| `E0_noise_free.xlsx` | sin ruido | log β = 3.0000079 (error de 7.9e-6 por la tolerancia de Powell; §3) |
| `E1_noise_2e-4.xlsx` | σ = 2e-4 | log β = 3.0269 ± 0.0170 |
| `E2_noise_2e-4_drift.xlsx` | σ = 2e-4 + deriva (semilla 1001, sin ruido de cola) | log β = 3.0123 ± 0.0167; E físico 3.6 %, E equivalente 1.4 % |

**Pasos en la pestaña Spectroscopy.**
1. **Select Excel File** → elegir el archivo; **Spectra Sheet Name** =
   `Spectra`; **Concentration Sheet Name** = `Conc`.
2. **Column names**: marcar `H` y `G`. Receptor = H, Guest = G.
3. **Channels** = `All`. **EFA**: sin marcar.
4. **Baseline** = `Off`. **Weighting** = `none`.
5. **ε solver** = `soft_penalty`, **mu** = `0`, **alpha_smooth** = `0`.
   **delta_rel** no se usa: con soft_penalty, delta queda off. No elegir
   `soft_bound` ni `nnls_hard`, porque imponen cotas aunque mu = 0.
6. **Modelo.** Dos componentes y una especie compleja con fila
   estequiométrica `1 1` (HG). Ninguna especie no absorbente.
7. **Model settings** = `Free`, **Algorithm** = `Newton-Raphson`,
   **Optimizer** = `powell`.
8. **Parámetro** log β: valor inicial (p. ej. 1.0, nunca el verdadero), Min
   = 0, Max = 6. Multi-start = 1.
9. **Process.** Comparar log β, SE y espectros con las hojas `TRUE_*`.

Que estos ajustes producen la misma configuración y el mismo resultado que la
API está comprobado por `test_gui_ols_settings_reproduce_the_api_fit`. La
interacción manual con ratón no se ejecutó en esta auditoría.

---

## 9. Respuestas a las preguntas científicas

1. **¿Recupera las constantes con datos exactos y sin procesamiento?** Sí, en
   el sistema de referencia, desde los 12 arranques. Excepción: el defecto de
   §6.3, que depende de la caja y del arranque.
2. **¿Con qué precisión?**
   * 4.6e-10 en log β desde arranques superiores a la verdad.
   * 7.9e-6 desde arranques inferiores, por la parada de Powell con su
     tolerancia por defecto.
   * El límite intrínseco de la especiación (rtol = 1e-10) es de unos 5e-10.
     La referencia alcanza 7e-15.
3. **¿Recupera las absortividades?** Sí, con un error relativo de 5e-10 a
   9.2e-6 que sigue al error de log β. Con deriva recupera las absortividades
   equivalentes, no las físicas (§7).
4. **¿Depende de las constantes iniciales?**
   * En la precisión numérica, sí (7.9e-6 frente a 4.6e-10).
   * En el resultado estadístico del sistema de referencia, no: la
     dispersión entre 12 arranques es ≤ 1.6e-5, frente a un SE ≥ 8.8e-4.
   * En perfiles con un mínimo local falso y caja ancha (A/4), sí, y de forma
     grave (§6.3).
5. **¿Coincide con la referencia independiente?** Sí, dentro de la tolerancia
   de Powell (≤ 2.3e-5 en log β) y con el mismo SE (± 4e-5 relativo con σ ≤ 2e-4).
   Discrepan solo cuando HM Fit termina en un mínimo no global: A/4, y
   perfiles multimodales a bajo SNR.
6. **¿Hay sesgo sistemático con ruido gaussiano independiente?** No para
   σ ≤ 1e-3: |sesgo| ≤ 0.13 SD, y los IC incluyen el 0 en 5 de 6 niveles.
   Con σ = 2e-3 aparece un sesgo de −0.027 (0.18 SD), por la no linealidad a
   bajo SNR.
7. **¿Coincide la precisión empírica con los SE?** Sí: SE/SD entre 0.95 y 1.05
   en todos los niveles; bootstrap SD/SE = 1.01.
8. **¿Se recupera la cobertura nominal del 95 %?** Sí para σ ≤ 5e-4: 93.3–95.0 %,
   con todos los IC conteniendo el 95 %. Con σ = 1e-3 y 2e-3 baja al 90 % y
   al 87 %: la linealización deja de ser válida.
9. **¿Persiste el 73 % sin procesamiento?** No. Es del 95 % sin procesamiento
   y se reproduce exactamente (73.3 %) al aplicar el procesamiento histórico a
   los mismos datos.
10. **¿Influye la deriva?** No influye en log β ni en el ajuste de los datos.
    Sí en los espectros: son los equivalentes, con un error físico del 3.7 %
    frente al 1.8 % equivalente.
11. **¿Influye el ruido heterogéneo?** Apenas en log β. Sí en el SE: el s²
    combinado de OLS lo sobreestima unas 5 veces en los conjuntos con cola, y
    la cobertura resulta conservadora.
12. **¿Qué problemas corresponden al diseño experimental?**
    * La unión débil con Htot fijo (A/1 no identificable, A/2 débil).
    * La unión muy fuerte (A/7).
    * La señal insuficiente del diseño B con log β ≥ 5, que B-SNR demuestra
      que es solo SNR.
    * El SNR bajo en general (σ ≥ 1e-3 en el sistema de referencia).
13. **¿Qué problemas corresponden al procesamiento espectral?** El sesgo de
    +0.015 y la cobertura del 73 % de la campaña confirmatoria, con SE/SD de
    0.78. Esta auditoría atribuye el efecto al procesamiento en conjunto: no
    separa línea base, pesos, soft_bound y μ.
14. **¿Qué problemas corresponden realmente al motor matemático?**
    * **(a) Defecto.** Powell con límites finitos puede terminar en un mínimo
      local falso, o devolver el arranque, con estado `valid` (§6.3).
    * **(b) Precisión numérica.** Las tolerancias por defecto de Powell, no
      configurables, limitan la precisión a unos 1e-5. Es estadísticamente
      inapreciable (≤ 2 % del SE más pequeño estudiado), pero impide la
      exactitud de 1e-8 desde la mitad de los arranques.
    * **(c) El estado científico no detecta mínimos locales.**
    * **(d) Detalles menores.**
      * La rama de ecuaciones normales con mu = 0 es inocua aquí.
      * La etiqueta `eps_constraint_active` es engañosa sin restricción
        activa.
      * El SE de Wald pierde validez a bajo SNR; es una propiedad del
        estimador, no un error.
    * No se encontraron errores en la especiación, la proyección variable,
      la resolución lineal, el cálculo del RMS ni el cálculo del SE en
      condiciones OLS.
15. **¿Qué modificaciones al código están justificadas por la evidencia?**
    Propuestas, sin implementar:
    1. **Optimizador exterior (prioridad alta).**
       * Para parámetros acotados, una búsqueda lineal local, o un escaneo
         del perfil y una búsqueda local, en lugar de la búsqueda de Powell
         sobre todo el segmento.
       * Como mínimo, no aceptar un resultado con F mayor que F(x0), y
         avisar cuando el optimizador no mejora el arranque.
       * Evidencia: §6.3, `bounds_probe.json` y el xfail estricto.
    2. **Estado científico.** Un diagnóstico de unicidad del mínimo
       (escaneo de perfil barato en 1-D, o un multistart corto) que rebaje
       `valid` cuando exista un mínimo mejor.
    3. **Tolerancias.** Exponer o endurecer xtol y ftol de Powell, o pasar a
       un criterio sobre el gradiente proyectado del perfil. Beneficio
       numérico, no estadístico.
    4. **Incertidumbre.** Ofrecer intervalos de perfil de verosimilitud o
       bootstrap a bajo SNR, y una advertencia cuando SE ≳ 0.05 unidades de
       log β. Con ruido heterogéneo, el SE de OLS no es válido: hacen falta
       pesos por varianza conocida, no pesos `std` empíricos.
    5. **Procesamiento.** Antes de corregir nada, descomponer C4r factor a
       factor con este mismo arnés, para atribuir el +0.015 a línea base,
       ponderación, cota o μ.
    6. **Menores.**
       * Usar `lstsq` también en la rama mu = 0 del resolvedor soft_penalty.
       * Renombrar o aclarar `eps_constraint_active`.
    * No está justificado cambiar la especiación, la proyección variable ni
      el cálculo del SE en condiciones OLS.

### Conclusiones por eje

* **Exactitud.** Sin procesamiento, sin sesgo apreciable hasta σ = 1e-3 en
  el sistema de referencia. El sesgo histórico de +0.015 procede del
  procesamiento.
* **Precisión.** Igual a la teórica (SE de proyección variable) en todos los
  regímenes con SNR suficiente. Numéricamente, de 1e-5 a 5e-10 según el
  arranque.
* **Robustez.** Buena en el sistema de referencia: ningún fallo en los 4 840 ajustes de ruido y multistart. Insuficiente frente a perfiles con un mínimo
  local falso y cajas anchas: Powell acotado (§6.3), con estado `valid` en
  todos los casos.
* **Identificabilidad.** La determinan el diseño (K·Htot) y la SNR, no el
  algoritmo. B-SNR da la misma precisión en log β de 1 a 7.
* **Incertidumbre estadística.** El SE analítico es correcto y la cobertura
  es nominal para σ ≤ 5e-4. Es anticonservadora a bajo SNR, y engañosa (en
  cualquier dirección) con ruido heterogéneo bajo OLS. La cobertura del 73 %
  no es un defecto del motor, sino del estimador procesado.
