# HM Fit — Consolidación científica definitiva previa al módulo de termodinámica

**Rama:** `fix/final-scientific-consolidation`, creada desde `a207cb9`. Se publicó
la rama para CI. No se fusionó con `main`, no hay etiquetas ni versión nueva, no
se usó ACARUS y no se empezó el módulo termodinámico.

Documentos de detalle:
* `docs/SPECIATION_NUMERICAL_METHODS.md`
* `docs/DIMENSIONLESS_REGULARIZATION.md`
* `docs/SCIENTIFIC_ACCEPTANCE.md`
* `docs/VALIDATION_MATRIX.md`

## 1. Resumen

* **Especiación (P0).** El núcleo nuevo, compartido por NR y LM, converge componente
  por componente en términos relativos y trata los ceros exactos como ceros.
  * En 1200 sistemas aleatorios, contrastados con una referencia de 50 dígitos,
    no hay ningún resultado erróneo ni ninguna excepción en 7676 resoluciones.
  * Con los resolvedores de a207cb9, los mismos sistemas dan 4305 resultados
    erróneos, LM incluido: LM devolvía resultados incorrectos sin avisar.
* **Sin éxitos falsos (P0.3).** Cada ajuste de espectroscopía o RMN informa de
  campos de estado separados y de una verificación independiente del balance de
  materia. Un resultado inválido no muestra incertidumbres.
* **Regularización (P1.1–P1.3).**
  * `dimensionless_v1` es invariante a la unidad y a la escala de los pesos (hasta
    1e-11) y no depende de la resolución espectral.
  * Es opcional: `legacy` sigue siendo la convención por defecto.
  * El diagnóstico ya no afirma más de lo que mide.
* **Aceptación (P1.4).**
  * El criterio histórico sigue fallando (3/3); es un verdadero negativo y se
    conserva.
  * El caso α = 0.02 es ahora una prueba explícita de detección de
    sobrerregularización.
  * La prueba positiva preregistrada se **acepta** en 60 conjuntos
    confirmatorios, con α̃ = 0 elegido por calibración: el suavizado no aporta
    beneficio en este diseño.
* **Derivadas (P1.6).** 78/78 comprobaciones de dC/dlogK y de los jacobianos VarPro
  coinciden con diferencias finitas adaptativas (error relativo máximo 1.4e-8).
* **Defectos corregidos.** Cuatro defectos reales del resolvedor interior de
  absortividades y de su comprobación de optimalidad. Aparecieron en la propia
  validación.
* **Rendimiento (P2.2).** Las pruebas comunes tardan un 22 % más que en a207cb9.
  La causa está investigada y documentada (§11).

## 2. Línea base (a207cb9)

Árbol de trabajo limpio de a207cb9 en este equipo (Python 3.14.10, numpy 2.4.2,
scipy 1.17.1, pandas 3.0.1, PySide6 6.10.2):

| conjunto | resultado |
|---|---|
| regresión | 962 superadas, **1 fallo** (prueba humo de campaña, causa en §10), 16 xfail; 211 s |
| aceptación | 3 fallos (criterio histórico) |
| CI 49390778659 | Linux, Windows y JAX superados; aceptación en rojo |

Los casos P0 se reprodujeron en `validation/results/p0_speciation_cases_before.json`.

## 3. P0.1 — Convergencia por componente

La convergencia exige |r_i| ≤ rtol·max(|T_i|, Σ|M_ij|c_j) para cada componente,
con rtol = 1e-10 por defecto y suelo de redondeo 4(s+1)ε. El tamaño del paso ya
no forma parte del criterio. La iteración es un Newton en forma log-balance con
región de confianza adaptativa, Armijo sobre el mérito y sobre el potencial
convexo, barridos coordenados exactos como respaldo y un pulido de especies.
LM comparte el núcleo.

| caso (H, G, log K) | a207cb9 NR | a207cb9 LM | rama |
|---|---|---|---|
| A (0.1, 5e-12, 1) | error 100 % en M/mM/µM | 100 % (M) | ≤ 3.7e-11 |
| B (1e-9, 1e-9, 7) | 2 % (M) | 2 % (M) | ≤ 1.5e-10 |
| C (1e-10, 1e-10, 9) | 19 % (M) | 19 % (M) | ≤ 1.1e-13 |
| D (1e-3, 1e-9, 9) | excepción (M) | 0.9 % (M) | ≤ 3.9e-11 |

## 4. P0.2 — Ceros exactos

* Solo se reduce una componente con total exactamente 0 cuya fila es no
  negativa. Las filas con signo (protones) no se reducen nunca.
* Un total negativo en una fila no negativa es infactible y se rechaza.
* Un total positivo diminuto se conserva.
* El caso Z da ceros exactos en las tres unidades; en a207cb9 lanzaba una
  excepción o dejaba "ceros" no nulos.
* Las derivadas se calculan sobre el sistema reducido: las especies ausentes
  tienen derivada exactamente cero y se rechazan los ceros no demostrados.

## 5. P0.3 — Sin éxitos falsos

`scientific_status_v1` incluye los campos:
* `optimizer_success`;
* `speciation_converged`;
* `mass_balance_valid` (recálculo independiente de T − Mc, ≤ 1e-8 relativo);
* `inner_solver_converged`;
* `physical_solution_valid`;
* `scientific_status` (valid / valid_with_warnings / not_verified / invalid);
* `uncertainty_status`;
* diagnósticos (peor componente y punto, puntos inválidos, constantes en límites,
  evaluaciones rechazadas, motivos).

Aparece en la consola y el registro de la GUI, el JSON de resultados, la hoja
XLSX `Scientific_status` y el indicador de ajuste de la GUI, que muestra un
resultado inválido como fallido. Un resultado inválido no tiene SE ni % de
error. Se aplica a espectroscopía y RMN; ácido-base y cinética tienen sus
propios motores (§12).

## 6. P1.1–P1.2 — `dimensionless_v1` y operador continuo

* μ_eff = μ̃·d_ref y α_eff = α̃·d_ref·n_λ. d_ref es la media por canal de
  λmax(Tᵀdiag(W²)T), calculada a partir de los **totales**: es fija para cada
  conjunto de datos, no se divide por una curvatura débil y la función objetivo
  no cambia durante la optimización externa.
* L discretiza ∫(a″)² sobre la coordenada normalizada. Es exacto para
  cuadráticas en mallas irregulares, admite cualquier orden y rechaza canales
  repetidos o no finitos.
* `export_data["regularization"]` registra los valores introducidos por el
  usuario y los efectivos. El bootstrap de la GUI reconstruye el estimador
  efectivo a partir de ese bloque.
* Sin ruido y con regularización fija, log β con `dimensionless_v1` es 3.0348–3.0359
  entre 31 y 481 canales; con la convención absoluta va de 3.25 a 3.00005.
* Con ruido, la dispersión baja con n mientras la media se mantiene. Así se
  separa el efecto de discretización de la ganancia de información.
* Invariancia a la unidad y a los pesos: ≤ 5e-11 con `dimensionless_v1` y 0.08
  con la absoluta.
* `legacy` y `absolute` no cambian y `legacy` sigue siendo la convención por
  defecto. El cambio de valor por defecto y su exposición en la GUI quedan a
  decisión del propietario.

**Hallazgo.** La convención no vuelve inocuo el suavizado. En el diseño golden,
log β se desplaza 0.016 con α̃ = 1e-12, cuando la atenuación de los espectros es
de solo 2e-7. La penalización resuelve la dirección casi colineal de los datos,
que es la que identifica K (λmin/λmax ≈ 1e-6). Es una propiedad del estimador
penalizado: la convención absoluta se comporta igual.

## 7. P1.3 — Diagnóstico de dominancia

El diagnóstico informa por separado de:
* la curvatura máxima de los datos, la mínima y el rango efectivo;
* `rho_alpha` (modo de mayor frecuencia frente a la mejor dirección; aviso si es > 1);
* `rho_alpha_weak`, una cota conservadora;
* si las penalizaciones están activas: μ se declara inactiva si no hay
  coeficientes negativos, y entonces `rho_mu` no se presenta como medida de sesgo;
* el efecto realizado frente a mínimos cuadrados sin penalizar;
* la atenuación de la estructura espectral estimada.

L se descompone una sola vez. El aviso indica que no es un sesgo medido.

## 8. P1.4 — Aceptación

* **Criterio histórico.** Se conserva intacto; falla en las semillas 1, 2 y 3.
* **Detección de sobrerregularización.**
  `test_golden_absolute_alpha_is_detected_as_over_regularization` (3/3) exige
  que el detector dispare, que el cambio de ajuste supere el 10 %, que la
  atenuación supere el 30 % y que |log β − 3| > 0.25.
* **Prueba positiva preregistrada.** El protocolo se registró en commit antes de
  generar los datos de calibración y confirmatorios.
  * Datos: desarrollo con las semillas 1–3, calibración con 101–140 y
    confirmación con 1001–1060.
  * Calibración: elige **α̃ = 0**. Los α̃ ≤ 1e-13 son admisibles pero nunca mejoran
    los espectros; con α̃ ≥ 1e-12 la constante se desplaza alrededor de 1 SE y los
    espectros empeoran.
  * Confirmación: **aceptada**. Se cumplen los 12 criterios y la invariancia de
    unidades: recuperación del 100 % dentro de 0.05 con bajo ruido, error medio
    0.011, RMS/ruido 0.98, error espectral 0.005, balances, límites, optimalidad
    interior, identificabilidad y estado de incertidumbre.
  * Informativo: solo el 73 % de los errores cae dentro de 2 SE. El SE analítico no
    es válido para este estimador restringido, y así lo declara su estado.
* **Desviaciones registradas.** La calibración se ejecutó tres veces porque las dos
  primeras usaban un resolvedor interior defectuoso (§10). La regla, la rejilla y
  las semillas no cambiaron, y la α̃ elegida fue la misma.

## 9. P1.5 — Campaña de especiación

1200 sistemas: 1:1, 1:2, 2:1, equilibrios simultáneos, competencia, 2:2, tres
componentes y protonación. Unión débil a extrema, totales de traza a
concentrados, 416 totales exactamente cero, M/mM/µM y Free / Step by step /
Non-cooperative. Cada punto se contrasta con un Newton decimal de 50 dígitos.

| resolvedor | correcto | erróneo | excepción |
|---|---|---|---|
| rama, NR y LM (7676 resoluciones en total) | 7676 | 0 | 0 |
| a207cb9 NR | 911 | 1622 | 1067 |
| a207cb9 LM | 917 | 2683 (silenciosos) | 0 |

Los contraejemplos encontrados durante el desarrollo se convirtieron en pruebas:
acoplamiento extremo, especies minoritarias, arranque en caliente malo y
barridos coordenados.

## 10. P1.6 y P1.7 — Estadística, derivadas y procedencia

**Derivadas.** dC/dlogK (5 sistemas × 3 unidades, con y sin cero inicial) y los
jacobianos VarPro de espectroscopía (Free, Step by step, Non-cooperative; sin
pesos, por canal y por punto) y de RMN se compararon con Richardson adaptativo:
78/78 dentro de 1e-6, con un máximo de 1.4e-8. El jacobiano es la forma de
Kaufman; con ruido difiere de la derivada completa entre un 0.08 % y un 2.9 %.
Es una aproximación conocida y se documenta.

**Defectos encontrados y corregidos por la validación.** Cada uno tiene su commit
y su prueba:
1. La prueba de parada del Newton interior era absoluta y dejaba sin converger
   los canales de peso pequeño.
2. El test de Armijo no admitía el error de redondeo de la función objetivo:
   en mallas finas o irregulares el resolvedor se estancaba y lanzaba una
   excepción.
3. La salida de respaldo cortaba el Newton semisuave mientras aún se ajustaba el
   conjunto activo.
4. La comprobación de optimalidad interior normalizaba con términos con signo que
   se cancelaban. Ahora usa la normalización de Oettli–Prager, que nunca es
   menos estricta que la anterior. Una prueba existente cambió explícitamente un
   umbral, de > 0.1 a > 1e3·tolerancia, sin perder su intención. Los ajustes
   legacy siguen marcados como no convergidos: lo están.

**Bootstrap de reajuste completo.** Reconstruye el estimador efectivo, convención
incluida. Las pruebas existentes de MC, límites, parámetros fijos, rango e
identificabilidad pasan en esta rama.

**P1.7.** La causa raíz de la prueba humo de campaña era que, con workers = 1, el
worker en proceso fijaba OMP_NUM_THREADS después de la instantánea de
procedencia. En CI no se veía porque OMP_NUM_THREADS ya está fijado
globalmente. Ahora los valores por defecto se aplican solo en procesos hijos.

## 11. P2 — GUI y rendimiento

**P2.1.** Las cuatro rutas ácido-base, más la entrega desde Espectroscopía y RMN,
el emparejamiento, la exportación y el guardado/reapertura, tienen pruebas
automáticas con PySide6 offscreen: 355 superadas, 2 omitidas y 2 xfail.

Se inspeccionaron renders offscreen de la ruta UV-Vis tras un ajuste (pKa
4.197/8.098 frente a 4.20/8.10, curvas coherentes). **No se realizó ninguna
interacción manual real** (ratón, diálogos de archivo, DPI y tema en
Windows/macOS): queda pendiente según `docs/MANUAL_VALIDATION_PROTOCOL.md`.

El motor ácido-base usa fracciones cerradas y brentq, no el núcleo de
especiación compartido.

**P2.2.** En las pruebas comunes con a207cb9, excluida la prueba humo, la suite
pasó de 208 s a 254 s (+22 %). Antes de la optimización era +28 %. En una
titulación 1:2, cada punto cuesta 45 µs en a207cb9 y 57 µs ahora (73 µs antes de
optimizar).

* **Causa.** El criterio es más estricto (relativo por componente, 1e-10) y la
  globalización es más robusta. El resolvedor anterior paraba antes y daba
  resultados erróneos en miles de casos de la campaña.
* **Mitigación** (commit 45506f4, campaña repetida sin errores):
  * reducciones pequeñas hechas en Python;
  * arranque en caliente por secante, que ahorra un 24 % de iteraciones.
* **Límite.** El coste restante es aritmética NumPy dentro de unas 3 iteraciones
  por punto. Reducirlo más exigiría código compilado, es decir, una dependencia
  nueva que no se introdujo.

La suite completa local en HEAD: 1051 superadas, 0 fallos, 281 s. Aceptación:
la prueba positiva nueva se supera y los 3 fallos históricos siguen.

## 12. Limitaciones y decisiones pendientes del propietario

1. **Valor por defecto de la regularización.** `dimensionless_v1` está validado
   pero es opcional. Faltan dos decisiones: hacerlo el valor por defecto y
   exponerlo en la GUI. Hoy la pestaña de espectroscopía no ofrece ni lee la
   convención, así que los ajustes lanzados desde la GUI usan `legacy`; solo se
   accede a la nueva por configuración o API.
2. **Configuración golden "enhanced".** α = 0.02 absoluto sobrerregulariza. No se
   cambió ni se regeneraron referencias; el criterio histórico sigue en rojo.
3. **PGD legacy de soft_bound.** El resolvedor interior no converge en las
   configuraciones legacy enhanced. Está informado y no corregido, porque cambia
   resultados históricos.
4. **SE de estimadores restringidos o penalizados.** La cobertura es del 73 % frente
   al 95 % nominal. Ya está marcado como no validado; un estimador de
   incertidumbre adecuado sería trabajo nuevo.
5. **Estado P0.3 en ácido-base y cinética.** Tienen motores propios; no se les
   añadió el bloque de estado de este trabajo.
6. **Rendimiento.** +22 % en las pruebas comunes. Si no es aceptable, la siguiente
   palanca sería código compilado (decisión de dependencias).
7. **Validación manual de la GUI.** Pendiente.

## 13. GO / NO-GO

**Fusión con `main`: GO condicionado**, a decisión del propietario.

A favor:
* Los defectos de corrección P0, graves y silenciosos en a207cb9, están
  corregidos y validados contra referencias independientes.
* La regresión está en verde.
* La prueba positiva se acepta.

Condiciones:
* revisar el resultado de CI de esta rama (§ anexo);
* aceptar que el trabajo de aceptación sigue en rojo por el criterio histórico,
  un verdadero negativo documentado, o decidir el punto 12.2;
* aceptar el coste de rendimiento del +22 %.

**Inicio del módulo de termodinámica: GO** sobre esta rama.

* La especiación es fiable en todas las unidades, con ceros exactos y estado
  científico explícito, y sus derivadas están verificadas. Eso es lo que la
  termodinámica necesita: constantes a varias temperaturas y sensibilidades.
* Recomendación: que la termodinámica no dependa del suavizado espectral (α̃ = 0)
  ni de los SE analíticos de estimadores restringidos (punto 12.4) mientras
  estos no se validen.

## Anexo — CI

* Ejecución 49413144678 (HEAD 7493115): Linux py3.14 y Windows py3.11/py3.14
  superados. Linux py3.11 y JAX fallaron en
  `test_existing_newton_matches_independent_golden_reference[1,2]`: la
  referencia L-BFGS-B independiente salía con 'ABNORMAL' en un óptimo ya
  alcanzado (gradiente proyectado ~1e-13; se reproduce localmente en 1 de 12
  perturbaciones de 1e-15). Corregido en be4a101: se acepta esa salida solo
  si el KKT se verifica de forma independiente (< 1e-9). El test no cambió.
  Aceptación: los 3 fallos históricos esperados.
* Ejecución 49416533815 (be4a101): cancelada por la subida siguiente.
* Ejecución 49416611626 (451176e, incluye be4a101): Linux py3.11 y py3.14,
  Windows py3.11 y py3.14 y JAX **superados**. Aceptación: 3 fallos, solo los
  del criterio histórico `test_spectro_golden_scientific_fit_quality[1,2,3]`
  (RMS ≈ 0.15 frente a un límite de ≈ 0.0074), y la prueba positiva nueva
  superada.
