# Patrón de flujo de trabajo de la interfaz (primera implementación: Kinetics)

Estado: **Kinetics, segunda iteración (editor manual de mecanismos, hipótesis, corridas con
nombre, canales ajustados frente a mostrados, curvas ajustadas); pendiente de revisión manual.**
Integrado sobre el sistema visual compartido de Phase 4.2 (`feat/phase4-ui`, 3ceb6a1).
Spectroscopy, NMR y Potentiometry se adaptarán después de aprobar el patrón; de momento solo
reciben la regla de presentación de curvas observadas/ajustadas (isotermas).

## Objetivo

Quien abre un módulo por primera vez debe poder importar un experimento, reconocer qué
importó, saber qué falta para ajustar y encontrar el resultado sin manual. Quien ya conoce
el programa conserva el acceso directo a cada etapa y puede abrir una configuración
completa e ir directo al ajuste. Caso de diseño: `run1` a 1366 × 768, temas claro y oscuro.

## Componentes (reutilizables)

| Componente | Archivo | Función |
|---|---|---|
| `WorkflowBar` | `hmfit_gui_qt/widgets/workflow.py` | Etapas numeradas con estado (pendiente, falta algo, hecho, con avisos, en curso) y un resumen de una línea; cada etapa es un acceso directo. |
| `ReadinessBanner` + `Issue` | `hmfit_gui_qt/widgets/workflow.py` | Una línea «To fit: …» con lo primero que falta y un botón que lleva al control que lo completa (o lo hace: «Validate now»). |
| `ActionsBar`, `DiagnosticsPanel` | `hmfit_gui_qt/widgets/module_panels.py` (Phase 4) | Import/Export Config, Save results, Reset, **Process Data** y Cancel fijos bajo el panel izquierdo; consola tipada y estado del ajuste. |
| Tema | `hmfit_gui_qt/style/theme.py` (Phase 4) | Tokens claro/oscuro; `follow_theme()` para re-estilar; `semantic_colors()` los expone a la interfaz de flujo. |
| `MechanismBuilder` | `hmfit_gui_qt/widgets/mechanism_builder.py` | Create mechanism / Use template; vistas Reactions (tabla) y Text sincronizadas; errores con número de línea; «What HM fit will integrate» leído del `KineticsModel`. |
| Curvas | `hmfit_gui_qt/style/plots.py` + `plots/plot_controller.py` | Observado = solo marcadores; ajuste = línea discontinua sin marcadores, tono emparentado, encima de los marcadores; clave «Observed / Fit». |
| Vista de datos | `hmfit_gui_qt/plots/kinetics_sources.py` | Página «Data» en cuanto hay una corrida; predicción densa verificada contra el ajuste. |

## Reglas de composición

1. **Gráfica protagonista.** Ocupa el panel derecho; el área de resultado/consola debajo es
   pequeña antes del ajuste y crece después (el usuario puede fijar su tamaño arrastrando).
   Las vistas se eligen con botones con nombre (Data, Data + fit, Residuals, …), no con
   Prev/Next; la barra de Matplotlib comparte esa fila. Leyendas cortas fuera de los ejes.
2. **Datos visibles al importar.** En cuanto el tiempo y los canales están definidos, la
   gráfica muestra las señales experimentales.
3. **Selector compacto e identidad de la corrida.** Nombre inicial «archivo · hoja» y alias
   editable (⋯ › Rename run, o doble clic) usado en selector, gráficas, residuos, resultado y
   exportación. Debajo, la corrida en pantalla: origen («archivo.xlsx › hoja»), tiempos y una
   línea que separa lo ajustado de lo mostrado: «Fit: 7 of 7 channels · Showing: 410 nm».
   Cambiar la traza visible (Show) es solo vista; cambiar los canales del ajuste (Change…) es
   una decisión explícita que deja el resultado desactualizado.
4. **Acción junto a su objeto.** Import data… en la tarjeta de datos; concentraciones bajo el
   dataset al que pertenecen; Validate bajo el editor; Inspect residuals, Uncertainty
   analysis… y Save results… bajo el resultado; Process Data en la barra de acciones.
5. **Acciones secundarias discretas.** Duplicate, Delete, Edit name and units… y Fit selected
   viven en el menú «⋯» de la tarjeta de datos y en el menú contextual de la lista. Delete pide
   confirmación.
6. **Lo que falta, con destino.** Cada `Issue` nombra el dato que falta y el control que lo
   completa; Process Data queda desactivado con el mismo texto en su tooltip. Ctrl+Enter ajusta si todo
   está listo, o lleva a lo primero que falta.
7. **Avisos junto al resultado.** Estado del ajuste (completo / con avisos / no fiable), métricas
   alineadas y las advertencias importantes resumidas en una línea cada una; el texto completo
   sigue en la consola (pestaña Console) y en el tooltip.
8. **Etiquetas y unidades.** Unidades entre paréntesis en cabeceras y ejes; números alineados a
   la derecha; parámetros con su columna de unidades. Los valores largos se muestran con 6
   cifras significativas sin alterar el valor almacenado.
9. **Hipótesis.** Varias versiones del mecanismo sobre las mismas corridas y concentraciones
   (Duplicate, ⋯ › Rename/Remove). Una especie nueva entra con 0 en las corridas que ya tienen
   concentraciones, y la consola lo dice. Cada hipótesis recuerda su texto, parámetros y RMS.
10. **Curvas ajustadas.** Las coordenadas salen del modelo: rejilla fina solo si existe la
   trayectoria real (Kinetics: integración del mismo modelo × A, comprobada en los tiempos
   medidos); si no, predicciones en las condiciones medidas (isotermas). Las observaciones nunca
   se suavizan ni se interpolan.
11. **Soluciones equivalentes junto a la tabla de parámetros**, con la frase sobre la asignación
   presentada; el detalle técnico queda en la consola y la estabilidad numérica aparte.
12. **Configuración completa.** Save config… guarda además los datasets (ruta relativa al JSON y
   absoluta, ajustes de lectura, canales, unidades y concentraciones; o los valores en línea si
   no hay archivo). Open config… los recarga; si un archivo no aparece, ofrece localizarlo.
   Las configuraciones antiguas (sin datasets) siguen funcionando.

## Kinetics: etapas y comprobaciones

| Etapa | Hecha cuando | Si falta |
|---|---|---|
| 1 Data | hay al menos un dataset; unidades compatibles en ajustes globales | Import data… / Edit units… |
| 2 Mechanism | el texto validado coincide con el editor y no hay error | Go to mechanism / Validate now / Fix mechanism |
| 3 Concentrations | cada dataset tiene concentraciones de todas las especies y alguna es > 0 | Enter concentrations (selecciona el dataset y enfoca [X]₀) |
| 4 Parameters | la tabla no tiene valores inválidos ni límites incoherentes | Go to parameters (selecciona la fila) |
| 5 Fit & results | hay resultado; ámbar si tiene avisos o quedó desactualizado | Process Data |

Cambios de comportamiento: editar el mecanismo después de validarlo bloquea Process Data hasta volver a
validarlo (antes se ajustaba el modelo anterior sin aviso), y concentraciones todas nulas
bloquean el ajuste. El núcleo matemático, las opciones científicas y los valores que recibe el
optimizador no cambian.

## Propuesta para los demás módulos (tras aprobación)

- **Spectroscopy:** Data (espectros + concentraciones; eje y canales) › Model (estequiometría y
  especies) › Conditions (concentraciones totales / titulante) › Parameters (log β iniciales,
  fijos) › Fit & results. Vista de datos: espectros frente a λ y absorbancia frente a titulante.
- **NMR:** Data (desplazamientos y concentraciones; señales elegidas) › Model › Conditions ›
  Parameters (incluye la decisión de pesos unitarios frente a IRLS) › Fit & results. Vista de
  datos: δ frente a la relación de concentraciones.
- **Potentiometry:** implementado como «Acid–base · pKa & speciation» (sección siguiente).

## Ácido–base · pKa y especiación (iteración 1)

`hmfit_gui_qt/tabs/acid_base_workspace.py` sustituye a la pestaña «Acid-base / Potentiometry».
La página inicial ofrece dos entradas: **Fit a potentiometric titration** y **Simulate
distribution with known pKa**, además de «Open project…» y el editor clásico, que sigue disponible sin cambios: ajusta pKa a partir de señales UV-Vis o
RMN medidas a pH conocido, de titulaciones potenciométricas y de sistemas con varios componentes.

| Modo | Etapas | Pide |
|---|---|---|
| Titulación | Data › Conditions › Equilibria › Parameters › Results | volumen añadido y respuesta (pH, pH* o mV, con unidad de volumen); V₀, concentraciones, titulante, ácido fuerte añadido, T, pKw; si la respuesta es mV, E₀ y s (fijos o ajustados) |
| Simulación | Equilibria › pH range › Distribution | sólo los pKa; sin archivo y sin optimizador (no hay Process Data) |

- **Convención y nombres.** La interfaz y las exportaciones llaman pKa₁ a la primera
  desprotonación (H₂L ⇌ HL⁻ + H⁺), pKa₂ a la segunda, etc., siempre junto a su reacción. Son
  constantes macroscópicas: el modelo distingue estados de protonación, no sitios, así que cada
  pKa corresponde a una etapa de protonación. Como detalle técnico se conserva la correspondencia
  con el núcleo, que guarda log βₙ (L + n H⁺ ⇌ HₙL) y numera pKaₙ = log βₙ − log βₙ₋₁ desde L:
  pKa₁ = pKa2 del núcleo = log β₂ − log β₁; pKa₂ = pKa1 del núcleo = log β₁. La tabla pKa del
  libro de resultados añade las columnas `Core parameter` y `pKa from cumulative constants`, y la hoja
  `pKa_convention` recoge la correspondencia. Los números no cambian: solo cambian etiquetas y
  orden (`hmfit_gui_qt/acid_base/report.py`). Los proyectos guardados no contienen nombres de
  constantes y se abren igual (prueba con un proyecto de b8b8876).
- **Comprobación en pH = pKa.** En pH = pKa de una etapa, las dos formas de esa etapa tienen la
  misma fracción del total. Esa fracción vale 50 % solo si las demás especies son despreciables. La
  interfaz muestra todas las fracciones respecto al total, calculadas por el núcleo. Ejemplo
  (pruebas): con pKa 4.0 y 5.0, a pH 4.0 hay 47.62 % H₂L, 47.62 % HL⁻ y 4.76 % L²⁻; a pH 5.0 hay
  4.76 %, 47.62 % y 47.62 %, y las fracciones suman 1.
- **Calibración en mV.** El núcleo ajusta los potenciales con E = E₀ + s·pH (residuos en mV).
  La interfaz lo explica y ofrece dos opciones: calibración fija (E₀ obligatorio; s nernstiana a
  T por defecto) o E₀ y s ajustados con los pKa. Muestra a qué intervalo de pH corresponden los
  potenciales con los valores actuales.
- **Resultados.** Curva observada (marcadores) con el modelo en línea fina discontinua calculado
  por el núcleo en una malla fina (se acepta sólo si reproduce `pH_calculated` del núcleo en los
  volúmenes medidos), residuos, pKa ± SE con intervalo al 95 % (impreso con los decimales que pide el SE; cualquier
  afirmación de inclusión se calcula con los límites sin redondear) («not estimable» cuando el núcleo
  no da SE; «fixed» si no se ajustó), especies frente a pH (con el intervalo de pH medido
  sombreado) y frente a volumen. Cada gráfico de distribución dice si sus constantes son
  ajustadas (y a qué datos) o introducidas.
- **Proyecto** (`hmfit_gui_qt/acid_base/project.py`, JSON `hmfit.acid_base_project` v1). Guarda
  química, medio, titulaciones (datos incluidos), simulación y el registro de constantes
  (origen, SE, IC, RMS, estabilidad). Distingue `pH_role = "observed"` (pH medido durante una
  valoración, es la respuesta) de `"known_input"` (pH fijado como variable independiente de una
  medida espectroscópica o de RMN). `add_known_ph_measurement(...)` es el punto de entrada
  previsto para «Determine pKa with these data» desde Spectroscopy y NMR. Las configuraciones
  del editor clásico de potenciometría se abren como proyecto; las demás van al editor clásico.

## Ácido–base · pKa por UV-Vis y RMN a pH conocido (iteración 2)

La página inicial ofrece cuatro acciones, cada una descrita por lo que el usuario tiene: titular
potenciométricamente, **Determine pKa by UV-Vis** («I have absorbance spectra measured at
different pH»), **Determine pKa by NMR** («I have chemical shifts measured at different pH (or
pD)») y simular con pKa conocidos. El editor clásico queda para los análisis avanzados y
multicomponente (varios analitos o componentes, especies a medida, componentes a concentración
fija). Spectroscopy y NMR tienen «Determine pKa with these data», que abre el mismo flujo con el
archivo, las hojas, los canales seleccionados y sus unidades
(`hmfit_gui_qt/acid_base/handover.py`); el pH (o pD) de las muestras se busca en la hoja de
concentraciones y, si falta, el flujo se abre en Samples para teclearlo.

| Modo | Etapas | Pide |
|---|---|---|
| UV-Vis / RMN | Data and signals › Equilibria › Parameters › Fit and results | una tabla con el pH (pD, pH*) de cada muestra y una columna por longitud de onda (absorbancia) o resonancia (δ, ppm); también espectros en columnas (λ en la primera) |

- **El pH es una entrada conocida** de cada muestra (`pH_role = "known_input"`), en la escala
  declarada. Con pD los pKa salen en la escala pD (en D₂O) y no se convierten; la interfaz, los
  ejes, la tabla y el libro de resultados lo dicen.
- **Importación guiada** (`hmfit_gui_qt/acid_base/known_ph.py`): se reconoce cada columna por su
  nombre (pH/pD/pH*, volumen, número de muestra, condiciones, longitud de onda) y se explica qué
  se encontró. **Un volumen nunca se propone como señal.** Si el archivo tiene volumen y pH sin
  señal, se ofrece «Open in Potentiometry» con el mismo archivo o corregir la asignación. La
  asignación y las muestras (pH editable, uso) son una vista previa editable, y los datos se
  dibujan en cuanto la asignación es válida.
- **Emparejar condiciones y muestras** (transferencia desde Spectroscopy o NMR). Cada muestra
  conserva su nombre y su posición original, también las que se descartan por tener el espectro
  o los desplazamientos vacíos. Se empareja por identificador cuando una columna de las
  condiciones nombra cada muestra una sola vez (sin importar el orden de las filas). Si una
  columna reconocible como identificador (texto, o nombre como Sample o ID) nombra alguna
  muestra varias veces o no la nombra, se conservan las muestras nombradas una sola vez y las
  demás quedan pendientes: la vista previa ofrece, para cada una, elegir su fila, teclear su pH
  o elegir otro emparejamiento, y el ajuste espera; nunca se recurre en silencio a la posición.
  Si una columna encabezada explícitamente como identificador (Sample, ID, Name...; no una simple
  numeración 1…n de las filas) no nombra ninguna muestra, la hoja puede ser de otro experimento:
  la vista previa muestra los nombres de cada hoja y ofrece elegir otra hoja de condiciones,
  teclear los pH o elegir expresamente el orden de las filas; Process Data espera hasta entonces.
  Sin identificadores, por
  posición, cuando hay una fila por cada muestra de la hoja de datos (una muestra vacía conserva
  su fila y no desplaza a las demás). En otro caso el emparejamiento es ambiguo: la vista previa
  ofrece las opciones posibles (por posición entre las muestras no vacías, o teclear cada pH) y
  el ajuste queda bloqueado hasta elegir o confirmar una. Samples muestra qué pH recibió cada
  muestra, por su nombre.
- **RMN en una sola hoja.** Si la hoja de desplazamientos contiene el pH, pD o pH*, se reconoce
  como acidez conocida con su escala y nunca se ofrece como resonancia, aunque esté marcada en
  la pestaña NMR. Sin hoja de condiciones aparte, las muestras se nombran por su fila.
- **Qué se comparte y qué es propio.** Los pKa son comunes a todas las señales incluidas. Cada
  longitud de onda o resonancia tiene su respuesta de cada especie, que el núcleo resuelve por
  mínimos cuadrados lineales en cada paso; no son valores iniciales. Parameters lo explica y la
  pestaña Signals da esas respuestas y el RMS de cada señal tras el ajuste.
- **Señales incluidas frente a señal mostrada.** La lista de Data and signals decide qué entra en
  el ajuste; «Signal shown» (o un clic en la lista o en Signals) solo cambia lo que se dibuja.
  Cambiar de vista o de señal mostrada conserva el ajuste. Cambiar los datos, las muestras
  usadas, las señales incluidas o los equilibrios lo marca como desactualizado: el registro
  guarda una huella de esas entradas (`fit_fingerprint`), también al guardar y reabrir.
- **Resultados.** Señal mostrada frente a pH/pD (marcadores; predicción en línea fina
  discontinua), residuos de esa señal, espectros de las muestras coloreados por pH (UV-Vis),
  pKa ± SE con IC 95 % y especies con el intervalo medido sombreado. Las curvas se recalculan
  con el núcleo a partir de los pKa ajustados (`predict_*_acid_base`); tras cada ajuste se
  comprueba que reproducen los valores calculados del núcleo. El libro añade todas las señales
  en `Experimental_vs_Calc` y la hoja `Signal_responses`.
- **Núcleo.** `run_acid_base` acepta los datos asignados (`known_pH`, `signal_matrix`,
  `channel_labels`) o columnas concretas del archivo (`ph_column`, `signal_columns`); sin esas
  claves, lee el archivo como antes. El ajuste no cambia: con los mismos datos, el resultado es
  idéntico bit a bit (prueba).
- El ajuste conjunto de varias técnicas queda para una fase posterior.

### Extensiones del modelo matemático (propuesta, no implementadas)

Estas capacidades requieren cambiar el núcleo y quedan fuera de esta iteración de interfaz:

1. **Correcciones de actividad** (Davies o Debye-Hückel extendida): `ionic_strength` se guarda
   pero el núcleo no lo usa; hoy las constantes son de concentración al medio dado.
2. **Calibración separada del electrodo** (titulación ácido fuerte–base fuerte, Gran) cuyo
   resultado (E₀, s, pKw) entre como valores fijos con incertidumbre.
3. **Calibración lineal pH ← E** (`ph_from_emf_intercept/slope` existen en
   `PotentiometryExperiment` pero el runner no los expone).
4. **Ajuste conjunto de varias titulaciones** (`fit_global_acid_base` existe pero no está
   conectado al runner ni a la interfaz) y, después, titulación + UV-Vis/RMN.
5. **Dependencia de pKw con la temperatura** (hoy pKw es un número del medio).

## Demostración

`tools/demo_kinetics_walkthrough.py --out <carpeta>` conduce la ventana real por dos
recorridos (primera vez y configuración completa) en ambos temas y deja capturas, GIF e
`index.html`; con `--live` se ve en pantalla.

`tools/demo_acid_base_walkthrough.py --out <carpeta>` hace lo mismo para Ácido–base:
titulación diprótica sintética (pKa 3.85 / 7.60) de la importación a guardar y reabrir el
ajuste, con la comparación de pKa recuperados, y simulación desde un proyecto vacío.

`tools/demo_known_ph_walkthrough.py --out <carpeta> [--titration-csv archivo]` recorre UV-Vis
desde Ácido–base (con un archivo de titulación abierto por error, que se lleva a
Potenciometría) y RMN desde su pestaña con los datos abiertos, y compara los pKa generadores
y recuperados. Los datos sintéticos salen de `tools/make_known_ph_examples.py`
(`examples/acid_base/`).
