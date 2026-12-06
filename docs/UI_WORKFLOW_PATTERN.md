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
- **Potentiometry:** Data (curva de valoración) › Model (componentes, especies, convención de
  constantes) › Titration setup (volúmenes, concentraciones, electrodo/pKw) › Parameters (pKa
  iniciales, orden) › Fit & results. Vista de datos: pH (o E) frente a volumen.

## Demostración

`tools/demo_kinetics_walkthrough.py --out <carpeta>` conduce la ventana real por dos
recorridos (primera vez y configuración completa) en ambos temas y deja capturas, GIF e
`index.html`; con `--live` se ve en pantalla.
