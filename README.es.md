# HM Fit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25546676.svg)](https://doi.org/10.5281/zenodo.25546676)

[English](README.md) · **Español**

Programa de escritorio libre para el ajuste global de equilibrios químicos y cinética de reacciones.

HM Fit compara un modelo químico con datos experimentales y determina sus constantes: constantes de formación, valores de p*K*<sub>a</sub> y constantes de velocidad. Tiene interfaz gráfica; no hace falta programar.

> **Versión beta.** La versión actual es **0.3.0-beta.1**. Se publica para que los investigadores la prueben con sus propios datos. Los resultados y los archivos todavía pueden cambiar antes de la 0.3.0. La última versión estable es la [0.2.0](https://github.com/PJGV333/GUI_HM_fit/releases/tag/v0.2.0), cuyos [errores tienen defectos conocidos](https://github.com/PJGV333/GUI_HM_fit/releases/tag/v0.3.0-beta.1) que aquí están corregidos.

![HM Fit después del ajuste global de tres señales de protón de una valoración por RMN](docs/images/window.png)

*Valoración por RMN del tutorial 4, con datos reales. El programa avisa de que las dos constantes están muy correlacionadas.*

## Descarga

| Sistema | Archivo |
|---|---|
| Windows 10 o posterior, instalador | [HMFit-0.3.0-beta.1-windows-x64-setup.exe](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-windows-x64-setup.exe) |
| Windows 10 o posterior, portátil | [HMFit-0.3.0-beta.1-windows-x64-portable.exe](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-windows-x64-portable.exe) |
| Linux x86_64, AppImage | [HMFit-0.3.0-beta.1-linux-x86_64.AppImage](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-linux-x86_64.AppImage) |
| Linux x86_64, Flatpak | [HMFit-0.3.0-beta.1-linux-x86_64.flatpak](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-linux-x86_64.flatpak) |

- **Windows:** ejecute el instalador, o el programa portátil sin instalar nada. Los archivos no están firmados digitalmente, así que Windows puede decir que el editor es desconocido. Compare su SHA-256 con [SHA256SUMS.txt](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/SHA256SUMS.txt) antes de abrirlos: `Get-FileHash .\<archivo> -Algorithm SHA256`.
- **AppImage:** `chmod +x HMFit-*.AppImage`, y ábralo.
- **Flatpak:** `flatpak install --user ./HMFit-0.3.0-beta.1-linux-x86_64.flatpak`.

No se ha probado en macOS. Para ejecutarlo desde el código fuente, véase [más abajo](#desde-el-código-fuente).

## Manuales

| | Español | English |
|---|---|---|
| Web | [Leer](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/index.html) | [Read](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/index.html) |
| PDF | [Descargar](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Manual_ES_0.3.0-beta.1.pdf) | [Download](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Manual_EN_0.3.0-beta.1.pdf) |

El manual ilustrado explica la química, cada módulo, los métodos numéricos, la estadística, la interpretación de los resultados y ejercicios resueltos. El programa incluye las dos ediciones: *Help → User Manual*, o F1, sin conexión. Todas las versiones están en [pjgv333.github.io/GUI_HM_fit](https://pjgv333.github.io/GUI_HM_fit/).

**Empiece aquí:** el [inicio rápido](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/quick-start.html) hace un primer ajuste con datos reales. Después elija entre los [24 tutoriales](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/tutorials/index.html); sus datos están en [HMFit_Tutorials_0.3.0-beta.1.zip](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Tutorials_0.3.0-beta.1.zip).

La interfaz del programa está en inglés; el manual en español conserva los nombres de los controles.

## Módulos

| Módulo | Datos | Determina |
|---|---|---|
| **Spectroscopy** (espectroscopía) | valoraciones UV-Vis, de fluorescencia o DC, a una o muchas longitudes de onda | constantes de formación y el espectro de cada especie |
| **NMR** (RMN) | desplazamientos químicos en intercambio rápido | constantes de formación y desplazamientos límite |
| **Acid–Base and Potentiometry** (ácido-base y potenciometría) | pH o potencial frente al volumen; espectros o desplazamientos a pH conocido | valores de p*K*<sub>a</sub>, constantes de protonación, distribución de especies |
| **Kinetics** (cinética) | concentraciones o señales frente al tiempo | constantes de velocidad de un mecanismo de pasos elementales |

| Espectroscopía (datos simulados) | Ácido-base (datos simulados) |
|---|---|
| ![Ajuste de los espectros de una valoración con dos complejos](docs/manual/images/gui/T02_result.png) | ![Ajuste de la absorbancia frente al pH, con dos pKa](docs/manual/images/gui/T08_result.png) |
| **Potenciometría (datos reales)** | **Cinética (datos reales)** |
| ![Valoración potenciométrica del ácido germánico](docs/manual/images/gui/T09_result.png) | ![Degradación de un compuesto y formación de su producto](docs/manual/images/gui/T13_result.png) |

## Qué hace

- **Ajuste global** de todas las longitudes de onda, señales o experimentos con las mismas constantes.
- **Modelos** escritos como matriz estequiométrica o como ecuaciones químicas: 1:1, 1:2, 2:1, dímeros, varios complejos, competencia entre huéspedes, y mecanismos con pasos reversibles, paralelos y consecutivos. Las especies que no dan señal se pueden declarar silenciosas.
- **Informes reproducibles.** Un libro XLSX guarda los resultados, los datos, los ajustes y las semillas aleatorias. HM Fit lo vuelve a abrir y repite el cálculo, también sin el archivo original de datos.
- **Diagnósticos en palabras**: convergencia, balance de masa, identificabilidad, condicionamiento, residuos y otros mínimos; cada uno *Passed*, *Warning*, *Failed* o *Not assessed*.

### Métodos numéricos

- Las respuestas lineales (espectros, desplazamientos límite) se eliminan por proyección de variables; las constantes se refinan por mínimos cuadrados con región de confianza y límites (TRF), con derivadas analíticas donde están implementadas. También hay optimizadores sin derivadas y globales.
- Los equilibrios se resuelven por Newton–Raphson, y las ecuaciones de velocidad con los integradores de SciPy.
- Refinamiento local, varios puntos iniciales, búsqueda global y búsqueda por perfil.

### Incertidumbre

- Errores estándar e intervalos de confianza a partir de la matriz de covarianza, propagados a las constantes derivadas; matriz de correlación.
- Bootstrap: linealizado, de un paso y con reajuste completo, por punto de la valoración o por dato. El programa dice cuántos puntos sostienen de verdad cada constante, y avisa cuando el intervalo es demasiado corto.
- Si los datos no localizan una constante, no se da error, y se dice por qué.

Un intervalo del 95 % contiene el valor verdadero el 95 % de las veces solo si se cumplen el modelo y las hipótesis sobre el ruido. El manual explica [qué error comunicar](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/10-statistics.html) y muestra casos medidos en los que los intervalos fallan.

## Limitaciones

- Disoluciones ideales: las constantes son condicionales al medio, la temperatura y la fuerza iónica del experimento. No hay coeficientes de actividad.
- RMN solo en intercambio rápido. En ácido-base se refina un compuesto cada vez, sin complejos metal–ligando a pH desconocido. La cinética sigue la ley de acción de masas en sistemas cerrados y mezclados.
- Los errores compartidos por muestras consecutivas, o una disolución madre equivocada, no los ve ningún error calculado con una sola valoración. Repita el experimento.
- HM Fit es un programa de investigación, no un programa certificado.

La [lista completa](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/11-interpretation.html) está en el manual.

## Comunicar un problema, o ayudar

- **Problemas y preguntas:** [abra un aviso](https://github.com/PJGV333/GUI_HM_fit/issues/new/choose), en español o en inglés. Lo más útil es el libro de resultados. Los avisos son públicos: no adjunte datos privados.
- **Pruebe la beta con sus propios datos**, y díganos dónde el resultado difiere del que considera fiable.
- **Cambios en el código o en el manual:** véase [CONTRIBUTING.md](CONTRIBUTING.md) (en inglés).

## Desde el código fuente

Python 3.11 a 3.14:

```bash
git clone https://github.com/PJGV333/GUI_HM_fit.git
cd GUI_HM_fit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements_qt.txt -c constraints.txt
python -m hmfit_gui_qt
```

`python examples/run_examples.py` hace cinco ajustes cortos y los compara con las respuestas conocidas.

## Citar

> P. J. Gomez Vega, J. O. Juárez Sánchez, A. K. Montaño Preciado, F. Medrano Valenzuela, D. O. Corona Martínez, K. Ochoa Lara (2026). *HM Fit — Global Analysis of Chemical Equilibria and Reaction Kinetics* (versión 0.3.0-beta.1). Zenodo. https://doi.org/10.5281/zenodo.25546677

Para reproducir un análisis, cite el DOI de la versión que utilizó. Para citar el proyecto en general, use el [DOI de todas las versiones](https://doi.org/10.5281/zenodo.25546676). GitHub ofrece la cita en APA y BibTeX mediante *Cite this repository* a partir de [CITATION.cff](CITATION.cff).

## Autores

Pedro Jancarlo Gomez Vega\*, José Octavio Juárez Sánchez, Alondra Karolina Montaño Preciado, Felipe Medrano Valenzuela, David Octavio Corona Martínez y Karen Ochoa Lara\*

Grupo de Química Supramolecular, Universidad de Sonora. \* Autores de correspondencia

## Licencia

[GPL-3.0-or-later](LICENSE). Los paquetes contienen [componentes de terceros](THIRD_PARTY_LICENSES.md), y los tutoriales contienen [datos de terceros](docs/manual/data/PROVENANCE.md), cada uno con su licencia.
