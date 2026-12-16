# Protocolo de validación manual independiente

**Para el autor.** Compara HM Fit 0.2.0 con la revisión candidata en datos reales de RMN y UV-Vis, complementados con controles sintéticos. Las pruebas automatizadas y las campañas Monte Carlo de la rama **no sustituyen** esta validación; la decisión de aceptación y la selección de casos experimentales adicionales (en particular UV-Vis, con el asesor) corresponden exclusivamente al autor.

## 1. Revisiones

| Papel | Referencia | SHA |
|---|---|---|
| Versión pública | etiqueta `v0.2.0` | `247c4df28a8d3c62f8c6e1d41cd13a4679474aee` |
| Candidata | rama `fix/stability-consolidation-phase1-3` | ver `STABILITY_CONSOLIDATION_REPORT.md`, sección «Dictamen» (commit congelado) |

Registrar en cada sesión: `git rev-parse HEAD`, sistema operativo, `python --version`, `python -m pip freeze`, fecha, hashes SHA-256 de cada archivo de entrada.

## 2. Instalación aislada (dos copias, dos entornos)

```
git clone https://github.com/PJGV333/GUI_HM_fit hmfit-020 && cd hmfit-020 && git checkout v0.2.0
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements_qt.txt          # README de 0.2.0: sin archivo de restricciones
python -m hmfit_gui_qt
```

```
git clone https://github.com/PJGV333/GUI_HM_fit hmfit-cand && cd hmfit-cand && git checkout <SHA candidato>
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements_qt.txt -c constraints.txt
python -m hmfit_gui_qt
```

No compartir entornos, proyectos ni carpetas de salida. Guardar proyectos y XLSX exportados con sufijo de versión.

**Dependencias distintas.** 0.2.0 declara Python 3.9+ sin versiones fijadas. Ensayo del 2026-12-02 en Linux, Python 3.14.10: 0.2.0 resolvió NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, PySide6 6.12.1 y Matplotlib 3.11.2; la candidata, con `constraints.txt`, NumPy 2.4.2, SciPy 1.17.1, pandas 3.0.1, PySide6 6.10.2 y Matplotlib 3.10.8. Una diferencia entre versiones puede deberse al código **o** a las bibliotecas. Para separar ambos efectos, instalar una tercera copia de 0.2.0 con `-c` apuntando al `constraints.txt` de la candidata y anotar las tres.

**Comprobación de instalación hecha por el agente** (clones limpios, venv nuevos, sin red de la copia de trabajo): ambas instalaciones terminaron sin error y con `pip check` limpio. En ambas, la ventana principal se construyó en modo `offscreen` y `r09a-r1-11-me` (mismo XLSX) dio log β 2.57, igual a la referencia publicada. El SE difirió (0.00296 en 0.2.0, 0.00313 en la candidata; SD publicada 0.0031), dentro de los cambios de covarianza esperados de §6. Esto prueba que ambas versiones se instalan y ejecutan, no que sean equivalentes. Windows y la interacción manual con la GUI no se ensayaron.

## 3. Entradas reproducibles

Desde la copia candidata: `python -m validation.manual_validation_inputs ../manual_inputs`. Genera un XLSX por caso y `manifest.json` con modelo (especies × componentes), mapa estequiométrico, valores iniciales, constantes fijas, referencia y SHA-256. **Generar una sola vez** (los XLSX incluyen marca de tiempo; su hash cambia en cada generación) y abrir esos mismos archivos en ambas versiones.

### 3.1 RMN — datos experimentales publicados (no sintéticos)

Fuente y procedencia: `tests/data/literature/SOURCES.md` (Roelens, Vacca, Venturi y col., *Chem. Eur. J.* 2009, 15, 2635–2644 y 8296–8302; información complementaria; referencias calculadas por los autores con HypNMR). Concentraciones en mol/L (`T_<reactivo>`), desplazamientos en ppm, hoja `data`. Inicio: log β publicado + 0.2; sin cotas; Powell; Newton–Raphson; `Free`.

| Caso | Filas | Especies refinadas (log β publicado) | Fijas | Notas |
|---|---:|---|---|---|
| `r09a-r1-11-me` | 20 | RG 2.57 | — | 1:1, una señal; caso de partida recomendado |
| `r09a-r1-11-3n` | 20 | RG 2.3781 | — | mismo dato, tres núcleos; mal ajuste deliberado |
| `r09a-r1-3sp` | 40 | RQX 6.5296, RX 2.1429, QX 4.256 | — | tres reactivos |
| `r09a-r1-5sp` | 40 | RQX 6.1213, RX 2.9461, R2 0.7825, R2X 4.5125, QX 4.0897 | — | modelo final del receptor 1 |
| `r09a-qx-dil` | 25 | QX 4.0508 | — | dilución; discrepancia no resuelta (xfail) |
| `r09a-p2-058` | 39 | PQX 7.1888, PX 3.5777, QX 4.0632, P2X 6.2558, P2QX 9.4656 | P2 0.1 | |
| `r09a-p2-106` | 40 | PQX 7.1419, PX 3.61, QX 4.0724, P2X 6.0807, P2QX 9.5975 | P2 0.1 | |
| `r09b-r-qx` | 40 | igual que `r09a-r1-5sp` | — | repetición publicada |
| `r09b-b-qx` | 50 | BQX 4.7668, BQ 1.3733 | QX 4.0897 | dos titulaciones |

No soportado: `r09b-d-qx` (desplazamientos límite fijos). Resultado automatizado actual de la rama: 2 reproducidos, 4 parciales, 3 no reproducidos, 1 no soportado (`docs/LITERATURE_BENCHMARK.md`). Una discrepancia con HypNMR no es por sí misma un defecto: clasificarla según estimador, ponderación, restricciones, convenciones químicas, datos transcritos o característica no soportada.

### 3.2 UV-Vis — controles sintéticos (no experimentales)

`uvvis_golden_{1,2,3}.xlsx`: generador `tests/test_spectro_golden_regression.py::_build_dataset`, semillas 1–3 (la 3 con `tail_noise=0.0015`); 1:1, log β verdadero 3.0, H 1 mM, G 0–2 mM en 10 puntos, 31 longitudes de onda 240–600 nm, ruido normal 2e−4 más una línea base del generador. Hojas `Spectra` (λ × puntos) y `Conc` (H, G). Configuración base en `manifest.json` (Powell, Newton–Raphson, inicio 3.0, cotas [0, 6], EFA desactivado). **El repositorio no contiene datos UV-Vis experimentales publicados**; los casos reales los aportarán el autor y su asesor.

La variante histórica (línea base 450–600 nm, pesos `std`, `soft_bound`, μ=0.01, cota relativa 0.005, α=0.02) falla la aceptación científica `RMS_enh ≤ 1.5·RMS_default` en los tres golden y su solver interior no converge (E.4/E.5); no usarla como configuración general.

## 4. Configuraciones que deben coincidir

Anotar en ambas versiones: datos y máscara; modelo y mapa estequiométrico; `model_settings`; inicio, cotas, fijos; optimizador y multistart (semillas); **pesos** (0.2.0 usa IRLS histórico en RMN; la candidata crea proyectos nuevos con pesos unitarios y ofrece IRLS explícito); línea base, pesos espectrales, restricciones, penalizaciones (μ, α, cota) y solver interior en UV-Vis; método de incertidumbre. Si alguno difiere, es una comparación de **estimadores distintos**, no una regresión.

## 5. Qué registrar

| RMN | Revisión / entorno | Caso y SHA-256 | Modelo / fijos / inicio / cotas | Pesos, ciclos y motivo de parada | log β / δ límite | RMS no ponderado / SSE / dof | SE y método | Advertencias (cotas, optimalidad local, condicionamiento) |
|---|---|---|---|---|---|---|---|---|
| 0.2.0 | | | | | | | | |
| Candidata | | | | | | | | |

| UV-Vis | Revisión / entorno | Caso, semilla y SHA-256 | Modelo / inicio / cotas | Preprocesamiento y pesos | μ / α / restricciones | log β / absortividades | SSE / RMS / MAE / LOF (reales y ponderados) | Optimalidad interior / avisos |
|---|---|---|---|---|---|---|---|---|
| 0.2.0 | | | | | | | | |
| Candidata | | | | | | | | |

Exportar matrices observada, calculada, residuos y absortividades; recalcular independientemente `r = calculada − observada`, `SSE`, `RMS = sqrt(SSE/N)` y `MAE` (MAE ≤ RMS para el mismo conjunto).

## 6. Criterios de interpretación

- **Mismo estimador y mismos datos:** constantes, residuos y coeficientes deberían coincidir dentro de las tolerancias del optimizador; investigar discrepancias repetibles antes de atribuirlas a un programa.
- **Cambios esperados en la candidata** (no son regresiones): SE de RMN IRLS condicionados a los pesos realmente usados; SE con `Step by step` o `Non-cooperative` corregidos a las constantes escalonadas (antes se informaba el SE de β acumulada); SE no disponible cerca de una cota; advertencias de optimalidad interior UV-Vis y de parada prematura de Powell en RMN; pesos unitarios por defecto en RMN nuevos; `explicit_lm` y JAX retirados.
- **No interpretar** una cobertura de full-refit IRLS como validada fuera de lo que indique `NMR_IRLS_FULL_REFIT.md`.
- Conservar resultados negativos y fallos.

## 7. Limitaciones conocidas que afectan la evaluación

Véase la matriz de capacidades del informe de consolidación. En particular: Powell puede detenerse antes del mínimo en superficies 1:2 correlacionadas (incluso informando éxito); el Newton–Raphson de equilibrio usa tolerancia absoluta 1e−10, con error relativo de balance ~5e−5 a escala µM; los tres golden UV-Vis fallan la aceptación científica; las incertidumbres de estimadores restringidos o suavizados no están validadas.
