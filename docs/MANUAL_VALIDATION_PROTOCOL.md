# Protocolo de validación manual independiente — borrador

**No es autorización de evaluación definitiva ni candidato congelado.** La consolidación sigue incompleta y hay tres criterios de aceptación científica espectroscópica no satisfechos. Este borrador se prepara para el autor, quien seleccionará los datos experimentales y realizará la validación independiente; no confundirlo con las pruebas automatizadas. Antes de usarlo como protocolo definitivo hay que fijar el commit candidato, verificar ambas instalaciones y registrar cualquier diferencia de estimador.

## Aislamiento y revisiones

La referencia pública Git `v0.2.0` apunta a `247c4df28a8d3c62f8c6e1d41cd13a4679474aee`. El estado de investigación comprobado localmente es `d67def2d75246054cc74690df5bef28fbad61b6d`, **no congelado ni aprobado como candidato**. Registrar el SHA exacto de la revisión finalmente elegida mediante `git rev-parse HEAD`, la plataforma, Python, paquetes (`python -m pip freeze`), fecha, fuentes de datos y hashes de archivos de entrada. Usar copias y entornos virtuales separados para evitar compartir configuración, dependencias o salidas. No sobrescribir los archivos originales ni migrar proyectos antiguos automáticamente.

En cada copia, consultar su propio README e instalar `requirements_qt.txt` en su propio entorno. Para la rama actual, el README indica `python -m pip install -r requirements_qt.txt -c constraints.txt` y `python -m hmfit_gui_qt`. Las instrucciones de instalación y ejecución de 0.2.0 deben comprobarse en el README de esa revisión; aún no se ha ensayado aquí su instalación aislada. Guardar los proyectos y XLSX con nombres distintos por versión.

## RMN: referencia publicada

- Caso `tests/data/literature/r09a-r1-11-me/`: datos en `data.csv`, modelo y referencia en `case.json`, procedencia en `tests/data/literature/SOURCES.md`. Fuente: Roelens, Vacca y Venturi, *Chem. Eur. J.* 15 (2009), 2635–2644, DOI 10.1002/chem.200802298, información complementaria S4–S5. Son datos publicados transcritos, no sintéticos; los PDF no se distribuyen en el repositorio.
- Modelo R + G ⇌ RG, una señal Me asignada a G, 20 observaciones; concentraciones en mol/L, desplazamientos en ppm. Referencia publicada HypNMR: log β(RG) = 2.5700 ± 0.0031 y RMS 0.00018092984 ppm; desplazamientos límite G 3.1068 y RG 3.0036 ppm. Los datos y precisión originales prevalecen sobre esta síntesis.
- Configuración del banco: Powell, Newton–Raphson, modelo `Free`, un arranque, sin cotas, parámetro libre inicial `log β = 2.7700` (valor publicado + 0.2). Ver `validation/literature_benchmark.py::gui_config` y `docs/LITERATURE_BENCHMARK.md`; preparar el XLSX con las hojas y columnas reconocidas por cada versión, verificar que las 20 filas se importan y registrar el archivo resultante. Si la opción unitaria no existe en 0.2.0, **no** asumir igualdad de estimador: anotar IRLS histórico y comparar por separado con IRLS explícito de la rama actual. El ajuste unitario actual es una comparación distinta.
- Registrar máscaras, pesos finales realmente empleados, ciclos, estimaciones, desplazamientos límite, RMS no ponderado, SSE, grados de libertad, errores estándar y advertencias. El SE analítico con IRLS está condicionado a los pesos finales; full-refit IRLS permanece bloqueado, no reportar cobertura del procedimiento.

## UV-Vis: sintético conocido

- Generador `tests/test_spectro_golden_regression.py::_build_dataset`; semillas 1 y 2, `tail_noise=0`, semilla 3 con `tail_noise=0.0015`. Son datos **sintéticos**, no de literatura. Modelo 1:1 con `log β=3`, diez concentraciones H = 0.001 M y G entre 0 y 0.002 M, 31 longitudes de onda entre 240 y 600 nm, ruido normal de escala 0.0002 en señal; el generador añade línea base. La hoja `Spectra` contiene λ por fila y puntos por columna; `Conc` contiene H/G.
- Generar el mismo archivo una sola vez desde la raíz de la rama actual, por ejemplo `python -c 'from pathlib import Path; from tests.test_spectro_golden_regression import _build_dataset; _build_dataset(Path("golden_1.xlsx"), seed=1, tail_noise=0.0)'`, y conservar su hash antes de abrirlo en ambas versiones. Se verificó localmente la generación de semilla 1: hojas `Spectra` (31 filas × 10 señales, más índice) y `Conc` (10 × 2). Configuración base en `_base_config`: Newton–Raphson, Powell, un inicio `3.0`, cotas [0,6], EFA desactivado y todos los canales. Registrar también cada parámetro que la interfaz de cada versión aplique por defecto; los valores predeterminados distintos invalidan una comparación como si fuera el mismo estimador.
- Variante histórica documentada: línea base 450–600 nm, `std`, potencia 1, normalizado, `soft_bound`, μ=0.01, cota relativa 0.005 y α=0.02. **No recomendada como configuración general**: E.4/E.5 documentan falta de optimalidad y sesgo para estos casos. No interpretar las constantes sin el estado de optimalidad interior y un examen de identificabilidad.
- Exportar las matrices observada corregida, calculada, residuos y absortividades, y comparar de forma independiente `r=calculada−observada`, `SSE=sum(r²)`, `RMS=sqrt(SSE/N)` y `MAE=mean(|r|)`. Para el mismo conjunto MAE≤RMS; no comparar el RMS ponderado de una proyección distinta con el MAE del ajuste real. La rama actual y 0.2.0 pueden etiquetar o exportar magnitudes distintas. Documentar línea base, pesos y penalizaciones antes de interpretar LOF.

## Plantillas de registro

| RMN | Revisión / entorno | Caso y hash | Modelo / fijos / inicio / cotas | Pesos y ciclos | log β / δ límite | Residuos / RMS / SSE / dof | SE y método | Advertencias / observaciones |
|---|---|---|---|---|---|---|---|---|
| Versión pública | | | | | | | | |
| Rama | | | | | | | | |

| UV-Vis | Revisión / entorno | Caso, semilla y hash | Modelo / inicio / cotas | Preprocesamiento y pesos | μ / α / restricciones | log β / absortividades | SSE / RMS / MAE / LOF | Optimalidad / avisos |
|---|---|---|---|---|---|---|---|---|---|
| Versión pública | | | | | | | | |
| Rama | | | | | | | | |

Si datos, modelo, máscara, unidades, pesos, restricciones o penalizaciones difieren, clasificar la discrepancia como comparación de estimadores distintos, no como regresión numérica. Con todos ellos iguales, comparar concentraciones, constantes, residuales, coeficientes y tolerancias junto con estados de parada; investigar discrepancias repetibles antes de atribuirlas a un programa. Conservar los resultados negativos y fallos. La decisión de aceptación y los casos experimentales definitivos corresponden exclusivamente al autor.
