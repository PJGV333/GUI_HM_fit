# Guía de selección de resolvedores, optimizadores y estrategias (HM Fit actual)

Esta guía es práctica: dice qué elegir **hoy**, con el código tal como está (motor en b613159),
según la evidencia de `docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md`. No es la propuesta de
rediseño, que está en `docs/OPTIMIZATION_SIMPLIFICATION_PROPOSAL.md`.

## 1. Resumen en cinco líneas

1. **Algorithm for C:** Newton-Raphson. LM es el mismo método con amortiguamiento: da los mismos
   resultados (≤3,6e-10 relativo), tarda ≈1,5 veces más y no hubo ningún caso en el que resolviera
   algo que NR no resolviera.
2. **Una constante libre:** Powell dentro de una caja **estrecha y físicamente razonable**. Con la
   caja [0, 6] se recuperaron 300 de 300 casos, frente a 2 de 300 con [−1, 9]. Si la caja es amplia,
   use `differential_evolution` o `global_local`, o compruebe a mano el perfil con varios arranques.
3. **Varias constantes:** no confíe en un arranque aleatorio. Parta de valores químicamente
   plausibles; el inicio guiado por concentraciones es igual de bueno. Repita con
   `global_local` o `differential_evolution` con una semilla fija (Multi-start con un rango de
   semillas, por ejemplo `1-1`).
4. **No use** CG ni BFGS (ignoran Min/Max), SLSQP (puede detenerse en el arranque declarando
   éxito) ni basinhopping (caro y menos fiable que DE).
5. Un estado `valid` **no** certifica que el mínimo sea global ni que haya mejorado respecto del
   arranque. Compare siempre el resultado con sus estimaciones iniciales.

## 2. Por tipo de problema

| Situación | Elección actual recomendada | Por qué |
|---|---|---|
| 1 constante, caja razonable (≈±3 log unidades en torno a la escala −log C) | `powell` | Rápido (≈30 evaluaciones) y fiable en la caja razonable |
| 1 constante, caja amplia o desconocida | `global_local` o `differential_evolution` con una semilla | Powell con límites amplios falla con éxito declarado; los locales dependen del arranque (40–80 %) |
| 2–4 constantes, diseño informativo | arranque plausible + `powell` o `trust-constr`; confirmar con `global_local` | Los locales recuperan ≈85 % desde arranques plausibles y ≈40 % desde aleatorios |
| ≥4 constantes | `global_local` o `differential_evolution` (semilla) | Nelder–Mead, COBYLA y L-BFGS-B se detienen en mesetas |
| Diseño poco informativo (SE ≫ 1 log) | Ninguna elección numérica arregla la falta de información: cambie el diseño | Mínimos múltiples equivalentes (Δχ² < 1) |
| Refits de bootstrap | el optimizador del ajuste principal | La GUI cambia a Nelder–Mead si el optimizador declara fallo; hay que revisarlo en el registro |
| Cinética, pKa, potenciometría | sin elección (TRF de SciPy); use Multi-start en cinética | Mínimos simétricos (intercambio de k1 y k2) en A→B→C |

## 3. Reproducibilidad

* Los optimizadores estocásticos (DE, dual annealing, basinhopping, global_local) usan
  `seed=None` salvo que se escriba un **rango** de semillas en Multi-start. Para reproducir
  un ajuste, escriba `s-s` (una semilla) o `1-10`.
* Con una perturbación de ≤3 ulp en los datos, por ejemplo al guardar y releer el XLSX, la
  constante cambia según el optimizador:
  - hasta 9e-4 log con dual annealing;
  - hasta 1,5e-5 con basinhopping;
  - entre 1e-6 y 1e-5 con los métodos de gradiente;
  - nada con Powell, Nelder–Mead y DE con semilla.

## 4. Cuándo desconfiar del resultado

* La constante final es igual a la inicial.
* La constante está en un límite (Min o Max), o en una meseta: un complejo con log β muy bajo
  no contribuye y su constante no se mueve.
* Un segundo ajuste desde otra estimación da otra constante con un RMS casi igual.
* El optimizador es CG o BFGS y la constante está fuera de [Min, Max].
