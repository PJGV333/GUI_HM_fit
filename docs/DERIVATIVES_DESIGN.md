# Derivadas especializadas: diseño inicial

**Implementación experimental parcial:** existen sensibilidades especializadas y rutinas estequiométricas genéricas para equilibrio y cinética de acción de masas. Ninguna está integrada en los ajustes productivos. La cobertura de modelos y el Jacobiano residual siguen pendientes. La Fase 4 de interfaz gráfica está fuera de alcance.

## Equilibrio

### Prototipo estequiométrico genérico

`stoichiometric_log_sensitivity(model, concentrations, totals, log_beta_jacobian, fixed_mask=...)` usa la convención real de `NewtonRaphson`: `model` es componentes × especies, `c = β exp(model.T @ log(free))` y balances `model @ c = totals`. El llamador suministra las concentraciones completas ya equilibradas y `B=d(log10 β)/dθ`, de especies × parámetros; la rutina no infiere automáticamente cooperatividad, constantes fijas ni transformaciones, y no comprueba la ley de acción de masas. Comprueba únicamente entradas, balance y condición del sistema logarítmico, resuelve sin invertir y devuelve derivadas de todas las especies; columnas fijadas se devuelven como ceros. Las tolerancias de balance y condición son salvaguardas, no garantías universales. El usuario debe verificar que B y la formulación sean correctas; una solución no compatible requiere respaldo por diferencias finitas.

`tests/test_generic_equilibrium_sensitivity.py` contrasta 1:1 y 1:2 `Free`, `Step by step` y `Non-cooperative` con diferencias centradas del solver existente, conservación de masa, parámetros fijos y rechazos por balance/condición; el 1:1 se contrasta además con el prototipo especializado y su raíz independiente. Estas pruebas son locales y no validan todas las escalas, especies ausentes, ácido-base, estimaciones mal condicionadas aceptables ni transformaciones arbitrarias. No es el Jacobiano del residuo con proyección variable ni prueba mejora de tiempo o precisión de ajustes, y no se utiliza en producción.

`newton_stoichiometric_sensitivity` es un adaptador experimental más estricto: obtiene la matriz de transformación de las convenciones reales `Free`, `Step by step` o `Non-cooperative` de `NewtonRaphson`, comprueba identidad de componentes, acción de masas y balances, y rechaza concentraciones libres nulas o recortadas. No pide al llamador una matriz B arbitraria. Para solver, representación o transformación no compatibles falla explícitamente; la llamada productiva sigue usando diferencias finitas y no hay fallback automático dentro del adaptador. Se contrastaron dos concentraciones de 1:2, tres transformaciones, columnas fijas y rechazo de ley de acción de masas y cero recortado; 31 pruebas dirigidas de derivadas pasaron localmente. El prototipo inferior `stoichiometric_log_sensitivity` se conserva como referencia matemática, no como interfaz productiva segura. Siguen pendientes ácido-base, escalas más amplias, adaptadores de otros solvers y validación del residuo completo.

Para `F(c, θ)=0`, resolver `F_c S = -F_θ` mediante un sistema lineal, sin inversión explícita. Especificar orden y unidades de parámetros, incluidos log10 y su factor `ln(10)`. Comprobar residuo del balance, condicionamiento y singularidad antes de aceptar sensibilidades. Ensayar primero 1:1, después otros modelos y ácido-base; comparar con soluciones analíticas y diferencias centradas en varias escalas y pasos.

### Asociación 1:1 implementada

`hmfit_core.derivatives.equilibrium.association_11_logk_sensitivity` recibe totales y concentraciones libres de H y G, y log10(K), con unidades coherentes. Devuelve derivadas de `[H, G, HG]` respecto a log10(K), manteniendo totales fijos, y el condicionamiento y error relativo de balance. Resuelve el sistema lineal de los dos balances sin invertir matrices; rechaza balances relativos superiores a 1e-9, entradas no físicas/no finitas y número de condición superior a 1e12. Estos umbrales son salvaguardas, no una demostración universal de precisión.

`tests/test_derivatives_equilibrium.py` compara tres escalas con una raíz escalar Brent independiente, una fórmula analítica y diferencias centradas, comprueba conservación, rechazos y una solución del Newton–Raphson existente con tolerancia ajustada. Para H_total=0.001, G_total=0.002 y log10(K)=3, diferencia absoluta máxima frente a diferencias centradas con paso 1e-4: 1.18023e-12; condición 3.2255. Medición exploratoria local de 1000 llamadas: 31.07 µs para la sensibilidad con equilibrio ya suministrado frente a 15.63 µs para dos raíces Brent independientes; no es una comparación de ajuste completo ni muestra una mejora de rendimiento. No se ha validado aún para 1:2, cooperatividad, ácido-base, otras singularidades o Jacobianos VarPro.

## Cinética

### Prototipo de acción de masas desde el parser

`solve_mass_action_sensitivities` consume `KineticsModel`, sus reacciones expandidas y matriz `S`, y resuelve con SciPy concentraciones y sensibilidades respecto a constantes físicas explícitas. Construye derivadas de productos sin dividir por concentraciones o constantes, permite especies fijas, nombres de parámetros compartidos y sensibilidades iniciales no nulas. Los parámetros que no se piden permanecen constantes. Las pruebas comparan con diferencias centradas de `KineticsModel.solve_concentrations` para primer y segundo orden, reversible, consecutivo/compartido y especie fija, además de valores nulos. Son comparaciones acotadas, no una validación general.

Una comprobación adicional contrasta el caso genérico de primer orden con `solve_first_order_sensitivity` para constantes 0, 0.8 y 10 y verifica conservación de sensibilidad. En Linux, con BLAS de un hilo, los cuatro archivos dirigidos de derivadas dieron 26 pruebas aprobadas; esto no incluye una comparación de ajuste completo ni validación multiplataforma.

El prototipo **rechaza** Arrhenius/Eyring y resolvers personalizados: no convierte logaritmos ni unidades, y no implementa ajustes globales, condiciones iniciales variables gestionadas automáticamente, Jacobiano residual, proyección variable, NNLS ni cambios de conjunto activo. El llamador debe escoger explícitamente diferencias finitas de respaldo para esas rutas. No se ha demostrado una ventaja de rendimiento o precisión de un ajuste completo y no se conecta a `least_squares`.

Integrar con SciPy el sistema aumentado `c'=f(c,θ)`, `S'=f_c S+f_θ`, con `S(0)=∂c(0)/∂θ`. Documentar tolerancias, condiciones iniciales, parámetros compartidos y fijos. Contrastar contra diferencias centradas de **la misma** integración y revisar convergencia al reducir paso y tolerancias. Incluir modelos de primer y segundo orden, reversibles y consecutivos antes de proponer integración en producción.

### Primer orden implementado

`hmfit_core.derivatives.kinetics.solve_first_order_sensitivity` integra con SciPy `A'=-kA`, `B'=kA` y `S_A'=-A-kS_A`, `S_B'=A+kS_A`, respecto a la constante física k (no log10 k). Admite sensibilidades iniciales no nulas y reporta método, tolerancias y evaluaciones; rechaza datos físicos, tiempos y tolerancias inválidos. Las pruebas contrastan soluciones analíticas y diferencias centradas usando BDF del modelo cinético existente, para k=0, 0.8 y 10, incluyendo condiciones iniciales dependientes de k. En k=0 la diferencia centrada usa una extensión matemática al valor negativo de k para referencia, no un ajuste físico negativo.

En un caso exploratorio con k=0.7, 25 tiempos y BDF (rtol=1e-10, atol=1e-13), el error absoluto máximo fue 4.00e-10 frente a la solución analítica y 6.43e-9 frente a diferencias centradas con paso 1e-4. En 20 llamadas locales, el sistema ampliado tomó 9.58 ms/llamada frente a 12.21 ms para dos integraciones de referencia: medición puntual, no evidencia de rendimiento en un ajuste. No se ha validado aún segundo orden, reacciones reversibles o consecutivas, parámetros compartidos/fijos ni múltiples experimentos. No se sustituye ningún Jacobiano productivo.

## Proyección variable

La derivada debe corresponder al objetivo efectivo y a sus pesos, penalizaciones y suavizado. Para NNLS o conjuntos activos cambiantes no presupone diferenciabilidad; informar el cambio y usar respaldo verificado. Comparar exactitud, tiempo, escalamiento y singularidad; no sustituir ninguna ruta productiva antes de demostrar equivalencia o mejora.
