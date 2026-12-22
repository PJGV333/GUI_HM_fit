# Interpreting results

Four questions are separate, and a good answer to one does not answer the others.

| Question | Where to look | What it does not tell you |
|---|---|---|
| Did the optimizer finish? | convergence, local optimality | whether another minimum is better |
| Do the data determine the constant? | status of the constant, correlations, rank | whether the model is right |
| How precise is it? | standard error, interval | the errors the model ignores: calibration, stock concentrations, temperature |
| Is the model chemically right? | residuals, comparison of models, independent evidence | — no statistic answers this alone |

## In order

1. **Read the warnings.** A result with an invalid speciation or a failed check should not be used.
2. **Look at the residuals of every signal, in the order of the titration.** A wave means a lack of fit. The standard errors are then too small, because they assume independent errors.
3. **Read the status of each constant.**

   | Status | Meaning | What to do |
   |---|---|---|
   | estimated | the data determine it | report it with its error and the model |
   | not located | the model could determine it, these data do not | do not report it as measured; design the experiment around it |
   | not identifiable | no data of this kind can separate it | fix it from another source, or report the combination that is determined |
   | at a bound | the optimizer stopped at a limit you set | check the limit; a symmetric interval is not valid |
   | insufficient dof | too few points for the model | simplify the model or measure more |

4. **Check the responses.** A negative absorptivity, or a limiting shift outside the range of the compound, is evidence about the model.
5. **Compare models by more than the RMS.** A model with more parameters always fits better. Use the nested F test or the information criteria, and ask whether the extra species is plausible.

## What to report

The model and the constants that were fixed; the definition of each constant (β or stepwise K, and the equilibrium of each pKa); temperature, solvent and ionic strength; the weights and the estimator; the value with its standard error and how it was obtained; the number of points and signals; the version of HM Fit. The workbook of *Save results* holds the numerical part.

## Frequent mistakes

- **Taking convergence as proof.** A titration without binding also converges. HM Fit then says *not located*.
- **Comparing β with K.** For H + 2G, K₂ = β₂/K₁.
- **Comparing with a published value without its conditions.** Two programs can solve different problems correctly: other weights, other fixed parameters, another definition of the constant.
- **Counting alternative fits as experiments.** Three models of one titration are one experiment.
- **Treating the standard error of one titration as the reproducibility.** Repeat the titration: the spread between repetitions is usually larger.
