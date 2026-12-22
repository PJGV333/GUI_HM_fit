# Part XI · Interpreting the results

## Is this result acceptable?

```{figure} images/fig/flow_decision.svg
:name: fig-decision
:alt: Decision flow for accepting a result
:width: 70%

Questions to answer, in this order. A *no* stops you: solve it before going on.
```

A good answer to one question does not answer the next. In particular, a converged fit with small errors may still describe the wrong chemistry.

1. **Converged, and balances hold?** See the label above the table and *Diagnostics* 1 to 3.
2. **Residuals without pattern?** Look at each signal in the order of the titration.
3. **Constants located?** Every free constant has an error and is not on a bound.
4. **One minimum?** Run *Multi-start* with 10 runs.
5. **Reasonable?** Absorptivities, limiting shifts, and the constant itself.
6. **Repeatable?** A second titration. No statistic replaces it.

## Reading the residuals

```{figure} images/fig/residual_gallery.svg
:name: fig-residuals
:alt: Six patterns of residuals

Six patterns (simulated). Green: acceptable. Orange: check the experiment. Red-orange: the model or its data are wrong.
```

| Pattern | Usual cause | What to do |
|---|---|---|
| random, of the size of the noise | — | go on |
| wave or curve | missing species, wrong stoichiometry, wrong totals | try another model with chemical sense; check the stocks |
| steady drift | dilution not included, baseline, evaporation, decomposition | check volumes and blank |
| funnel | error that grows with the signal or with the added guest | bootstrap; weights if you know the error |
| one isolated point | pipetting, a bubble, a typing mistake | find the cause. Remove it only with a reason other than its residual, and say so |
| neighbours alike, no clear shape | errors shared by successive points | real errors are larger than the calculated ones; repeat |

{numref}`fig-t03` shows a real case: the wave of the 1:1 model disappears with the second complex.

## Labels above the table

| Label | Meaning |
|---|---|
| Optimization converged | finished, with no observation |
| Converged with limitations | finished, but something limits the interpretation: open *Diagnostics* |
| Results available with warnings | there are values; at least one check needs attention |
| Stability: Stable / Warning / Ill-conditioned (Singular) | correlation between the constants ([Part X](10-statistics.md#correlation-and-conditioning)) |
| Uncertainty: conditional (see notes) | the errors are valid under the stated conditions, such as fixed weights and this minimum |
| Stored results | read from a file; nothing has been recalculated |
| Recomputed | a repetition of a stored calculation |

## From the message to the bench

The table goes from what you read to what you do. Read a row from left to right, and stop at the first cause that you can check.

```{table} Messages, meaning, causes, consequences and actions
:name: tab-messages

| Message | Mathematical meaning | Causes in the experiment | Consequence | What to do |
|---|---|---|---|---|
| **Converged with limitations** | the optimizer ended well, but a check on rank, bounds, uncertainty or other minima was not passed or not made | short titration; too many species; one start only | the constants are the best *for this model and start*; some may mean nothing | open *Diagnostics*, find the line that is not *Passed*, and look for it below |
| **Uncertainty: conditional** | the covariance was calculated with something taken as exact: weights, fixed constants, a constraint, this minimum | — | the real uncertainty is larger or equal | quote the condition; repeat with the fixed constant moved by its own error |
| **Stable** | correlation matrix with a small condition number | well-planned titration | the constants can be read one by one | go on. It says nothing about the model |
| **Ill-conditioned** | the condition number is large: a combination of constants is hardly seen | two complexes that grow together; range too short; similar spectra | large errors, correlated; $K_1K_2$ may be good and each K bad | samples at other ratios and concentrations; report the good combination |
| **Ill-conditioned (Singular)** | the rank is lower than the number of constants | only the sum or the ratio acts on the signal | infinitely many solutions | measure another species, fix one constant from another source, or simplify. {ref}`Tutorial 21 <tutorial-21>` |
| **Not identifiable** | zero sensitivity, or a direction without rank | the species does not form, or gives no signal and moves nothing | no error; the value shown depends on the start | remove the constant from the model or change the experiment |
| **Not located** | the sum of squares rises so slowly that the interval would exceed three decades (or the rules of [Part VII](07-acid-base.md#when-can-a-pka-be-determined)) | the pK<sub>a</sub> is outside the pH range; binding too strong or too weak for the concentrations | the order of magnitude is unknown | extend the range; report at most a limit |
| **At bound** | the optimizer wanted to go on; the gradient is not zero | data that push K to 0 or infinity; a wrong model | the value is *your* bound, not a result | widen once. If it follows, treat as *not located* |
| **High correlation** (\|r\| > 0.95) | the valley of the sum of squares is long and narrow | successive complexes; an electrode E₀ with a pK<sub>a</sub> | each constant uncertain, the combination not | give r; use equation {eq}`eq-varK2` for derived constants |
| **Negative coefficients** | the least-squares response is below zero | baseline, missing species, difference spectra | physical only for signed signals | [list of causes](05-spectroscopy.md#what-a-negative-absorptivity-is-telling-you); {ref}`tutorial 19 <tutorial-19>` |
| **Alternative minima: Not assessed** | one start was made | — | a better solution may exist | *Multi-start*, 10 runs |
| **A better minimum exists** | the scan of the only free constant found a lower objective elsewhere | start far from the solution; a signal that responds twice | the constant shown and its SE belong to the worse solution | start again from the value in the message, and compare the residuals |
| **SE not reported (EFA rank)** | fewer singular values than independently absorbing species | too much was cut from the data | the constants may be shifted or imprecise | keep more values, or switch *EFA* off |
| **Equivalent solutions, different constants** | several minima with the same objective | A → B → C with an unknown spectrum of B; symmetric models | the data do not choose | decide with chemistry, and say so |
```

*Not identifiable* and *not located* differ. In the first, no amount of the same data would help. In the second, the constant has an effect, but too small or outside your range: better data of the same kind could be enough.

## Dictionary of diagnostics

The five possible states are *Passed*, *Warning*, *Failed*, *Not assessed* (the check was not made) and *Not applicable*. **A warning is information, not a verdict.**

### 1. Numerical convergence

**Optimizer reported success** · severity: high.
: *Meaning:* the optimizer ended by one of its criteria. *If it fails:* starting values far away, bounds too narrow, or a model that the data do not determine. *Action:* *Suggest initial values*, then *Multi-start*. *Example:* `gtol termination condition is satisfied` is a normal end.

**Numerical convergence assessment** · high.
: *Meaning:* whether the objective improved and the fit moved from the start. *If it fails:* a fit that returns the starting values has learned nothing. *Action:* change the start and compare.

**Weight iteration (IRLS)** · low.
: *Meaning:* how many times the weights of NMR signals were updated, and why it stopped. *Consequence:* the errors are conditional on the last weights. *Action:* compare with *Unit*.

**Convergence warning / Multi-start run failed** (kinetics) · medium.
: *Meaning:* some runs did not finish. *Action:* if the best run is valid, the others only reduce the evidence. Narrow the bounds.

### 2. Chemical and physical feasibility

**Physical solution; Speciation converged at every point** · critical.
: *If it fails:* the concentrations are not valid. *Action:* **do not use the result.** Check the matrix, the units and extreme starting values.

**Constants inside the user bounds; Constants at a bound** · high.
: *Causes:* bounds too narrow, or data that push the constant to infinity. *Consequence:* the error is not valid. *Action:* widen the bound; if the constant follows it, it is not located. *Example:* log K running to 15 in a titration with very strong binding: only a lower limit is known.

### 3. Mass balance

**Stoichiometric mass balance (independent check)** · critical.
: *Meaning:* the totals are recalculated from the species. A normal value is below 10⁻⁹. *If it fails:* do not use the result, and report the problem.

### 4. Local optimality

**First-order optimality** · medium.
: *Meaning:* one more ideal step would not lower the sum of squares. *If it fails:* the fit stopped early. *Action:* start again from the fitted values. *Limit:* says nothing about other minima.

**Nelder–Mead polish** · medium.
: *Meaning:* a short search with another method around the solution found nothing better.

### 5. Parameter identifiability

**Structural and practical identifiability** · high.
: *Meaning:* effective rank, and which constants are weak. *Example:* `rank 1 of 2 free` means that only one combination of the two constants is determined. *Action:* fix one from another experiment, simplify the model, or change the experiment.

**Screening SE** · technical.
: a quick estimate used for the previous check. It is not the reported error.

**Observed species; NMR integral species; Known-pH components; Sample concentrations** · information.
: what you declared, so that a reader can check it.

### 6. Uncertainty reliability

**Uncertainty reliability; Uncertainty status reported by the core; Note** · medium.
: *Meaning:* the conditions of the errors. *Example:* *Analytic uncertainty is conditional on the weights used in the final fit*. *Action:* quote the condition. If the text says *not located* or *not identifiable*, do not report that constant as measured.

**Residuals independent along the titration; Residuals independent between wavelengths** · high.
: *Meaning:* the {index}`lag-1 autocorrelation`, that is, how much each residual resembles the next one: about 0 for independent noise. *Action:* along the titration, look for a missing species or a drift. Between wavelengths, use the bootstrap by *Titration point*: the analytical error is too small. A failed line is a warning, not a proof; a passed one does not prove independence.

**Bootstrap of the Errors tab; Errors tab: limitation** · high.
: *Meaning:* what the bootstrap resampled, how many units and how many effective ones, how many replicates were valid, and its limits. *Action:* {numref}`tab-which-error`.

**EFA: singular values kept; EFA: structure in the discarded part** · high.
: *Meaning:* the values kept against the species that absorb, and the first discarded value against the level of white noise. *Action:* {ref}`tutorial 20 <tutorial-20>`.

**Uncertainty method of an earlier version** · high.
: *Meaning:* stored results of a fit with *EFA* made before version 0.3.0-beta.1. Their SE, RMS and LOF refer to the reconstructed spectra. *Action:* repeat the fit.

### 7. Alternative minima

**Alternative minima search** · medium.
: *Not assessed* after one start: nobody looked. *Action:* *Multi-start*. With one free constant the line is scanned: *none found*, *found* (worse or equivalent) or *better found*. It covers the interval written there, not every value.

**Multi-start seeds; Equivalent multi-start solutions** · medium.
: *Meaning:* seeds, runs and selection rule. If runs with the same objective have different constants, the data do not choose between them. *Example:* A → B → C ({ref}`tutorial 11 <tutorial-11>`).

### 8. Inner solver

**Speciation (inner) solver; Spectral linear subproblem** · high.
: the calculations inside each step. *If they fail:* see *Feasibility*.

**Negative absorptivities (informative)** · depends on your signal.
: see [Part V](05-spectroscopy.md#what-a-negative-absorptivity-is-telling-you).

### 9. Numerical conditioning

**Parameter conditioning (correlation matrix)** · medium.
: *Example:* `condition number 307; max |correlation| 0.976`. *Action:* report the correlation, or the well-determined combination.

### 10. Computational performance

**Evaluations and time**
: information only.

## Good and bad fits, side by side

| Situation | What you see | Where in this manual |
|---|---|---|
| good | RMS equal to the noise, random residuals | {ref}`tutorial 2 <tutorial-2>` |
| model too simple | wave in the residuals, small errors | {ref}`tutorials 3 and 4 <tutorial-4>`, {ref}`12 <tutorial-12>` |
| wrong assignment | low RMS, impossible chemistry | {numref}`fig-wrong-parent` |
| constraint that hides a misfit | no negative values, much larger RMS | {numref}`fig-f01` |
| correlated constants | \|r\| above 0.95, errors above 20 % | {ref}`tutorial 4 <tutorial-4>` |
| constant not located | perfect fit, no error | {numref}`fig-pka-range` |
| local minimum | converged, residuals nearly normal | {numref}`fig-two-minima` |
| overfitting | RSS slightly lower, errors ten times larger | {numref}`fig-overfit` |

## What to report

1. The model, with every species, and the definition of each constant (β or stepwise K; the equilibrium of each pK<sub>a</sub>).
2. The constants that were fixed, and their source.
3. Solvent, temperature, ionic strength, and the range of concentrations.
4. Weights, estimator of the responses, and any constraint.
5. The value with its standard error, how it was calculated, and the number of points and signals.
6. The number of *independent titrations* and their spread.
7. RMS, and a figure with the residuals.
8. The program and version. Offer the workbook as supporting information.

*Example.* "log β₁₁ = 2.516 ± 0.037 and log β₁₂ = 4.54 ± 0.13 (standard errors from the covariance matrix; correlation 0.98), from a global fit of three ¹H signals at 13 concentrations to the model H, G, HG, HG₂, unit weights, HM Fit; one titration, RMS 0.0016 ppm."

## Limitations of the program

**Chemistry**

- Ideal solutions, constant temperature within a data set, additive volumes.
- NMR shifts in fast exchange only.
- One titratable compound refined at a time; no metal–ligand complexes with unknown pH.
- Kinetics by mass action in closed, mixed systems; initial concentrations are not refined.
- Limiting shifts and absorptivities cannot be fixed to known values in Spectroscopy and NMR.

**Statistics and calculation**

- Standard errors are linearized and assume independent errors.
- Measured pH values are taken as exact.
- Potentiometric points are not weighted by the slope.
- No optimizer guarantees the global minimum.
- Very stiff mechanisms can be slow.

**Testing**

- The dilution at known pH has been checked with synthetic data only.
- Laws with temperature have less testing than the rest.
- macOS has not been tested, and manual tests on Windows are limited.
- Results of version 0.2.0 have known defects, mainly in the errors. Repeat the calculation with a current version.

## Exercises

The worked answers are in [Solutions](solutions.md#part-xi).

1. *Converged with limitations*, RMS equal to the noise, log β₁₂ on its upper bound of 8. What do you report?
2. The residuals of three protons show the same wave. Name a cause in the model and two in the laboratory.
3. A fit is *Stable* and its RMS is five times the repeatability of the instrument. Is it acceptable?
