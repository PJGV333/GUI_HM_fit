# Uncertainty and identifiability

## What the standard error is

At the minimum, the model is replaced by its tangent plane. With the Jacobian J of the weighted residuals, after eliminating the linear responses, the covariance is

$$\operatorname{Cov}(\hat\theta)=s^2(J^\top J)^{-1},\qquad s^2=\frac{\mathrm{SSR}}{n_\text{obs}-p-n_\text{lin}} .$$

Here $p$ counts the refined constants and $n_\text{lin}$ the responses that the data determine. The 95 % interval is $\hat\theta\pm t_{0.975,\nu}\,\mathrm{SE}$. It assumes that the model is right, that errors are independent with the variance implied by the weights, and that the model is nearly linear over the interval. It does not include errors in the pH, the volumes or the stock concentrations.

In NMR with IRLS weights, the errors are conditional on the final weights.

## When no standard error is given

The fitted value is always shown. The error is left out, never set to zero, when:

| Status | Criterion |
|---|---|
| not identifiable | The Jacobian is rank-deficient, or the constant does not change the calculated data |
| not located (log₁₀ constants) | The 95 % half-width exceeds 3 decades: not even the order of magnitude is known |
| not located (pKa at measured pH) | No significant titration in a nested F test (p ≥ 0.05); or the sum of squares does not rise on one side within the pH range ± 3; or the half-width exceeds the pH range |
| at a bound | The value is on a limit |
| insufficient dof | $n_\text{obs}-p-n_\text{lin}\le 0$ |

The limits of 3 decades and of the pH range are reporting conventions. They remove intervals such as ±651 decades from a titration without binding. A constant just inside the limit is still poorly known: read the interval, not only the status.

## Structural and practical identifiability

*Structural*: two sets of parameters give exactly the same curve. More data of the same kind do not help. Example: with two components whose species all absorb at constant concentration, their individual molar responses cannot be separated, although the pKa can. HM Fit reports those responses as undetermined.

*Practical*: the parameters differ in principle, but these data do not separate them. Better data may help. In a kinetic study of anhydride hydrolysis used for validation, only the ratio of two constants could be determined in one of ten data sets; HM Fit marks both as not located.

A correlation above 0.95 between two constants is a warning, not an error. Report the combination that is well determined as well.

## Bootstrap

HM Fit generates synthetic data sets from the fit and refits them.

- **Standard** starts each refit at the solution. It checks the linear approximation, conditional on that minimum.
- **Robust** uses five starts and counts how many replicates prefer another minimum. It is not offered for NMR binding or kinetics.
- A bootstrap does not repair a wrong model, and with few points its intervals are not better than the analytical ones.
- With IRLS weights in NMR there is no full refit.

Set the seed and record it: the same seed, data and settings give the same replicates.

## Several minima

Multi-start runs the fit from several starts and keeps the lowest objective; among equivalent runs, the first. The result does not depend on the number of processors. If equivalent runs have different constants, Diagnostics says so. That is a property of the data, and no optimizer removes it.

## How far this has been checked

Synthetic studies compared the errors with the spread over many data sets:

- UV-Vis with two constants and noise that grows with the signal (500 data sets per level): ratio of standard error to real spread 0.95–1.00, coverage of the 95 % interval 0.93–0.95 (`docs/HETEROSCEDASTICITY_C20.md`).
- pKa at measured pH with two components (30–60 per case): coverage between 0.93 and 1.00, with wide binomial intervals because there were few data sets.
- Errors correlated along the spectrum: no method reached reliable coverage (`docs/STATISTICAL_VALIDATION.md`).
