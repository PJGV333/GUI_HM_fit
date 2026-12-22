# Part X · Statistics and uncertainty

## Six words that are not synonyms

| Word | Question it answers | Example |
|---|---|---|
| {index}`Precision <precision>` | how close are repeated results to each other? | 2.46, 2.47, 2.46 |
| {index}`Accuracy <accuracy>` | how close are they to the true value? | all 0.3 too high because of a wrong stock |
| {index}`Uncertainty <uncertainty>` | what range of values is reasonable? | 2.47 ± 0.05 |
| {index}`Repeatability <repeatability>` | spread in one laboratory, same solutions | three titrations in one day |
| {index}`Reproducibility <reproducibility>` | spread with new solutions, days or laboratories | usually larger |
| {index}`Convergence <convergence>` | did the calculation finish? | nothing about the chemistry |

To these add {index}`identifiability` (can these data determine the parameter?) and {index}`model validity` (is the model right?). A fit can converge, with tiny standard errors, and be wrong in all the others.

## Residuals and measures of misfit

The {index}`residual` is $r=y_{obs}-y_{calc}$. With $N$ values:

| Quantity | Definition | Unit |
|---|---|---|
| {index}`RSS` (or SSE) | $\sum r^2$ | signal² |
| {index}`RMS` | $\sqrt{\mathrm{RSS}/N}$ | signal |
| {index}`MAE` | $\sum\lvert r\rvert/N$ | signal |
| {index}`LOF <lack of fit>` | $100\,\mathrm{RSS}/\sum(y-\bar y)^2$ | % |
| $s^2$, {index}`residual variance` | $\mathrm{RSS}/\nu$ | signal² |

*Example.* Residuals 1, −2, 0, 1, 2 (10⁻³ ppm). RSS = 10, RMS = √(10/5) = 1.41, MAE = 6/5 = 1.2.

RMS is larger than MAE when a few residuals dominate. Compare the RMS with the error of your instrument: about 0.001–0.002 absorbance, or 0.001–0.005 ppm in ¹H NMR. An RMS several times larger means that the model is incomplete.

:::{note}
LOF in HM Fit is a ratio of *squares*, taken over all the signals together. Other programs use its square root, or another reference. A LOF of 0.01 % does not show that the model is right: the fit of tutorial 3 has 0.0013 % and an obvious pattern in the residuals. In the workbooks of Spectroscopy, the text beside LOF describes the denominator as Σy²; the number is calculated with the formula of the table above.
:::

## Degrees of freedom

$$\nu=N-p-n_{lin}$$ (eq-dof)

$p$ is the number of refined constants and $n_{lin}$ the number of responses *that the data determine*: the rank of the design of each channel, added over the channels.

*Example.* Tutorial 1: 17 samples × 301 wavelengths = 5117 values; 3 absorbing species × 301 = 903 responses; 1 constant. $\nu=5117-903-1=4213$.

## Covariance and standard error

Near the minimum the model is almost a plane, and

$$\operatorname{Cov}(\hat\theta)=s^2(\mathbf J^{\mathsf T}\mathbf J)^{-1},\qquad \mathrm{SE}_i=\sqrt{\operatorname{Cov}_{ii}} .$$ (eq-cov)

*A numeric case.* Two constants, $s=0.002$ and $\mathbf J^{\mathsf T}\mathbf J=\begin{pmatrix}4&3\\3&4\end{pmatrix}$. The inverse is $\frac17\begin{pmatrix}4&-3\\-3&4\end{pmatrix}$, so SE = $0.002\sqrt{4/7}=0.0015$ for both, and the {index}`correlation` is $-3/4$. If the other constant were known, the SE would be $0.002/\sqrt4=0.0010$.

The {index}`standard error` is valid if

1. the model is right;
2. the errors are {index}`independent <independent errors>`;
3. their size is the one assumed by the weights;
4. the model is nearly linear within the interval.

It includes *nothing* about errors in stock solutions, volumes, temperature or pH.

The {index}`confidence interval` of 95 % is $\hat\theta\pm t_{0.975,\nu}\,\mathrm{SE}$. With many degrees of freedom $t=1.96$; with $\nu=5$ it is 2.57.

## From log K to K

HM Fit refines log₁₀ K. To speak about $K$, the errors must be transformed. By the {index}`delta method`,

$$\mathrm{SE}(K)\approx\left|\frac{dK}{d\log K}\right|\mathrm{SE}(\log K)=\ln(10)\,K\,\mathrm{SE}(\log K).$$ (eq-delta)

**Worked example.** $\log_{10}K=2.3781$, SE = 0.1179.

| Step | Calculation | Result |
|---|---|---|
| value | $10^{2.3781}$ | 238.8 M⁻¹ |
| standard error | $2.3026\times238.8\times0.1179$ | 64.8 M⁻¹ |
| relative standard error | $2.3026\times0.1179$ | 27.1 % |
| 95 % interval of log K (large $\nu$) | $2.3781\pm1.96\times0.1179$ | 2.147 to 2.609 |
| 95 % interval of K, transformed | $10^{2.147}$ to $10^{2.609}$ | 140 to 407 M⁻¹ |

```{figure} images/fig/delta_method.svg
:name: fig-delta
:alt: Distribution of log K and of K

The example of the text. Symmetric in log K, not in K. The shaded areas are the 95 % intervals.
```

**Why the error of K is not 10^SE.** $10^{0.1179}=1.312$. This is a *factor*, not an error: K lies between $238.8/1.312$ and $238.8\times1.312$ (182 to 313), one standard error to each side. An error of "1.31 M⁻¹" would be 50 times too small.

**When to prefer the interval.** For SE(log K) above about 0.1, quote log K ± SE or the transformed interval. $238.8\pm1.96\times64.8$ would give 112 to 366: the wrong centre and the wrong ends.

### Derived constants

For $\log K_2=\log\beta_{12}-\log\beta_{11}$ the correlation enters:

$$\mathrm{SE}^2(\log K_2)=\mathrm{SE}_1^2+\mathrm{SE}_2^2-2\,r\,\mathrm{SE}_1\mathrm{SE}_2 .$$

In tutorial 4 the errors are 0.0371 and 0.1302, with $r=0.976$. Then SE(log K₂) = 0.094. Ignoring $r$ would give 0.135.

## Correlation and conditioning

```{figure} images/fig/correlation.svg
:name: fig-correlation
:alt: Confidence ellipses for three correlations

Two estimated constants, in units of their standard errors, for three values of $r$ (simulated; the ellipse contains 95 %). The separate errors are the same in the three cases. With $r=0.99$ almost only one combination is known.
```

The {index}`condition number` that HM Fit shows is that of the correlation matrix. It is 1 for independent constants, and also for a model with only one constant, where it says nothing.

| Label | Condition number | or largest \|r\| |
|---|---|---|
| Stable | below 10⁴ | below 0.95 |
| Warning | from 10⁴ | from 0.95 |
| Ill-conditioned | above 10⁸, or singular | from 0.99 |

A high correlation is not a mistake. In a model with HG and HG₂ it is normal. It means that you should report the covariance, or the combination that is well determined.

## Identifiability

**{index}`Structural <identifiability; structural>`**: two different sets of parameters give *exactly* the same signal. More data of the same kind do not help. Examples: $k_1$ and $k_2$ in A → B + C when only A is seen; E₀ and pK<sub>a</sub> in some electrode calibrations.

**{index}`Practical <identifiability; practical>`**: in principle they differ, but these data do not show it. A better experiment may help. Example: the pK<sub>a</sub> outside the measured range of {numref}`fig-pka-range`.

The {index}`likelihood profile` is the clearest picture. Fix one constant at several values, refit the rest each time, and draw the sum of squares. A closed valley means *determined*; a side that stays flat, *not located*. *Optimization strategy: Profile search* draws it for a model with one free constant.

### When HM Fit gives no error

The value is always shown. The error is omitted, never written as zero:

```{table} States of a constant
:name: tab-status

| Status | Criterion | What it means |
|---|---|---|
| Free | — | estimated, with its error |
| Fixed | set by you | not estimated |
| not identifiable | rank-deficient Jacobian, or the signal does not change with it | no data of this kind determine it |
| not located | 95 % half-width above 3 decades; for pK<sub>a</sub> at known pH, the three tests of Part VII | these data do not determine it |
| at a bound | the value is on *Min* or *Max* | the interval is not valid |
| insufficient degrees of freedom | $\nu\le0$ | more unknowns than data |
```

The limit of 3 decades is a convention of the program. A constant with ±2.9 decades has an error, and is still unknown.

## When the errors are not ideal

{index}`Heteroscedasticity <heteroscedasticity>` means that the error changes from point to point. {index}`Correlated errors <correlated errors>` means that one point's error resembles its neighbour's; it is typical of titrations, because a wrong volume affects all the later points, and of spectra, because a baseline shift affects all the wavelengths.

```{figure} images/fig/coverage.svg
:name: fig-coverage
:alt: Confidence intervals in three noise situations

Coverage of the 95 % interval. Each line is the interval from one simulated 1:1 titration of 16 points (true log K = 2.80); orange intervals miss the true value. 40 of the 1000 simulations of each case are drawn; the percentages use the 1000.
```

```{table} The simulations of the previous figure
:name: tab-coverage

| Noise | Coverage (nominal 95 %) | Mean SE / real spread |
|---|---|---|
| independent, constant | 96.0 % | 1.02 |
| independent, growing with [G] | 97.8 % | 1.12 |
| correlated between neighbours (coefficient 0.8) | **63.8 %** | 0.43 |
```

With correlated noise the standard error is less than half of what it should be, and one interval in three misses the truth, with a perfect model. This is the usual reason why repeated titrations differ more than their standard errors say. **The remedy is to repeat the titration, not to change the statistics.** For three titrations with log K = 2.41, 2.49 and 2.47, report the mean 2.457 and the standard deviation 0.042, or its standard error $0.042/\sqrt3=0.024$.

## Bootstrap and Monte Carlo

Both replace formulas by simulation: create many synthetic data sets, fit each one, and look at the spread.

- **{index}`Monte Carlo <Monte Carlo simulation>`** creates the noise from an assumed distribution. HM Fit does not offer it for user data; the figure above is an example.
- **{index}`Bootstrap <bootstrap>`** takes it from the residuals of the fit. HM Fit uses the {index}`wild bootstrap <bootstrap; wild>`: each new data set is the fitted curve plus the residuals of each point multiplied by a random factor, +1 or −1 (*Rademacher*) or two asymmetric values (*Mammen*). A point with large residuals keeps large errors, so changing noise is respected. The residuals are enlarged by $\sqrt{N/\nu}$ to compensate for the fit.
- **{index}`Block bootstrap <bootstrap; block>`**: with *Titration point* the same factor multiplies all the signals of one sample, which preserves the correlation *between wavelengths*. It does not preserve correlation *between samples*.

In tutorial 14, for the data of tutorial 3, the analytical error of log K is 0.0101 and that of the full bootstrap 0.0184. The difference has a cause: the largest residuals are at the ends of the titration, where they weigh most. It is another sign that the 1:1 model is not enough.

| | Analytical | Bootstrap |
|---|---|---|
| Cost | none | seconds to minutes |
| Noise that changes | no | yes |
| Asymmetric intervals | no | yes, with full refit |
| Errors shared by neighbouring samples | no | no |
| Wrong model | no | no |
| Few points (below about 10) | poor | poor |

With 16 points there are only $2^{16}$ sign combinations; with 6, 64. HM Fit warns when they are few.

## Comparing models

A model with more parameters always has a lower RSS. Ask whether it is lower *enough*. For nested models with independent errors, the {index}`F test`:

$$F=\frac{(\mathrm{RSS}_1-\mathrm{RSS}_2)/(\nu_1-\nu_2)}{\mathrm{RSS}_2/\nu_2} .$$ (eq-ftest)

*Example, tutorials 3 and 4.* RSS₁ = 1.0337×10⁻³ with ν₁ = 32; RSS₂ = 9.593×10⁻⁵ with ν₂ = 28. $F=(9.377\times10^{-4}/4)/(3.426\times10^{-6})=68.4$; the 1 % limit is 4.1. The second complex is strongly supported *by these residuals*. Correlated errors make $F$ too large, so treat values close to the limit as undecided.

HM Fit does not compute this test for complexes. The numbers needed are in the sheet *Statistics* of the workbooks.

```{figure} images/fig/overfit.svg
:name: fig-overfit
:alt: Sum of squares and standard error for three models

Overfitting. Simulated 1:1 titration of 14 points (log K = 3.0, noise 0.003 ppm) fitted with one, two and three complexes. The sum of squares falls each time. The error of log K₁₁ rises from 0.03 to 0.5 and 0.7: the extra species explain noise and destroy the information about the real one.
```
