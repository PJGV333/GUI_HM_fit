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

RMS is larger than MAE when a few residuals dominate. Compare the RMS with the repeatability of *your* measurement. Values often met are 0.001–0.002 absorbance and 0.001–0.005 ppm in ¹H NMR, but they depend on the instrument, the line width and the operator: measure the same sample several times and use that number. An RMS several times larger says that something is not described: the model, the concentrations, the baseline or the assumed noise. It does not say which.

An RMS *smaller* than the repeatability is also a sign. The model may have so many parameters that it follows the noise.

:::{note}
LOF in HM Fit is a ratio of *squares*, taken over all the signals together. Other programs use its square root, or another reference. A LOF of 0.01 % does not show that the model is right: the fit of tutorial 3 has 0.0013 % and an obvious pattern in the residuals.
:::

## Degrees of freedom

The residuals of a fit are smaller than the true errors, because the parameters were chosen to make them small. Each parameter that the data determine uses up one value. What remains are the {index}`degrees of freedom`:

$$\nu=N-p-n_{lin}$$ (eq-dof)

$p$ is the number of refined constants and $n_{lin}$ the number of responses *that the data determine*: the rank of the design of each channel, added over the channels.

*Example.* Tutorial 1: 17 samples × 301 wavelengths = 5117 values; 3 absorbing species × 301 = 903 responses; 1 constant. $\nu=5117-903-1=4213$. The residual variance is $s^2=\mathrm{RSS}/\nu$: the best estimate of the noise variance *if the model is right*. If it is wrong, $s^2$ also contains the misfit, and no formula separates the two.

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

:::{admonition} Relative standard error is not relative error
:class: note
The column *Relative SE (%)* is $100\,\mathrm{SE}(K)/K$. It is a prediction of the spread of $K$ if the experiment were repeated with other random noise. It is **not** the difference between your $K$ and the true value. That difference, the *error*, is unknown in a real experiment; only with simulated data can it be calculated. In tutorial 2 the relative SE of β₁₂ is 0.41 % and the real error is 0.21 %. In tutorial 22 without the volumes, the standard error of the pK<sub>a</sub> is 0.006 and the real error is 0.14, twenty times more.
:::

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

For $\log K_2=\log\beta_{12}-\log\beta_{11}$ the covariance enters:

$$\operatorname{Var}(\log K_2)=\operatorname{Var}(\log\beta_{12})+\operatorname{Var}(\log\beta_{11})-2\operatorname{Cov}(\log\beta_{12},\log\beta_{11}).$$ (eq-varK2)

*Tutorial 4, step by step.* The sheet *Parameters* gives SE 0.03706 and 0.13017, and the sheet *Correlation* $r=0.9764$.

| Step | Calculation | Result |
|---|---|---|
| variances | $0.13017^2$ and $0.03706^2$ | 0.016944 and 0.001374 |
| covariance | $0.9764\times0.13017\times0.03706$ | 0.004710 |
| variance of log K₂ | $0.016944+0.001374-2\times0.004710$ | 0.008898 |
| SE(log K₂) | $\sqrt{0.008898}$ | **0.0943** |
| relative SE of K₂ | $230.26\times0.0943$ | 21.7 % |

The *Step by step* fit of {ref}`tutorial 17 <tutorial-17>` gives the same 0.0943. Without the covariance the result would be 0.135, 43 % too large. The general rule is the {index}`delta method` with a matrix: for any function $g(\theta)$, $\operatorname{Var}(g)\approx\nabla g^{\mathsf T}\operatorname{Cov}(\theta)\,\nabla g$ {ref}`[17] <ref-gum>`.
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

A parameter is {index}`identifiable <identifiability>` if the data can tell its value from others. Two questions are different {ref}`[18] <ref-bellman>` {ref}`[19] <ref-raue>`.

**{index}`Structural <identifiability; structural>`**: two different sets of parameters give *exactly* the same signal. More data of the same kind do not help. Examples: $k_1$ and $k_2$ in A → B + C when only A is seen; E₀ and pK<sub>a</sub> in some electrode calibrations.

**{index}`Practical <identifiability; practical>`**: in principle they differ, but these data do not show it. A better experiment may help. Example: the pK<sub>a</sub> outside the measured range of {numref}`fig-pka-range`.

The {index}`likelihood profile` is the clearest picture. Fix one constant at several values, refit the rest each time, and draw the sum of squares. A closed valley means *determined*; a side that stays flat, *not located*. The values with

$$\mathrm{RSS}(\theta)\le\mathrm{RSS}_{min}\Big(1+\frac{F_{0.95}(1,\nu)}{\nu}\Big)$$ (eq-profile)

form a 95 % interval that does not need the curve to be a parabola.

```{figure} images/fig/profiles_t04.svg
:name: fig-profiles-t04
:alt: Profiles of the two constants of tutorial 4

Profiles for the data of tutorial 4, calculated for this manual outside HM Fit. Dashed: limit of equation {eq}`eq-profile`. Red: interval from the standard error. The real interval of log β₁₂, 4.16 to 4.87, is wider and less symmetric than 4.27 to 4.81.
```

HM Fit does not draw profiles of two or more constants. You can make one by hand: tick *Fixed* for the constant, fit at five or six values, and write down the RSS. *Optimization strategy: Profile search* scans a model with one free constant; it is a search for the start, not an interval. The module Acid–base uses a profile inside, to decide whether a pK<sub>a</sub> is located ([Part VII](07-acid-base.md#when-can-a-pka-be-determined)).

**{index}`Conditional uncertainty <uncertainty; conditional>`.** Every standard error answers "how uncertain is this, *given* the rest?" The rest includes the model, the fixed constants, the weights, the minimum that was found and the totals. When you fix log β₁₁ of tutorial 4 at 2.467, the SE of log β₁₂ falls from 0.130 to 0.042. Nothing was measured better. The uncertainty of β₁₁ was declared to be zero.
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

With correlated noise the standard error is less than half of what it should be, and one interval in three misses the truth, with a perfect model. This is one common reason why repeated titrations differ more than their standard errors say; different stock solutions are another. **The remedy is to repeat the titration, not to change the statistics.** For three titrations with log K = 2.41, 2.49 and 2.47, report the mean 2.457 and the standard deviation 0.042, or its standard error $0.042/\sqrt3=0.024$.

(efa-errors)=
### After a reconstruction (EFA)

The option [*EFA*](05-spectroscopy.md#efa) fits a copy of the spectra with $k$ singular values. Which residuals measure the noise? In a fit without weights or constraints the two parts of equation {eq}`eq-three-residuals` are orthogonal, so

$$\mathrm{RSS}_{exp}=\mathrm{RSS}_{rec}+\mathrm{RSS}_{discarded} .$$ (eq-rss-efa)

*Example.* {ref}`Tutorial 20 <tutorial-20>`, three values: $5.651\times10^{-4}=0.371\times10^{-4}+5.280\times10^{-4}$. The copy keeps 7 % of the residual sum of squares. Dividing that 7 % by the 859 degrees of freedom of the whole matrix gives an SE four times too small. HM Fit did so before version 0.3.0-beta.1.

The noise reaches the constants through the reconstruction. If $\mathbf J_j$ is the derivative of the residuals with $\theta_j$ (as a matrix), $\mathbf W$ the weights and $D\Pi_k$ the derivative of the operation "keep $k$ singular values" {ref}`[47] <ref-feppon>`, then to first order

$$\operatorname{Cov}(\boldsymbol\theta)=s^2\,\mathbf G^{-1}\mathbf H\mathbf H^{\mathsf T}\mathbf G^{-1},\qquad \mathbf G=\mathbf J\mathbf J^{\mathsf T},\qquad \mathbf H_j=D\Pi_k[\mathbf W\circ\mathbf J_j]\oslash\mathbf W,\qquad s^2=\frac{\mathrm{RSS}_{exp}}{\nu} .$$ (eq-cov-efa)

Rows of $\mathbf J$ and $\mathbf H$ are the constants; $\circ$ and $\oslash$ multiply and divide element by element. When $k$ is at least the number of independent species and the noise is small, the derivatives $\mathbf J_j$ already belong to what the reconstruction keeps. Then $\mathbf H=\mathbf J$, and the equation becomes $s^2(\mathbf J\mathbf J^{\mathsf T})^{-1}$: **the covariance of the fit without EFA**.

```{figure} images/fig/efa_precision.svg
:name: fig-efa-precision
:alt: Constants, standard errors and coverage with and without EFA in 1000 simulated titrations

Why cleaning the data does not make the constants better: 1000 **simulated** repetitions of tutorial 2, fitted with 3 and 4 singular values and without EFA. Left: each point is one repetition (the first 200); both fits give the same constant. Centre: the spread of the constants, and the mean SE calculated with each set of residuals. Right: how many intervals of 95 % contain the true value. Made by `tools/efa_validation.py`.
```

```{table} Simulated titrations: true spread, SE and coverage of the intervals of 95 %
:name: tab-efa

| System, first constant | Values kept | SD of 1000 results | Mean SE | Coverage | Coverage with the residuals of the copy |
|---|---|---|---|---|---|
| 1:2 (tutorial 2) | off | 0.00187 | 0.00178 | 94.3 % | 94.3 % |
| 1:2 (tutorial 2) | 4 | 0.00187 | 0.00178 | 94.3 % | **56.6 %** |
| 1:2 (tutorial 2) | 3 | 0.00187 | 0.00178 | 94.3 % | **37.7 %** |
| 2:1 | off | 0.00793 | 0.00826 | 95.9 % | 95.9 % |
| 2:1 | 3 | 0.00793 | 0.00826 | 95.9 % | **45.3 %** |
```

A coverage calculated from 1000 repetitions has an uncertainty of 0.7 %.

Conditions of the equation: those of any linear SE (independent errors, correct weights, a correct model) and a $k$ that is not lower than the number of independent species. With a lower $k$ HM Fit gives no SE, neither here nor with the bootstraps: they would take the chemical signal that was removed for noise. With enough values, the bootstrap with full refit repeats the reconstruction in each replicate with *your* $k$. If you chose $k$ by looking at the same data, no method here includes that choice.

Correlated noise breaks the linear SE with and without EFA. In simulations of tutorial 2 with a correlation of 0.8 between neighbouring wavelengths, its intervals of 95 % contained the true constant only 66 % of the times. *Resample by: Titration point*, which takes each whole spectrum as one unit, does better: 91 % in {numref}`tab-bootstrap-coverage`.

## Bootstrap and Monte Carlo

Both replace formulas by simulation: create many synthetic data sets, fit each one, and look at the spread {ref}`[20] <ref-efron>` {ref}`[21] <ref-wu>` {ref}`[22] <ref-mammen>`.

- **{index}`Monte Carlo <Monte Carlo simulation>`** creates the noise from an assumed distribution. HM Fit does not offer it for user data; the figure above is an example.
- **{index}`Bootstrap <bootstrap>`** takes it from the residuals of the fit. HM Fit uses the {index}`wild bootstrap <bootstrap; wild>`: each new data set is the fitted curve plus the residuals of each point multiplied by a random factor, +1 or −1 (*Rademacher*) or two asymmetric values (*Mammen*). A point with large residuals keeps large errors, so changing noise is respected. The residuals are enlarged by $\sqrt{N/\nu}$ to compensate for the fit.
- **{index}`Block bootstrap <bootstrap; block>`**: with *Titration point* the same factor multiplies all the signals of one sample, which preserves the correlation *between wavelengths*. It does not preserve correlation *between samples*.

*By hand, one replicate.* Fitted values 7.00, 7.40, 7.60; residuals +0.02, −0.01, +0.03. The random signs are −, +, −. New data: $7.00-0.02$, $7.40-0.01$, $7.60-0.03$. Fit them, write down $\log K$, and repeat 1000 times. The standard deviation of the 1000 values is the bootstrap SE; the values that leave 2.5 % on each side are the 95 % interval.

In tutorial 14, for the data of tutorial 3, the analytical error of log K is 0.0101 and that of the full bootstrap 0.0184. **What does such a difference mean?** Only that at least one assumption of the formula matters here: equal variances, independence between the signals, or linearity. In this case the largest residuals are at the ends of the titration, where they weigh most. The difference alone does not prove that the chemical model is wrong, and two methods that agree do not prove that it is right. The case against the 1:1 model comes from the pattern of the residuals.

| | Analytical | Bootstrap |
|---|---|---|
| Cost | none | seconds to minutes |
| Noise that changes | no | yes |
| Asymmetric intervals | no | yes, with full refit |
| Errors shared by neighbouring samples | no | no |
| Wrong model | no | no |
| Few points | good, if its assumptions hold | too short by titration point |

(bootstrap-unit)=
### Titration point or data element?

*Resample by* decides what counts as one independent error.

- **Titration point** (the default): the errors of one sample stay together. The program learns the noise from the samples, so it needs many of them.
- **Data element**: each absorbance or shift has its own error. There are hundreds of them, but only if they really are independent.

How good is each one? The table counts, in **simulated** titrations, how many intervals of 95 % contain the true constant. The model is correct in all of them. In the *spread* design (tutorial 2) many samples inform about the constants. In the *concentrated* one, host and guest grow together from almost zero, and very few samples decide.

```{table} Simulated 1:2 titrations: intervals of 95 % that contain the true log β₁₁
:name: tab-bootstrap-coverage

| Design | {index}`Effective points <effective points>` | Noise between wavelengths | Analytical | Titration point | Data element |
|---|---|---|---|---|---|
| spread, 24 samples | 14 | independent | 95 % | 92 % | 95 % |
| spread, 24 samples | 14 | correlated (0.8) | **67 %** | 91 % | **66 %** |
| spread, 12 samples | 7 | independent | 95 % | 87 % | 95 % |
| spread, 12 samples | 7 | correlated (0.8) | **66 %** | 87 % | **64 %** |
| concentrated, 24 samples | 2 | independent | 95 % | **74 %** | 93 % |
| concentrated, 24 samples | 2 | correlated (0.8) | **53 %** | **75 %** | **45 %** |
```

Made by `tools/bootstrap_validation.py`: 4000 titrations in each row, linearized bootstrap with 1000 replicates. The uncertainty of these percentages is below 1 %. A full refit of every replicate gave the same picture.

Three lessons:

1. *Correlated noise ruins the analytical error and Data element*, with any number of samples. That is why *Titration point* is the default.
2. *Titration point is a little short with few samples, and very short when few of them decide the constant.* The cause is not the number of replicates: a larger B does not help.
3. *What counts is the number of effective points*, not of samples. If $q_i$ is the part of the variance of a constant that comes from sample $i$, the effective number is $(\sum q_i)^2/\sum q_i^2$ {ref}`[49] <ref-satterthwaite>`. Two samples with all the information give 2, however many others there are.

*Example.* Four samples contribute 0.4, 0.4, 0.1 and 0.1 of the variance: $1^2/(0.16+0.16+0.01+0.01)=2.9$ effective points.

HM Fit writes the effective number of the least supported constant next to the result, and repeats it in *Diagnostics*, in the *Full report* and in the workbook. Below 20 it says that the interval tends to be short. Below 5 it asks you not to report it as an interval of 95 %. The corrections for few blocks that exist in the literature {ref}`[50] <ref-pustejovsky>` are not in this version.

### Which error should I report?

```{table} Choice of the method
:name: tab-which-error

| Your data | Use | Remember |
|---|---|---|
| residuals without pattern, equal noise | analytical | it is enough in most cases |
| spectra with a baseline that moves, or *Diagnostics* says that neighbouring wavelengths are correlated | bootstrap by *Titration point* | the analytical error can be half of the real one |
| the same, with less than 20 effective points | both; report the larger one | even that one may be short. Repeat the titration |
| the same, with less than 5 effective points | no method here is reliable | add samples where the signal changes, or repeat the titration |
| few samples, and signals with independent noise | analytical, or *Data element* | check first that *Diagnostics* finds no correlation |
| noise that grows along the titration | bootstrap by *Titration point*; or weights, if you know the noise | the analytical error assumes equal noise |
| NMR: a few signals | analytical and *Titration point*; report the larger one | an error in the added volume moves all the signals together |
| residuals alike in neighbouring samples | none is enough | a missing species or a drift. Correct the model, then repeat the titration |
| spectra reconstructed with *EFA* | the same rules | the errors already refer to the experimental spectra |
| an important constant | repeated titrations with new solutions | the only way to include volumes, stocks and temperature |
```

*What an SE is.* The spread that log K would have if the same titration were repeated many times with new random noise. *What a {index}`confidence interval` of 95 % is.* The result of a recipe that contains the true value in 95 of 100 such repetitions, **when its assumptions hold**. It is not a probability of 95 % for *your* interval, and no recipe here knows about a wrong stock solution.

## Comparing models

Two models are {index}`nested <nested models>` if one is the other with a restriction: HG is HG + HG₂ with β₁₂ = 0. The larger model contains all the solutions of the smaller one. So, *for the same data, the same objective and the global minimum of both*, its RSS cannot be larger. It can be equal, and it is nearly always a little smaller, because it also fits noise.

The rule has limits, and seeing it broken is a useful warning:

- a **local minimum** can leave the larger model with the higher RSS: the larger fit is not finished;
- **bounds or fixed constants** can exclude the solution of the smaller model;
- with **penalties**, **NNLS**, or **weights estimated from the residuals** (*Per signal (IRLS)*), the objective is not the plain RSS, or is not the same for both models. Then compare the objectives, or repeat with *Unconstrained* and *Unit*;
- models that are **not nested**, such as HG₂ against H₂G, obey no rule.

So ask whether the RSS is lower *enough*. For nested models with independent normal errors of equal size, the {index}`F test`:

$$F=\frac{(\mathrm{RSS}_1-\mathrm{RSS}_2)/(\nu_1-\nu_2)}{\mathrm{RSS}_2/\nu_2} .$$ (eq-ftest)

*Example, tutorials 3 and 4.* RSS₁ = 1.0337×10⁻³ with ν₁ = 32; RSS₂ = 9.593×10⁻⁵ with ν₂ = 28. $F=(9.377\times10^{-4}/4)/(3.426\times10^{-6})=68.4$. The table of $F(4,28)$ gives 4.07 for 1 %.

### What F = 68 does not say

**The table is not strictly valid here.** Its derivation needs that, when the smaller model is true, the extra parameters have ordinary values inside their range. That fails twice. If HG₂ does not exist, β₁₂ = 0 is on the *boundary* of the possible values {ref}`[23] <ref-self>`. And then the shifts of HG₂ multiply a concentration of zero: any value is as good, so they are {index}`unidentifiable under the null hypothesis <F test; nuisance parameters>` {ref}`[24] <ref-davies>`. The four "extra parameters" are not four ordinary parameters.

A direct answer is a simulation. Take the fitted HG model as the truth, add noise, fit both models, calculate $F$, and repeat.

```{figure} images/fig/null_ratio.svg
:name: fig-null
:alt: Distribution of F when only HG exists

$F$ in 2000 simulated copies of tutorial 3 in which only HG exists, calculated for this manual outside HM Fit. Left: independent noise. Right: noise in which each sample resembles its neighbour (coefficient 0.8).
```

| Noise in the simulation | 95 % of the values are below | 99 % below | Largest of 2000 |
|---|---|---|---|
| table of F(4, 28) | 2.71 | 4.07 | — |
| independent | 2.47 | 3.69 | 7.1 |
| correlated along the titration | 11.2 | 18.3 | 35.6 |

With independent noise the table happens to be a fair guide. With correlated noise the limit is four times higher: an $F$ of 8 would mean nothing. In both cases 68 is outside. The conclusion is solid: *noise alone, of these two kinds, does not explain the failure of the HG model*.

**Three claims, three kinds of evidence:**

| Claim | Evidence | For tutorial 4 |
|---|---|---|
| statistical: HG alone does not describe the data | $F$ with a simulated reference, residuals | yes |
| adequacy: HG + HG₂ describes them | residuals without pattern, of the size of the repeatability, constants that are located | yes, with β₁₂ known to 30 % |
| chemical: HG₂ exists in the solution | another titration at a different host concentration, another technique, structure | **not shown by this fit** |

Anything that bends the curve in a similar way would also give a large $F$: a wrong host concentration, aggregation of the guest, a change of the medium, or H₂G. (With H₂G in place of HG₂ the RMS is 0.00244, worse than 0.00157, but far better than HG alone.)

### Other tools

- **{index}`Information criteria <information criteria>`** compare models that need not be nested. For least squares, $\mathrm{AICc}=N\ln(\mathrm{RSS}/N)+2k+2k(k+1)/(N-k-1)$, with $k$ all the parameters, the responses and the variance included {ref}`[25] <ref-akaike>` {ref}`[26] <ref-hurvich>`; the model with the lower value is preferred {ref}`[45] <ref-burnham>`. In the example $k$ is 8 and 12, and the difference is −78 in favour of HG₂. Like $F$, it assumes independent errors. HM Fit writes AIC and BIC only in some reports of Acid–base; you can calculate them from the sheet *Statistics*.
- **Simulation of the null model**, as above: valid for boundary cases, and for any noise that you can describe.
- **Prediction**: fit half of the samples and predict the other half, or predict a titration at another concentration. It is the test that means most to a chemist.

HM Fit computes neither the F test for complexes nor the simulation. The numbers needed for the first are in the sheet *Statistics*.

```{figure} images/fig/overfit.svg
:name: fig-overfit
:alt: Sum of squares and standard error for three models

Overfitting. Simulated 1:1 titration of 14 points (log K = 3.0, noise 0.003 ppm) fitted with one, two and three complexes. The sum of squares falls each time. The error of log K₁₁ rises from 0.03 to 0.5 and 0.7: the extra species explain noise and destroy the information about the real one.
```

## What each module offers

| | Spectroscopy | NMR | Acid–base | Kinetics |
|---|---|---|---|---|
| analytical covariance, SE, correlation | yes | yes | yes | yes |
| bootstrap | linearized, one step, full refit | the same | linearized, full refit | linearized, one step, full refit |
| resampling unit | titration point or element | the same | the same | time point or element |
| multi-start | yes | yes | no | yes |
| test of location (interval above 3 decades) | yes | yes | tests of Part VII | yes |
| profile likelihood | no | no | inside, for *not located* | no |
| Monte Carlo with your own noise | no | no | no | no |
| F test between models, AICc | no | no | F against "no titration"; AIC, BIC | no |
| Bayesian intervals | no | no | no | no |

The rows with *no* are explained in this part as theory, because you may need them to judge a result.

## Exercises

The worked answers are in [Solutions](solutions.md#part-x).

1. log K = 4.20 with SE 0.05. Calculate $K$, its SE, its relative SE and the 95 % interval ($\nu$ large).
2. log β₁₁ = 3.00 ± 0.04, log β₁₂ = 5.20 ± 0.10, $r=0.90$. Find log K₂ and its SE. And with $r=-0.90$?
3. Model 1 has RSS = 4.0×10⁻⁴ with 40 degrees of freedom; model 2 adds one complex observed in two signals and has RSS = 3.6×10⁻⁴. Calculate $F$. What do you conclude?
4. A colleague adds HG₂ and the RSS *increases*. Name two possible causes.
5. The bootstrap SE is 1.8 times the analytical one. Which of these follow? (a) the model is wrong; (b) the formula assumes something that these data do not fulfil; (c) the bootstrap value is the true uncertainty.
