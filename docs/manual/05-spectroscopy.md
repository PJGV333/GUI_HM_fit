# Part V · Spectroscopy

This module fits UV-Vis, fluorescence and circular dichroism titrations measured at one or many wavelengths. Start with [tutorial 1](tutorials/t01.md) and [tutorial 2](tutorials/t02.md).

## The model of the signal

The {index}`Beer–Lambert law` says that a species of concentration $c$ in a cell of path $\ell$ gives

$$A(\lambda)=\varepsilon(\lambda)\,\ell\,c .$$

{index}`Absorbance` has no unit, $\ell$ is in cm, $c$ in M, so the {index}`molar absorptivity` $\varepsilon$ is in M⁻¹ cm⁻¹. Absorbances are {index}`additive <additivity>`: with several species,

$$A(\lambda)=\ell\sum_j c_j\,\varepsilon_j(\lambda).$$

For all samples and wavelengths at once this is a matrix product, with a residual:

$$\mathbf Y=\mathbf C\,\mathbf E+\mathbf R .$$ (eq-ace)

```{figure} images/fig/beer_blocks.svg
:name: fig-ace
:alt: Block picture of Y = C E + R

The matrix equation of a titration. **Y** ($m\times w$) holds the measured absorbances, **C** ($m\times s$, in M) the concentrations of the absorbing species, **E** ($s\times w$, in M⁻¹) the responses, **R** the residuals; $m$ samples, $w$ wavelengths, $s$ absorbing species.
```

*A small example.* Two samples, species H and HG, two wavelengths:

$$\underbrace{\begin{pmatrix}0.20&0.05\\0.12&0.21\end{pmatrix}}_{\mathbf Y}=\underbrace{\begin{pmatrix}20&0\\8&12\end{pmatrix}10^{-6}}_{\mathbf C}\ \underbrace{\begin{pmatrix}10000&2500\\3333&15833\end{pmatrix}}_{\mathbf E} .$$

Check one element: $8\times10^{-6}\times2500+12\times10^{-6}\times15833=0.21$.

HM Fit does not ask for the {index}`path length`. The numbers in **E** are $\varepsilon\ell$: they are molar absorptivities only for a 1 cm cell. The constants do not depend on $\ell$.

### Why many wavelengths help

The constants are common to every wavelength; the responses are different at each. A {index}`global fit` therefore adds many measurements and only a few responses. It also avoids choosing the "best" wavelength, a choice that biases the result {ref}`[29] <ref-gampp>` {ref}`[30] <ref-maeder90>`. But the gain is smaller than the number of points suggests: neighbouring wavelengths carry almost the same information and almost the same error.

### Two kinds of unknowns

The constants enter through **C** and are non-linear. The responses enter linearly. For any trial value of the constants, the best **E** follows from linear least squares, so the optimizer needs to search only over the constants. This is {index}`variable projection`; [Part IX](09-numerics.md#variable-projection) develops it. You never need starting values for the spectra.

## Absorbing and silent species

A {index}`silent species` takes part in the equilibria but gives no signal; its row is missing from **E**. In HM Fit, mark it in the matrix (*Select non-absorbent species*).

- If the guest does not absorb in the window used, mark it. The model has fewer unknowns and the constants are better determined.
- If it does absorb, even weakly, do not mark it. Marking it forces its absorption into the other species and biases the constant. In tutorial 1 the molar absorptivity of G is small, but G is in excess: with G marked, log K falls from 3.58 to 3.05 and the RMS grows eight times.
- To decide, measure the spectrum of the guest alone at the highest concentration of the titration.

## Absolute absorbance and signed signals

| Data | Can a response be negative? |
|---|---|
| absorbance against a solvent blank | no, a negative ε has no physical meaning |
| difference spectra (minus the host) | yes |
| circular dichroism, linear dichroism | yes |
| fluorescence, with the dark signal subtracted | no |

HM Fit does not know which kind you have. By default it lets responses be negative and reports it as information in *Diagnostics*.

### What a negative absorptivity is telling you

For absolute absorbance, a clearly negative ε is a symptom. In order of frequency:

1. a species is missing, or the stoichiometry is wrong;
2. a baseline offset, or a blank with a different solvent;
3. the species is hardly present, so its spectrum is badly determined; look at its largest concentration;
4. two species have nearly proportional concentrations;
5. noise around a true value of zero. A value of −20 M⁻¹ cm⁻¹ next to a band of 20 000 is not a problem;
6. wrong totals.

## Constraints on the responses

You can also forbid or discourage negative values. The four {index}`estimators <estimator>` minimize different functions of **E**, for given constants:

| ε solver | What is minimized | Parameter |
|---|---|---|
| Unconstrained (OLS/WLS) | $\lVert\mathbf W\circ(\mathbf Y-\mathbf{CE})\rVert^2$ | — |
| Soft penalty | the same $+\ \mu\sum\min(E_{jw},0)^2$ | `mu` = 0.01 |
| Soft bound | the same, with $E_{jw}\ge-\delta\max_w\lvert E^{(0)}_{jw}\rvert$ | `delta_rel` $=\delta$ = 0.01 |
| NNLS (hard) | the same, with $E_{jw}\ge0$ | — |

$\mathbf E^{(0)}$ is the unconstrained solution. *alpha_smooth* adds $\alpha\sum$(second differences of each spectrum)². These are {index}`regularization` terms: they prefer some solutions for reasons outside the data.

Two warnings:

- **`mu` has units.** It competes with $\mathbf C^{\mathsf T}\mathbf C$, in M². With micromolar solutions that is about $10^{-9}$, so 0.01 is not soft at all: it acts as a prohibition.
- **A constraint changes the constants.** It is part of the model and must be reported.

### Case study: a constraint that hides the problem

```{figure} images/fig/f01_constraint.svg
:name: fig-f01
:alt: Effect of non-negativity on a fluorescence titration

Titration of a protein with a drug followed by fluorescence at two wavelengths (HGtitrManifree example data {ref}`[2] <ref-hgtitr>`; H emits, G is silent). Left: fit at the first wavelength. Centre: residuals. Right: constant obtained with each estimator.
```

```{table} The same data and the same 1:1 model with different estimators
:name: tab-f01

| Estimator | log K | SE | RMS |
|---|---|---|---|
| Unconstrained | 4.906 | 0.019 | 0.00878 |
| Soft penalty, μ = 10⁻⁴ to 1 | 5.080 | 0.047 | 0.0234 |
| Soft bound, δ = 0.01 | 5.089 | 0.049 | 0.0239 |
| NNLS | 5.080 | 0.047 | 0.0234 |
```

Without constraints, the emission of the complex comes out at −9 % of that of the free protein: impossible for fluorescence. The constraint removes the impossible number. But it also multiplies the RMS by 2.7, moves $K$ by 49 %, and leaves a strong wave in the residuals. The constraint did not fix the fit. The reading is: *a 1:1 model with these totals does not describe the experiment*. The usual suspects in fluorescence are absorption of the exciting light by the drug (inner-filter effect), a second site, or a wrong protein concentration. The constraint only moved the misfit from the response to the residuals.

{ref}`Tutorial 19 <tutorial-19>` repeats the three fits step by step.

**Recommendation.** Fit first without constraints. If a response is significantly negative, look for the cause. Use a constraint when the cause is known to be noise, and then quote both constants.

## Weights

*{index}`Weighted least squares <weights>`* gives each residual a factor $\omega=1/\sigma$. If all the values have the same error, use none: it is the default, {index}`ordinary least squares`.

*std* and *max* are not error estimates. They give more importance to the channels with more change or more signal. They can be useful when most channels are empty, but selecting wavelengths is clearer.

## Baseline

*Range* subtracts from each spectrum its mean over a region where nothing absorbs. It corrects a vertical shift between spectra, not a slope and not scattering. *Auto* takes the wavelengths that change least; it is wrong if everything changes. Correct the baseline only when the spectra show a shift where they should be zero.

(efa)=
## Singular values and the number of species

The data matrix of $s$ independent absorbing species has $s$ large {index}`singular values <singular value decomposition>`; the others are noise. The number of values above the noise is a *lower* limit of the number of absorbing species, because species may have proportional concentrations or spectra.

Two methods share a name:

| | Classic evolving factor analysis | Option *EFA* of HM Fit |
|---|---|---|
| What it does | repeats the decomposition as samples are added {ref}`[34] <ref-maeder87>`, also in titrations {ref}`[48] <ref-gampp4>` | one decomposition of the whole matrix |
| What it gives | where each species appears and disappears | a copy of the data with the first $k$ singular values |
| Needs a chemical model | no | the copy does not; the fit that follows does |

The option replaces the experimental spectra $\mathbf Y_{exp}$ by

$$\mathbf Y_{rec}=\mathbf U_k\operatorname{diag}(s_1\dots s_k)\mathbf V_k^{\mathsf T},$$ (eq-efa)

the matrix of rank $k$ nearest to them in the sense of least squares {ref}`[46] <ref-eckart>`. You choose $k$. The optimizer then fits $\mathbf Y_{rec}$. So there are three residuals, and *Statistics* gives them apart:

$$\underbrace{\mathbf Y_{exp}-\mathbf Y_{calc}}_{\text{experimental}}=\underbrace{\mathbf Y_{rec}-\mathbf Y_{calc}}_{\text{reconstruction}}+\underbrace{\mathbf Y_{exp}-\mathbf Y_{rec}}_{\text{discarded}} .$$ (eq-three-residuals)

- **RMS, RSS, LOF, s² and SE refer to the experimental spectra.** The rows marked *reconstructed spectra* say how well the model follows the copy. They are not an error of the experiment.
- **EFA does not make the constants more precise.** The model already rejects what does not look like its species, so the noise that EFA removes was not disturbing the constants. [Part X](10-statistics.md#efa-errors) gives the reason, and {ref}`tutorial 20 <tutorial-20>` the numbers.
- **What is discarded is not only noise.** With too few values it contains chemistry. If you keep fewer values than the species (or groups) that absorb independently, HM Fit gives no SE. If the first discarded value is larger than white noise allows, there is a warning: it may be another species, the instrument, or noise that is correlated or not uniform.

Leave the option off for constants to be published. It is useful to count species and to look at clean spectra.

## A real titration, step by step

```{figure} images/fig/t01_fit.svg
:name: fig-t01
:alt: Spectra, fit at two wavelengths and resolved spectra

Published UV-Vis titration (Musketeer example {ref}`[1] <ref-soloviev>`), 17 samples and 301 wavelengths, fitted with H, G and HG absorbing. Left: data. Centre: two of the wavelengths. Right: resolved spectra. G absorbs little per mole, but at the end it is 289 times more concentrated than H.
```

The fit gives log K = 3.5802 ± 0.0027. Notice how small the standard error is: 5117 values contribute. It assumes that all are independent. They are not, so the real uncertainty is larger. A repeated titration would tell.

## Good practice

1. Choose the host concentration so that the absorbance is between 0.1 and 1.
2. Choose the range of guest so that the host goes from 10 % to at least 80 % bound. As a guide, use $[\mathrm H]_t$ between $0.1/K$ and $10/K$. With $[\mathrm H]_t\gg100/K$ the curve is two straight lines and gives only a lower limit of $K$.
3. Measure the guest alone.
4. Take 15 to 25 points, with more where the curve bends.
5. Repeat the titration with new stock solutions.
