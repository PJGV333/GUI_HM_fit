# Part VI · NMR

This module fits {index}`chemical shifts <chemical shift>` measured along a titration, when exchange is fast. For integrals against time use [Kinetics](08-kinetics.md). Tutorials [3](tutorials/t03.md), [4](tutorials/t04.md), [5](tutorials/t05.md) and [6](tutorials/t06.md) belong to this part.

## Is your exchange fast?

A nucleus of H feels a different field in H and in HG. What the spectrum shows depends on the rate of {index}`exchange <exchange; fast and slow>` $k_{ex}$ compared with the separation $\Delta\nu$ of the two signals, in Hz.

```{figure} images/fig/exchange.svg
:name: fig-exchange
:alt: Line shapes for slow, intermediate and fast exchange

Calculated line shapes of two sites with equal populations, 100 Hz apart. Slow: two signals whose *areas* give the concentrations. Intermediate: a broad signal. Fast: one signal at the average position.
```

| What you see during the titration | Exchange | In HM Fit |
|---|---|---|
| the signal moves and stays sharp | fast | this module |
| new signals grow, the old ones do not move | slow | integrate; calculate the concentrations directly |
| the signal broadens and disappears | intermediate | not supported; change temperature or field |

## The model of the shift

In fast exchange the {index}`observed shift` is the average over the places where the nucleus is, weighted by the *population of nuclei* in each. If the signal belongs to component $p$ and species $j$ contains $\nu_{pj}$ units of $p$:

$$\delta_{obs}=\sum_j\frac{\nu_{pj}\,c_j}{T_p}\ \delta_j .$$ (eq-shift)

$\delta_j$ is the {index}`limiting shift` of species $j$ and $T_p$ the total concentration of $p$. The fractions add up to 1, because of the mass balance. The $\delta_j$ are linear, like the absorptivities in Part V, and need no starting values.

### The factor of H₂G

If H is observed, H₂G holds *two* H, so its weight is $2[\mathrm{H_2G}]/H_t$. If G is observed, its weight is $[\mathrm{H_2G}]/G_t$, without the 2.

*Example.* $H_t=2.00$ mM; $[\mathrm H]=0.80$, $[\mathrm{HG}]=0.40$, $[\mathrm{H_2G}]=0.40$ mM. The populations of H are $0.80/2=0.40$, $0.40/2=0.20$ and $2\times0.40/2=0.40$; they add up to 1. With shifts of 8.12, 8.91 and 8.48 ppm, $\delta_{obs}=0.40(8.12)+0.20(8.91)+0.40(8.48)=8.422$ ppm. Forgetting the 2 leaves populations that add up to 0.80.

```{figure} images/fig/h2g_factor.svg
:name: fig-h2g
:alt: Populations with and without the factor 2 and fits of tutorial 5

Left: populations of the nuclei of H in tutorial 5 (simulated data); the dotted line is H₂G without its factor 2. Centre and right: data and fit. The minimum of the ArH signal shows directly that there is more than one complex.
```

HM Fit takes the factor from the matrix. You only state to which component the signal belongs.

## Assigning the signals

The *parent component* decides the denominator $T_p$ and which species contribute. It is chemical information, and only you have it. HM Fit does not guess: the fit does not start until every ticked signal has a parent.

| Observed nucleus | Parent |
|---|---|
| a proton of the host | H |
| a proton of the guest | G |
| both in the same titration | each signal with its own |
| solvent, reference, or an impurity | none; do not tick it |

A signal whose molecule does not appear in any complex, or a species without that nucleus, is {index}`silent <silent species>` for that signal; the model gives it weight zero.

### A wrong assignment can fit better

```{figure} images/fig/wrong_parent.svg
:name: fig-wrong-parent
:alt: RMS of four fits with right and wrong assignment

The published titration of tutorial 3, in which the three protons are on H. The same data were fitted with the correct assignment and with the signals given to G.
```

With the 1:1 model the *wrong* assignment has the lower RMS: 4.04 against 5.15 (10⁻³ ppm). The same happens with two complexes: 0.93 against 1.57. A program that chose by RMS would choose wrong twice. The wrong model also gives reasonable-looking constants, so nothing warns you.

It fits because the wrong model is just another flexible curve. {ref}`Tutorial 18 <tutorial-18>` repeats the fit and looks for the signs. **The fit does not test the assignment. The spectrum does**: a proton that is present before any guest is added belongs to the host.

## Several signals

All the signals share the constants, and each has its own limiting shifts. A {index}`global fit` of this kind is preferable to averaging the constants of single signals {ref}`[41] <ref-lowe>`. Use every signal that moves and that you can follow. Signals that hardly move add little, but do no harm.

**Weights.** With *Unit*, a signal that moves 2 ppm and one that moves 0.02 ppm have the same error in ppm, which is reasonable for one nucleus. If the signals come from different nuclei, or one is much broader, *Per signal (IRLS)* estimates one error per signal and weights by its inverse, repeating at most 5 times. The two options can give different constants. State which one you used, and use *Unit* to compare with programs that have no weights.

**Missing values.** If a signal is hidden in some samples, leave those cells empty.

## Published examples

### One host proton set, 1:1 or 1:2?

```{figure} images/fig/t03_t04.svg
:name: fig-t03
:alt: Three proton signals fitted with one and two complexes

¹H NMR titration from the Musketeer article (Fig. 3b and 3c) {ref}`[1] <ref-soloviev>`. Dashed: HG only. Solid: HG and HG₂. Below: residuals.
```

| Model | log β₁₁ | log β₁₂ | RMS (ppm) |
|---|---|---|---|
| HG | 2.4670 ± 0.0101 | — | 0.00515 |
| HG + HG₂ | 2.5164 ± 0.0371 | 4.5411 ± 0.1302 | 0.00157 |

The 1:1 model gives $K=293$ M⁻¹, the published value. Its residuals form a wave of up to 0.015 ppm, far more than the error of a shift. With HG₂ they fall below 0.004 ppm and lose the pattern. Even so, β₁₂ is known only to 30 %, and the correlation between the two constants is 0.976. Tutorials 3 and 4 go through both fits.

### Phosphorus

```{figure} images/fig/t04b_fit.svg
:name: fig-t04b
:alt: Phosphorus titration and its residuals

³¹P NMR titration with 52 points (Musketeer article, Fig. 4b), fitted with HG and HG₂. The residuals are not random.
```

HM Fit finds log β₁₁ = 4.890 ± 0.103 and log β₁₂ = 5.739 ± 0.233. The curve looks excellent. The residuals show a wave of ±0.15 ppm, about ten times more than expected for ³¹P. The standard errors assume independent errors, so here they are too small.

### Comparison with HypNMR

The program HypNMR {ref}`[42] <ref-frassineti>` has been used in published studies of receptors for sugars {ref}`[3] <ref-roelens1>` {ref}`[4] <ref-roelens2>`. The data of those articles may not be redistributed, so they are not in this manual. The comparison made by the authors of HM Fit is summarized in the repository (`docs/LITERATURE_BENCHMARK.md`). Its lesson is about weights: with unit weights, as in the reference, HM Fit reproduced 8 of 9 cases. With one estimated variance per signal some constants were different. {ref}`Tutorial 23 <tutorial-23>` describes two of those cases. When two programs disagree, compare first the weights, the model and the definition of the constant.

## What NMR shifts cannot tell

- A constant above about $10^5$ M⁻¹ with millimolar solutions: the curve is two straight lines.
- The stoichiometry, by itself. An inflection at 1:1 is evidence only when binding is strong.
- Whether H dimerizes, if its concentration is constant. Do a dilution experiment first and, if needed, include H₂ in the model.
