# Scientific roadmap

Limits of the uncertainty estimates of HM Fit that are known and communicated today, and what could remove
them. Nothing here is implemented. The items are candidates for version 0.4.0; the authors decide which ones
and in what order. Current behaviour: chapter *Statistics* of the manual (`docs/manual/10-statistics.md`).

## What the present version assumes

Every standard error is conditional on the chemical model, the selected minimum, the declared concentrations
and the weights. The analytical covariance and the bootstrap by data element also assume independent errors.
The bootstrap by titration point accepts any correlation *inside* a sample, but not between samples, and
estimates the noise from as many units as there are samples.

## 1. Few blocks

**Evidence.** Simulated 1:2 titrations with a correct model (`docs/manual/tools/bootstrap_validation.py`, 4000
of each kind): the 95 % interval by titration point covers 92 % with 24 samples, 87 % with 12, and 74 % when
about two of 24 samples decide the constant (mean SE 0.63 of the real spread). The cause is known: a block
variance scaled by the global factor sqrt(n/(n-p)) ignores the leverage of each sample, and percentiles ignore
the uncertainty of the variance.

**What was compared** (linearized, 1000 titrations of each kind; coverage of log β₁₁):

| Correction of the blocks | 24 spread | 12 spread | 24 concentrated | mean SE / spread |
|---|---|---|---|---|
| present, global factor | 90.5 % | 86 % | 74 % | 0.93, 0.87, 0.62 |
| HC2 / CR2 | 91 % | 89 % | 82 % | 0.97, 0.96, 0.89 |
| HC3 / CR3 | 94.5 % | 96 % | 92 % | 1.11, 1.34, 1.72 |
| CR2 with Student t and effective degrees of freedom | 94 % | 94 % | 99 % | 0.97, 0.96, 0.89 |

The bootstrap was not changed. The rule written before the simulations asked for a gain of three points in every
reference case, and CR2 gains one with 24 spread samples; with a concentrated design it still covers only 82 %.
CR3 inflates the error without control when one sample dominates.

- **Candidate: CR2 with effective degrees of freedom** (Bell–McCaffrey; Pustejovsky and Tipton, 2018, doi
  10.1080/07350015.2016.1247004). It was the best compromise, it is analytical and it needs no replicates. It is very
  wide with two effective points, which is honest. *Needed:* rank-deficient linear blocks, NMR signals with missing
  points, weights and IRLS, penalties and NNLS, EFA, and an independent validation.
- **Studentized bootstrap** and **BCa** (Efron, 1987, doi 10.1080/01621459.1987.10478410). They correct the percentiles, not
  the variance of a single dominant sample. BCa needs a jackknife by samples. See also Cameron, Gelbach and Miller
  (2008, doi 10.1162/rest.90.3.414) on the bootstrap with few clusters.

## 2. Covariance of the experimental noise

- **Measured covariance.** Blanks or repeated spectra give the correlation between wavelengths directly. Format,
  minimum number of repetitions and regularization to be defined.
- **Correlated spectral noise.** Low-rank baseline plus white noise, or AR(1) along the wavelength, estimated from the
  residuals. Risk: a missing species looks like correlated noise, and the estimate would hide it.
- **Correlated noise along the titration or in time.** Kinetic traces and pH titrations are series. Today it is only
  detected (lag-1 autocorrelation). No method in the program gives a valid error in that case.
- **Generalized least squares (GLS).** With a covariance from one of the previous points: whiten data and model,
  and the present covariance applies. It changes the constants, not only their errors, so it is a separate, explicit option.

## 3. Errors that are not in the signal

- **Concentration, volume, pH and temperature.** Propagate the declared uncertainty of stocks and additions, by Monte
  Carlo over the inputs or by first-order derivatives. An error of a stock is common to all samples: it moves the constant and
  leaves no trace in the residuals.
- **Systematic errors.** A sensitivity table: change of each constant for +1 % of each stock, an offset of the pH, or a
  blank. It needs no assumption about distributions and may be the most useful first step.
- **Several titrations together.** Variation between experiments, the one that a chemist finally reports.

## 4. Activity

Constants are concentration constants at the ionic strength of the experiment. Debye–Hückel, Davies or SIT corrections
need charges, ionic strength at every point and, for SIT, tabulated coefficients with their source.

## Conditions for any of these changes

1. Hypothesis and decision rule written before the simulations.
2. Simulated designs with few *effective* points as well as spread ones, independent and correlated noise.
3. Same definition in Spectroscopy, NMR, Acid–base and Kinetics, or a written reason why not.
4. Stored results keep the definition with which they were calculated.
5. Manual in English and Spanish in the same pull request.
