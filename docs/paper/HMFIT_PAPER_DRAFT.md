# HM Fit: An Open-Source Framework for Global Analysis of Chemical Equilibria and Reaction Kinetics

> **First technical draft, 21 December 2026. Not submitted.** Authors, affiliations and acknowledgements are to be completed by the authors. Text in **[brackets]** is pending. Every number comes from a file named in *Provenance* (SI-1).

## Abstract

Equilibrium constants, acidity constants and rate constants are usually obtained by fitting a chemical model to titrations or time courses. The programs that do this differ in weights, treatment of the spectral responses and error estimates, and these choices are often not recorded. HM Fit is a free desktop program, written in Python under the GPLv3, that brings together spectroscopic and NMR titrations, acid–base equilibria and reaction kinetics. The linear responses are eliminated by variable projection, the constants are refined with a bounded trust-region method, and derivatives are analytic where implemented. The program separates four questions: whether the optimizer converged, whether the data determine each constant, how precise the constant is, and whether the model describes the data. When the data do not locate a constant, its standard error is withheld and the reason is given. Each result is saved with its data, settings and random seeds, so it can be recomputed. We evaluated 112 published data series. In 103 of them HM Fit reproduced an independent calculation of the same problem, seven of these with a flat minimum in which the constant is less defined than the fit. Eight series did not determine the constant and one had no control. Agreement with published constants, where a comparable value existed, was assessed separately: 54 of 67 series agreed within the stated criteria. New experimental data on potentiometry, NMR of amine mixtures and kinetics with silent species were also analysed; they exposed one defect in the program, now corrected.

## 1. Introduction

A binding constant or a rate constant is not measured directly. It is the parameter that makes a model reproduce a set of signals. The result therefore depends on the data and also on the model, the weights, the constraints on the spectral responses and the numerical method.

Several programs address parts of this problem. HYPERQUAD refines stability constants from potentiometric and spectrophotometric data [1]. Musketeer [2] and SupraFit [3] analyse supramolecular titrations. mkin fits degradation kinetics with silent sinks [4]. Practical guidance on titrations has been reviewed [5]. **[The authors should extend this paragraph with the programs they consider relevant, after checking each one.]**

Two difficulties motivated this work. First, a fit can converge although the data contain no information about a constant; a program that then prints a standard error gives a false impression of a measurement. Second, choices that change the result, such as a non-negativity penalty or the species that a signal observes, are often implicit.

HM Fit follows one rule: a decision that can change the chemical interpretation, the parameters or the uncertainty must be explicit, verifiable and recorded. This article describes the models and methods, and evaluates the program with independent calculations, synthetic data and published experiments. We do not claim better accuracy than other programs; for the same problem, correct programs give the same answer.

## 2. Theoretical framework

### 2.1 Equilibria

Species $j$ is formed from components $i$ with stoichiometry $M_{ij}$ and cumulative constant $\beta_j$:

$$c_j=\beta_j\prod_i [\mathrm X_i]^{M_{ij}},\qquad \sum_jM_{ij}c_j=T_i. \tag{1}$$

With $u=\ln[\mathrm X]$, the solution minimizes the strictly convex function $F(u)=\sum_jc_j-T^\top u$, so it is unique.

### 2.2 Observables

Absorption, emission and dichroism are linear in the concentrations, $Y=C\,E^\top$. A chemical shift in fast exchange is the average over the species that contain the observed component, weighted by its stoichiometry:

$$\delta_s=\sum_j\frac{\nu_{pj}c_j}{T_p}\,\delta_{js}. \tag{2}$$

### 2.3 Acid–base equilibria

Constants are cumulative protonation constants, and $\mathrm pK_{a,n}=\log\beta_n-\log\beta_{n-1}$, so pKa1 is the most basic site. In a potentiometric titration the pH at each volume solves the charge balance

$$[\mathrm H^+]-\frac{K_w}{[\mathrm H^+]}+Q+\sum_cC_c\,(z_c+\bar n_c)=0, \tag{3}$$

with concentrations corrected for dilution. When the pH is measured, the fractions follow directly and several components can contribute to one spectrum. Solutions are treated as ideal.

### 2.4 Kinetics

Elementary steps follow mass action, $\dot{\mathbf c}=N\mathbf r(\mathbf c,\mathbf k)$. Each signal declares the species it observes. The others are *silent*: they take part in the reaction, contribute exactly zero to the signal and add no parameter.

## 3. Numerical methods

**Speciation.** Newton steps in logarithmic variables, with a trust region. Convergence is relative to each mass balance, which makes it independent of the concentration unit. In a synthetic campaign of 1200 systems and 7676 solutions, all agreed within $10^{-8}$ with a 50-digit reference (SI-1, row 7).

**Variable projection.** For given constants, the linear responses are obtained by least squares and eliminated [6]. Only the constants are refined. Least squares without constraints is the default; negative responses are kept and reported.

**Optimization.** Bounded trust-region reflective least squares from SciPy [7], on NumPy arrays [8]. Equilibrium and titration derivatives use implicit differentiation, and kinetics uses forward sensitivities. For NMR titrations Powell's method remains the default.

**Uncertainty.** The covariance is $s^2(J^\top J)^{-1}$ with $\nu=n_\text{obs}-p-n_\text{lin}$, where $n_\text{lin}$ is the rank of the linear problem. Intervals use Student's $t$. The standard error is withheld when the Jacobian is rank-deficient (*not identifiable*), when the 95 % half-width of a logarithmic constant exceeds three decades, or, for a pKa at measured pH, when the titration is not statistically significant or the sum of squares does not rise on both sides (*not located*). The limit of three decades is a convention. Full-refit bootstrap is available for most techniques.

**Several minima.** Runs from several starts are compared by one rule that does not depend on their order or on the number of processors. Seeds are stored.

## 4. Software architecture

The scientific core (`hmfit_core`, `hmfit.kinetics`) does not depend on the interface (`hmfit_gui_qt`, PySide6) and can be used from scripts. A run produces a record from which the screen, the plots and the workbook are generated. The workbook embeds the data, the configuration and the versions of the libraries; HM Fit can reopen it and repeat the calculation. The test suite runs in six continuous-integration jobs on Linux and Windows.

**Figure 1 (proposal).** Data flow from the input to the reproducible workbook. *Source:* architecture of the repository.

## 5. Experimental datasets

| Set | Technique | Data | Source |
|---|---|---|---|
| Bank of 112 series | NMR (62), spectroscopy (14), acid–base (3), kinetics (33) | published titrations and time courses, transcribed from supporting information | **[full reference list of the 112 series pending: check each primary source]** |
| Musketeer controls | NMR, UV-Vis | 5 examples distributed with the program and 1 alternative reading | [2] |
| Ion-pair binding | NMR | 9 titration cases with three reagents | [9, 10] |
| Germanic acid and ligands | potentiometry | 20 titrations, 25 °C, KNO₃ 0.1 or 1 M | [11, 12] |
| Amine mixtures | ¹H NMR at measured pH | 28 mixtures of two amines, 10 amines | [13] |
| Anhydride hydrolysis | ¹H NMR integrals against time | 10 files, 23 time courses | [14, 15] |
| FOCUS decays | concentration against time | 3 sets | [4] |

Series of one publication are not independent experiments, and alternative models of one series are not counted.

## 6. Validation methodology

Five kinds of evidence are kept apart.

1. **Mathematical**: high-precision references and analytic against numerical derivatives.
2. **Synthetic**: data generated with known constants, to measure bias and coverage.
3. **Comparison between programs**: an independent solution of the same problem.
4. **Experimental**: published constants, with their conditions.
5. **Performance.**

Each experimental case received three separate evaluations. **A**, computational reproduction: the sum of squares must agree within $10^{-6}$ and the constant within the rounding of the control. **B**, agreement with the literature: rounding of the published value, resolution of the data, and scatter of the family of cases. **C**, statistical adequacy: autocorrelation of the residuals and location of the constants. A standard error was never used to accept a difference between two solutions of the same problem. Three titrations without binding served as negative controls: the correct answer is that the constant is not determined.

The criteria of A, B and C were defined after the fits had been made and replaced an earlier set that mixed the three questions. They were applied to the stored results without refitting. This is a limitation, because the criteria were not preregistered.

## 7. Results and discussion

### 7.1 Computational reproduction

**Table 1.** Evaluation of the 112 original series.

| | Pass | Pass with limitations | Inconclusive | Fail | Pending |
|---|---|---|---|---|---|
| A. Computational reproduction | 96 | 7 | 8 | 0 | 1 |
| B. Agreement with the literature | 15 | 42 | 8 | 5 | 42 |
| C. Statistical adequacy | 46 | 37 | 29 | 0 | 0 |

The seven limited cases in A have the same sum of squares as the control and constants that differ by $3\times10^{-5}$ to $2.5\times10^{-3}$ log units: the minimum is flat. The eight inconclusive cases do not determine the constant in HM Fit or in the control, and include the three negative controls.

### 7.2 Agreement with published constants

Of the 70 series with a comparable statement in the literature, three are the negative controls and 67 have a constant; 54 of these 67 agree (12 pass, 42 with limitations).

Published uncertainties were not available for the series, which limits evaluation B. Five series disagree beyond the scatter of their family (A24, C02, C07, C11, C14; 0.09 to 0.19 log units), although the independent control gives the same constant as HM Fit. The cause must be sought in the original data treatment. Four series (D01, D02, D05, D06) differ by 0.5 to 1.6 log units, but agree within 0.01 to 0.10 if receptors 1 and 3 are exchanged, which suggests a labelling error in the source or in the transcription. **[Check the primary document before stating this.]**

For the three series fitted with two binding steps, a single 1:1 complex is rejected ($p<10^{-5}$ in each).

**Figure 2 (proposal).** Difference in log K against the published value, by technique, with the family scatter. *Source:* `reclasificacion.csv`.

### 7.3 Weights change NMR constants

In the comparison with HypNMR [9, 10], single-nucleus cases with consistent data were reproduced. Cases with several nuclei differed when HM Fit used one estimated variance per signal. With unit weights, as in the reference, the direct model reproduced it in 8 of 9 cases; the ninth was not reproduced by an independent calculation either. The program now offers both schemes and records the choice.

### 7.4 Potentiometry with dilution

HM Fit and an independent solution agree within $2\times10^{-7}$ pKa units. For the 8 titrations of germanic acid alone, the published values are 0.01 to 0.12 units higher. Repeating the independent calculation with the weights of HYPERQUAD, which depend on the slope of the curve, reproduces the published values within $3\times10^{-4}$. The difference is therefore due to the weights and not to the chemical model. HM Fit does not offer this weighting.

This set also exposed a defect: with several components the program refined the first one and ignored the one selected. It was corrected and a regression test was added.

### 7.5 Two acids in one sample

In 28 mixtures of two amines, HM Fit reproduces the pKaH of the source worksheets within 0.001 in 55 of 56 values, when the same equation is used. That equation multiplies the ratio [BH⁺]/[B] by the activity coefficient of BH⁺, whereas the thermodynamic definition divides by it. The two conventions differ by 0.05 to 0.13 units, more than the numerical precision of either calculation. **[Ask the author of the data before publishing this remark.]** The same amine in different mixtures varies with a standard deviation of 0.04 to 0.15.

### 7.6 Kinetics with silent species

The hydrolysis of anhydrides catalysed by pyridines was fitted with a silent intermediate. The rate constant $k_2$ agrees with the authors' within 0.03 % in 8 of 10 files. In one, the deposited data are not exactly those of the published fit: the published curve gives a sum of squares of 0.709 with the deposited file, against 0.860 reported. In the other, $k_2$ and the ratio $a=k_{-2}/k_3$ cannot be separated, and HM Fit marks both as not located. The initial concentrations were taken from the authors' fit.

For the FOCUS sets the rate constants agree with mkin within its printed precision.

Declaring the observed species matters. For one decay with only the reactant measured, a model in which the product also responds gives $k=0.457$ d⁻¹ and a smaller residual; the correct observation model gives 0.416 d⁻¹.

**Figure 3 (proposal).** Sum of squares over $(k_2,a)$ for a determined and an undetermined file. *Source:* `resultados/cinetica/`.

### 7.7 Uncertainty

In synthetic UV-Vis titrations with two constants and noise that grows with the signal (500 data sets per level), the ratio of the standard error to the observed spread was 0.95 to 1.00, and the 95 % interval covered the true value in 93 to 95 % of cases. With errors correlated along the spectrum no method tested reached reliable coverage. For a design with three correlated constants, 200 data sets often had more than one minimum, and the best strategy recovered the true constants in 94. No optimizer removes that ambiguity.

## 8. Computational performance

Times were measured on one desktop computer and are not a comparison with other programs. With an analytic Jacobian and a guided start, the median time of an equilibrium fit was 0.056 s with the trust-region method and 0.87 s with Powell's, with acceptable solutions in 98.2 % and 95.6 % of 4000 synthetic data sets. An acid–base fit of 41 pH values by 301 wavelengths took 6 ms. Mechanisms with a very fast step are slow: some files of Section 7.6 needed more than a minute.

## 9. Limitations

Solutions are ideal; there is no activity model. One acid–base component is refined at a time, and mixed complexes are not available in potentiometry. NMR shifts require fast exchange. Potentiometric points have equal weights. Standard errors are linearized and assume independent errors. Dilution at measured pH has been tested with synthetic data only. The published conditions of the 112 series have not all been checked against the primary documents.

## 10. Conclusions

HM Fit treats equilibria, acid–base chemistry and kinetics with the same estimation framework, and records the decisions that affect a result. For the same problem it agrees with independent calculations. Where it differs from published constants, the difference could often be traced to the weights, the activity convention or the labels of the data, and these must be reported together with the constant. Withholding the error of a constant that the data do not determine avoids presenting convergence as evidence.

## Software and data availability

Source code: https://github.com/PJGV333/GUI_HM_fit, GPL-3.0. **[Version, tag and archived DOI: to be assigned when the authors release the version of the article.]** Third-party data are available from the cited sources under their own licences.

## References

1. P. Gans, A. Sabatini, A. Vacca, *Talanta* **1996**, *43*, 1739–1753. DOI 10.1016/0039-9140(96)01958-3
2. Soloviev, Hunter, Musketeer: a software tool for the analysis of titration data, *Chem. Sci.* **2024**. DOI 10.1039/d4sc03354j
3. Hübler, SupraFit, *Chemistry–Methods* **2022**. DOI 10.1002/cmtd.202200006
4. Ranke, mkin: Kinetic Evaluation of Chemical Degradation Data, CRAN. DOI 10.32614/cran.package.mkin (version 1.2.10 used)
5. P. Thordarson, *Chem. Soc. Rev.* **2011**, *40*, 1305–1323. DOI 10.1039/c0cs00062k
6. G. H. Golub, V. Pereyra, *SIAM J. Numer. Anal.* **1973**, *10*, 413–432. DOI 10.1137/0710036
7. P. Virtanen et al., *Nat. Methods* **2020**, *17*, 261–272. DOI 10.1038/s41592-019-0686-2
8. C. R. Harris et al., *Nature* **2020**, *585*, 357–362. DOI 10.1038/s41586-020-2649-2
9. S. Roelens, A. Vacca, C. Venturi, *Chem. Eur. J.* **2009**, *15*, 2635–2644. DOI 10.1002/chem.200802298
10. S. Roelens, A. Vacca, O. Francesconi, C. Venturi, *Chem. Eur. J.* **2009**, *15*, 8296–8302. DOI 10.1002/chem.200900342
11. M. Biver, Zenodo **2023** (data). DOI 10.5281/zenodo.8150769
12. M. Biver, M. Filella, *Inorg. Chem.* **2024**. DOI 10.1021/acs.inorgchem.3c03640
13. A. Darnell, Zenodo **2025** (data). DOI 10.5281/zenodo.15903650
14. R. Baral, J. Gunn, S. Hartley, Zenodo **2025** (data). DOI 10.5281/zenodo.16922296
15. Baral, Gunn, Hartley, *ChemSystemsChem* **2025**. DOI 10.1002/syst.202500042

Bibliographic data were checked in Crossref and Zenodo on 21 December 2026. Volumes and pages missing above must be completed.

## Supporting Information

### SI-1. Provenance

| # | Evidence | Section | Version of HM Fit | Where |
|---|---|---|---|---|
| 1 | Fits of the 112 series, controls and variants | 7.1, 7.2 | `7289337` | validation archive of the authors, `auditoria_nemochonk` |
| 2 | S01–S12 with only the reactant observed | 7.1 | `2a0c435` | `validacion_final_opus/resultados/serie_S.txt` |
| 3 | Classification A, B, C (no refit) | 7.1, 7.2 | — | `validacion_final_opus/scripts/reclasificar.py` |
| 4 | Potentiometry, amines, anhydrides, FOCUS | 7.4–7.6 | `36c9d74` | `validacion_final_opus/resultados/` |
| 5 | HypNMR comparison | 7.3 | `d67def2` and later | `docs/LITERATURE_BENCHMARK.md` |
| 6 | Uncertainty with heteroscedastic noise; three-constant design | 7.7 | see the documents | `docs/HETEROSCEDASTICITY_C20.md`, `docs/PRACTICAL_IDENTIFIABILITY_C15.md` |
| 7 | Speciation campaign | 3 | see the document | `docs/SPECIATION_NUMERICAL_METHODS.md` |
| 8 | Times and optimizer comparison | 8 | see the documents | `docs/NUMERICAL_PERFORMANCE.md`, `docs/OPTIMIZER_SELECTION_GUIDE.md` |

The versions differ between campaigns. **[Before submission, run the selected cases once with the released version.]**

### SI-2. Planned contents

Table of the 112 series with source, conditions, constants and the three evaluations; tables of Sections 7.4–7.6; workbooks that reproduce each figure; mathematical manual (`docs/manual/09-numerics.md`, `10-statistics.md`).
