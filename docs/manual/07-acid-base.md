# Part VII · Acid–base equilibria and potentiometry

Tutorials [7](tutorials/t07.md), [8](tutorials/t08.md) and [9](tutorials/t09.md) belong to this part.

## Definitions

The {index}`acid dissociation constant` of $\mathrm{HL\rightleftharpoons L^-+H^+}$ is $K_a=[\mathrm{H^+}][\mathrm L^-]/[\mathrm{HL}]$ and $\mathrm pK_a=-\log K_a$ ({index}`pKa`). Taking logarithms gives the {index}`Henderson–Hasselbalch equation`:

$$\mathrm{pH}=\mathrm pK_a+\log\frac{[\mathrm L^-]}{[\mathrm{HL}]} .$$

The {index}`ionic product of water` is $K_w=[\mathrm{H^+}][\mathrm{OH^-}]$. At 25 °C and zero ionic strength pK<sub>w</sub> = 14.00. It changes with temperature, with the salt and with the solvent: 13.78 is usual at 0.1 M ionic strength. For a titration in basic solution this number matters as much as the concentration of the titrant.

### Protonation constants and the order of the pKa

Inside the program the equilibria are written as {index}`protonations <protonation constant>` with cumulative constants:

$$\mathrm{L}+n\mathrm H^+\rightleftharpoons\mathrm{H}_n\mathrm L,\qquad \beta_n=\frac{[\mathrm H_n\mathrm L]}{[\mathrm L][\mathrm H^+]^n},$$

and each pK<sub>a</sub> is a difference, $\log\beta_n-\log\beta_{n-1}$. This produces two ways of numbering:

| For H₂L with pKa 4.20 and 8.10 | On screen and in reports | Name in the core |
|---|---|---|
| H₂L ⇌ HL⁻ + H⁺ | **pKa₁ = 4.20** | pKa2 = log β₂ − log β₁ |
| HL⁻ ⇌ L²⁻ + H⁺ | **pKa₂ = 8.10** | pKa1 = log β₁ |

On screen pKa₁ is the first proton lost, as in most textbooks. The column *Technical (core)* gives the other name. Here log β₁ = 8.10 and log β₂ = 12.30. When you copy a value, copy the *reaction* with it.

The constants are macroscopic: they describe protonation states, not places in the molecule. In a molecule with two similar groups, a pK<sub>a</sub> is not "the pK<sub>a</sub> of the amine".

### Fraction of each form

The {index}`fraction <fraction of a species>` with $n$ protons is

$$\alpha_n=\frac{\beta_n10^{-n\,\mathrm{pH}}}{\sum_m\beta_m10^{-m\,\mathrm{pH}}} .$$ (eq-alpha)

For one proton, $\alpha_{\mathrm L}=1/(1+10^{\mathrm pK_a-\mathrm{pH}})$. One unit below the pK<sub>a</sub>, 9 % is deprotonated; two units below, 1 %. {numref}`fig-spec-ph` shows two diprotic acids.

## Spectra or shifts at known pH

You measure the pH of each sample with an electrode, and a signal. The pH is an input, so equation {eq}`eq-alpha` gives the fractions directly.

- **UV-Vis**: $A_{kw}=\ell_kC_k\sum_n\alpha_n(\mathrm{pH}_k)\,\varepsilon_{nw}$.
- **NMR** {ref}`[42] <ref-frassineti>`: $\delta_{ks}=\sum_n\alpha_n(\mathrm{pH}_k)\,\delta_{ns}$. The concentration cancels.

### When the concentration changes

If you add base to one cuvette, the compound is diluted and its absorbance falls. Undeclared, the model takes the fall for protonation. In {ref}`tutorial 22 <tutorial-22>` (simulated), a dilution to 70 % moves the pK<sub>a</sub> by 0.14. Open *Concentrations…* and say what happened:

- *the same in every sample*: separate solutions, or volumes below 1–2 %;
- *already corrected*: you corrected the signals in the file;
- *given for each sample*;
- *from the volumes added*: HM Fit applies $C=(C_0V_0+C_tV)/(V_0+V)$.

Choose one. Correcting the signals and also declaring the volumes corrects twice.

### pD and mixed solvents

*pD* and *pH\** are labels: the values are used as given, and the constants are on that scale. A pK<sub>a</sub> in D₂O is not the one in H₂O.

## Potentiometric titrations

Here the pH is the *signal*. You add volumes of titrant, and the model calculates the pH of each point from the {index}`charge balance`:

$$[\mathrm H^+]-\frac{K_w}{[\mathrm H^+]}+Q+\sum_cC_c\big(z_c+\bar n_c(\mathrm{pH})\big)=0 .$$ (eq-charge)

- $Q$ is the net charge of the strong ions: positive for Na⁺ added as NaOH, negative for Cl⁻ added as HCl;
- $C_c$ is the concentration of compound $c$, $z_c$ the charge of its form without protons;
- $\bar n_c=\sum_n n\,\alpha_{cn}$ is the mean number of protons bound.

The concentrations and $Q$ include {index}`dilution` at each volume. The left side always decreases when the pH increases, so there is exactly one solution.

*Check with a simple case.* A 0.010 M solution of HCl: $Q=-0.010$, no other compound. The equation is $[\mathrm H^+]-K_w/[\mathrm H^+]-0.010=0$, so $[\mathrm H^+]=0.010$ and pH = 2.00.

```{figure} images/fig/titration_curves.svg
:name: fig-titration
:alt: Calculated titration curves and the germanic acid data

Left: calculated curves of 20 mL of a 0.01 M acid with 0.02 M strong base, for four pKa values. All meet after the equivalence point (10 mL), where only the base matters. Right: measured titration of germanic acid with excess base, with strong acid {ref}`[5] <ref-biver>`, and the fit of tutorial 9. The inset shows the residuals.
```

### Electrode

A pH meter that has been calibrated gives pH. If you record the potential, HM Fit uses $E=E_0+s\,\mathrm{pH}$ with the ideal slope $s=-RT\ln10/F=-59.16$ mV at 25 °C. {index}`Calibration <electrode calibration>` can be fixed, or $E_0$ and $s$ can be fitted together with the pK<sub>a</sub>. The second option needs a titration that reaches a region where only the strong acid or base matters. Otherwise $E_0$ and the pK<sub>a</sub> are almost the same parameter.

### Points near the equivalence point

In a steep region, an error of 0.01 mL changes the pH by tenths. HM Fit gives all the points the same weight. Programs such as Hyperquad {ref}`[11] <ref-gans>` reduce the weight of the steep points. In 8 titrations of germanic acid the two treatments differed by 0.01 to 0.12 units of pK<sub>a</sub>. If your result depends on two or three steep points, repeat the fit without them (*Exclude selected* in the classic editor) and report the difference.

## Several compounds at once

The classic editor accepts several titratable compounds in the same solution, such as two amines or a buffer. **One compound is refined, the {index}`analyte`.** The constants of the others keep the values that you enter. For NMR, assign each signal to its compound. For spectra, mark which species absorb.

The pK<sub>a</sub> of the reference compound then becomes the ruler: an error of 0.05 in it moves the analyte by about the same amount.

If all the species of two compounds absorb and the concentrations are constant, their individual spectra cannot be separated, although the pK<sub>a</sub> can. HM Fit reports those responses as undetermined.

## When can a pKa be determined?

You need both forms. As a rule, the data must cover at least one unit on each side of the pK<sub>a</sub>.

```{figure} images/fig/pka_out_of_range.svg
:name: fig-pka-range
:alt: A pKa outside the measured range

Simulated acid of pKa 10.40, with noise of 0.002. Orange: measured from pH 2 to 9. Blue: from pH 5 to 12. Left: both curves pass through the points. Right: increase of the sum of squares when the pKa is forced to other values. The orange curve never rises on the right.
```

From pH 2 to 9 the minimum is at 9.40, one unit away from the truth. The fit is perfect and the optimizer converged. The profile tells the truth: any value from about 8.8 upwards describes the data. HM Fit reports the pK<sub>a</sub> as **not located** and gives no error. The same acid measured up to pH 12 gives 10.395 ± 0.004.

HM Fit withholds the error of a pK<sub>a</sub> at known pH in three cases:

1. the data show no significant titration ($F$ test against a model without it, $p\ge0.05$);
2. the sum of squares does not rise on one side, within the measured range ± 3 units;
3. the 95 % half-width is larger than the measured pH range.

Two pK<sub>a</sub> closer than about 0.6 units overlap so much that their correlation is high. For two identical independent sites the difference is exactly log 4 = 0.60.

## Limitations

- **Activities.** An electrode measures activity of H⁺ {ref}`[43] <ref-buck>`; the other species enter as concentrations. The result is a *mixed* constant for the ionic strength of the experiment. HM Fit applies no Debye–Hückel correction.
- **Ionic strength.** Keep it constant with an inert salt, and quote it.
- **Carbon dioxide** absorbed by basic solutions behaves as an extra acid with pK<sub>a</sub> near 6.3 and 10.3. Protect the solution with nitrogen or argon.
- **Metal complexes with pH unknown** (metal, ligand and protons in the same balance) are not supported.
- **Weights.** Potentiometric points have the same weight.
