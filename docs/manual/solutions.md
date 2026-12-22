# Solutions to the exercises

Try the exercise first. The numbers come from HM Fit or, where the text says *by hand*, from a calculator. The program that repeats them is `docs/manual/tools/solutions.py`.

## Part II

1. Rows `1 0`, `0 1`, `1 1`, `2 1`, `1 2`. Five species minus two components: **three** independent reactions, and three constants.
2. log K₂ = 9.30 − 5.10 = 4.20. Two equal sites would give 5.10 − 0.60 = 4.50. The factor is $\alpha=10^{-0.30}=0.50$: mild **negative** cooperativity, if the errors of both constants are clearly below 0.3.
3. $1/K=10$ mM, so $b=1+2+10=13$ mM and $[\mathrm{HG}]=(13-\sqrt{169-8})/2=0.156$ mM: **16 %**.
4. $K=2.5$ mM⁻¹ = 2500 M⁻¹; **log K = 3.40** and ΔG°′ = −5.708 × 3.398 = **−19.4 kJ/mol**, with 1 M as reference.
5. Equation {eq}`eq-quadratic` with $1/K=0.1$ mM: at 1.0 mM, $b=2.1$ and **73 %** is bound; at 0.10 mM, $b=0.30$ and **38 %**. Dilution breaks complexes.
6. ***Step by step***. There the second parameter *is* log K₂. In *Free* you would fix log β₁₂, and log K₂ = log β₁₂ − log β₁₁ would change while β₁₁ is refined.

## Part IX

1. $b=1+4+0.631=5.631$ mM and $x=(5.631-\sqrt{31.71-16})/2=$ **0.834**.
2. $1.5-0.25/3=1.4167$; the exact value is 1.4142. Three digits are right. The next step, 1.414216, gives six.
3. The second is 3 times the first: rank 1, so **one** combined spectrum. The data matrix cannot tell how it is shared.
4. $\sum c^2=20\times10^{-6}=2\times10^{-5}$. μ = 0.01 is 500 times larger: **not soft**.

## Part X

1. $K=15\,850$ M⁻¹; SE = 2.303 × 0.05 × 15 850 = 1825 M⁻¹; relative SE 11.5 %. Interval in the logarithm, 4.102 to 4.298, so $K$ from **12 600 to 19 900**: not symmetric.
2. log K₂ = 2.20. Variance = 0.0100 + 0.0016 − 2 × 0.90 × 0.10 × 0.04 = 0.0044: SE **0.066**. With $r=-0.90$: 0.0188, SE **0.14**. The sign of the covariance matters.
3. Three more unknowns (one constant, two limiting shifts), so ν₂ = 37. $F=(0.4\times10^{-4}/3)/(3.6\times10^{-4}/37)=$ **1.4**. The table gives 2.86 for 5 %. There is no evidence for the second complex. It is not evidence *against* it either.
4. The larger fit stopped in a local minimum; or a bound, a penalty or a changed weight makes the two objectives different.
5. Only **(b)**. The pattern of the residuals, not this ratio, speaks about the model. And the bootstrap knows nothing of the stock solutions.

## Part XI

1. log β₁₁ and its error, conditional on the model. For β₁₂, *not located*: widen the bound once; if it follows, say that the data do not determine it. The value 8 is yours.
2. Model: a missing complex, or a wrong stoichiometry. Laboratory: the concentration of H or G is wrong; the medium changes along the titration (salt, water, pH).
3. No. *Stable* speaks about the correlation of the constants. An RMS five times the repeatability says that something is not described.

(tutorial-1-solution)=
## Tutorials

### Tutorial 1

With G silent: log K = **3.050 ± 0.015** and RMS 0.0078, against 3.580 and 0.00096. The RMS is eight times larger and K falls to 1/3. So **G absorbs enough to matter**: little per mole, but it is in large excess at the end.

With 250–300 nm: 3.5625 ± 0.0027. The SE is the same with one sixth of the data: neighbouring wavelengths repeat each other. The two results differ by 0.018, more than six SE. That is a first look at the real uncertainty.

### Tutorial 2

*Step by step*: log K₁ = 4.8016 and log K₂ = **3.7994**, as calculated, with the same RMS, 0.00076. The SE of log K₂ is 0.0008.

With HG alone: log K = 3.872 and an RMS of **0.048**, 63 times larger. The residuals form one large arch: at 385 nm, −0.31 at the start, +0.13 near 2 equivalents and −0.10 at the end.

### Tutorial 3

NH: 2.478 ± 0.017. ArH 1: 2.423 ± 0.010. ArH 2: 2.063 ± 0.046. They do **not** agree: NH and ArH 2 differ by eight times their combined SE. All the protons are on the same molecule, so a correct model must give one constant. Something is missing in the description.

### Tutorial 4

log β₁₂ = 4.325 ± **0.042**. The RMS hardly rises, from 0.00157 to 0.00161 ppm. The small error is false because it takes 2.467 as exact. That value came from a model *without* HG₂, and it is not even the K₁₁ of this model, 2.516. The free fit gives 0.130.

### Tutorial 5

With the 10 samples that remain: 3.78 ± 0.61 and **6.97 ± 1.26**. The value is no longer known to one unit. H₂G exists mainly while H is in excess: the discarded samples had the information. The RMS is as good as before.

### Tutorial 6

log K(HG) = 4.201 ± **0.005**, against ± 0.08. The error falls by a factor of 15, because the well-known difference now rests on a fixed point. If the 3.00 were wrong by 0.05, the result would move by about 0.05, ten times the SE.

### Tutorial 7

Up to pH 7 (12 samples): 6.796 ± 0.0040, an error almost five times larger. Up to pH 5.5 (7 samples): the fit runs to 15.2, and HM Fit says **not located**. Only 5 % of the acid is deprotonated at pH 5.5, and the spectrum of L⁻ was never seen.

### Tutorial 8

One value, **8.16 ± 0.04**, near the second pK<sub>a</sub>, where the spectra change most. The residuals go from −0.3 to +0.2 absorbance on crossing pH 4.3: the model cannot follow the first deprotonation. The error is 34 times larger than with the right model, and it still does not include the true 4.20.

### Tutorial 9

| pK<sub>w</sub> | pK<sub>a</sub> | RMS (pH) |
|---|---|---|
| 13.70 | 9.119 ± 0.012 | 0.048 |
| 13.78 | 9.112 ± 0.010 | 0.039 |
| 14.00 | 9.097 ± 0.043 | 0.179 |

The pK<sub>a</sub> moves by only 0.02, but the RMS says clearly that 14.00 is wrong for this medium. In the basic part the pH *is* pK<sub>w</sub> plus the logarithm of the free base. Know pK<sub>w</sub> to about ±0.05, for the ionic strength used.

### Tutorial 10

With 6 points: k = 0.419 ± 0.044 d⁻¹. It changes by 0.003, less than a tenth of the error. The last points hardly influence k; they influence what you *believe* about the end. To explain them, measure the products or the blank of the soil, and more points between 7 and 26 days.

### Tutorial 11

The sum of squares is **the same**, 9.928×10⁻⁴, with the constants exchanged: k₁ = 0.00397, k₂ = 0.0501 s⁻¹. The spectrum of B decides:

| λ (nm) | 320 | 360 | 400 | 440 | 480 | 520 |
|---|---|---|---|---|---|---|
| k₁ > k₂ | 140 | 420 | 780 | 559 | 211 | 60 |
| exchanged | −7747 | −2139 | 6960 | 6007 | 2319 | 625 |

A negative absorptivity of −7747 M⁻¹ cm⁻¹ is impossible: discard the exchanged solution. When both spectra are possible, only another experiment can decide.

### Tutorial 12

With k₃ = 1000: k₁ = 0.00721 (unchanged), k<sub>r</sub> = 135.1, ratio **0.1351** mM⁻¹ (unchanged), and the sum of squares 2.091. With k₃ free the fit goes to k<sub>r</sub> = 9091 and k₃ = 67 300, with standard errors of 10⁹: *not identifiable*. The ratio is still 0.135.

### Tutorial 13

The sum of squares rises from 167 to **1989**. All of P must now become M, so the calculated curve of M is too high. The fit compromises: P decays too slowly (k₁ = 0.071 in place of 0.10) and M disappears too fast (k₃ = 0.020). The measured P lies below the curve at nearly all times. The measured M lies below it until about 50 days and above it afterwards.

### Tutorial 14

| Model | Constant | Analytical | *Titration point* | *Data element* |
|---|---|---|---|---|
| HG | log K | 0.0101 | 0.0184 | 0.0163 |
| HG + HG₂ | log β₁₁ | 0.037 | 0.039 | 0.031 |
| HG + HG₂ | log β₁₂ | 0.130 | 0.164 | 0.122 |

*Data element* gives a smaller error. *Titration point* is the right one: an error in the volume of a sample moves its three signals together. With the better model, the analytical and the bootstrap errors come closer, because the residuals no longer have a strong pattern.

### Tutorial 15

The RMS with H₂G is 0.00244 ppm (RSS 2.33×10⁻⁴): better than HG alone, worse than HG₂. But log β₂₁ is **on its lower bound**, −2, without error. The complex practically does not exist. Its enormous "limiting shift", multiplied by a tiny concentration, bends the curve. It is a mathematical patch, not a species.

### Tutorial 16

*Run_Info*: rows *HM Fit version* and the hash (SHA-256) of the input. The starting values are in *Init_guess_K* and in the column *Initial value* of *Parameters*.

### Tutorial 17

log β₁₂ = 2.5164 + 2.0248 = 4.5412. Now it is a *sum*, so the covariance is added: $0.0371^2+0.0943^2+2(0.9545)(0.0371)(0.0943)=0.01695$, and the SE is **0.130**. Both agree with tutorial 4.

In *Non-cooperative* there is no covariance to look for: log β₁₂ = 2 × 2.4740 − log 4 = **4.346**, and its SE is 2 × 0.0122 = **0.024**.

### Tutorial 18

`NH` → H. `CH3` → G. `CHCl3` → **do not tick it**: it belongs to no component. If you assign it to H, and its shift is constant, the model fits it with equal limiting shifts and the constant hardly moves. With *Per signal (IRLS)*, however, a signal that never moves has tiny residuals and receives a very large weight. If the reference drifts, that drift is then taken for binding.

### Tutorial 19

$\sum[\mathrm{HG}]^2\approx11\times(5\times10^{-6})^2=2.8\times10^{-10}$ M². The penalty begins to act near **μ = 10⁻¹⁰**. At 10⁻⁴ it is already a prohibition, as {numref}`tab-f01` shows.

### Tutorial 20

(a) **Two**: the complex, and the baseline, which behaves as one more "species" with a flat spectrum. The baseline does not follow the equilibrium, and the model will not explain it. Correct it before the fit.

(b) The experimental one: $s^2=8.0\times10^{-4}/900=$ **8.9×10⁻⁷**. The other gives 5.6×10⁻⁸, and an SE $\sqrt{8.0/0.5}=$ **4 times too small**.

### Tutorial 21

A follows $[\mathrm A]=[\mathrm A]_0\left(k_{-1}+k_1e^{-(k_1+k_{-1})t}\right)/(k_1+k_{-1})$. The rate gives the **sum**. The ratio of the plateau to the start gives $k_{-1}/(k_1+k_{-1})$, whatever the response. So **both** constants can be found, if the start and the plateau are measured. Knowing the response reduces the errors; it is not essential. The difference with the tutorial is that here A does not go to zero.

### Tutorial 22

$C=1.00\times10^{-4}\times2.00/2.86=$ **6.99×10⁻⁵ M**; the absorbance is lowered by a factor of 0.70. For 1 %, the volume must stay below 0.02 mL. The base must neutralize 0.2 µmol of acid and leave about 6×10⁻⁵ M free: 0.33 µmol in 0.02 mL, that is **0.017 M** or more.

### Tutorial 23

$\log K=4.7668-1.3733=$ **3.394**. For free Q it is 4.0897. BQ binds X five times more weakly than free Q does: the receptor and the anion disturb each other on the cation.

### Tutorial 24

$[\mathrm D]=(\sqrt{1+8\beta D_t}-1)/(4\beta)$ with β = 31 623 M⁻¹. Fraction as dimer: **10 %**, **50 %** and **82 %**.
