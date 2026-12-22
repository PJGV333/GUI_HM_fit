# Part VIII · Kinetics

This module finds rate constants from any signal measured against time. Tutorials [10](tutorials/t10.md) to [13](tutorials/t13.md) belong to this part.

## From a mechanism to equations

A {index}`mechanism` is a list of {index}`elementary steps <elementary step>`. Each step has the rate given by the law of mass action, equation {eq}`eq-rate`, and changes the concentration of its reactants and products. The result is a system of {index}`ordinary differential equations`:

$$\frac{d\mathbf c}{dt}=\mathbf N\,\mathbf r(\mathbf c,\mathbf k),\qquad \mathbf c(t_0)=\mathbf c_0,$$ (eq-ode)

with $\mathbf N$ the matrix of net coefficients (products positive, reactants negative).

*Example.* For A ⇌ B followed by B → C,

$$\mathbf r=\begin{pmatrix}k_1[\mathrm A]\\k_{-1}[\mathrm B]\\k_2[\mathrm B]\end{pmatrix},\qquad
\frac{d}{dt}\begin{pmatrix}[\mathrm A]\\ [\mathrm B]\\ [\mathrm C]\end{pmatrix}=\begin{pmatrix}-1&1&0\\1&-1&-1\\0&0&1\end{pmatrix}\mathbf r .$$

Each column adds up to zero: no matter is created.

## Writing a mechanism

```text
species: A, B, C
A -> B ; k1
B <-> C ; k2, k3
```

The first line lists the species. Each other line is a step, with its constant after the semicolon. `<->` takes two constants, forward and reverse. Coefficients go before the species: `2 A -> B ; k1`. The same steps can be written in the table *Reactions*. *Validate* shows the rate laws and the equations that will be integrated. Read them.

**Shared constants.** The same name in two steps means the same number. Both steps must have the same order.

**Constant species.** A species whose concentration does not change, such as the solvent or a catalyst, goes in *Constant species*. Its concentration still enters the rate law.

Two books treat the subject in depth: {ref}`[39] <ref-espenson>` for the chemistry and {ref}`[35] <ref-maederbook>` for the calculation.

## Common mechanisms

```{figure} images/fig/mechanisms.svg
:name: fig-mechanisms
:alt: Diagrams of five mechanisms

Five elementary mechanisms.
```

```{figure} images/fig/profiles.svg
:name: fig-profiles
:alt: Concentration profiles of five mechanisms

Calculated concentrations for those mechanisms, with $k_1=0.10$ and $k_2=k_{-1}=0.04$; for A + B → C, [A]₀ = 1 and [B]₀ = 0.6.
```

| Mechanism | Solution | Notes |
|---|---|---|
| A → B | $[\mathrm A]=[\mathrm A]_0e^{-k_1t}$ | the half-life, $\ln2/k_1$, does not depend on [A]₀ |
| A ⇌ B ({index}`reversible <reaction; reversible>`) | exponential with $k_{obs}=k_1+k_{-1}$ | one curve gives the sum; the final ratio gives $K=k_1/k_{-1}$ |
| A → B → C ({index}`consecutive <reaction; consecutive>`) | $[\mathrm B]=[\mathrm A]_0\dfrac{k_1}{k_2-k_1}\left(e^{-k_1t}-e^{-k_2t}\right)$ | [B] has a maximum at $t=\ln(k_1/k_2)/(k_1-k_2)$ |
| A → B, A → C ({index}`parallel <reaction; parallel>`) | [A] decays with $k_1+k_2$ | [B]/[C] = $k_1/k_2$ at all times. The decay of A alone cannot separate them |
| A + B → C ({index}`second order <reaction; second order>`) | — | $k$ has units of M⁻¹ s⁻¹ and depends on the concentration unit |

{index}`Competitive <reaction; competitive>` reactions, such as two substrates for one reagent, are written as separate steps that share the reagent.

*Second order by hand.* 2 A → B with $r=k[\mathrm A]^2$, $k=0.5$ M⁻¹ s⁻¹ and [A]₀ = 0.10 M. A disappears at $2k[\mathrm A]^2$, so $1/[\mathrm A]=1/[\mathrm A]_0+2kt$. After 20 s: $1/[\mathrm A]=10+20=30$, and [A] = 0.033 M. With 0.10 M replaced by 100 mM and the same number 0.5 the result would be absurd: in mM the constant is 0.0005 mM⁻¹ s⁻¹.

*Consecutive reactions by hand.* In tutorial 11, $k_1=0.0501$ and $k_2=0.00397$ s⁻¹. B is largest at $t=\ln(12.6)/0.0461=55$ s, with a yield of $(k_1/k_2)^{-k_2/(k_1-k_2)}=0.80$.

## Units

The time unit of the file is the time unit of the constant. HM Fit does not convert. It recognizes milliseconds, seconds, minutes, hours and days, with their usual abbreviations (`s`, `min`, `h`, `d`, `day`, `days`). With another unit, such as weeks, the constant is right but its label reads *time unit unspecified*: it is in the inverse of the unit of your file. In the Eyring law, which needs seconds, HM Fit uses the exact factor (a day is 86 400 s). A second-order constant also needs the concentration unit: a $k$ of 5 M⁻¹ s⁻¹ is 0.005 mM⁻¹ s⁻¹.

## From concentrations to signals

$$D(t,w)=\sum_{i\in O_w}c_i(t)\,a_{iw} .$$ (eq-kin-signal)

$O_w$ are the species *observed* in channel $w$, and $a_{iw}$ their {index}`response factors <response factor>`. They are found by linear least squares, as in Part V. **No constant background is added.** Subtract it first.

| Your signal | *Signal species…* |
|---|---|
| a spectrum in which everything absorbs | *Every species, in every channel* |
| only the reactant is measured | *Same observed species for all channels*, tick the reactant |
| each channel measures one compound | *Species chosen per channel* |
| the signal *is* the concentration | per channel, with known coefficient 1 |
| two integrals of the same molecule with 3 H and 2 H | per channel, with a known ratio |

Species that are not observed are {index}`silent <silent species>`: they react, contribute exactly zero, and add no unknown.

### Why the choice matters: a real case

```{figure} images/fig/s03_silent.svg
:name: fig-s03
:alt: Degradation of a herbicide with two observation models

Degradation of the herbicide 2,4-D in soil (example data of the R package mkin {ref}`[6] <ref-mkin>`; means of replicates), fitted with A → B. Blue: only A is observed. Orange: B is also allowed to respond.
```

The analysis measured only the herbicide. If B is allowed to contribute, its response is found by the fit: 3.0 % of the applied amount. It acts as a constant background that nobody measured, and $k$ rises from 0.416 to 0.457 d⁻¹, 10 % more. The sum of squares falls from 97.3 to 72.0, as expected with one more parameter.

The background may be real: a strongly bound residue, for example. Then write it as chemistry, with a species that remains. Do not let an unmeasured product play that role by accident.

## NMR integrals

An {index}`integral <NMR integral>` is proportional to concentration times number of nuclei. Three situations:

- *integrals calibrated to concentration* with an internal standard: use known coefficients of 1. The initial concentrations must be in the same unit;
- *relative integrals, number of nuclei known*: impose the ratio of the coefficients;
- *independent factors*: each species has its own free factor. It is the most flexible option and determines the constants worst.

Impose what you know. In parallel reactions with only relative and free factors, $k_1/k_2$ cannot be determined at all.

## Initial conditions

The {index}`initial concentrations <initial conditions>` are data, not parameters. They refer to the *first time of the file*. If the first spectrum was taken 30 s after mixing, either set $t=0$ at mixing and give the concentrations at mixing, or give those of the first point.

## Several runs together

Import several files. Each one has its own initial concentrations and conditions; the constants are common. Runs with different initial concentrations are the best way to distinguish a first-order from a second-order step. For runs at different temperatures the mechanism may include the Arrhenius law, $k=A\,e^{-E_a/RT}$, or the Eyring law.

## Does a good fit prove the mechanism?

No. HM Fit *assumes* the mechanism you write and tests whether the data contradict it.

```{figure} images/fig/t12_models.svg
:name: fig-t12
:alt: Two mechanisms for the hydrolysis of an anhydride

Hydrolysis of an anhydride (An) to its acid (Ac), followed by ¹H NMR {ref}`[7] <ref-baral>`. Dashed: An → 2 Ac. Solid: a reversible first step. Tutorials 12 and 15 use these data.
```

The first-order model is contradicted: its residuals have a clear pattern. The second model is *compatible* with the data. Other mechanisms with the same mathematics would be equally compatible. Some mechanisms cannot be told apart by any data of one kind {ref}`[44] <ref-vajda>`. Evidence for a mechanism comes from elsewhere: orders measured at several concentrations, a detected intermediate, isotope effects, or the effect of a catalyst.

### Ambiguities that no fit resolves

- **Exchange of constants in A → B → C.** If the spectrum of B is unknown, a fast first step and a slow second give the same curves as a slow first and a fast second, with a different spectrum of B. HM Fit warns: *equivalent solutions*. Decide with chemistry: the spectrum of B must be reasonable.
- **Only a ratio is determined.** For a reactive intermediate that does not accumulate, only $k_r/k_3$ can be found, not each constant. See [tutorial 12](tutorials/t12.md).
- **A sum is determined.** The decay of A in parallel reactions gives $k_1+k_2$ ({ref}`tutorial 21 <tutorial-21>`).

## Practical advice

1. Follow the reaction for at least 4 or 5 half-lives, and measure well at the beginning.
2. Keep the temperature constant.
3. Include runs at several initial concentrations.
4. Mechanisms with a very fast step ({index}`stiff <stiff equations>`) can take more than a minute. Replace the fast step by a pre-equilibrium when possible.
