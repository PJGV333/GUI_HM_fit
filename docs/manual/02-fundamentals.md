# Part II · Physicochemical fundamentals

## Chemical equilibrium and the law of mass action

{index}`Equilibrium <equilibrium>` is reached when the forward and the reverse reactions go at the same rate, so that no concentration changes any more. For

$$\mathrm{H}+\mathrm{G}\rightleftharpoons\mathrm{HG}$$

the {index}`law of mass action <mass action>` states that, at a given temperature,

$$K=\frac{[\mathrm{HG}]}{[\mathrm H][\mathrm G]}$$ (eq-mass-action)

has always the same value, whatever amounts were mixed. A large $K$ means that the complex is favoured. The concentrations in the equation are those of the *free* species at equilibrium, not the amounts weighed.

### Activities, concentrations and standard states

The exact law uses {index}`activities <activity>`. The activity of a species in solution is

$$a_j=\gamma_j\,\frac{c_j}{c^\circ},\qquad c^\circ=1\ \mathrm{mol\,L^{-1}},$$ (eq-activity)

where $c^\circ$ is the {index}`standard state` and $\gamma_j$ the {index}`activity coefficient`. Both $\gamma$ and $c/c^\circ$ are pure numbers, and so is the activity. The {index}`thermodynamic constant <constant; thermodynamic>` is written with activities:

$$K^\circ=\frac{a_{\mathrm{HG}}}{a_{\mathrm H}a_{\mathrm G}}=\underbrace{\frac{[\mathrm{HG}]}{[\mathrm H][\mathrm G]}}_{K\ (\mathrm M^{-1})}\,c^\circ\;\frac{\gamma_{\mathrm{HG}}}{\gamma_{\mathrm H}\gamma_{\mathrm G}} .$$ (eq-thermo)

Three different quantities appear here, and they are often confused:

| Quantity | Symbol | Unit | Depends on the medium? |
|---|---|---|---|
| thermodynamic constant | $K^\circ$ | none | no; only on temperature and on the choice of standard state |
| {index}`concentration quotient <constant; concentration>` at equilibrium | $K$, $\beta$ | M⁻¹, M⁻²… | yes, through the coefficients $\gamma$ |
| the number whose logarithm is taken | $K\,(c^\circ)^{n-1}$ | none | yes |

If the ionic strength is kept constant with an inert salt, the coefficients hardly change during the titration. Then $K$ is a constant too: the {index}`conditional constant` of that medium.

**HM Fit determines conditional constants written with concentrations.** It has no model of $\gamma$: no Debye–Hückel, Davies or Pitzer equation, and no correction to zero ionic strength. Report the medium, the ionic strength and the temperature with the constant. Do not compare constants of different media as if they were the same quantity {ref}`[13] <ref-scholz>`.

### What log K means, and its relation with the free energy

A logarithm needs a pure number. "log K = 3.58" is short for $\log_{10}(K/\mathrm M^{-1})=3.58$, and "log β₁₂ = 4.54" for $\log_{10}(\beta_{12}/\mathrm M^{-2})=4.54$. The convention is harmless while every concentration is in mol/L. It fails when units change: with concentrations in mM the same complex has log K = 0.58. HM Fit takes the numbers of your file; if they are in M, its logarithms are the usual ones.

The standard free energy is $\Delta G^\circ=-RT\ln K^\circ$. With a conditional constant the same formula gives the free energy *for that medium*, with $c^\circ=1$ M as reference:

$$\Delta G^{\circ\prime}=-RT\ln\!\big(K\,(c^\circ)^{n-1}\big)=-2.303\,RT\,\log_{10}K .$$

*Example.* log K = 3.580 at 25 °C gives $-5.708\times3.580=-20.4$ kJ/mol. For β₁₂ with log β₁₂ = 4.541 the result, −25.9 kJ/mol, belongs to H + 2 G ⇌ HG₂, not to the second step. An error of 0.05 in log₁₀ K is only 0.3 kJ/mol, but it is 12 % of $K$.

The value changes with the reference: with $c^\circ=1$ mM, ΔG° would be 17.1 kJ/mol less negative. So comparing free energies of reactions with a *different number of particles* compares also a convention.

## Components and species

A {index}`component` is one of the independent building blocks: H and G in the example. A {index}`species` is anything that exists in solution: H, G and HG. Every species is made of components, and the {index}`stoichiometric matrix` says how. Each row is a species and each column a component.

```{figure} images/fig/matrix_anatomy.svg
:name: fig-matrix
:alt: From reactions to the stoichiometric matrix

From the reactions to the matrix, for H + G ⇌ HG and H + 2 G ⇌ HG₂. Reading a row gives the composition of a species. Reading a column gives the mass balance of a component.
```

### Why the free components are in the matrix

Beginners often write only the complexes. The free components must be there for two reasons.

- **Mass.** Part of H is free. Its mass balance is $[\mathrm H]_t=[\mathrm H]+[\mathrm{HG}]+[\mathrm{HG_2}]$, and the first term is the row `1 0`.
- **Signal.** Free H may absorb light, or have its own chemical shift. The program needs a row to give it a response.

HM Fit writes these rows for you: *Define Model Dimensions* fills the first rows with the free components. You write the complexes. The free components have no constant to refine: their formation constant is 1 by definition.

### Independent reactions, and how to build a matrix

A set of species can be connected by many reactions, but only some are {index}`independent <reaction; independent>`. H, G, HG and HG₂ take part in H + G ⇌ HG, HG + G ⇌ HG₂, H + 2 G ⇌ HG₂ and 2 HG ⇌ H + HG₂. Any two of them imply the others. With $N_s$ species and $N_c$ components, the number of independent reactions is

$$N_r=N_s-N_c=4-2=2,$$

and each needs one constant. The {index}`components <component>` must be independent too: no component can be made from the others. You are free to choose them; the usual choice is the substances that you weigh.

A recipe that always works:

1. List every species that you expect, including the free ones.
2. Choose the components. Check that each species is a combination of them.
3. Write one row per species: how many units of each component it holds.
4. Read each *column* aloud as a mass balance. If a term is missing, a row is wrong.
5. Count the constants: rows minus columns.

*Example with a metal.* Copper(II) and ethylenediamine form [Cu(en)]²⁺ and [Cu(en)₂]²⁺. With components Cu and en the rows are `1 0`, `0 1`, `1 1`, `1 2`: the same matrix as for HG and HG₂. The chemistry is different and the algebra is not.

*Example with three components.* A metal M, a ligand L and an anion X form ML, MLX and MX:

| | M | L | X | Constant |
|---|---|---|---|---|
| M, L, X | 1 0 0 | 0 1 0 | 0 0 1 | 1 (free components) |
| ML | 1 | 1 | 0 | $\beta_{110}$ |
| MLX | 1 | 1 | 1 | $\beta_{111}$ |
| MX | 1 | 0 | 1 | $\beta_{101}$ |

Six species, three components, three constants. The exchange ML + X ⇌ MLX is not a fourth constant: it is $\beta_{111}/\beta_{110}$.

## Formation constants: stepwise and overall

The same equilibria can be written in two ways.

| | Reactions | Constants |
|---|---|---|
| {index}`Stepwise <constant; stepwise>` | H + G ⇌ HG; HG + G ⇌ HG₂ | $K_1$, $K_2$ in M⁻¹ |
| {index}`Overall <constant; overall>` (cumulative) | H + G ⇌ HG; H + 2 G ⇌ HG₂ | $\beta_{11}$ in M⁻¹, $\beta_{12}$ in M⁻² |

They are linked by multiplication:

$$\beta_{11}=K_1,\qquad \beta_{12}=\frac{[\mathrm{HG_2}]}{[\mathrm H][\mathrm G]^2}=K_1K_2,\qquad \log\beta_{12}=\log K_1+\log K_2 .$$ (eq-beta)

In general, with $M_{ij}$ the number of units of component $i$ in species $j$ and $x_i$ the free concentration of component $i$, the concentration of any species is

$$c_j=\beta_j\prod_i x_i^{M_{ij}} .$$ (eq-species)

HM Fit refines log₁₀ of the constants. With *Model settings: Free*, the default, they are log β. With *Step by step* they are log K. {numref}`tab-constants` follows both through the whole program.

### Worked conversions

**From K to β.** With $K_1=2.0\times10^4$ M⁻¹ and $K_2=5.0\times10^2$ M⁻¹:

- $\log K_1=4.301$ and $\log K_2=2.699$;
- $\beta_{12}=2.0\times10^4\times5.0\times10^2=1.0\times10^7$ M⁻², so $\log\beta_{12}=7.000=4.301+2.699$.

**From β to K.** Tutorial 4 gives $\log\beta_{11}=2.516$ and $\log\beta_{12}=4.541$. Then $\log K_2=4.541-2.516=2.025$ and $K_2=106$ M⁻¹. Reading 4.541 as a second binding constant would be wrong by a factor of 328.

**With two hosts.** For 2 H + G ⇌ H₂G, $\beta_{21}=[\mathrm{H_2G}]/([\mathrm H]^2[\mathrm G])$. If HG + H ⇌ H₂G has $K_{2}=300$ M⁻¹ and $K_{11}=2500$ M⁻¹, then $\beta_{21}=7.5\times10^5$ M⁻² and $\log\beta_{21}=5.875$.

**Dissociation constants.** $K_d=1/K$. A $K_d$ of 50 µM is $K=2.0\times10^4$ M⁻¹ and log K = 4.301.

(which-constant)=
### Which constant am I entering, and which am I reading?

The names in the window can mislead. In *Optimization* the rows are called `K1` and `K2`, whatever they mean. What they mean is decided by *Model settings*. In *Results*, HM Fit writes the name of the constant itself: `K1`, `β12`.

```{figure} images/fig/constants_map.svg
:name: fig-constants
:alt: The constants refined with each option of Model settings

The same equilibrium written with stepwise and with overall constants, and what each option of *Model settings* refines. The numbers are the results of tutorials 4 and 17 for the same data.
```

```{table} From the starting value to the report, for H, G, HG and HG₂
:name: tab-constants

| | Free (default) | Step by step | Non-cooperative |
|---|---|---|---|
| You enter in `K1` | log β₁₁ | log K₁ | log K₁ |
| You enter in `K2` | **log β₁₂** | **log K₂** | no second row |
| Sensible start for this system | 3 and 4 | 3 and 1 | 2.5 |
| Refined by the optimizer | log β₁₁, log β₁₂ | log K₁, log K₂ | log K₁ |
| Used to solve the equilibria | β₁₁, β₁₂ | β₁₁ = K₁, β₁₂ = K₁K₂ | β₁₁ = K₁, β₁₂ = K₁·K₁/4 |
| Shown in *Results* | `K1` = 2.516, `β12` = 4.541 | `K1` = 2.516, `K2` = 2.025 | `K1` = 2.474; `K2` = 1.872 and `β12` = 4.346 *Derived* |
| Unit of the linear value | M⁻¹, M⁻² | M⁻¹, M⁻¹ | M⁻¹, M⁻¹ |
| RMS (ppm) | 0.00157 | 0.00157 | 0.00160 |
```

*Free* and *Step by step* are the same model in other words. They give the same curve, the same RMS and the same concentrations. *Non-cooperative* is another model, with one constant less.

Rules that avoid the usual mistakes:

- **All the scales are log₁₀** in *Spectroscopy* and *NMR*: starting values, bounds, results. Write 4.54, not 34 800.
- **Fixed or free does not change the meaning.** If you fix `K2` in *Free*, fix log β₁₂. To impose log K₂ = 2.0 use *Step by step*. In *Free* it cannot be imposed while β₁₁ is refined, because β₁₂ would have to follow it.
- **The order matters in *Step by step*.** The program multiplies the constants down the list of complexes: β of each row is the product of all the K up to it. For HG, HG₂, HG₃ these are the usual stepwise constants. For models that are not a series, such as HG and HX, or HG and H₂G written in another order, the second number would be a mere quotient β₂/β₁. Use *Free* there.
- ***Non-cooperative* needs a complete series** 1:1, 1:2 … 1:N (or N:1) of two components.

#### From β to K, with the real numbers of tutorial 4

$$K_1=\beta_{11}=10^{2.5164}=328\ \mathrm M^{-1},\qquad K_2=\frac{\beta_{12}}{\beta_{11}}=\frac{10^{4.5411}}{10^{2.5164}}=\frac{34\,764\ \mathrm M^{-2}}{328.4\ \mathrm M^{-1}}=105.9\ \mathrm M^{-1},$$

$$\log K_2=4.5411-2.5164=2.0247 .$$

*Step by step*, a separate fit, gives 2.0248. The uncertainty of $K_2$ needs the covariance: [Part X](10-statistics.md#derived-constants) does the calculation.

### Is the second binding cooperative?

**Statistics first.** A host with two identical and independent sites binds the first guest in two ways, and the second complex can lose either of two guests. Counting alone makes $K_2=K_1/4$, although both sites are equally strong. For $N$ sites with the microscopic constant $\kappa$,

$$K_j=\kappa\,\frac{N-j+1}{j},\quad\Longrightarrow\quad K_j=K_1\,\frac{N-j+1}{jN} .$$ (eq-noncoop)

*Model settings: Non-cooperative* imposes this relation and refines one constant, $K_1$. The others are $K_1$ times fixed numbers, so they are not new information and do not count as parameters. Their errors follow exactly, for $K_j$ and for $\beta_{1j}=K_1K_2\cdots K_j$:

$$\mathrm{SE}(\log K_j)=\mathrm{SE}(\log K_1),\qquad \mathrm{SE}(\log\beta_{1j})=j\;\mathrm{SE}(\log K_1) .$$ (eq-se-noncoop)

**Then chemistry.** The {index}`cooperativity` factor compares the measured constants with the statistical ones:

$$\alpha=\frac{4K_2}{K_1}\quad(N=2),\qquad \Delta G_{coop}=-RT\ln\alpha .$$

$\alpha=1$: the sites ignore each other. $\alpha>1$: positive cooperativity; the first guest helps the second. $\alpha<1$: negative. A second constant smaller than the first is therefore *not* by itself a sign of negative cooperativity.

*Example.* In tutorial 4, $\alpha=4\times105.9/328=1.29$, that is $\log\alpha=\log4+2.025-2.516=0.11$. The standard error of this difference, with the correlation of 0.955 that *Step by step* gives, is 0.06. The *Non-cooperative* model, which imposes $\alpha=1$, fits almost as well: RMS 0.00160 against 0.00157. So these data do not show cooperativity. For assemblies with several components, counting the statistical factors needs more care {ref}`[14] <ref-ercolani>` {ref}`[15] <ref-hunter>`.

## A family of equilibria

```{figure} images/fig/equilibria.svg
:name: fig-equilibria
:alt: Five equilibria with their constants and units

Five models that HM Fit can fit, with the overall constant and its unit. The unit of β is M raised to one minus the number of units that combine.
```

| Reaction | Components | Row of the complex | Mass balances |
|---|---|---|---|
| H + G ⇌ HG | H, G | 1 1 | $H_t=[H]+[HG]$; $G_t=[G]+[HG]$ |
| H + 2 G ⇌ HG₂ | H, G | 1 2 | $G_t=[G]+[HG]+2[HG_2]$ |
| 2 H + G ⇌ H₂G | H, G | 2 1 | $H_t=[H]+[HG]+2[H_2G]$ |
| 2 H ⇌ H₂ | H | 2 | $H_t=[H]+2[H_2]$ |
| H + G + X ⇌ HGX | H, G, X | 1 1 1 | each total includes $[HGX]$ once |

### Not only hosts and guests

HM Fit is a general program for equilibria and kinetics. This manual writes H and G because the letters are short. The matrix does not know what the components are.

| Chemistry | Components | Species beyond the free ones | Where in this manual |
|---|---|---|---|
| supramolecular complex | host, guest | HG, HG₂, H₂G | tutorials 1 to 6 |
| metal complex, pH constant | M, L | ML, ML₂, ML₃ | Part II, recipe above |
| protein and drug | P, D | PD | {numref}`fig-f01`, tutorial 19 |
| self-association of a dye or a drug | D | D₂ | {ref}`tutorial 24 <tutorial-24>` |
| ion pairs that bind as such | R, Q, X | RQX, RX, QX | {ref}`tutorial 23 <tutorial-23>` |
| polyprotic acid, amino acid, indicator | L (and H⁺) | HL, H₂L | tutorials 7 to 9 and 22 |
| reaction in solution, degradation | the reactants | intermediates and products | tutorials 10 to 13 and 21 |

Not supported: metal, ligand *and* protons in one balance with unknown pH; solids that precipitate; two phases.

## Mass and charge balances

The {index}`mass balance` of component $i$ says that its {index}`total concentration <concentration; total>` (also *analytical*) is the sum of its {index}`free concentration <concentration; free>` and of what is bound:

$$T_i=\sum_j M_{ij}\,c_j .$$ (eq-balance)

You know $T_i$ from the weights and volumes. The free concentrations are unknown; equations {eq}`eq-species` and {eq}`eq-balance` determine them. For a 1:1 complex the solution is a quadratic formula:

$$[\mathrm{HG}]=\tfrac12\Big(b-\sqrt{b^2-4H_tG_t}\Big),\qquad b=H_t+G_t+\tfrac1K .$$ (eq-quadratic)

*Example.* $H_t=1.0$ mM, $G_t=2.0$ mM, $K=10^4$ M⁻¹. Then $b=3.1$ mM and $[\mathrm{HG}]=\tfrac12(3.1-\sqrt{9.61-8})=0.916$ mM. So 91.6 % of H is bound, and $[\mathrm G]=1.084$ mM, not 2.0 mM. Using the total in place of the free concentration would give $K=5.4\times10^3$ M⁻¹: a wrong constant from good data.

With more species there is no formula, and the program solves the system numerically ([Part IX](09-numerics.md)).

The {index}`charge balance`, or {index}`electroneutrality`, says that a solution is neutral: $\sum_jz_jc_j=0$, with every ion included. It adds no new information when all the totals are known. It is needed when one is *not*: the pH of a potentiometric titration ([Part VII](07-acid-base.md)).

*Example.* 0.010 M sodium acetate. The ions are Na⁺, H⁺, OH⁻ and Ac⁻:

$$0.010+[\mathrm H^+]=[\mathrm{Ac^-}]+[\mathrm{OH^-}],\qquad [\mathrm{Ac^-}]=0.010\,\frac{K_a}{K_a+[\mathrm H^+]} .$$

With pK<sub>a</sub> = 4.76 the solution is pH = 8.38. There $[\mathrm{OH^-}]=2.4\times10^{-6}$ M and [HAc] is the same amount: the acetate that took a proton left an OH⁻ behind.

## Species distributions

```{figure} images/fig/speciation_binding.svg
:name: fig-spec-binding
:alt: Species distribution for three binding models

Fraction of H in each species while G is added, at $H_t=1$ mM. Calculated from the models with log β₁₁ = 4.0 (left); 4.0 and log β₁₂ = 7.2 (centre); 3.6 and log β₂₁ = 7.4 (right). Notice that H₂G appears early, when H is in excess, and HG₂ late.
```

These diagrams tell you where to measure. A species that never reaches a few per cent cannot be seen, and its constant cannot be determined. *Before* a titration, simulate it: choose totals that make every species of interest visible.

### Competition

When two guests G and X bind to one host, each takes host away from the other:

$$\mathrm{H+G\rightleftharpoons HG},\qquad \mathrm{H+X\rightleftharpoons HX} .$$

{index}`Competition <competition>` is useful when a constant is too large to be measured directly. The apparent constant of G in the presence of free X is $K_{app}=K_{HG}/(1+K_{HX}[\mathrm X])$. HM Fit needs no such approximation: write three components and two complexes, as in [tutorial 6](tutorials/t06.md).

### Protonation

An acid is a species that can lose H⁺. For a {index}`diprotic acid <polyprotic acid>`,

$$\mathrm{H_2L\rightleftharpoons HL^-+H^+}\ (K_{a1}),\qquad \mathrm{HL^-\rightleftharpoons L^{2-}+H^+}\ (K_{a2}),$$

and $\mathrm pK_a=-\log K_a$. At pH = pK<sub>a</sub> the two forms of that step have equal concentrations.

```{figure} images/fig/speciation_ph.svg
:name: fig-spec-ph
:alt: Species distribution of two diprotic acids against pH

Species of a diprotic acid against pH, calculated. Left: pKa₁ = 4.20 and pKa₂ = 8.10; HL⁻ reaches almost 100 %. Right: 4.40 and 5.00; the intermediate never exceeds one half, and the two constants are harder to separate.
```

## Dilution

In a titration the volume grows, and {index}`dilution` moves the equilibria even if nothing is added: a complex HG diluted ten times dissociates in part. If a solution of volume $V_0$ contains H at $C_0$, and a titrant contains G at $C_t$, then after adding $V$:

$$H_t=\frac{C_0V_0}{V_0+V},\qquad G_t=\frac{C_tV}{V_0+V} .$$ (eq-dilution)

```{figure} images/fig/dilution.svg
:name: fig-dilution
:alt: Totals along a titration and effect of a wrong concentration unit

Left: totals along a titration in which G is twice as concentrated as H. If H is also present in the titrant at the same concentration, H stays constant. Right: the data of tutorial 3 fitted with the correct unit and with millimolar values entered as if they were molar. The fit is equally good; log K is wrong by exactly 3.
```

In Spectroscopy and NMR you give the totals of each sample, already diluted. In Potentiometry you give the volumes and HM Fit applies equation {eq}`eq-dilution`. Never do both.

## Chemical kinetics

Equilibrium says where a reaction ends; {index}`kinetics` says how fast. The {index}`rate <reaction rate>` of A → B is $r=-d[\mathrm A]/dt=d[\mathrm B]/dt$. For an {index}`elementary step`, one that happens as written, the law of mass action gives

$$r=k\prod_i[\mathrm X_i]^{\nu_i},$$ (eq-rate)

where the exponents are the stoichiometric coefficients of the reactants. Their sum is the {index}`order <reaction order>`. For a global reaction the exponents must be measured; they cannot be read from the balanced equation {ref}`[16] <ref-laidler>`. HM Fit integrates elementary steps. A measured rate law with fractional or negative exponents, or a saturation law such as Michaelis–Menten, must be written as the elementary steps that produce it.

| Order | Rate | Unit of $k$ | Half-life |
|---|---|---|---|
| 1 | $k[\mathrm A]$ | s⁻¹ | $\ln2/k$ |
| 2 (A + A) | $k[\mathrm A]^2$ | M⁻¹ s⁻¹ | $1/(2k[\mathrm A]_0)$ for 2 A → products |
| 2 (A + B) | $k[\mathrm A][\mathrm B]$ | M⁻¹ s⁻¹ | $\ln2/(k[\mathrm B]_0)$ with a large excess of B |

In HM Fit, *r* is the rate of the *step*. For 2 A → B with $r=k[\mathrm A]^2$, A disappears at $2r$. Some books put the 2 inside $k$. State which one you use.

At equilibrium the two rates of a reversible step are equal, so $K=k_f/k_r$. [Part VIII](08-kinetics.md) develops the mechanisms.

## Conventions of HM Fit

| Convention | In HM Fit |
|---|---|
| Direction | constants are *formation* constants; K<sub>d</sub> is the inverse |
| Scale | log₁₀; natural logarithms are never shown |
| Unit | the inverse of the unit of the concentrations you load; the labels assume mol/L |
| Matrix | rows are species, columns are components, free components first |
| Names in reports | components `C1, C2…`; species `Sp1, Sp2…`; reactions `Rxn1…` |
| pKa numbering | pKa₁ is the first proton lost (the most acidic step). The core counts from the other end; the reports show both names |
| Kinetics | every step is elementary; constants in linear scale |

## To read more

Chemical equilibria and their constants: {ref}`[13] <ref-scholz>`, {ref}`[37] <ref-beck>`, {ref}`[36] <ref-yats>` for metal complexes, {ref}`[38] <ref-connors>` for binding in general. Titrations in supramolecular chemistry: {ref}`[10] <ref-thordarson>`.

## Exercises

The worked answers are in [Solutions](solutions.md#part-ii).

1. Write the matrix for H, G, HG, H₂G and HG₂. How many independent reactions are there?
2. log β₁₁ = 5.10 and log β₁₂ = 9.30, two identical sites. Is the second step cooperative?
3. In the example after equation {eq}`eq-quadratic`, what fraction of H is bound if K = 100 M⁻¹?
4. A paper gives K = 2.5 mM⁻¹ for a 1:1 complex. What is log K for HM Fit, with concentrations in M? And ΔG at 25 °C?
5. A solution with 1.0 mM of a 1:1 complex (total H = total G = 1.0 mM, K = 10⁴ M⁻¹) is diluted ten times. What fraction of H is bound before and after?
6. You want to fix log K₂ = 2.0 in a model with HG and HG₂ and refine K₁. Which *Model settings* do you choose, and why?
