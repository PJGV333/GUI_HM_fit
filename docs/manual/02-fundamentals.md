# Part II · Physicochemical fundamentals

## Chemical equilibrium and the law of mass action

{index}`Equilibrium <equilibrium>` is reached when the forward and the reverse reactions go at the same rate, so that no concentration changes any more. For

$$\mathrm{H}+\mathrm{G}\rightleftharpoons\mathrm{HG}$$

the {index}`law of mass action <mass action, law of>` states that, at a given temperature,

$$K=\frac{[\mathrm{HG}]}{[\mathrm H][\mathrm G]}$$ (eq-mass-action)

has always the same value, whatever amounts were mixed. A large $K$ means that the complex is favoured. The concentrations in the equation are those of the *free* species at equilibrium, not the amounts weighed.

### Activities, concentrations and standard states

The exact law uses {index}`activities <activity>`. The activity of a species is $a=\gamma\,c/c^\circ$, where $c^\circ=1$ mol/L is the {index}`standard state` and $\gamma$ the {index}`activity coefficient`. The *thermodynamic* constant is

$$K^\circ=\frac{a_{\mathrm{HG}}}{a_{\mathrm H}a_{\mathrm G}}=K\,c^\circ\,\frac{\gamma_{\mathrm{HG}}}{\gamma_{\mathrm H}\gamma_{\mathrm G}} .$$

If the ionic strength is kept constant with an inert salt, the coefficients hardly change during the titration. Then $K$ is a constant too: the {index}`conditional constant` of that medium. **HM Fit determines conditional constants.** It does not compute $\gamma$. Report the medium with the constant, and do not compare constants of different media as if they were the same quantity.

The free energy follows from $\Delta G^\circ=-RT\ln K^\circ$. At 25 °C one unit of log₁₀ K is 5.71 kJ/mol. An error of 0.05 in log₁₀ K is only 0.3 kJ/mol, but it is 12 % of $K$.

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

## Formation constants: stepwise and overall

The same equilibria can be written in two ways.

| | Reactions | Constants |
|---|---|---|
| {index}`Stepwise <constant; stepwise>` | H + G ⇌ HG; HG + G ⇌ HG₂ | $K_1$, $K_2$ in M⁻¹ |
| {index}`Overall <constant; overall>` (cumulative) | H + G ⇌ HG; H + 2 G ⇌ HG₂ | $\beta_{11}$ in M⁻¹, $\beta_{12}$ in M⁻² |

They are linked by multiplication:

$$\beta_{11}=K_1,\qquad \beta_{12}=\frac{[\mathrm{HG_2}]}{[\mathrm H][\mathrm G]^2}=K_1K_2,\qquad \log\beta_{12}=\log K_1+\log K_2 .$$ (eq-beta)

In general, with $M_{ij}$ the number of units of component $i$ in species $j$, the concentration of any species is

$$c_j=\beta_j\prod_i[\text{free}_i]^{M_{ij}} .$$ (eq-species)

HM Fit refines log₁₀ of the constants. With *Model settings: Free*, the default, they are log β. With *Step by step* they are log K.

### Worked conversions

**From K to β.** With $K_1=2.0\times10^4$ M⁻¹ and $K_2=5.0\times10^2$ M⁻¹:

- $\log K_1=4.301$ and $\log K_2=2.699$;
- $\beta_{12}=2.0\times10^4\times5.0\times10^2=1.0\times10^7$ M⁻², so $\log\beta_{12}=7.000=4.301+2.699$.

**From β to K.** Tutorial 4 gives $\log\beta_{11}=2.516$ and $\log\beta_{12}=4.541$. Then $\log K_2=4.541-2.516=2.025$ and $K_2=106$ M⁻¹. Reading 4.541 as a second binding constant would be wrong by a factor of 328.

**With two hosts.** For 2 H + G ⇌ H₂G, $\beta_{21}=[\mathrm{H_2G}]/([\mathrm H]^2[\mathrm G])$. If HG + H ⇌ H₂G has $K_{2}=300$ M⁻¹ and $K_{11}=2500$ M⁻¹, then $\beta_{21}=7.5\times10^5$ M⁻² and $\log\beta_{21}=5.875$.

**Dissociation constants.** $K_d=1/K$. A $K_d$ of 50 µM is $K=2.0\times10^4$ M⁻¹ and log K = 4.301.

### Is the second binding cooperative?

With two identical and independent sites, statistics alone make $K_2=K_1/4$: the first guest can choose between two sites, and the second complex can lose either of two guests. For $N$ identical sites,

$$K_j=K_1\,\frac{N-j+1}{jN} .$$ (eq-noncoop)

*Model settings: Non-cooperative* imposes this relation and refines one constant. $K_2>K_1/4$ means positive {index}`cooperativity`.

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

The models are not limited to hosts and guests. The components can be a metal and a ligand, a protein and a drug, or a dye that dimerizes. The matrix is the same.

## Mass and charge balances

The {index}`mass balance` of component $i$ says that its {index}`total concentration <concentration; total>` (also *analytical*) is the sum of its {index}`free concentration <concentration; free>` and of what is bound:

$$T_i=\sum_j M_{ij}\,c_j .$$ (eq-balance)

You know $T_i$ from the weights and volumes. The free concentrations are unknown; equations {eq}`eq-species` and {eq}`eq-balance` determine them. For a 1:1 complex the solution is a quadratic formula:

$$[\mathrm{HG}]=\tfrac12\Big(b-\sqrt{b^2-4H_tG_t}\Big),\qquad b=H_t+G_t+\tfrac1K .$$ (eq-quadratic)

*Example.* $H_t=1.0$ mM, $G_t=2.0$ mM, $K=10^4$ M⁻¹. Then $b=3.1$ mM and $[\mathrm{HG}]=\tfrac12(3.1-\sqrt{9.61-8})=0.916$ mM. So 91.6 % of H is bound, and $[\mathrm G]=1.084$ mM, not 2.0 mM. Using the total in place of the free concentration would give $K=5.4\times10^3$ M⁻¹: a wrong constant from good data.

With more species there is no formula, and the program solves the system numerically ([Part IX](09-numerics.md)).

The {index}`charge balance` says that a solution is neutral: the positive charges equal the negative ones. It is needed when the pH is unknown, as in a potentiometric titration ([Part VII](07-acid-base.md)).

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

In a titration the volume grows. If a solution of volume $V_0$ contains H at $C_0$, and a titrant contains G at $C_t$, then after adding $V$:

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

where the exponents are the stoichiometric coefficients of the reactants. Their sum is the {index}`order <reaction order>`. For a global reaction the exponents must be measured; they cannot be read from the balanced equation.

| Order | Rate | Unit of $k$ | Half-life |
|---|---|---|---|
| 1 | $k[\mathrm A]$ | s⁻¹ | $\ln2/k$ |
| 2 (A + A) | $k[\mathrm A]^2$ | M⁻¹ s⁻¹ | $1/(2k[\mathrm A]_0)$ for 2 A → products |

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

## Exercises

1. Write the matrix for H, G, HG, H₂G and HG₂. *(Rows: 1 0; 0 1; 1 1; 2 1; 1 2.)*
2. log β₁₁ = 5.10 and log β₁₂ = 9.30. Is the second step cooperative? *(log K₂ = 4.20; the statistical value is 5.10 − 0.60 = 4.50. It is negatively cooperative.)*
3. In the example after equation {eq}`eq-quadratic`, what fraction of H is bound if K = 100 M⁻¹? *(b = 13 mM; [HG] = 0.156 mM; 15.6 %.)*
