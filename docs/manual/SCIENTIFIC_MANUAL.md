# Scientific and mathematical manual

The equations below are the ones the code uses. Each section names the source file.

## 1. Chemical equilibrium

**Model.** Components $i=1\dots n$ with total concentrations $T_i$; species $j$ with integer stoichiometry $M_{ij}$ and cumulative formation constant $\beta_j$ (1 for free components). With $u_i=\ln[\text{free}]_i$:

$$c_j=\beta_j\exp\Big(\sum_i M_{ij}u_i\Big),\qquad \sum_j M_{ij}c_j=T_i .$$

The potential $F(u)=\sum_j c_j-\sum_i T_iu_i$ is strictly convex when $M$ has full row rank, and its gradient is the mass-balance error. The positive solution is therefore unique.

**Solution.** Newton steps on $u$ with a trust region and a line search on $F$ (Newton–Raphson), or with Marquardt damping (Levenberg–Marquardt). Convergence is judged for each component on its own scale:

$$|T_i-\textstyle\sum_jM_{ij}c_j|\le\text{rtol}\cdot\max\big(|T_i|,\textstyle\sum_j|M_{ij}|c_j\big),\qquad \text{rtol}=10^{-10}.$$

A component with zero total and the species that need it are exactly zero. A point that does not converge is an error, never a value.

**Parameterization.** The refined values are log₁₀ constants.

| Setting | Refined | Relation |
|---|---|---|
| Free | $\log\beta_j$ | — |
| Step by step | $\log K_j$ | $\log\beta_j=\sum_{k\le j}\log K_k$ |
| Non-cooperative (1:N or N:1, two components) | $\log K_1$ | $K_j=K_1\,\dfrac{N-j+1}{jN}$ |

*Source:* `hmfit_core/solvers/speciation_core.py`, `nr_conc.py`, `lm_conc.py`, `utils/noncoop_utils.py`. Study: `docs/SPECIATION_NUMERICAL_METHODS.md`.

## 2. Observation models

**Spectroscopy.** For point $k$ and channel $w$, over the species that respond:

$$Y_{kw}=\sum_j c_{kj}\,\varepsilon_{jw}+e_{kw}.$$

Path length is not separated: with a cell of 1 cm, $\varepsilon$ is the molar absorptivity.

**NMR, fast exchange.** Signal $s$ belongs to component $p$. With $\nu_{pj}$ the number of units of $p$ in species $j$:

$$\delta_{ks}=\sum_j\frac{\nu_{pj}\,c_{kj}}{T_{kp}}\,\delta_{js}.$$

**Acid–base at measured pH.** The fraction of component $c$ with $n$ protons is

$$\alpha_{cn}=\frac{\beta_{cn}10^{-n\,\mathrm{pH}}}{\sum_m\beta_{cm}10^{-m\,\mathrm{pH}}} .$$

For spectra, $A_{jw}=\ell_j\sum_cC_{cj}\sum_n\alpha_{cn}(\mathrm{pH}_j)\,\varepsilon_{cnw}$, with the totals $C_{cj}$ and the path length $\ell_j$ of each sample. For NMR the totals cancel. When volumes are given, $C=(C_0V_0+C_tV)/(V_0+V)$.

*Source:* `processors/spectroscopy_processor.py`, `processors/nmr_processor.py`, `nmr_assignment.py`, `acid_base_multicomponent.py`, `acid_base_samples.py`.

## 3. Acid–base conventions and potentiometry

Constants are cumulative protonation constants, $\mathrm L+n\mathrm H^+\rightleftharpoons\mathrm H_n\mathrm L$, and

$$\mathrm pK_{a,n}=\log\beta_n-\log\beta_{n-1}\quad\text{for}\quad \mathrm H_n\mathrm L\rightleftharpoons \mathrm H_{n-1}\mathrm L+\mathrm H^+ .$$

**pKa1 is the most basic site.** No activity coefficients are applied. With pH from a calibrated electrode and concentrations for the other species, these are mixed constants.

In a titration, the pH at each volume is the root of the charge balance

$$[\mathrm H^+]-\frac{K_w}{[\mathrm H^+]}+Q+\sum_cC_c\big(z_c+\bar n_c(\mathrm{pH})\big)=0,$$

with $Q$ the net charge of the strong ions, $z_c$ the charge of the fully deprotonated species and $\bar n_c$ the mean number of protons bound. The totals and $Q$ include dilution. The left side decreases strictly with pH, so the root is unique. The electrode follows $E=E_0+S\,\mathrm{pH}$.

*Source:* `acid_base.py`, `potentiometry.py`, `potentiometry_sensitivities.py`.

## 4. Kinetics

Each step has the rate $r=k\prod_i[\mathrm X_i]^{\nu_i}$ over its reactants, and

$$\frac{d\mathbf c}{dt}=N\,\mathbf r(\mathbf c,\mathbf k),\qquad \mathbf c(t_0)\ \text{given}.$$

It is integrated with a BDF method (relative tolerance 10⁻⁸, absolute 10⁻¹²). The signal of channel $w$ is $D(t,w)=\sum_{i\in O_w}c_i(t)\,a_{iw}$, where $O_w$ are the species declared as observed. The others are silent: they react, contribute exactly zero, and add no parameter. No intercept is added. A coefficient may be known, or a ratio between coefficients may be imposed.

Arrhenius, $k=A\,e^{-E_a/RT}$, and Eyring, $k=\frac{k_BT}{h}e^{\Delta S^\ddagger/R}e^{-\Delta H^\ddagger/RT}$, relations can be declared in the mechanism.

*Source:* `hmfit/kinetics/model/`, `simulate/`, `observation/`.

## 5. Estimation

**Linear responses are eliminated** (variable projection). For given constants $\theta$, the responses that minimize the weighted squares are $\hat B(\theta)=C(\theta)^+Y$, and the constants minimize

$$S(\theta)=\sum_{kw}\Big[\omega_{kw}\big(Y-C(\theta)\hat B(\theta)\big)_{kw}\Big]^2,$$

where $\omega$ multiplies the residual, that is, $\omega=1/\sigma$ for a known standard deviation.

**Estimator of the responses.** Ordinary or weighted least squares without constraints is the default. The alternatives in Spectroscopy (soft penalty on negative values, soft bound, NNLS, smoothing) define other objectives and give other constants.

**Weights.**

| Module | $\omega$ |
|---|---|
| Spectroscopy | none; per channel, proportional to its standard deviation or to its maximum along the titration |
| NMR | unit; or $\omega_s=1/\max(\hat\sigma_s,10^{-4})$ with $\hat\sigma_s$ the RMS residual of signal $s$, updated in at most 5 cycles |
| Potentiometry | unit |
| Kinetics | per point or per element, given with the data |

**Optimizer.** A trust-region reflective method (`scipy.optimize.least_squares`) with bounds. The Jacobian is analytic where it has been implemented: equilibrium by implicit differentiation of the mass balances, titrations by implicit differentiation of the charge balance, kinetics by forward sensitivities. Elsewhere finite differences are used, and Diagnostics says which. For the projected residual, with $P^\perp=I-CC^+$ and unit weights,

$$\frac{\partial r}{\partial\theta_i}=-\Big[P^\perp\frac{\partial C}{\partial\theta_i}\hat B+(C^+)^\top\Big(\frac{\partial C}{\partial\theta_i}\Big)^\top r\Big].$$

NMR keeps Powell's method as its default; TRF can be selected.

**Several starts.** Among the valid runs, those within 10⁻⁹ relative of the lowest objective are equivalent, and the first of them is reported. The seeds are stored.

*Source:* `hmfit_core/optimization/`, `hmfit_core/derivatives/`, `hmfit/kinetics/fit/`. Studies: `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`, `docs/KINETIC_SENSITIVITIES.md`.

## 6. Statistics

$$s^2=\frac{S(\hat\theta)}{\nu},\qquad \nu=n_\text{obs}-p-n_\text{lin},\qquad \operatorname{Cov}(\hat\theta)=s^2(J^\top J)^{-1}.$$

$n_\text{lin}$ is the rank of the design of each channel, added over the channels: collinear concentration profiles are not counted twice. Intervals use Student's $t$ with $\nu$ degrees of freedom. For a constant in linear scale, $\mathrm{SE}(K)\approx\ln(10)\,K\,\mathrm{SE}(\log K)$.

**Rank.** Singular values above $\max(m,n)\,\epsilon\,s_\max$ count.

**Test of titration** (pKa at measured pH). The model with the component is compared with the model without its pH dependence by an $F$ test. The reference distribution is approximate, because the constant exists only under the alternative.

**Scan of a pKa.** The pKa moves over the pH range ± 3 while the responses are estimated again. With one pKa this is its likelihood profile. With several, the others are held, and the interval is narrower than the profile.

The criteria for not reporting an error are in [UNCERTAINTY.md](UNCERTAINTY.md).

*Source:* `hmfit_core/utils/errors.py`, `acid_base_errors.py`.
