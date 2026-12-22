# Part IX · Mathematics and numerical methods

This part describes what the code does. Source files are named so that a reader can check. Each section starts from the idea and ends with the formula used.

## The two nested problems

Every fit of an equilibrium model solves one problem inside another.

```{figure} images/fig/flow_varpro.svg
:name: fig-flow-varpro
:alt: Flow diagram of a fit

A fit in HM Fit. The outer loop changes the constants. In each turn the concentrations are calculated, the responses are eliminated by linear least squares, and the Jacobian says where to go next.
```

The notation is the same in the whole part. $\theta$: the refined constants, in log₁₀ units for equilibria. $\mathbf C(\theta)$: concentrations. $\mathbf E$: responses. $\mathbf r$: residuals, in the units of the signal. The objective is $S(\theta)=\lVert\mathbf W\circ\mathbf r\rVert^2$, with $\mathbf W=1$ unless you choose weights.

(hand-equilibrium)=
## A complete fit by hand: a 1:1 equilibrium

This example uses every idea of this part, and a calculator is enough. Invented data, not an experiment: $H_t=1.0$ mM in all samples, one proton of H.

| $G_t$ (mM) | 0 | 1.0 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|---|
| δ (ppm) | 7.00 | 7.39 | 7.58 | 7.77 | 7.87 |

**Step 1. Concentrations for a trial constant.** Try log K = 3.0, that is $K=1$ mM⁻¹. Equation {eq}`eq-quadratic` with $b=H_t+G_t+1/K$ gives the bound fraction $x=[\mathrm{HG}]/H_t$. For $G_t=2$: $b=4$ and $x=(4-\sqrt{16-8})/2=0.586$. All five: 0, 0.382, 0.586, 0.764, 0.877.

**Step 2. The linear unknowns.** $\delta=\delta_{\mathrm H}+(\delta_{\mathrm{HG}}-\delta_{\mathrm H})\,x$ is a straight line in $x$. Ordinary linear regression of δ on $x$ gives the intercept 7.003 and the slope 0.995 ppm. So $\delta_{\mathrm H}=7.003$ and $\delta_{\mathrm{HG}}=7.998$. No starting value was needed for them: this *is* the [variable projection](#variable-projection) below.

**Step 3. The residuals.** Measured minus calculated: −0.003, +0.007, −0.006, +0.007, −0.005. The sum of squares is $S=1.69\times10^{-4}$ ppm².

**Step 4. Other constants.** Repeat for 2.8 and 3.2:

| log K | $x$ at $G_t$ = 1, 2, 4, 8 mM | $\delta_{\mathrm H}$ | $\delta_{\mathrm{HG}}$ | $S$ (ppm²) |
|---|---|---|---|---|
| 2.8 | 0.305, 0.488, 0.677, 0.819 | 7.033 | 8.102 | 4.359×10⁻³ |
| 3.0 | 0.382, 0.586, 0.764, 0.877 | 7.003 | 7.998 | 0.169×10⁻³ |
| 3.2 | 0.461, 0.677, 0.834, 0.918 | 6.981 | 7.917 | 3.012×10⁻³ |

**Step 5. The minimum.** A parabola through the three points, with spacing $h=0.2$:

$$\log K=3.0-\frac h2\,\frac{S_+-S_-}{S_+-2S_0+S_-}=3.0-0.1\,\frac{3.012-4.359}{3.012-0.339+4.359}=3.019 .$$

**Step 6. The uncertainty.** Near the minimum $S\approx S_{min}+a(\log K-3.019)^2$, with $a=(S_+-2S_0+S_-)/(2h^2)=0.0879$ and $S_{min}=1.37\times10^{-4}$. There are 5 values and 3 unknowns, so $\nu=2$ and $s^2=S_{min}/2=6.9\times10^{-5}$. Then $\mathrm{SE}=\sqrt{s^2/a}=0.028$.

```{figure} images/fig/hand_fits.svg
:name: fig-hand
:alt: The two fits by hand

The two examples that can be followed by hand. Left: titration, with the lines for log K = 2.8, 3.0 and 3.2. Centre: the three sums of squares and the parabola. Right: the first-order kinetics of [the second example](#hand-kinetics).
```

HM Fit, with the same five points, gives 3.0165 ± 0.0286. The difference, 0.003, is the error of replacing the curve by a parabola. With only two degrees of freedom the 95 % interval is ±4.30 × SE = ±0.12.

*Limits of the method by hand:* one constant only. With two, three values each make nine calculations, and the valley may be curved. That is why the rest of this part exists.

## Solving the equilibria

For given constants and totals, the free concentrations satisfy the mass balances {eq}`eq-balance`, a {index}`nonlinear system <nonlinear equations>` of polynomials.

### Newton–Raphson

The {index}`Newton–Raphson method` replaces the function by its tangent and solves for zero: $x_{new}=x-f(x)/f'(x)$. With several unknowns, $f'$ becomes a matrix of derivatives and each step solves a {index}`linear system <linear system>`, $\mathbf J\,\Delta\mathbf x=-\mathbf f$.

*By hand.* Find [H] in $f=[\mathrm H]+\dfrac{K G_t[\mathrm H]}{1+K[\mathrm H]}-H_t$ with $H_t=1$, $G_t=2$ mM and $K=10$ mM⁻¹. Start at 0.1 mM: $f=0.1+1-1=0.1$ and $f'=1+KG_t/(1+K[\mathrm H])^2=6$, so the next value is $0.1-0.0167=0.0833$. There $f=-0.0076$ and $f'=6.95$; next, 0.08441. The exact answer is 0.08443 mM. The number of correct digits roughly doubles each time.

### Logarithms

Newton applied to concentrations can jump to negative values. HM Fit works with $u_i=\ln[\text{free}_i]$ ({index}`logarithmic transformation`):

$$c_j=\exp\Big(\ln\beta_j+\sum_iM_{ij}u_i\Big).$$

Concentrations are then always positive, and there is more. The function

$$F(\mathbf u)=\sum_jc_j-\sum_iT_iu_i,\qquad \frac{\partial F}{\partial u_i}=\sum_jM_{ij}c_j-T_i$$ (eq-potential)

has the mass-balance errors as its gradient, and its second derivatives $\mathbf M^{\mathsf T}\operatorname{diag}(\mathbf c)\,\mathbf M$ are positive definite. So $F$ is {index}`convex <convex function>`: a bowl with one minimum. **For given constants the chemical solution exists and is unique.**

```{figure} images/fig/newton.svg
:name: fig-newton
:alt: Convex potential and convergence of Newton's method

A 1:1 equilibrium ($H_t=1$, $G_t=2$ mM, $K=10^4$ M⁻¹), calculated. Left: the function $F$, with G already eliminated. Right: error of the mass balance in each iteration of a simple Newton method started far away.
```

```{figure} images/fig/flow_speciation.svg
:name: fig-flow-speciation
:alt: Flow diagram of the speciation

Solution of the equilibria of one sample. A sample that does not pass the final check stops the calculation with an error; it never returns approximate numbers.
```

*One Newton step with the matrix.* For H, G and HG in the logarithms, $\mathbf M^{\mathsf T}\operatorname{diag}(\mathbf c)\mathbf M$ is a 2×2 matrix that contains only concentrations:

$$\begin{pmatrix}[\mathrm H]+[\mathrm{HG}]&[\mathrm{HG}]\\ [\mathrm{HG}]&[\mathrm G]+[\mathrm{HG}]\end{pmatrix}\begin{pmatrix}\Delta u_{\mathrm H}\\ \Delta u_{\mathrm G}\end{pmatrix}=\begin{pmatrix}H_t-[\mathrm H]-[\mathrm{HG}]\\ G_t-[\mathrm G]-[\mathrm{HG}]\end{pmatrix}.$$

Take $H_t=1$, $G_t=2$, $K=1$ (mM), and start at [H] = 0.5, [G] = 1.5, so [HG] = 0.75. The matrix is $\begin{pmatrix}1.25&0.75\\0.75&2.25\end{pmatrix}$ and the right side $(-0.25,-0.25)$. The solution is $\Delta u=(-0.167,-0.056)$: multiply by $e^{\Delta u}$ to get [H] = 0.423, [G] = 1.419. The exact values are 0.4142 and 1.4142. After a second step the error is 10⁻⁴, and after a third 10⁻⁸.

**Safeguards.** Far from the solution a Newton step can be enormous. HM Fit limits the change of each $u_i$ to 2 units (a factor of 7.4 in concentration) with a {index}`trust region` that adapts. It then halves the step until the balances, or $F$, really improve. If that fails, it solves the balances one by one, in turn: each has a single unknown and one solution, and each solution lowers $F$. This last method is slow and always goes in the right direction. The option *Levenberg-Marquardt* adds damping to the diagonal instead ({index}`Levenberg–Marquardt method`). Both options share the same core and give the same concentrations.

The solution is accepted when, for every component,

$$\Big|T_i-\sum_jM_{ij}c_j\Big|\le10^{-10}\max\Big(|T_i|,\ \sum_j|M_{ij}|c_j\Big).$$

A component with total zero, as the guest in the first sample, is exactly zero, and so are its species.

*Source:* `hmfit_core/solvers/speciation_core.py`. *Study:* `docs/SPECIATION_NUMERICAL_METHODS.md`.

### Potentiometry

The unknown of each point is the pH. The charge balance {eq}`eq-charge` is strictly decreasing, so its root is bracketed and found with certainty. *Source:* `hmfit_core/potentiometry.py`.

### Kinetics

Equation {eq}`eq-ode` is integrated with a {index}`backward differentiation formula <BDF method>` (BDF), an implicit method for stiff systems, {ref}`[27] <ref-shampine>`, with relative tolerance 10⁻⁸ and absolute tolerance 10⁻¹².

*Why implicit.* Take $dc/dt=-kc$ with $k=1000$ s⁻¹ and a step $h=0.01$ s. The explicit formula $c_{n+1}=c_n(1-kh)$ multiplies by −9 in each step: 1, −9, 81… The implicit one, $c_{n+1}=c_n/(1+kh)$, multiplies by 1/11: it is not accurate for that step, but it stays {index}`stable <stability; numerical>` and decays, as the chemistry does. In a {index}`stiff <stiff equations>` mechanism the fast step would force an explicit method to use tiny steps during the whole reaction. BDF adapts the step and its order to the tolerance, and solves a linear system in each step. *Source:* `hmfit/kinetics/simulate/`.

## Linear least squares

With **C** known, equation {eq}`eq-ace` is linear in **E**. The best **E** minimizes $\lVert\mathbf Y-\mathbf{CE}\rVert^2$.

```{figure} images/fig/projection.svg
:name: fig-projection
:alt: Geometric picture of least squares
:width: 65%

{index}`Least squares <least squares; linear>` as a projection. The fitted signal is the point of the plane closest to the data, so the residual is perpendicular to the plane.
```

Perpendicular means $\mathbf C^{\mathsf T}(\mathbf Y-\mathbf{C\hat E})=0$, the {index}`normal equations`, whose formal solution is $\hat{\mathbf E}=(\mathbf C^{\mathsf T}\mathbf C)^{-1}\mathbf C^{\mathsf T}\mathbf Y=\mathbf C^+\mathbf Y$. $\mathbf C^+$ is the {index}`pseudoinverse`.

**A formula is not an algorithm.** Forming $\mathbf C^{\mathsf T}\mathbf C$ squares the {index}`condition number` and loses half the digits. The solvers used for the fit work on **C** through orthogonal factorizations:

- {index}`QR <QR factorization>`: $\mathbf C=\mathbf{QR}$, with $\mathbf Q$ orthonormal and $\mathbf R$ triangular;
- {index}`SVD <singular value decomposition>`: $\mathbf C=\mathbf U\operatorname{diag}(s)\mathbf V^{\mathsf T}$, which also shows the {index}`rank`.

*A small case of lost rank.* If [HG] = 0.5 [HG₂] in every sample, the columns $(1,2,3)^{\mathsf T}$ and $(2,4,6)^{\mathsf T}$ are proportional. The singular values are 8.37 and 0, the rank is 1, and infinitely many pairs of spectra fit equally well. HM Fit counts as non-zero the singular values above $\max(m,n)\,\epsilon\,s_{max}$, with $\epsilon=2.2\times10^{-16}$, and counts 1, not 2, when it calculates the degrees of freedom.

## Variable projection

Write the residual with the responses already eliminated ({index}`variable projection` {ref}`[8] <ref-golub>`):

$$\mathbf r(\theta)=\mathbf y-\mathbf C(\theta)\mathbf C(\theta)^+\mathbf y=\mathbf P^\perp\mathbf y .$$

It depends only on the constants $\theta$. With 2 constants and 300 wavelengths, a search in 2 dimensions replaces one in 902. The idea is that, at the best $\mathbf E$ for each $\theta$, the derivative with respect to $\mathbf E$ is already zero. The minimum found is the same as that of the search in all the variables {ref}`[28] <ref-golub2>`. In the example by hand, step 2 is the projection and steps 4 and 5 are the search in $\theta$. In chemistry the method was introduced for titrations followed by spectra {ref}`[29] <ref-gampp>` {ref}`[30] <ref-maeder90>`.

*Limits.* It needs the signal to be linear in the responses. With NNLS or the soft bound the solution is no longer a projection; the code then uses the derivative of the active set, or finite differences. When $\mathbf C$ has lost rank, $\mathbf C^+$ gives the smallest $\mathbf E$ among the infinitely many, and the individual spectra have no meaning.

The derivative (Golub and Pereyra) is

$$\frac{\partial\mathbf r}{\partial\theta_i}=-\Big[\mathbf P^\perp\frac{\partial\mathbf C}{\partial\theta_i}\hat{\mathbf e}+(\mathbf C^+)^{\mathsf T}\Big(\frac{\partial\mathbf C}{\partial\theta_i}\Big)^{\mathsf T}\mathbf r\Big].$$ (eq-varpro)

*Source:* `hmfit_core/optimization/varpro.py`. *Study:* `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`.

## Derivatives

The {index}`Jacobian` $\mathbf J$ holds the change of each residual with each constant.

**{index}`Finite differences`** approximate it: $\partial r/\partial\theta\approx[r(\theta+h)-r(\theta)]/h$. They need one more calculation per constant, and $h$ is a compromise between truncation and rounding. *Example:* $f=e^x$ at 0, true derivative 1. $h=10^{-1}$ gives 1.0517; $h=10^{-8}$ gives 0.99999999; $h=10^{-15}$ gives 1.11 in double precision, because the subtraction has lost nearly all the digits.

**{index}`Implicit differentiation`** is exact. The free concentrations satisfy $\mathbf g(\mathbf u,\theta)=\mathbf 0$ always, so the total derivative is zero:

$$\frac{\partial\mathbf g}{\partial\mathbf u}\frac{d\mathbf u}{d\theta}+\frac{\partial\mathbf g}{\partial\theta}=0 .$$

One linear system, with a matrix already available from Newton, gives $d\mathbf u/d\theta$. The pH in potentiometry is treated in the same way through the charge balance.

**{index}`Sensitivity equations`** serve kinetics. Differentiating {eq}`eq-ode` with respect to $k$ gives another system for $\mathbf S=\partial\mathbf c/\partial k$,

$$\frac{d\mathbf S}{dt}=\frac{\partial(\mathbf{Nr})}{\partial\mathbf c}\mathbf S+\frac{\partial(\mathbf{Nr})}{\partial k},$$

integrated together with the concentrations.

HM Fit uses exact derivatives where they are implemented, and finite differences elsewhere. *Diagnostics*, with *Technical details*, says which were used.

*By hand, for 1:1.* With $\ln K$ as the constant and the matrix of the Newton step, $d\mathbf u/d\ln K$ solves the same system with the right side $(-[\mathrm{HG}],-[\mathrm{HG}])$. For [H] = 0.414, [G] = 1.414, [HG] = 0.586 the solution is $(-0.500,-0.146)$. So $d\ln[\mathrm{HG}]/d\ln K=1-0.500-0.146=0.354$: raising K by 1 % raises [HG] by 0.35 %. Above 1 % would be impossible, and a value near 0 means that the constant is not felt by the data.

(hand-kinetics)=
## A complete fit by hand: first-order kinetics

Invented data. The signal is proportional to A, and nothing else is seen: $y=a\,e^{-kt}$.

| $t$ (min) | 0 | 1 | 2 | 4 | 6 |
|---|---|---|---|---|---|
| $y$ | 1.00 | 0.62 | 0.36 | 0.14 | 0.04 |

**The old way.** $\ln y=\ln a-kt$ is a straight line; its slope gives $k=0.531$ min⁻¹. The logarithm changes the weights: an error of 0.01 in the last point is an error of 0.25 in $\ln y$, and of 0.01 in the first. The worst point pulls the line. HM Fit fits the signal itself.

**One Gauss–Newton step** from $k=0.5$:

1. Model: $e^{-kt}$ = 1, 0.6065, 0.3679, 0.1353, 0.0498.
2. Linear unknown: $a=\sum y\,e^{-kt}/\sum e^{-2kt}=1.5294/1.5240=1.0036$.
3. Residuals $r=y-a\,e^{-kt}$: −0.0036, +0.0113, −0.0092, +0.0042, −0.0100; $S=3.418\times10^{-4}$.
4. Derivatives of the model. With $a$: $e^{-kt}$. With $k$: $-a\,t\,e^{-kt}$ = 0, −0.6087, −0.7384, −0.5433, −0.2998.
5. {index}`Normal equations`, $\mathbf J^{\mathsf T}\mathbf J\,\Delta=\mathbf J^{\mathsf T}\mathbf r$:

$$\begin{pmatrix}1.5240&-0.7293\\-0.7293&1.3007\end{pmatrix}\begin{pmatrix}\Delta a\\ \Delta k\end{pmatrix}=\begin{pmatrix}0\\6.10\times10^{-4}\end{pmatrix}\ \Rightarrow\ \Delta k=6.4\times10^{-4}.$$

6. New value: $k=0.5006$ min⁻¹, with $S=3.414\times10^{-4}$. The next step is −9×10⁻⁶: {index}`converged <convergence>`.

The zero on the right side is no accident: $a$ is already the best for this $k$.

**Uncertainty.** $\nu=5-2=3$ and $s^2=3.414\times10^{-4}/3=1.138\times10^{-4}$. The inverse of the matrix has the element $1.5231/(1.5231\times1.2975-0.7278^2)=1.053$ for $k$, so $\mathrm{SE}(k)=\sqrt{1.138\times10^{-4}\times1.053}=0.0109$.

HM Fit gives $k=0.50063\pm0.01095$ min⁻¹: the same. The half-life is $\ln2/0.5006=1.38$ min. The logarithmic line was 6 % too high.

## The optimizer

### Gauss–Newton, and why it needs brakes

The step above is the {index}`Gauss–Newton method`. It treats the residuals as linear in the constants and ignores their curvature. Near the solution it is excellent. Far away the step can make the fit worse. Two brakes are usual:

- **damping** {ref}`[31] <ref-marquardt>`: solve $(\mathbf J^{\mathsf T}\mathbf J+\lambda\mathbf D)\Delta=\mathbf J^{\mathsf T}\mathbf r$. A large λ gives a short step downhill, a small one the Gauss–Newton step;
- **trust region**: the best step inside a radius in which the linear model is believed.

They are two forms of the same idea. HM Fit uses the second for the constants.

### Trust-region reflective

The default is the {index}`trust-region reflective <trust-region reflective method>` method (TRF) {ref}`[32] <ref-branch>` as programmed in SciPy {ref}`[9] <ref-scipy>`, on top of NumPy {ref}`[12] <ref-numpy>`. In each step it replaces the residual by its linear approximation and minimizes $\lVert\mathbf r+\mathbf J\mathbf p\rVert^2$ for steps $\mathbf p$ no longer than a radius. If the real decrease matches the prediction, the radius grows; if not, it shrinks. Bounds are respected by scaling and reflection. It ends when one of three quantities falls below its tolerance:

| Criterion | What is small | Equilibria | Acid–base | Message |
|---|---|---|---|---|
| `ftol` | relative decrease of the sum of squares | 10⁻¹² | 10⁻¹⁰ | *ftol* termination condition |
| `xtol` | relative change of the constants | 10⁻¹² | 10⁻¹⁰ | *xtol* … |
| `gtol` | gradient, scaled with the distance to the bounds | 10⁻¹⁰ | 10⁻¹⁰ | *gtol* … |

Any of them is a normal end. Reaching the maximum number of evaluations is not.

### All the options

| Option | Type | Uses derivatives | Comment |
|---|---|---|---|
| `trf` | local, least squares | yes | default in the interface |
| `powell` | local | no | slower; the default of old projects that name no optimizer |
| `nelder-mead` | local | no | robust near a minimum, slow with more than 3 constants |
| `l-bfgs-b`, `tnc`, `trust-constr`, `cobyla` | local | some | general purpose; kept for comparison |
| `differential_evolution`, `dual_annealing` | global search | no | hundreds of evaluations; need sensible bounds |
| `global_local` | global, then local | — | the two stages together |

Kinetics uses TRF only. *Guide:* `docs/OPTIMIZER_SELECTION_GUIDE.md`.

### Local and global minima

A local method goes downhill from the start. If the surface has two valleys, the start decides.

```{figure} images/fig/two_minima.svg
:name: fig-two-minima
:alt: Sum of squares of a competition model with two minima

Sum of squares of tutorial 6 (competition; simulated data with log K = 4.20 and 3.00, star). Left: a narrow curved valley. Right: the best sum of squares for each value of log K(HX). From the start at (3.5, 2.5) the fit ends at the square. Ten starts find the circle, which is better.
```

The optimizer *converged* both times. No local test can see the difference: the gradient is zero in both. That is what {index}`multi-start` is for.

**One constant is a special case**, because a line can be looked at from end to end. When only one constant is free (*NMR* and *Spectroscopy*), HM Fit calculates the objective every 0.1 log units between your bounds, or up to 6 units at each side if the bounds are wider, and refines each dip it finds. It costs a fraction of a second and uses no random numbers. The result of *Local refinement* is **not** changed. If another minimum is better, *Results* says so and gives its value; the decision is yours. {ref}`Tutorial 17 <tutorial-17>` shows a case. A dip narrower than the step can escape, and nothing outside the interval is seen: *none found* does not mean *there is none*.

**Selection.** Among the valid runs HM Fit takes the lowest objective. Runs within a relative 10⁻⁹ of it are equivalent and the first is reported, so the result does not depend on the number of processors. The seeds are stored. If equivalent runs have different constants, *Diagnostics* says so.

**No method guarantees the global minimum.** Ten starts that agree are good evidence, not proof.

## Convergence

"Converged" means that no small step improves the fit appreciably. After each fit, HM Fit adds independent checks: the mass balances are recalculated, a Gauss–Newton step is tried to see whether it would still lower the sum of squares, and in some fits a short Nelder–Mead search starts from the end point. The reported constants are not changed by these checks.

## Bounds, constraints and regularization

- **Bounds** limit a constant. At the solution they should be inactive. If one is active, the gradient there is not zero, and the covariance formula does not apply to that constant.
- **Constraints** on the responses (Part V) change the function that is minimized. NNLS {ref}`[33] <ref-lawson>` finds, for each wavelength, which responses must be zero, and solves ordinary least squares for the others.
- **{index}`Penalties <penalty>`** make a violation expensive instead of forbidden. Between the two there is only the size of μ.
- **{index}`Regularization <regularization>`** adds a preference that does not come from the data. The result depends on its strength, which must be reported.

*A penalty by hand.* One species, one wavelength, three samples: $c$ = 1, 2, 3; $y$ = −0.1, −0.3, −0.2. Unconstrained: $\varepsilon=\sum cy/\sum c^2=-1.3/14=-0.093$. With the penalty, $\varepsilon=-1.3/(14+\mu)$: μ = 1 gives −0.087, μ = 100 gives −0.011. With NNLS, 0. The sum of squares goes from 0.0193 to 0.140 with NNLS. The comparison that matters is always μ against $\sum c^2$. With $c$ in M and near 10⁻⁵, $\sum c^2$ is near 10⁻⁹, and μ = 0.01 is ten million times larger.

## Stability and conditioning

An algorithm is {index}`stable <stability; numerical>` if rounding errors do not grow. A *problem* is {index}`ill-conditioned <conditioning>` if small changes of the data move the answer a lot, whatever the algorithm. HM Fit can choose stable algorithms. It cannot repair the conditioning; only a better experiment can.

*Example.* $\begin{pmatrix}1&1\\1&1.001\end{pmatrix}\mathbf x=\begin{pmatrix}2\\2.001\end{pmatrix}$ has the solution (1, 1). Change 2.001 to 2.002 and it becomes (0, 2). The {index}`condition number` is about 4000. Two complexes with nearly proportional concentrations give exactly this kind of matrix.

## Parallel calculation

Multi-start and the bootstrap can use several processes. Each run has its own seed, so the numbers do not depend on how many processes there are nor on which one ends first.

## Particularities of each module

| | Spectroscopy | NMR | Acid–base | Kinetics |
|---|---|---|---|---|
| Inner problem | mass balances | mass balances | fractions, or charge balance | differential equations |
| Refined scale | log₁₀ K or β | log₁₀ K or β | log β, shown as pK<sub>a</sub> | k, or its logarithm |
| Linear unknowns | absorptivities | limiting shifts | responses, except in potentiometry | response factors |
| Weights | per wavelength, optional | per signal, optional | none in potentiometry | per point, with the data |
| Constraints | penalty, bound, NNLS, smoothing | — | — | NNLS |

## Precision to expect

The equilibrium concentrations are correct to about 10 digits, and the constants at the minimum to 6 or more. These digits are numerical. The chemical uncertainty is in the third or fourth digit, and it is the subject of the next part.

## To read more

The book {ref}`[35] <ref-maederbook>` develops equilibria, kinetics and fitting with short programs, in the same order as this part. {ref}`[33] <ref-lawson>` is the reference for least squares.

## Exercises

The worked answers are in [Solutions](solutions.md#part-ix).

1. In the first example by hand, calculate $x$ for $G_t=4$ mM and log K = 3.2.
2. Do one Newton step for $f=x^2-2$ from $x=1.5$. How many digits are right?
3. Two species have the concentrations (1, 2, 4) and (3, 6, 12). How many spectra can be determined?
4. A fit with NNLS uses $c$ of about 10⁻³ M in 20 samples. Is μ = 0.01 soft for *Soft penalty*?
