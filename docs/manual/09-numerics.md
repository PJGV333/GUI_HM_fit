# Part IX · Mathematics and numerical methods

This part describes what the code does. Source files are named so that a reader can check. Each section starts from the idea and ends with the formula used.

## The two nested problems

Every fit of an equilibrium model solves one problem inside another.

```{figure} images/fig/flow_varpro.svg
:name: fig-flow-varpro
:alt: Flow diagram of a fit

A fit in HM Fit. The outer loop changes the constants. In each turn the concentrations are calculated, the responses are eliminated by linear least squares, and the Jacobian says where to go next.
```

## Solving the equilibria

For given constants and totals, the free concentrations satisfy the mass balances {eq}`eq-balance`, a {index}`nonlinear system <nonlinear equations>` of polynomials.

### Newton–Raphson

The {index}`Newton–Raphson method` replaces the function by its tangent and solves for zero: $x_{new}=x-f(x)/f'(x)$.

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

Steps that are too long are shortened by a {index}`trust region` and a line search on $F$. The option *Levenberg-Marquardt* adds damping to the diagonal instead ({index}`Levenberg–Marquardt method`). Both options share the same core and give the same concentrations.

The solution is accepted when, for every component,

$$\Big|T_i-\sum_jM_{ij}c_j\Big|\le10^{-10}\max\Big(|T_i|,\ \sum_j|M_{ij}|c_j\Big).$$

A component with total zero, as the guest in the first sample, is exactly zero, and so are its species.

*Source:* `hmfit_core/solvers/speciation_core.py`. *Study:* `docs/SPECIATION_NUMERICAL_METHODS.md`.

### Potentiometry

The unknown of each point is the pH. The charge balance {eq}`eq-charge` is strictly decreasing, so its root is bracketed and found with certainty. *Source:* `hmfit_core/potentiometry.py`.

### Kinetics

Equation {eq}`eq-ode` is integrated with a {index}`backward differentiation formula <BDF method>` (BDF), an implicit method for stiff systems, with relative tolerance 10⁻⁸ and absolute tolerance 10⁻¹². *Source:* `hmfit/kinetics/simulate/`.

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

It depends only on the constants $\theta$. With 2 constants and 300 wavelengths, a search in 2 dimensions replaces one in 902. Its derivative (Golub and Pereyra) is

$$\frac{\partial\mathbf r}{\partial\theta_i}=-\Big[\mathbf P^\perp\frac{\partial\mathbf C}{\partial\theta_i}\hat{\mathbf e}+(\mathbf C^+)^{\mathsf T}\Big(\frac{\partial\mathbf C}{\partial\theta_i}\Big)^{\mathsf T}\mathbf r\Big].$$ (eq-varpro)

*Source:* `hmfit_core/optimization/varpro.py`. *Study:* `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`.

## Derivatives

The {index}`Jacobian` $\mathbf J$ holds the change of each residual with each constant.

**{index}`Finite differences`** approximate it: $\partial r/\partial\theta\approx[r(\theta+h)-r(\theta)]/h$. They need one more calculation per constant, and $h$ is a compromise between truncation and rounding.

**{index}`Implicit differentiation`** is exact. The free concentrations satisfy $\mathbf g(\mathbf u,\theta)=\mathbf 0$ always, so the total derivative is zero:

$$\frac{\partial\mathbf g}{\partial\mathbf u}\frac{d\mathbf u}{d\theta}+\frac{\partial\mathbf g}{\partial\theta}=0 .$$

One linear system, with a matrix already available from Newton, gives $d\mathbf u/d\theta$. The pH in potentiometry is treated in the same way through the charge balance.

**{index}`Sensitivity equations`** serve kinetics. Differentiating {eq}`eq-ode` with respect to $k$ gives another system for $\mathbf S=\partial\mathbf c/\partial k$,

$$\frac{d\mathbf S}{dt}=\frac{\partial(\mathbf{Nr})}{\partial\mathbf c}\mathbf S+\frac{\partial(\mathbf{Nr})}{\partial k},$$

integrated together with the concentrations.

HM Fit uses exact derivatives where they are implemented, and finite differences elsewhere. *Diagnostics*, with *Technical details*, says which were used.

## The optimizer

### Trust-region reflective

The default is the {index}`trust-region reflective <trust-region reflective method>` method (TRF) of SciPy {ref}`[9] <ref-scipy>`. In each step it replaces the residual by its linear approximation and minimizes $\lVert\mathbf r+\mathbf J\mathbf p\rVert^2$ for steps $\mathbf p$ no longer than a radius. If the real decrease matches the prediction, the radius grows; if not, it shrinks. Bounds are respected by scaling and reflection. It ends when the gradient, the step or the decrease falls below its tolerance.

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

**Selection.** Among the valid runs HM Fit takes the lowest objective. Runs within a relative 10⁻⁹ of it are equivalent and the first is reported, so the result does not depend on the number of processors. The seeds are stored. If equivalent runs have different constants, *Diagnostics* says so.

**No method guarantees the global minimum.** Ten starts that agree are good evidence, not proof.

## Convergence

"Converged" means that no small step improves the fit appreciably. After each fit, HM Fit adds independent checks: the mass balances are recalculated, a Gauss–Newton step is tried to see whether it would still lower the sum of squares, and in some fits a short Nelder–Mead search starts from the end point. The reported constants are not changed by these checks.

## Bounds, constraints and regularization

- **Bounds** limit a constant. At the solution they should be inactive.
- **Constraints** on the responses (Part V) change the function that is minimized.
- **{index}`Regularization <regularization>`** adds a preference that does not come from the data. The result depends on its strength, which must be reported.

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
