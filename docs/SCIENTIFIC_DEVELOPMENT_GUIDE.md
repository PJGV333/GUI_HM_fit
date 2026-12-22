# Scientific development guide

## Principle: explicit decisions

> Any automatic decision that may affect chemical interpretation, fitted parameters,
> uncertainty estimates or reproducibility must be explicit, verifiable and recorded.

*Explicit*: the researcher makes the decision, or sees it being made (a visible default, a
logged message), never a silent fallback. *Verifiable*: the decision can be checked against
the data and the model on screen and in the report. *Recorded*: the run configuration, the
result record (Diagnostics), the XLSX report and the embedded project keep it, so that a
replay of the project makes the same decision.

### Two kinds of fallback

| Mathematically equivalent (allowed, recorded when relevant) | Model-changing (not allowed silently) |
|---|---|
| Finite differences when an analytic Jacobian is not available (same objective; the source is reported) | Spreading a signal over every species or component when its parent was not chosen |
| A parallel run falling back to sequential (same starts, same seeds, same selection rule) | Replacing invalid or missing seeds with unseeded starts |
| QR row reduction of an over-determined linear problem (same residual norm) | Reading `1.5` as `1`, a blank cell as `0`, or text as a default |
| Grouping channels that share one least-squares design | Using component 0 when the component is not named |
| Minimum-norm least squares on a rank-deficient design (pKa unaffected; the rank is reported) | Adding a baseline, a normalisation or a non-negativity constraint that was not asked for |

A model-changing fallback is replaced by an error that names what is missing (signal,
species, cell, seed) and, in the interface, by a highlighted control that blocks the run.

### Examples in HM Fit

- **Assignments.** NMR signals (NMR module, and acid-base at known pH with several
  components) have an explicit parent component ("Select component…" until chosen; automatic,
  logged and recorded only when a single component is eligible). Kinetic NMR integrals follow
  the species chosen for each integral (one, several with independent coefficients, or a known
  ratio with one scale factor); unassigned integrals block the fit. Every other kinetic signal
  records its observed and silent species (see *observed and silent species* below).
- **Data conversions.** Stoichiometric coefficients, h_count and charges of the acid-base
  model are exact integers: `1`, `1.0`, `-2.0` are accepted; fractions, NaN, inf, text and
  blank matrix cells are errors located by species, component and value.
- **Constraints.** Coefficients excluded by an assignment are exactly 0 in the projection,
  the Jacobian, the parameter count and the degrees of freedom; a known ratio is held exactly.
- **Model selection.** The fitted acid-base component is the analyte named in the model; the
  other components keep their model constants and are reported as held. UV-Vis absorbing
  species are the observable species of the model (Beer–Lambert over all components).
- **Random seeds.** Multi-start (NMR, Spectroscopy, Kinetics): explicit seeds are used exactly or
  rejected; missing seeds are generated before dispatch and stored with the run; the best run
  is the lowest run index among those equivalent to the minimum objective, independent of the
  number of workers.
- **Numerical fallbacks.** Analytic → finite-difference Jacobians, parallel → sequential
  multi-start: equivalent, and the source is reported in Diagnostics.

### Where decisions are recorded

| Decision | Configuration | Result / Diagnostics | XLSX |
|---|---|---|---|
| NMR signal parents | `signal_parents`, `signal_data` | `signal_assignment` | Model › Signals (C/Sp ids) |
| Acid-base known-pH components | `component_name`, `signal_components`, `signal_component_source`, `absorbing_species` | `known_ph_layout` (fitted/held components, design rank) | Diagnostics › Known-pH components |
| Known-pH sample concentrations | `sample_concentrations` | `export_data.sample_concentrations` (mode, totals of each sample) | Diagnostics › Sample concentrations; HMFit_Project |
| Kinetic observed / silent species | dataset `observation_mode`, `observed_species`, `signal_assignment` | `signal_assignments` (mode, observed and silent species, Sp ids, signals) | Model › Species; Diagnostics › Observed species |
| Kinetic NMR integral species | dataset `signal_assignment` | `signal_assignments` (Sp ids, mode, ratios, coefficients refined) | Diagnostics › NMR integral species |
| Multi-start seeds | `multi_start_runs`, `multi_start_seeds`, `multi_start_seed_source` | `multistart` (requested, used, source, strategy, selection) | Diagnostics › Multi-start seeds; HMFit_Project |

Results saved before these changes remain viewable as stored; a configuration whose
decisions are now ambiguous (an NMR signal without a parent, an integral without species)
opens with those decisions pending and the run is blocked until they are made.

## Model integers and names (acid–base)

- `h_count` has three states, all recorded per species (`h_count_source`):
  - *explicit*: the value given, 0 included. If the matrix carries a proton row that disagrees, the model is rejected and the error names the species.
  - *matrix*: no value given; the proton row of a given stoichiometric matrix provides it. This is the free custom matrix mode, which used to send 0 for every species.
  - *not applicable*: the model has no proton component.

  With a proton component and neither a value nor a proton row, `h_count` is unknown. That is an error, never 0.
- Custom species names are kept through normalisation and export/import. Previously a missing `species_names` key replaced them with names derived from the component. The default names of the classic editor follow the analyte (HB, H2B), as in the core.

## Kinetics: number of linear coefficients

The degrees of freedom are `n_obs − p_free − n_linear`. If `n_linear` cannot be determined (for example, non-finite concentrations at the solution), the residual variance, covariance and uncertainties are reported as unavailable with a note. The fit used to take `n_linear = 0`, which overstated dof and understated every uncertainty.

## Kinetics: observed and silent species

The signal model is D(t, λ) = Σ_i c_i(t) a_i(λ), without intercept. `observation_mode` of each run says which species enter the sum:

| Mode | Meaning | Linear coefficients |
|---|---|---|
| `all` | every dynamic species in every channel (default of spectra and spectral channels) | species × channels |
| `common` | the species of `observed_species` in every channel | observed × channels |
| `per_channel` | the entry of `signal_assignment` for each channel (always so for `nmr_integrals`; default of `scalar`, where every channel starts unassigned and blocks the fit) | one per species, one per known ratio, none for known coefficients |

A species left out is *silent*: it reacts and enters the mass balances, its contribution is exactly 0, and it is not in the projection, the Jacobian, the parameter count or the degrees of freedom. The count is the rank of the design of each block of channels (`n_linear_blocks`), so collinear concentration profiles are not counted twice. `known` coefficients are given in signal per concentration unit (1 when the signal is the concentration, 100/c0 for a percentage of the initial value). A baseline is not modelled and is recorded as `none`.

"All species" and "only the reactant" are different models, not two settings of one. For the S03 decay (parent compound only) they give k = 0.4568 1/d (RMS 2.829) and 0.4159 1/d (RMS 3.289): the smaller RMS of the first belongs to an amplitude for B that acts as a residual plateau.

## Kinetics: NMR observation models

| Technique | Model | Linear coefficients |
|---|---|---|
| `nmr_integrals` | I_s(t) = Σ_i a_si c_i(t) over the species assigned to integral s; a_si = 0 for the others; no baseline | one per assigned species, or one scale per integral with a known ratio |
| `nmr_full` (time × ppm) | D(t, ppm) = Σ_i c_i(t) A_i(ppm) over every species, as for UV-Vis spectra (slow exchange; each species has its own spectrum and any species may contribute at any point) | species × points (rank of C) |

A "parent component" per ppm point has no role in the full-spectrum model, and the fit never applied one. The import wizard therefore does not ask for it. A parent stored by an earlier version is kept as a label and reported in Diagnostics ("labels only, not used by the fit").

**Response factors.** They are estimated by (weighted) least squares, without sign constraints; NNLS applies only when the user selects it. A negative factor for an integral is not physical and is reported in Diagnostics (Warning) with the integral and species. It appears when the assignment omits a species that contributes, or attributes the integral to species whose concentrations are linear combinations of the true one. Example: the decay of A assigned to {B, C}, with A = A0 − B − C, gives negative factors in 10 of 10 replicates (`validation/results/kinetics_nmr_integral_modes.json`). A baseline offset, phasing or integration-window errors have the same effect.

**When a known ratio is a ratio of nuclei.** A ratio r_B : r_C imposed on one integral equals the ratio of contributing nuclei only when the following hold:
- quantitative acquisition (relaxation delay ≥ 5 T1 of the slowest nucleus, or T1-corrected), uniform excitation over the window, no saturation transfer or NOE differences between species;
- slow exchange on the NMR timescale, so each species keeps its own signal;
- the same integration window and baseline treatment for all contributing signals, with no overlap from species outside the assignment.

The fit does not assume any of these. It holds the ratio the user gives. Otherwise, use independent responses.

**Synthetic check** (A → B → C, k1 = 0.04, k2 = 0.01, noise 0.02, 40 replicates):

| Mode | n_linear | dof | coverage 95 % (k1, k2) | SD / median SE (k1) | analytic vs FD Jacobian |
|---|---|---|---|---|---|
| exclusive | 3 | 238 | 38/40 = 0.95 (0.83–0.99), 38/40 = 0.95 (0.83–0.99) | 2.5e-4 / 2.6e-4 | 4e-8 |
| shared, independent | 4 | 237 | 37/40 = 0.93 (0.80–0.98), 37/40 = 0.93 (0.80–0.98) | 2.5e-4 / 2.5e-4 | 9e-8 |
| shared, known ratio | 3 | 238 | 37/40 = 0.93 (0.80–0.98), 38/40 = 0.95 (0.83–0.99) | 1.9e-4 / 1.7e-4 | 8e-8 |

## Acid–base at known pH with several components: identifiability

The analysis distinguishes four properties.

**1. Linear identifiability (species responses).** The fractions of each component sum to 1 at every pH. When all species of two components absorb, or one component and a baseline, the constant vector is represented more than once. The design then has a structural rank deficiency of (number of such representations − 1) at every pH. The design is replaced by a basis of the same column space: one constant column, and the h = 0 column of each complete component removed (α_c0 = 1 − Σ_k α_ck). As a result:
- residuals, fitted values and pKa are identical;
- the reduced Jacobian is analytic;
- the individual responses that are not identifiable are reported as NaN, never as a minimum-norm guess;
- the differences within a component and the sum of the constant terms are identifiable.

**2. Numerical rank and conditioning.** Singular values of the column-scaled, weighted design (and of the reduced Jacobian) above max(m, n)·eps·s_max count toward the rank; this is the LAPACK and `numpy.matrix_rank` criterion. A condition number above eps^−1/2 ≈ 6.7e7 is reported as ill-conditioned: the normal matrix then has cond > 1/eps, and a covariance built from it keeps no correct digit.

**3. Nonlinear identifiability (pKa), one or several components.** The fitted value is always reported. Its uncertainty is not when one of these holds, and the category says which:

| Category | Meaning | Status |
|---|---|---|
| structural | rank-deficient reduced Jacobian: a combination of constants leaves the model unchanged | not identifiable |
| no_sensitivity | moving the constant across the whole pH range changes the weighted fitted values by less than √eps of the data | not identifiable |
| insufficient_evidence | the nested F test of the pH dependence of the component is not significant (p ≥ 0.05). H0 removes its columns and pKa; the reference distribution is approximate because the pKa exist only under H1. It says that these data do not show the titration, **not** that the constant is structurally non-identifiable | not located |
| open_interval | (SSE − SSE_min)/s² does not reach t²(0.975, dof) on one side within the pH range ± 3 | not located |
| wide_interval | t(0.975, dof)·SE exceeds the pH range of the data: a practical criterion | not located |
| outside_domain | the pKa lies outside the measured pH: note only, the uncertainty is kept | estimated |

The scan re-estimates the responses and holds the other pKa. With one pKa it is the likelihood profile; with several it is a **conditional scan**, narrower than the profile. An open side is then conclusive and a closed one is not proof. Pairs with |r| > 0.95 are noted.

**4. Counts.** n_linear is the rank of each channel's design, and dof = n_obs − p_free − n_linear.

Synthetic study (`validation/acid_base_multicomponent_identifiability.py`, results in `validation/results/acid_base_multicomponent_identifiability.json`). pH 2–11, 31 points; 4 UV channels or 3 NMR signals; fitted A (pKa 4.5), held B (8.0 separated, 4.8 close):

| Case | noise | reps | bias | SD | median SE | coverage 95 % | not located | rank/columns | n_linear / dof | J vs FD |
|---|---|---|---|---|---|---|---|---|---|---|
| UV separated, distinct spectra | 1e-3 | 60 | −2.9e-5 | 9.0e-4 | 9.5e-4 | 56/60 = 0.93 (0.84–0.98) | 0 | 3/4 | 12 / 111 | 2e-9 |
| UV separated, distinct spectra | 1e-2 | 60 | −3.0e-4 | 9.0e-3 | 9.5e-3 | 56/60 = 0.93 (0.84–0.98) | 0 | 3/4 | 12 / 111 | 2e-9 |
| UV separated, correlated spectra (r > 0.999) | 1e-3 | 60 | +1.9e-4 | 9.9e-4 | 9.5e-4 | 58/60 = 0.97 (0.88–1.00) | 0 | 3/4 | 12 / 111 | 2e-9 |
| UV close, distinct spectra | 1e-3 | 60 | −8.8e-4 | 4.8e-3 | 5.4e-3 | 59/60 = 0.98 (0.91–1.00) | 0 | 3/4 | 12 / 111 | 1e-8 |
| UV close, distinct spectra | 1e-2 | 60 | −7.7e-3 | 4.6e-2 | 5.3e-2 | 60/60 = 1.00 (0.94–1.00) | 0 | 3/4 | 12 / 111 | 1e-8 |
| UV close, correlated spectra | 1e-3 | 60 | +1.6e-4 | 5.2e-3 | 5.4e-3 | 59/60 = 0.98 (0.91–1.00) | 0 | 3/4 | 12 / 111 | 1e-8 |
| UV, A's species share one spectrum | 0 / 1e-3 | 1 / 30 | — | 2.8 | — | — | 1.00 | 3/4 | 12 / 111 | round-off |
| UV, A does not absorb | 1e-3 | 1 | — | — | — | — | 1.00 | 2/2 | 8 / 115 | 0 |
| UV, pKa of A = 13 (outside the data) | 1e-3 | 30 | +2.9 | 3.1 | — | — | 1.00 | 3/4 | 12 / 111 | 4e-5 |
| UV, constant concentrations | 1e-3 | 30 | −5.8e-5 | 8.4e-4 | 9.7e-4 | 29/30 = 0.97 (0.83–1.00) | 0 | 3/4 | 12 / 111 | 2e-9 |
| UV, common dilution 1 → 0.7, uncorrected | 1e-3 | 30 | −6.2e-2 | 9.3e-4 | 1.6e-2 | 0/30 = 0.00 (0.00–0.12) | 0 | 3/4 | 12 / 111 | 2e-9 |
| UV, B's concentration 0.5 → 1.5 (non-proportional) | 1e-3 | 30 | −9.0e-4 | 9.3e-4 | 3.5e-2 | 30/30 = 1.00 (0.88–1.00) | 0 | 3/4 | 12 / 111 | 1e-9 |
| NMR separated | 2e-3 | 30 | −1.2e-4 | 3.6e-3 | 3.4e-3 | 29/30 = 0.97 (0.83–1.00) | 0 | 4/4 | 6 / 86 | 5e-9 |
| NMR close | 2e-3 | 30 | −4.5e-4 | 4.0e-3 | 3.5e-3 | 28/30 = 0.93 (0.78–0.99) | 0 | 4/4 | 6 / 86 | 5e-9 |

Coverage is given as intervals that contain the true value over the replicates with a reported uncertainty, with the exact (Clopper–Pearson) 95 % binomial interval of that proportion. With 30, 40 or 60 replicates it is wide: these studies detect a gross failure (0/30 for the dilution) and are compatible with 0.95 elsewhere, but they cannot tell 0.93 from 0.97. The single-replicate rows give no coverage.

Notes on the study:
- **Known-pH model assumption.** With `sample_concentrations` absent the model assumes the same analytical concentration of each component in every sample. An undeclared dilution is then a model error, not an identifiability issue, and the uncertainty does not cover it (coverage 0 for dilution 1 → 0.7, bias −0.062). It shows as a lack of fit: residual lag-1 autocorrelation 0.79 and 0.82 against −0.07, and a reduced χ² 280 and 1270 times the noise variance. Declare the volumes or the concentrations (next section); do not divide the signals.
- **Close pKa and correlated spectra of the held component.** These do not prevent locating the fitted pKa, because only one component's constants are refined. The SE grows about 5× when the pKa are 0.3 units apart.
- **J vs FD.** The analytic reduced Jacobian agrees with central differences to 1e-8 relative in identifiable cases. In the flat cases both are at round-off (analytic 4e-16, FD 3e-10).

## Spectroscopy: the estimator of the absorptivities and its matrices

New calculations use unconstrained OLS/WLS (`eps_solver_mode = "unconstrained"`). Negative responses are kept: they are informative. A penalty, a bound or NNLS is always an explicit choice and is recorded with the result.

| Where the key is missing | What is used |
|---|---|
| `run_spectroscopy(config)`, batch or a script | unconstrained, with a notice in the progress messages |
| a project file opened in the interface | the soft penalty (μ from the file), because files without the key were written when that was the only behaviour; the selector shows it and it is saved explicitly from then on |
| the record of an earlier result (errors panel, refit) | the soft penalty, for the same reason: it describes a calculation already done |

To repeat an old project through the API, write `"eps_solver_mode": "soft_penalty"` and its `mu`.

| Exported matrix | What it is | Use |
|---|---|---|
| `A_solver` | responses of the chosen estimator at the final constants | **the final prediction**: `yfit = C · A_solverᵀ`, residuals, RMS, plots and XLSX |
| `A_analytic_unconstrained` | auxiliary OLS/WLS projection of the data on the same `C`, computed by the error analysis | comparison only; with a penalty or a bound it does not reproduce `yfit` |
| `A` | earlier name of `A_analytic_unconstrained`, kept for compatibility | do not use it to rebuild the prediction |

`A_solver` and `A` are channels × species. A 2 × 2 case cannot show a transposition; the check uses D04 (4 channels × 2 species). With the unconstrained estimator both matrices coincide. With a penalty they do not, and the constants differ too, because the objective is another one. Reference case F01: log K = 4.90590, RMS = 0.00877896 (unconstrained) and log K = 5.08032, RMS = 0.0234235 (soft penalty, μ = 0.01).

## Uncertainties that are not reported

Every module follows the same convention: the fitted value stays, the uncertainty is NaN (never 0 or a finite number that looks reliable) and the reason is written next to it.

| Status | When |
|---|---|
| not identifiable | rank-deficient Jacobian or no sensitivity |
| not located | identifiable in principle, not placed by these data. Constants refined as log10 (NMR, Spectroscopy, Kinetics): the linearized 95 % half-width exceeds 3 decades (`LOG10_HALF_WIDTH_LIMIT`), so not even the order of magnitude is known and the quadratic approximation does not hold. Known-pH acid–base: the table above |
| at a bound | the estimate is on a limit; a symmetric interval is not valid |
| insufficient dof | n_obs − p_free − n_linear ≤ 0 |

The 3-decade limit is a reporting convention. It only removes intervals such as ±651 decades that used to be shown as an ordinary standard error (a binding constant from data without binding). A finite uncertainty is still conditional on the model: it does not test the model, and convergence does not imply identifiability. Alternative minima are a separate question: see the multi-start section (equivalent runs that differ) and, in Kinetics, the exchange of consecutive rate constants.

## Acid–base at known pH: concentrations that change along the samples

`sample_concentrations` (`hmfit_core/acid_base_samples.py`) says how the totals of each sample are taken: `constant` (default), `corrected` (the file already holds corrected signals: totals are then refused, so nothing is corrected twice), `per_sample` (values given) or `volumes`, C = (C₀V₀ + CₜV)/(V₀ + V) with additive volumes, for each component.

**UV-Vis.** A_jw = l_j Σ_c C_cj Σ_k α_ck(pH_j) ε_ckw [+ baseline]. The factor l_j C_cj multiplies the design columns; the measured signal, its noise and its weights are not touched. The responses obtained are the molar ones.

**Structural rank.** A component whose species all absorb contributes its total column w_c whatever the pKa. With constant or proportional totals (a pure dilution) the total columns of two components are dependent: deficiency 1, as before. With independent totals they are not, and every response is determined. A baseline is dependent only on constant totals. The rank of the matrix of total columns (relative tolerance 1e-10) decides, it does not depend on the pKa, and the basis spans exactly the column space of the species design. A response is NaN only if its entry in the null space is not zero.

**NMR.** In fast exchange at known pH the total of the parent component cancels in the population-weighted shift, so totals are recorded and not applied. This assumes species mononuclear in the component, one parent component per signal, and constants that do not change with the dilution (ionic strength). No activity correction is made.

## Multi-start selection (NMR, Spectroscopy, Kinetics)

- **Valid runs.** Only runs that finished, with a finite objective and every parameter finite, can be selected.
- **Choice.** Three steps over all the runs (`select_run`): (1) the minimum objective of the valid runs; (2) the runs equivalent to it, i.e. within 1e-9 relative, or within 1e-12 of the RMS of the data when the objective is zero to round-off; (3) the lowest run index among them. Comparing each run with the best so far, as before, let a chain of small steps end above the minimum by more than the tolerance and depended on the order.
- **Consequences.** Completion order, number of workers and round-off (another platform, BLAS) do not change the chosen run. Equal parameters across platforms are expected to tolerance, not bit for bit.
- **Equivalent runs that differ.** If runs with the same objective have parameters more than 0.01 apart (refined scale), the data do not tell those solutions apart. Diagnostics says so; the reported one is the lowest index, not a better solution.
- **No valid run.**
  - Spectroscopy: an error. It previously continued from the unoptimised starting values.
  - NMR: the user's start is run again in the main process (same start, same optimizer: an equivalent fallback), recorded as `fallback` and accepted only if valid.
- **Start records.** A run with non-finite parameters is recorded as `invalid_result`, not `completed`.
- **Replay.** Generated seeds are stored with the run and in the project; replaying a saved configuration uses them exactly.

## The manual

The manual (`docs/manual/`) is the public statement of what the program computes. A change of a formula, a
default, a constant's definition, a diagnostic, a unit or a control is not finished until the manual says the same,
in English and in Spanish. `docs/manual/traceability.yml` tells which chapters, tutorials and tests belong to
each source file, and continuous integration reads it. The steps are in [CONTRIBUTING.md](../CONTRIBUTING.md#the-manual).

If the manual and the code disagree, find out which one is wrong. Never change an algorithm or a stored result to
make it agree with the text.
