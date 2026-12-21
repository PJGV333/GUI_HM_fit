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
  ratio with one scale factor); unassigned integrals block the fit.
- **Data conversions.** Stoichiometric coefficients, h_count and charges of the acid-base
  model are exact integers: `1`, `1.0`, `-2.0` are accepted; fractions, NaN, inf, text and
  blank matrix cells are errors located by species, component and value.
- **Constraints.** Coefficients excluded by an assignment are exactly 0 in the projection,
  the Jacobian, the parameter count and the degrees of freedom; a known ratio is held exactly.
- **Model selection.** The fitted acid-base component is the analyte named in the model; the
  other components keep their model constants and are reported as held. UV-Vis absorbing
  species are the observable species of the model (Beer–Lambert over all components).
- **Random seeds.** Multi-start (NMR, Spectroscopy): explicit seeds are used exactly or
  rejected; missing seeds are generated before dispatch and stored with the run; the best run
  is the lowest objective with ties to the lowest run index, independent of the number of
  workers.
- **Numerical fallbacks.** Analytic → finite-difference Jacobians, parallel → sequential
  multi-start: equivalent, and the source is reported in Diagnostics.

### Where decisions are recorded

| Decision | Configuration | Result / Diagnostics | XLSX |
|---|---|---|---|
| NMR signal parents | `signal_parents`, `signal_data` | `signal_assignment` | Model › Signals (C/Sp ids) |
| Acid-base known-pH components | `component_name`, `signal_components`, `signal_component_source`, `absorbing_species` | `known_ph_layout` (fitted/held components, design rank) | Diagnostics › Known-pH components |
| Kinetic NMR integral species | dataset `signal_assignment` | `signal_assignments` (Sp ids, mode, ratios, coefficients refined) | Diagnostics › NMR integral species |
| Multi-start seeds | `multi_start_runs`, `multi_start_seeds`, `multi_start_seed_source` | `multistart` (requested, used, source, strategy, selection) | Diagnostics › Multi-start seeds; HMFit_Project |

Results saved before these changes remain viewable as stored; a configuration whose
decisions are now ambiguous (an NMR signal without a parent, an integral without species)
opens with those decisions pending and the run is blocked until they are made.
