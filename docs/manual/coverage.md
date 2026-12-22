# Coverage of the manual

This table lets a maintainer see where each function is documented and checked. *Verified* means that the control was used in the real window while the manual was built, or that the number was compared with a stored run. *Verified without window* means that the same calculation was made with the calculation core, without the window. *Described* means that the text was checked against the code and the screen, without a worked example.

```{table} Functions, chapters, figures and examples
:name: tab-coverage-map

| Function | Module | Chapter | Figure | Example | State |
|---|---|---|---|---|---|
| Load XLSX, choose sheets and components | Spectroscopy, NMR | [III](03-data.md), [IV](04-interface.md) | {numref}`fig-spec-data`, {numref}`fig-nmr-data` | T01–T06 | Verified |
| Channel selection | Spectroscopy | [IV](04-interface.md) | {numref}`fig-spec-data` | exercise T01 | Verified without window |
| EFA | Spectroscopy | [V](05-spectroscopy.md) | {numref}`fig-efa` | T20 | Verified |
| Baseline, weights | Spectroscopy | [V](05-spectroscopy.md) | {numref}`fig-spec-data` | — | Described |
| ε solver: OLS, penalty, bound, NNLS | Spectroscopy | [V](05-spectroscopy.md) | {numref}`fig-f01` | T19 | Verified |
| Silent species | Spectroscopy | [V](05-spectroscopy.md) | {numref}`fig-matrix-editor` | T02 | Verified |
| Signal assignment | NMR | [VI](06-nmr.md) | {numref}`fig-wrong-parent` | T03–T06, T18 | Verified |
| Weights per signal (IRLS) | NMR | [VI](06-nmr.md), [IV](04-interface.md) | {numref}`fig-nmr-data` | — | Described |
| Matrix and its expanded editor | Spectroscopy, NMR | [II](02-fundamentals.md), [IV](04-interface.md) | {numref}`fig-model-matrix` | T01–T06, T24 | Verified |
| Equation editor | Spectroscopy, NMR | [IV](04-interface.md) | {numref}`fig-equation-editor` | T02 | Described |
| Model settings | Spectroscopy, NMR | [II](02-fundamentals.md), [IV](04-interface.md) | {numref}`fig-constants` | T17 | Verified |
| Optimizers and strategies | Spectroscopy, NMR | [IX](09-numerics.md) | {numref}`fig-optimization` | T06 | TRF verified, others described |
| Multi-start | all but Acid–base | [IX](09-numerics.md) | {numref}`fig-two-minima` | T06 | Verified in NMR |
| Bounds, fixed constants | all | [IV](04-interface.md) | {numref}`fig-optimization` | T06, T12, T17 | Verified |
| Suggest initial values | Spectroscopy, NMR | [IV](04-interface.md) | {numref}`fig-optimization` | — | Described |
| pKa from spectra at known pH | Acid–base | [VII](07-acid-base.md) | {numref}`fig-ab-known` | T07, T08 | Verified |
| pKa from shifts at known pH | Acid–base | [VII](07-acid-base.md) | {numref}`fig-ab-start` | `examples/` | Described |
| Potentiometry | Acid–base | [VII](07-acid-base.md) | {numref}`fig-titration` | T09 | Verified |
| Electrode calibration (E₀, slope) | Acid–base | [VII](07-acid-base.md) | — | — | Described |
| Sample concentrations and dilution | Acid–base | [VII](07-acid-base.md) | {numref}`fig-T22-dialog` | T22 | Verified |
| Several components | Acid–base, classic | [VII](07-acid-base.md) | {numref}`fig-ab-classic` | — | Described |
| Simulation with known pKa | Acid–base | [IV](04-interface.md) | {numref}`fig-ab-sim` | — | Verified |
| Import wizard | Kinetics | [IV](04-interface.md) | {numref}`fig-kin-wizard` | T10 | Verified |
| Mechanism: text, table, validation | Kinetics | [VIII](08-kinetics.md) | {numref}`fig-kin-main` | T10–T13 | Verified |
| Constants not determined, singular case | all | [XI](11-interpretation.md) | {numref}`fig-T21-result` | T21 | Verified in Kinetics |
| Observed and silent species | Kinetics | [VIII](08-kinetics.md) | {numref}`fig-s03` | T10, T12, T13, T21 | Verified |
| Known responses | Kinetics | [VIII](08-kinetics.md) | {numref}`fig-t12` | T12, T13 | Verified |
| Several runs together | Kinetics | [VIII](08-kinetics.md) | — | T13 | Verified |
| Arrhenius and Eyring laws | Kinetics | [VIII](08-kinetics.md) | — | — | Mentioned |
| Results, decimals, copy | all | [IV](04-interface.md) | {numref}`fig-results` | all | Verified |
| Diagnostics | all | [XI](11-interpretation.md) | {numref}`fig-diagnostics` | all | Verified |
| Analytical errors | all | [X](10-statistics.md) | {numref}`fig-errors` | all | Verified |
| Bootstrap, full refit | all | [X](10-statistics.md) | {numref}`fig-T14-result` | T14 | Verified in NMR |
| Plots and export | all | [IV](04-interface.md) | {numref}`fig-plots` | — | Described |
| Save results | all | [XII](12-reports.md) | {numref}`fig-xlsx-summary` | all | Verified |
| Reopen and repeat | all | [XII](12-reports.md) | {numref}`fig-T16-re` | T16 | Verified in NMR |
| Help menu and F1 | window | [IV](04-interface.md) | {numref}`fig-help-menu` | — | Verified |
```

The tests and the source files behind each row are in `docs/manual/traceability.yml`, which the automatic check of every change reads.
