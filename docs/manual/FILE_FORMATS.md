# Input and output

## Rules for every file

- Use a decimal point, never a decimal comma.
- Leave missing values empty. Do not write 0.
- Use the same unit for all the concentrations of a model. Its inverse is the unit of the constants.
- Column names are used as labels; give each one a different name.

## Spectroscopy (`.xlsx`)

Signals: one row per wavelength, one column per titration point. Concentrations: one row per point, **in the same order**, one column per component, total concentrations including dilution.

| nm | S1 | S2 | S3 |
|---|---|---|---|
| 300 | 0.412 | 0.405 | 0.391 |
| 305 | 0.455 | 0.449 | 0.437 |

| H | G |
|---|---|
| 2.0e-5 | 0 |
| 2.0e-5 | 1.0e-5 |
| 2.0e-5 | 2.0e-5 |

## NMR (`.xlsx`)

Shifts: one row per titration point, one column per signal, in ppm. Concentrations as above.

## Acid–base (`.csv`, `.txt`, `.xlsx`)

| Technique | Columns |
|---|---|
| Potentiometry | `volume_mL, pH` or `volume_mL, E_mV` |
| Spectra at measured pH | `pH`, one column per wavelength |
| NMR at measured pH | `pH`, one column per signal |

## Kinetics (`.xlsx`, `.csv`)

A time column and one column per channel. Initial concentrations, temperature and units are entered in the interface.

## The results workbook

*Save results* writes one `.xlsx` file. The sheets `Summary`, `Parameters`, `Statistics`, `Model`, `Uncertainty`, `Covariance`, `Correlation`, `Diagnostics`, `Optimization` and `Run_Info` are for reading. `Exp_*` hold the data as used. `HMFit_Project` holds everything needed to repeat the calculation; do not edit it. Its hashes detect accidental changes, they are not a signature.

Numbers are stored in full precision; only the display is rounded. In Spectroscopy, rebuild the calculated spectra with `A_solver`, not with the older `A` (see `docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md`).

Details: [XLSX_REPORT_FORMAT.md](../XLSX_REPORT_FORMAT.md), [PROJECT_REPRODUCIBILITY.md](../PROJECT_REPRODUCIBILITY.md).

## Older files

Projects and workbooks with an `HMFit_Project` sheet open with the settings they were saved with. Older results workbooks without it can be read as tables but not reopened; HM Fit lists what is missing. Old spectroscopy projects that do not name the estimator open with the soft penalty used at that time, and show it.
