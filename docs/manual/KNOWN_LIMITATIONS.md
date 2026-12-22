# Known limitations

## Chemistry

- **Ideal solutions.** Activity coefficients are not computed. Constants are concentration or mixed constants at the ionic strength of the experiment. Do not compare titrations at different ionic strength as if they were one.
- **Constant temperature** in each data set. Temperature-dependent rate laws exist, but have less testing than the rest.
- **NMR shifts** need fast exchange. Intermediate exchange is not modelled.
- **Acid–base:** one component is refined at a time. Complexes between two titratable components (a metal and a ligand, for example) cannot be modelled with pH as the unknown. Carbon dioxide uptake is not corrected. The electrode is ideal.
- **Kinetics:** mass action only; closed, well-mixed systems. Initial concentrations are not refined. No baseline.
- **Limiting shifts and molar responses** cannot be fixed to known values in the equilibrium modules.

## Numerical and statistical

- Potentiometric points are not weighted by the slope of the curve. Near an equivalence point an error in volume has a large effect on the pH, and programs that weight by it give other constants. In 8 titrations of germanic acid the difference was 0.01 to 0.12 pKa units.
- Standard errors are linearized and assume independent errors. Correlated residuals make them optimistic.
- pH values are taken as exact when pH is measured.
- Stiff mechanisms, with a very fast step, can take more than a minute per fit.
- No optimizer guarantees the global minimum.

## Validation

- Dilution at measured pH has been checked with synthetic data only.
- Comparisons with published constants depend on conditions and data treatment that are not always documented. See [VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md).
- The interface is tested automatically without a screen on Linux. Manual testing on Windows is limited, and macOS is not tested.

## Results from version 0.2.0

That version has known defects, mostly in the reported uncertainties. Read [KNOWN_ISSUES_v0.2.0.md](../KNOWN_ISSUES_v0.2.0.md) (draft, in Spanish) before using its errors.
