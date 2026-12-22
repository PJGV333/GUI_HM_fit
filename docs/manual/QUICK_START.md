# Quick start

The file `examples/acid_base/uvvis_diprotic_pKa1_4.20_pKa2_8.10.csv` holds synthetic absorption spectra of a diprotic acid at several pH values. The true pKa are 4.20 and 8.10.

1. Start the program with `python -m hmfit_gui_qt` and open **Acid–base · pKa & speciation**.
2. Press **Start with UV-Vis spectra**, import the file and check the role of each column: the sample, the pH and the wavelengths.
3. In **Equilibria**, set two protonation steps.
4. In **Parameters**, enter 9 and 5 as initial values.
5. Press **Process Data**.

You should get pKa1 ≈ 8.10 and pKa2 ≈ 4.20.

**pKa1 is the most basic site.** HM Fit numbers the constants by protonation: pKa1 = log β₁ belongs to HL ⇌ L + H⁺. For a diprotic acid H₂A, the first dissociation is therefore pKa2. Every table shows the equilibrium next to the number.

Before using a result, look at three things:

- **The residuals.** They should scatter around zero. A curve in them means that the model or the data treatment is wrong.
- **The status of each constant.** A constant marked *not located* or *not identifiable* has no error bar, because the data do not support one.
- **The warnings** in Diagnostics.

**Save results** writes a workbook with the report, the data and the settings. HM Fit can open that workbook later and repeat the calculation without the original files.

Next: [USER_MANUAL.md](USER_MANUAL.md) for the other modules, [INTERPRETING_RESULTS.md](INTERPRETING_RESULTS.md) before publishing a number.
