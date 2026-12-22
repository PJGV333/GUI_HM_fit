# Part III · Preparing your data

A wrong file is the most frequent cause of a wrong constant, and most mistakes leave a perfect-looking fit. Read this part before your first own data set.

## Rules for every file

- Use a decimal point, never a decimal comma.
- Put one header row at the top, with a different name in each column. No merged cells, no units in the number cells, no notes under the table.
- Leave a {index}`missing value <missing values>` **empty**. Do not write 0, `-` or `n.d.`. A zero is a measurement.
- Use mol/L for the concentrations of Spectroscopy, NMR and Acid–base. The unit of the constant is the inverse of what you enter.
- Keep the order of the samples the same in every sheet. HM Fit pairs them by position.
- Work on a copy. HM Fit never writes to your data file.

| Format | Where | Notes |
|---|---|---|
| `.xlsx` | all modules | one sheet per table |
| `.csv`, `.txt` | Acid–base, Kinetics | comma, semicolon, tab or space |
| `.json` | all | settings saved by HM Fit (*Export Config*, *Save project*) |
| results `.xlsx` | all | opened with *Import Config* or *Open project*, not as data |

## Layout by technique

```{figure} images/fig/layouts.svg
:name: fig-layouts
:alt: Correct and transposed spectroscopy sheets

Spectroscopy sheets. Left and centre: correct. Right: the transposed table, a common export format of spectrometers. Transpose it in the spreadsheet (*Paste special → Transpose*).
```

```{table} Orientation of the data in each module
:name: tab-layout

| Module | Rows | Columns | Concentrations |
|---|---|---|---|
| Spectroscopy | wavelengths (first column, nm) | samples | separate sheet: samples × components, totals in M |
| NMR | samples | signals, in ppm | separate sheet: samples × components, totals in M |
| Potentiometry | additions | volume; pH or E in mV | in the interface |
| Spectra at known pH | samples | pH; one column per wavelength | in the interface, only if they change |
| NMR at known pH | samples | pH; one column per signal | not needed for one compound |
| Kinetics | times | time; one column per signal | in the interface: values at the first time |
```

Note the difference: in Spectroscopy a sample is a *column* of the signal sheet; in NMR it is a *row*.

### Templates

Each template is editable and has the right layout. The numbers are invented; replace them.

| Technique | File |
|---|---|
| Spectroscopy | {download}`template_spectroscopy.xlsx <data/templates/template_spectroscopy.xlsx>` |
| NMR | {download}`template_nmr.xlsx <data/templates/template_nmr.xlsx>` |
| Potentiometry | {download}`template_potentiometry.csv <data/templates/template_potentiometry.csv>` |
| Spectra at known pH | {download}`template_ph_spectra.csv <data/templates/template_ph_spectra.csv>` |
| NMR at known pH | {download}`template_ph_nmr.csv <data/templates/template_ph_nmr.csv>` |
| Kinetics | {download}`template_kinetics.csv <data/templates/template_kinetics.csv>` |

## Calculating the total concentrations

Suppose 2.00 mL of host 1.00 mM, titrated with guest 20.0 mM in *pure solvent*. After 0.10 mL:

$$H_t=\frac{1.00\times2.00}{2.10}=0.952\ \text{mM},\qquad G_t=\frac{20.0\times0.10}{2.10}=0.952\ \text{mM}.$$

If the titrant also contains host 1.00 mM, $H_t$ stays at 1.00 mM. In a spreadsheet, with the volume in cell `A2` in mL, the two formulas are `=0.001*2/(2+A2)` and `=0.02*A2/(2+A2)`.

Give the *total* concentrations. HM Fit calculates the free ones.

## Replicates

- **Repeated readings of one sample** (three spectra of the same cell): average them. They inform about the instrument, not about the constant.
- **Repeated titrations**: fit each one separately and compare the constants. Their spread is the {index}`reproducibility`. In Kinetics, several runs can be fitted together with shared constants.
- Never paste two titrations one under the other to double the number of points. The errors of stock solutions are common to all the points of a titration, so the calculated error would be too small.

## Consequences of the usual mistakes

```{table} What a wrong file does to the result
:name: tab-mistakes

| Mistake | What you see | What happens to the constant |
|---|---|---|
| mM entered as M | normal fit, identical residuals | log K is 3 too low for 1:1; log β₁₂ is 6 too low ({numref}`fig-dilution`) |
| time in minutes, read as seconds | normal fit | k is 60 times too large |
| matrix transposed | an error, or absurd plots with as many "wavelengths" as samples | meaningless |
| dilution applied twice (totals already diluted, and volumes declared) | small systematic residuals | biased; the signals seem to fall too fast |
| totals not corrected for dilution | small systematic residuals | biased |
| signal assigned to the wrong component | often a *better* fit | wrong model; see [Part VI](06-nmr.md#assigning-the-signals) |
| stepwise constant read as overall | the fit is right, the reading is wrong | a factor of K₁ |
| K typed where log K is expected | the start is far away, the fit fails or stops at a bound | none, if it fails visibly |
| free concentrations entered as totals | good fit | too low; the error grows with the fraction bound |
| samples in a different order in the two sheets | scattered residuals | meaningless |
| 0 in place of a missing value | one enormous residual | strongly biased |
```

The first row deserves a comment. In a study made for this manual the data of tutorial 3 were fitted twice: with the concentrations in mol/L, log K = 2.467; with the same numbers in mmol/L, log K = −0.533. The two fits have the same RMS, 0.00515 ppm. **No statistic can detect a wrong unit.** Check the unit first when a constant differs from the literature by about 3 units of log K.

## A checklist before pressing *Process Data*

1. Does the first sample have the concentrations you prepared?
2. Are the totals in mol/L? A typical NMR host is `0.001`, not `1`.
3. Do both sheets have the same number of samples in the same order?
4. Does the plot of the raw signal against the added guest look like your experiment?
5. Are empty cells really missing measurements?
6. Has the dilution been applied exactly once?
