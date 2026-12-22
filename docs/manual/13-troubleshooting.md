# Part XIII · Troubleshooting

## About the constants

### Why does my constant change when I change the starting value?

Either there are several minima, or the data do not determine the constant.

1. Compare the RMS of the two results. If they differ, the lower one wins: use *Multi-start* with 10 runs.
2. If the RMS is the same and the constants differ, they are not determined. Look at the correlation and at section 5 of *Diagnostics*.
3. If it happens only with extreme starts, use *Suggest initial values*.

See {numref}`fig-two-minima` and {ref}`tutorial 6 <tutorial-6>`.

### Why is the relative SE larger than 100 %?

The relative *standard* error is $2.303\times\mathrm{SE}(\log K)$. It passes 100 % when SE(log K) is above 0.43. The constant is known only within a factor of 3 or worse. Usual causes: the species hardly forms, the titration stopped too early, or the model has too many species. Simulate the distribution of species with your constants: is the species ever above 10 %?

### Why does it converge, and the constant is wrong?

Convergence speaks about the calculation only. Check, in this order: unit of the concentrations (an error of exactly 3 in log K); definition (β or K); dilution applied twice; assignment of signals; stock concentrations; model. No statistic detects the first five. See {numref}`tab-mistakes`.

### My constant is at the limit. What do I do?

Widen the bound and repeat. If the constant follows the bound, the data give only a limit: for example, "log K > 6". Use a competition titration for very strong binding, or higher concentrations for weak binding. Do not report the value of the bound.

### Can I trust a constant without error?

No. *not located* or *not identifiable* means that many other values fit equally well. You may say which values the data exclude.

### Why can I not determine all the pKa values?

A pK<sub>a</sub> needs data on both sides, a signal that changes with that step, and enough distance from the others. If the pK<sub>a</sub> is 12 and you stopped at pH 10, no program can find it. See {numref}`fig-pka-range`.

### I typed K₂ and *Results* shows β₁₂

With *Free*, the rows `K1`, `K2` of *Optimization* are log β. To enter and read stepwise constants choose *Step by step*. See {numref}`tab-entry`.

### Two methods give different errors. Is my model wrong?

Not necessarily. Analytical and bootstrap errors differ when the noise is not equal everywhere, when the values are not independent, or when the model is strongly non-linear. Look at the residuals to judge the model.

## About the model

### How many species should I include?

The fewest that leave residuals without pattern and make chemical sense.

1. Start with the simplest model.
2. Look at the residuals. If they have a pattern larger than the noise, add *one* species suggested by the chemistry.
3. Keep it only if the residuals lose the pattern, its constant has a reasonable error, and it is found again in a second titration.

### How do I choose between 1:1 and 1:2?

Fit both to the same data. Compare residuals, RSS with equation {eq}`eq-ftest` (and [its limits](10-statistics.md#what-f-68-does-not-say)), the error of the second constant, and the limiting shifts or spectra. Then look outside the fit: is there room for a second guest? A Job plot is not reliable evidence for weak complexes {ref}`[40] <ref-hibbert>`. The best test is a titration at another host concentration: only the right model gives the same constants in both. Example: {ref}`tutorial 4 <tutorial-4>`.

### How do I know if a species does not absorb?

Measure it alone, in the same solvent, at the highest concentration of the titration. If you cannot, fit with the species absorbing. If its spectrum is zero within noise at all wavelengths, mark it as silent and check that the constant hardly changes.

### Why is an absorptivity negative?

Read [the list of causes](05-spectroscopy.md#what-a-negative-absorptivity-is-telling-you). Is your signal a difference spectrum or circular dichroism? Then it is normal.

### Which species does my NMR signal belong to?

To the molecule that has the nucleus. Compare with the spectra of the pure components. Never decide by the RMS ({numref}`fig-wrong-parent`).

## About the calculation

### When should I use TRF, and when another optimizer?

TRF always, first. If you doubt the result, use *Multi-start* with TRF rather than another optimizer. `differential_evolution` is an option when you have no idea of the constants and can give sensible bounds. If TRF and `powell` give different results with the same model, there are two minima or a flat valley.

### When should I use bootstrap?

When the residuals are larger in one part of the titration, when the model is strongly non-linear (error above 20 %), or as a check of an important constant. Not to rescue a bad model, nor in place of repeating the experiment. {numref}`tab-which-error` helps you to choose.

### HM Fit says that few points decide the constant. What now?

The bootstrap by *Titration point* learns the noise from the samples. If only two or three of them inform about K, its interval is too short: in simulations it contained the true value in 60 to 85 % of the cases in place of 95 %. A larger B changes nothing. Compare it with the analytical error and keep the larger one. Better: add samples in the part of the titration where the signal changes most, or repeat it. See [Titration point or data element?](10-statistics.md#bootstrap-unit).

### The fit does not start

The button says why when the pointer rests on it. Usual reasons: no file, an NMR signal without component, number of components different from the ticked columns, an empty starting value, or an unfinished step (marked `!`).

### The calculation is slow

- Kinetics: is there a very fast step? Give bounds; start nearer; simplify.
- Bootstrap with full refit: reduce B while you explore.
- *Global search* evaluates hundreds of points by design.
- *Cancel* stops the calculation and keeps the previous results.

## About the plots

### Why does my plot look like a vertical line?

One value is far from the rest and stretches the axis, or the X axis is not what you think. Check:

1. a concentration typed in another unit in one row;
2. a 0 or a missing decimal point in a signal;
3. *X axis* in the *Plots* tab: with a host of constant concentration, the total of H is the same in every sample, and all the points fall on one vertical line. Choose the guest.

### The plot is empty

Press *Process Data*, or choose a *Preset*. In Kinetics, choose *All channels* in *Channels drawn*.

### The panels have disappeared or are tiny

*Restore layout*.

## About comparison and publication

### How do I compare with HypNMR, Musketeer or another program?

Make the two problems equal before comparing the answers:

1. the same species and the same definition (log β in HypNMR and Hyperquad; look at the definition in others);
2. the same points and signals;
3. unit weights in HM Fit, unless the other program weights;
4. the same fixed constants (pK<sub>w</sub>, pK<sub>a</sub> of the ligand);
5. no constraints on the responses.

Then compare log K *and* RMS. Equal RMS and different constants: not determined. Different RMS: different problems, or one is in a local minimum. The published Musketeer value of tutorial 3 (293 M⁻¹) is reproduced exactly.

### How many replicates do I need?

At least three independent titrations with new stock solutions for a constant to be published. Three give a rough idea of the spread; its own uncertainty is about 50 %. More points in one titration do not replace them ({numref}`fig-coverage`).

### What must I report in an article?

The [list in Part XI](11-interpretation.md#what-to-report).

### How do I reproduce a calculation from months ago?

If you kept the results workbook: *Import Config*, choose it, *Process Data*. If you kept only the `.json`, you also need the data file. If you kept only a picture, repeat the fit: from today, use *Save results*. See [Part XII](12-reports.md#opening-a-workbook-again).

## About files and installation

### HM Fit does not read my file

Check decimal commas, headers in the first row, text in number cells, merged cells and empty rows at the end. If the file came from an instrument, copy the *values* to the template of [Part III](03-data.md#templates).

### Kinetics refuses my file with "missing" values

Every row needs a value in every channel. If two compounds were measured at different times, save them in two files, import both, and give each one its species. {ref}`Tutorial 13 <tutorial-13>` does so.

### The rate constant says "time unit unspecified"

The unit written in the file is not one that HM Fit recognizes, for example weeks. The number is right, in the inverse of your unit. Milliseconds, seconds, minutes, hours and days are recognized.

### The manual does not open from the Help menu

A copy without the manual says so. If the browser shows a page without format, open *User Manual (PDF)* instead: some sandboxed browsers cannot read a folder of local files.

### Windows warns about an unknown publisher

The files are not signed. Compare the SHA-256 with the published one ([Part I](01-introduction.md#windows)).

### How do I report a problem?

Open an issue on the GitHub page of the project. Attach the results workbook, or a small example with invented data if yours are private, and the text of the *Console*.
