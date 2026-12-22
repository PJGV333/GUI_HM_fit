# Quick start

This example takes less than ten minutes. It uses a published ¹H NMR titration of a host H with a guest G {ref}`[1] <ref-soloviev>` and finds the constant of H + G ⇌ HG.

1. **Get the file.** Download {download}`T03_nmr_musketeer_H1.xlsx <data/tutorials/T03_nmr_musketeer_H1.xlsx>`. The sheet `C` holds the total concentrations of H and G in mol/L. The sheet `D` holds three chemical shifts in ppm. Each row is one sample.
2. **Load it.** Start HM Fit, open the *NMR* tab and press *Choose File…*. Set *Concentration Sheet Name* to `C` and *Chemical Shift Sheet Name* to `D`. Tick `H` and `G`.
3. **Say what each signal belongs to.** Tick the three signals and choose *Assign all to…* → `H`: the three protons are on the host.
4. **Write the model.** In the *Model* tab set *Number of Components* to 2 and *Number of additional species* to 1, press *Define Model Dimensions*, and fill the last row with 1 and 1. That row is the complex HG.
5. **Give a starting value.** In *Optimization*, write 3 as the value of K1. It is log₁₀ K, not K.
6. **Press *Process Data*.**

```{figure} images/gui/T03_result.png
:name: fig-quick-result
:alt: HM Fit window after the fit of the quick start
:width: 80%

The result of the quick start. The plot shows the measured shifts and the fitted curves; the table below gives the constant. Data: Musketeer example, Fig. 3b.
```

You should read log₁₀ K = 2.4670 with a standard error of 0.0101, that is, K = 293 M⁻¹. The article gives 293 M⁻¹.

7. **Look before you believe.** Use *Next* to see the residuals, and open *Diagnostics*. These residuals are not random: a model with a second complex describes the data better. [Tutorial 4](tutorials/t04.md) follows that lead.
8. **Save.** *Save results* writes one Excel workbook with the report, the data and the settings. *Import Config* opens it again later and repeats the calculation, even without the original file.

What to read next: [how to prepare your own data](03-data.md), and the chapter for [spectroscopy](05-spectroscopy.md), [NMR](06-nmr.md), [acid–base](07-acid-base.md) or [kinetics](08-kinetics.md). Inside the program, F1 opens the chapter of the tab on screen.
