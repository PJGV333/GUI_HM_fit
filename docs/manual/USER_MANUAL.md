# User manual

## Common to all modules

The left panel holds the data and the settings; the right one the plot and, under it, the results workspace: *Results*, *Diagnostics* and *Console*. On a small screen the left panel scrolls.

| Action | What it does |
|---|---|
| Process Data | Runs the fit with the settings on screen |
| Save results | Writes one workbook: report, data and settings |
| Import Config / Open project | Restores a JSON configuration or a results workbook. Stored results are shown as stored; nothing is recalculated until Process Data |
| Restore layout | Returns the panels to automatic sizes |

HM Fit does not decide for you when the decision changes the chemistry. If a signal has no assigned component, or a kinetic signal no observed species, the control is marked and the fit does not start.

## Spectroscopy

For UV-Vis, fluorescence and circular dichroism titrations.

1. **Data.** Choose the sheet of signals (wavelengths in the first column, one column per titration point) and the sheet of total concentrations (one row per point, one column per component).
2. **Model.** Write the stoichiometric matrix, species by components, or the equations. For H + G ⇌ HG the species are H, G and HG.
3. **Silent species.** Mark the species that do not contribute to the signal, for example a guest that does not absorb. Marking a species that does absorb biases the constants.
4. **Constants.** *Free* refines log β of every complex; *Step by step* the stepwise log K; *Non-cooperative* one constant with statistical factors.
5. **Molar responses.** *Unconstrained* is the default. Negative values are allowed and reported, because they inform: they are normal in circular dichroism and in difference spectra, and in absorption they point to a wrong model or baseline. The soft penalty, the soft bound and NNLS are explicit choices and change the constants.
6. **Optimization.** Use TRF. If you have no idea of the constants, use *Suggest initial values* or *Multi-start*.

Baseline correction and weights are off by default. *std* and *max* weights give more weight to the channels with the larger signal; they are not estimates of the noise.

## NMR

For chemical shifts in fast exchange. Do not use it when each species has its own signal.

1. Choose the sheets of shifts (one row per point, one column per signal) and of concentrations.
2. **Assign every signal to the component that carries the nucleus.** The assignment sets the denominator of the mole fractions. Empty cells are missing values, not zeros.
3. Write the model as in Spectroscopy.
4. **Weights.** *Unit* gives every signal the same weight, as most programs do. *Per signal (IRLS)* estimates one variance per signal and weights by its inverse. With several signals of different quality the two give different constants. State which one you used, and use *Unit* to compare with other programs.

## Acid–base

pKa from a potentiometric titration, from spectra at measured pH, or from ¹H NMR shifts at measured pH. The guided page covers the usual cases; the classic interface gives access to the full model tables.

**Potentiometry.** Enter the initial volume, the concentrations, the titrant and pKw. The pH is computed from the charge balance and the dilution is part of the model. Data may be pH or electrode potential. If a strong acid was added at the start, enter it as the initial strong charge: −0.011 for 0.011 M HCl.

**Spectra and NMR at measured pH.** The pH is taken as exact. If concentrations change along the samples, say so in the sample concentrations: constant, already corrected in the file, given for each sample, or computed from the volumes. Do not correct the signals and declare the volumes as well. An undeclared dilution to 70 % moved the pKa by 0.06 in a synthetic study.

**Several components.** One component is refined, the *analyte*. The constants of the others stay at the values of the model. For NMR, assign each signal to its component; for spectra, mark the species that absorb.

**pKw** depends on the medium and the temperature. The default is 14.

## Kinetics

1. **Data.** The import wizard reads a time column and one column per channel. State the technique: spectra, NMR integrals, full NMR spectra or a scalar signal.
2. **Mechanism.** One line per step:

   ```text
   species: A, B, C
   A -> B ; k1
   B <-> C ; k2, k3
   ```

   Every step follows the law of mass action with its own coefficients as orders. Constants of second order depend on the concentration unit.
3. **Initial concentrations.** They are data, not parameters.
4. **Observed species.** State which species each signal sees. *All species* is the model of a complete spectrum. If only the reactant was measured, choose only the reactant: with *All species* the amplitude of the invisible product acts as a plateau and changes k. In one real data set k went from 0.416 to 0.457 d⁻¹.
5. **Known coefficients.** If the signal is already a concentration, set its coefficient to 1 and it is not refined.

For A → B → C, k₁ and k₂ can often be exchanged with the same fit. HM Fit warns; choose with chemical knowledge.

## Errors

| Method | When |
|---|---|
| Analytical covariance | By default. Fast and reliable for well-determined constants |
| Bootstrap, full refit (Standard) | To check the linear approximation. It is conditional on the minimum found |
| Bootstrap, full refit (Robust) | When there may be several minima |

See [UNCERTAINTY.md](UNCERTAINTY.md).
