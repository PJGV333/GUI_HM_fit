# Validation protocol

## Three questions, three answers

A single verdict hides the reason. Each case gets three separate evaluations.

| | Question | Compared with | A failure means |
|---|---|---|---|
| **A** | Is the calculation right? | an independent program solving the **same** problem | an error in one of the two programs |
| **B** | Does it agree with the literature? | the published value | a discrepancy to explain: data, conditions, weights, definition or model |
| **C** | Does the model describe the data? | the residuals and a competing model | the model or the experiment is not adequate |

## Criteria

**A.** Same data, model, weights and fixed values. The sums of squares must agree within 10⁻⁶ relative and the constants within the rounding of the control plus 10⁻⁵ in log₁₀. If the sums agree and the constants do not, the minimum is flat: *pass with limitations*. A standard error is never an excuse for a difference between two implementations of one calculation.

**B.** *Pass* if the difference is within the rounding of the published value, or its stated uncertainty. *Pass with limitations* if the data cannot tell the two values apart, or the difference is within the scatter of its family (same source and technique). *Fail* if it is outside both with the same technique. *Inconclusive* if the technique or the estimator differs, or the labels of the source are doubtful. *Pending* without a comparable value.

**C.** Autocorrelation of the residuals along the titration (permutation test), whether the constants are located, and a nested F test when there is a competing model.

**Negative controls** pass when the program says that the data do not determine the constant.

## Kinds of evidence

Keep them apart and never add their counts: mathematical checks (analytic derivatives, high-precision references), synthetic data with known truth, experimental data, and comparisons between programs. Alternative models of one data set are not new experiments.

## Record of each case

DOI or link, authors and year; the original file and the table it comes from; units; temperature, solvent, ionic strength and pKw; the model and the constants held; published values and uncertainties; every transformation applied; the configuration; the commit of HM Fit; the versions of the libraries. Mark digitized data and keep them apart. If a condition is missing, write that it is missing.

## Before running

Fix the criteria, the seeds and the budget. Do not change a tolerance after seeing a result. If a reference turns out to be wrong, document the evidence and correct it in a separate commit.

## Automatic checks

Six jobs run on every change: Linux with Python 3.11 and 3.14, Linux with JAX, Windows with Python 3.11 and 3.14 without the interface, and a scientific acceptance job. Locally:

```bash
python -m pip install -r requirements.txt -c constraints.txt
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

For the manual comparison of versions in the interface, see [MANUAL_VALIDATION_PROTOCOL.md](../MANUAL_VALIDATION_PROTOCOL.md) (in Spanish).
