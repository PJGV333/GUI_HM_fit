# Reproducible examples

`examples/run_examples.py` runs one short fit per technique from a script. The data are synthetic, with known constants and a fixed seed.

```bash
python examples/run_examples.py              # all
python examples/run_examples.py kinetics     # one
```

| Example | What it shows | True | Fitted |
|---|---|---|---|
| `binding_nmr` | 1:1 binding from two chemical shifts | log K = 2.80 | 2.8007 ± 0.0045 |
| `binding_uvvis` | 1:1 binding from spectra, silent guest | log K = 4.60 | 4.6000 ± 0.0015 |
| `acid_base` | two pKa from spectra at measured pH | 8.10, 4.20 | 8.0975 ± 0.0012, 4.1973 ± 0.0028 |
| `titration` | pKa from a potentiometric titration | 4.76 | 4.7584 ± 0.0026 |
| `kinetics` | A → B → C, only B observed | 0.12, 0.03 | 0.1197 ± 0.0014, 0.0301 ± 0.0002 |

± is one standard error. The values were obtained with the versions of `constraints.txt`; the last digits may change on another platform.

The configuration dictionaries of the script are the same ones the interface builds and saves, so they are a starting point for batch work. Name the estimator, the weights and the seeds in your own scripts instead of relying on defaults.
