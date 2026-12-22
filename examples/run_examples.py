#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducible examples of the four modules, without the interface.

    python examples/run_examples.py            # all, a few seconds
    python examples/run_examples.py kinetics   # one: binding_nmr, binding_uvvis, acid_base, titration, kinetics

The data are synthetic: they are computed here with known constants and noise from a fixed seed
(acid_base reads the synthetic file of examples/acid_base). Each example prints the true value
next to the fitted one and fails if they differ by more than four standard errors.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_11 = [[1, 0], [0, 1], [1, 1]]          # species H, G, HG (rows) by components H, G (columns)


def quiet(_message):
    return None


def show(name, truth, value, se):
    ok = abs(value - truth) <= 4 * se
    print(f"  {name:10s} true {truth:9.4f}   fitted {value:9.4f} ± {se:.4f}   {'ok' if ok else 'DIFFERENT'}")
    return ok


def complex_11(k, h, g):
    b = h + g + 1 / k
    return 0.5 * (b - np.sqrt(b * b - 4 * h * g))


def workbook(folder, conc, signals, index=None):
    path = Path(folder) / "titration.xlsx"
    with pd.ExcelWriter(path) as xl:
        pd.DataFrame(conc).to_excel(xl, sheet_name="C", index=False)
        pd.DataFrame(signals, index=index).to_excel(xl, sheet_name="D", index=index is not None)
    return str(path)


def binding_nmr():
    """1:1 binding from two chemical shifts of the host (fast exchange)."""
    from hmfit_core.run_nmr import run_nmr

    rng = np.random.default_rng(1)
    h, g = np.full(16, 1e-3), np.linspace(0, 8e-3, 16)
    f = complex_11(10 ** 2.8, h, g) / h
    signals = {"Ha": 7.20 + 0.45 * f + rng.normal(0, 1e-3, 16), "Hb": 8.10 - 0.30 * f + rng.normal(0, 1e-3, 16)}
    with tempfile.TemporaryDirectory() as tmp:
        out = run_nmr({
            "file_path": workbook(tmp, {"H": h, "G": g}, signals), "nmr_sheet": "D", "conc_sheet": "C",
            "column_names": ["H", "G"], "signal_names": ["Ha", "Hb"],
            "signal_data": [{"col_name": "Ha", "parent": "H"}, {"col_name": "Hb", "parent": "H"}],
            "receptor_label": "H", "guest_label": "G", "modelo": MODEL_11, "non_abs_species": [],
            "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "trf",
            "initial_k": [2.0], "bounds": [[-2.0, 12.0]], "k_fixed": [False], "weights_mode": "unit",
            "render_graphs": False}, progress_cb=quiet)
    data = out["export_data"]
    return show("log K", 2.8, data["k"][0], data["SE_log10K"][0])


def binding_uvvis():
    """1:1 binding from absorption spectra; the guest does not absorb."""
    from hmfit_core.run_spectroscopy import run_spectroscopy

    rng = np.random.default_rng(2)
    h, g = np.full(18, 2e-5), np.linspace(0, 1.2e-4, 18)
    hg = complex_11(10 ** 4.6, h, g)
    nm = np.arange(300, 401, 5.0)
    eps = np.array([2.0e4 * np.exp(-((nm - 335) / 18) ** 2), 1.6e4 * np.exp(-((nm - 362) / 20) ** 2)])
    spectra = np.c_[h - hg, hg] @ eps + rng.normal(0, 5e-4, (18, nm.size))
    with tempfile.TemporaryDirectory() as tmp:
        path = workbook(tmp, {"H": h, "G": g}, {f"S{i + 1}": s for i, s in enumerate(spectra)}, index=nm)
        out = run_spectroscopy({
            "file_path": path, "spectra_sheet": "D", "conc_sheet": "C", "column_names": ["H", "G"],
            "receptor_label": "H", "guest_label": "G", "efa_enabled": False, "efa_eigenvalues": 0,
            "modelo": MODEL_11, "non_abs_species": [1], "algorithm": "Newton-Raphson", "model_settings": "Free",
            "optimizer": "trf", "initial_k": [4.0], "bounds": [[-2.0, 12.0]], "channels_raw": "All",
            "channels_mode": "all", "channels_resolved": [], "eps_solver_mode": "unconstrained",
            "weighting_mode": "none", "render_graphs": False}, progress_cb=quiet)
    data = out["export_data"]
    return show("log K", 4.6, data["k"][0], data["SE_log10K"][0])


def acid_base():
    """Two pKa from UV-Vis spectra at measured pH. pKa1 is the most basic site."""
    from hmfit_core.run_acid_base import run_acid_base

    data = pd.read_csv(ROOT / "examples/acid_base/uvvis_diprotic_pKa1_4.20_pKa2_8.10.csv")
    channels = [c for c in data.columns if c not in ("Sample", "pH")]
    out = run_acid_base({
        "data_type": "spectroscopy", "known_pH": data["pH"].tolist(), "signal_matrix": data[channels].to_numpy().tolist(),
        "channel_labels": channels, "pka_initial": [9.0, 5.0], "base_charge": -2, "defer_graphs": True}, progress_cb=quiet)
    return fitted_pka(out, {"pKa1": 8.10, "pKa2": 4.20})


def fitted_pka(out, truth):
    rows = {r["parameter"]: r for r in out["export_data"]["parameter_table"]}
    return all([show(name, value, rows[name]["value"], rows[name]["stderr"]) for name, value in truth.items()])


def titration():
    """pKa of a weak acid from a potentiometric titration with strong base; dilution included."""
    from hmfit_core.acid_base import make_simple_acid_base_system
    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration
    from hmfit_core.run_acid_base import run_acid_base

    volume = np.linspace(0, 9, 46)
    exp = PotentiometryExperiment(initial_volume=20.0, titrant_volumes=volume, analyte_concentration=1e-2,
                                  titrant_concentration=0.05, titrant_type="base")
    ph = simulate_pH_titration(exp, make_simple_acid_base_system(pka=[4.76]), {})
    ph = ph + np.random.default_rng(3).normal(0, 0.01, volume.size)
    out = run_acid_base({
        "data_type": "potentiometry", "signal_type": "pH", "titrant_volume": volume, "observed_signal": ph,
        "initial_volume": 20.0, "analyte_concentration": 1e-2, "titrant_concentration": 0.05, "titrant_type": "base",
        "pka_initial": [5.5], "defer_graphs": True}, progress_cb=quiet)
    return fitted_pka(out, {"pKa1": 4.76})


def kinetics():
    """A -> B -> C where only B is seen: A and C are silent, and the response of B is estimated."""
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.fit.objective import GlobalKineticsObjective
    from hmfit.kinetics.fit.optimizer import fit_global
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    k1, k2, t = 0.12, 0.03, np.linspace(0, 90, 40)
    b = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    signal = 2.5 * b + np.random.default_rng(4).normal(0, 0.01, t.size)
    model = KineticsModel(parse_mechanism("species: A, B, C\nA -> B ; k1\nB -> C ; k2"))
    data = KineticsFitDataset(t=t, y0={"A": 1.0, "B": 0.0, "C": 0.0}, D=signal[:, None], technique="scalar",
                              channel_labels=["signal"], name="run 1", time_unit="s", observation_mode="common",
                              observed_species=["B"])
    # k1 and k2 can be exchanged without changing the fit: k1 > k2 is chosen by the start
    fit = fit_global(GlobalKineticsObjective(model, [data], ["k1", "k2"], log_params={"k1", "k2"}), np.array([-0.5, -2.0]))
    errors = dict(zip(["k1", "k2"], fit.errors))
    return all([show(n, v, fit.params[n], errors[n]) for n, v in (("k1", k1), ("k2", k2))])


EXAMPLES = {f.__name__: f for f in (binding_nmr, binding_uvvis, acid_base, titration, kinetics)}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(EXAMPLES)
    unknown = [n for n in chosen if n not in EXAMPLES]
    if unknown:
        sys.exit(f"Unknown example: {', '.join(unknown)}. Available: {', '.join(EXAMPLES)}")
    results = []
    for name in chosen:
        print(f"{name}: {EXAMPLES[name].__doc__.splitlines()[0]}")
        results.append(EXAMPLES[name]())
    sys.exit(0 if all(results) else 1)
