# SPDX-License-Identifier: GPL-3.0-or-later
"""Scripted walkthrough of the Acid–base · pKa & speciation workspace, for design review.

Drives the real main window at 1366 × 768 through two journeys and saves one screenshot per step:

* titration: start page → "Fit a potentiometric titration" → import a synthetic diprotic
  titration (pKa 3.85 and 7.60, 0.003 pH noise) → conditions → equilibria from the example →
  parameters → fit → residuals → species vs pH → save the project → reopen it in a new window;
* simulation: from an empty project, "Simulate distribution with known pKa" → species
  distribution → edit a pKa → read fractions at a chosen pH. No file and no optimizer.

Usage (repository root, project virtual environment)::

    python tools/demo_acid_base_walkthrough.py --out /path/to/folder           # both themes, offscreen
    python tools/demo_acid_base_walkthrough.py --out /path/to/folder --live    # watch it on screen

The folder receives ``diprotic_titration.csv``, ``diprotic.hmab.json``, the PNG steps per theme,
``walkthrough_<theme>.gif``, ``recovery.json`` and ``index.html`` (storyboard).
File dialogs are replaced by the methods they call (``load_data_file``, ``save_project``,
``open_project``) so the journey runs unattended.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRUE_STEPS = [3.85, 7.60]
DESIGN = {"V0_mL": 20.0, "analyte_M": 2e-3, "titrant": "NaOH", "titrant_M": 0.05, "volumes_mL": "0–2.0 in 51 points",
          "noise_pH": 0.003, "pKw": 14.0, "T_C": 25.0}


def make_titration(path: Path) -> None:
    import numpy as np

    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration
    from hmfit_gui_qt.acid_base.chemistry import make_system

    vols = np.linspace(0.0, 2.0, 51)
    system = make_system("L", -2, TRUE_STEPS, concentration=2e-3, pkw=14.0, temperature_k=298.15)
    exp = PotentiometryExperiment(initial_volume=20.0, titrant_volumes=vols, analyte_concentration=2e-3,
                                  titrant_concentration=0.05, titrant_type="base")
    ph = simulate_pH_titration(exp, system, {}) + np.random.default_rng(7).normal(0.0, 0.003, vols.size)
    with open(path, "w", encoding="utf-8") as f:
        f.write("V NaOH (mL),pH\n")
        for v, p in zip(vols, ph):
            f.write(f"{v:.4f},{p:.4f}\n")
    with open(path.with_name("diprotic_titration_mV.csv"), "w", encoding="utf-8") as f:
        f.write("V NaOH (mL),E (mV)\n")          # E = 400 − 59.16·pH (a glass electrode)
        for v, p in zip(vols, ph):
            f.write(f"{v:.4f},{400.0 - 59.16 * p:.2f}\n")


class Walkthrough:
    def __init__(self, app, out: Path, theme: str, *, live: bool, size: tuple[int, int]) -> None:
        self.app, self.out, self.theme, self.live, self.size = app, out, theme, live, size
        self.steps: list[dict] = []
        self.window = None
        self.ws = None
        self.recovery: dict = {}

    def pump(self, ms: int = 0) -> None:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtTest import QTest

        for _ in range(25):
            self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if ms:
            QTest.qWait(ms)

    def click(self, widget) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        assert widget.isVisible() and widget.isEnabled(), f"cannot click {getattr(widget, 'text', lambda: widget)()}"
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
        self.pump()

    def open_window(self):
        from hmfit_gui_qt.main_window import MainWindow

        MainWindow.check_for_updates_on_startup = lambda self: None
        win = MainWindow()
        win.resize(*self.size)
        win.show()
        tabs = win.centralWidget()
        for i in range(tabs.count()):
            if tabs.tabText(i).startswith("Acid"):
                tabs.setCurrentIndex(i)
                self.ws = tabs.widget(i)
        self.window = win
        self.pump(300)
        return win

    def shot(self, key: str, journey: str, caption: str) -> None:
        self.pump(150)
        name = f"{len(self.steps) + 1:02d}_{key}_{self.theme}.png"
        self.window.grab().toImage().save(str(self.out / name))
        self.steps.append({"key": key, "journey": journey, "caption": caption, "file": name})
        print(f"[{self.theme}] {name}: {caption}")
        self.pump(1400 if self.live else 0)

    def wait_fit(self, timeout: float = 180.0) -> None:
        t0 = time.time()
        self.pump(50)
        while (self.ws._is_running or self.ws._worker is not None) and time.time() - t0 < timeout:
            self.pump(30)
        self.pump(200)
        if self.ws._is_running:
            raise RuntimeError("fit did not finish in time")

    # ---- journey 1 ----
    def titration(self, data_path: Path, project_path: Path) -> None:
        J = "Titration"
        self.open_window()
        ws = self.ws
        self.shot("start", J, "Start page: the two ways in, open a project, and the classic editor for UV-Vis/NMR vs pH.")
        self.click(ws.btn_start_titration)
        self.shot("empty", J, "Titration workspace: the banner asks only for what this experiment needs: the data.")
        ws.load_data_file(str(data_path))      # what “Import data…” does once the file is chosen
        self.pump(200)
        self.shot("imported", J, "Data imported: volume and pH columns recognised, units shown, 51 points.")
        ws.sections.setCurrentIndex(0)
        ws.edit_conc.setText("2e-3")
        ws.edit_conc.editingFinished.emit()
        ws.edit_titrant_conc.setText("0.05")
        ws.edit_titrant_conc.editingFinished.emit()
        self.shot("conditions", J, "Conditions: V₀, analyte and titrant concentrations, T and pKw. No electrode section for pH data.")
        mv_path = data_path.with_name("diprotic_titration_mV.csv")
        ws.load_data_file(str(mv_path))
        self.click(ws.banner.btn_action)
        self.shot("mv_preview", J, "Aside: the same titration read as a potential (mV). Only then the electrode section appears: "
                  "E = E₀ + s·pH, fixed or fitted with the pKa.")
        ws.load_data_file(str(data_path))
        ws.use_template("diprotic")
        for row, value in enumerate([4.0, 8.0]):    # starting values away from the truth
            ws.table_eq.item(row, 1).setText(f"{value}")
        self.pump(100)
        self.shot("equilibria", J, "Equilibria from the diprotic example: each pKa with its reaction, the HM fit name and log β; half-point check.")
        ws.sections.setCurrentIndex(2)
        self.shot("parameters", J, "Parameters: both pKa fitted from 4.0 and 8.0; concentrations, offset and pKw fixed.")
        self.click(ws.btn_process)
        self.wait_fit()
        self.shot("fit", J, "Fit: markers observed, thin dashed model from the core; pKa ± SE and 95 % interval in deprotonation order.")
        ws.show_view("residuals")
        self.shot("residuals", J, "Residuals in pH units, without structure (noise 0.003 pH).")
        ws.show_view("species")
        self.shot("species", J, "Species vs pH from the fitted constants (labelled), with the measured pH range shaded.")
        ws.save_project(str(project_path))
        rec = ws.project.constants
        self.recovery = {"true": TRUE_STEPS, "fitted": rec.pka_steps, "se": rec.se_steps, "ci95": rec.ci95_steps,
                         "rms": rec.rms, "rms_unit": rec.rms_unit, "stability": rec.stability}
        self.window.close()
        self.pump(100)
        self.open_window()
        self.shot("reopen_start", J, "New window: start page again; “Open project…” reopens the saved analysis.")
        self.ws.open_project(str(project_path))
        self.pump(200)
        self.shot("reopened", J, "Reopened: saved fit restored and labelled as such; curves recomputed by the core from the saved constants.")
        self.window.close()
        self.pump(100)

    # ---- journey 2 ----
    def simulation(self) -> None:
        J = "Simulation"
        self.open_window()
        ws = self.ws
        self.click(ws.btn_start_simulation)
        self.pump(200)
        self.shot("sim", J, "Simulation from an empty project: the distribution appears at once, from constants entered. No file, no fit.")
        ws.sections.setCurrentIndex(1)
        ws.table_eq.item(0, 1).setText("2.15")
        ws.table_eq.item(1, 1).setText("7.20")
        self.pump(200)
        self.shot("sim_edit", J, "Editing a pKa redraws the diagram; the half-point check follows the new values.")
        ws.spin_read_ph.setValue(7.4)
        ws.sections.setCurrentIndex(0)
        ws.spin_ph_min.setValue(1.0)
        ws.spin_ph_max.setValue(11.0)
        self.pump(200)
        self.shot("sim_read", J, "pH range narrowed; fractions read at pH 7.4 under the table.")
        ws.spin_ph_min.setValue(0.0)
        ws.spin_ph_max.setValue(10.0)
        ws.sections.setCurrentIndex(1)
        ws.table_eq.item(0, 1).setText("4.0")
        ws.table_eq.item(1, 1).setText("5.0")
        ws.spin_read_ph.setValue(4.0)
        self.pump(200)
        self.shot("sim_close", J, "Close pKa (4.0 and 5.0): at pH = pKa₁ the check gives 47.62 % H₂L, 47.62 % HL⁻ "
                  "and 4.76 % L²⁻: the pair is equal, but not 50 % each.")
        self.window.close()
        self.pump(100)


def write_gif(out: Path, theme: str, steps: list[dict]) -> Path | None:
    sys.path.insert(0, str(ROOT / "tools"))
    from demo_kinetics_walkthrough import write_gif as kinetics_gif

    return kinetics_gif(out, theme, steps)


def recovery_rows(recovery: dict) -> list[dict]:
    """One row per pKa (deprotonation order) with the inclusion test done on the raw numbers."""
    labels = [("pKa₁", "H₂L ⇌ HL⁻ + H⁺"), ("pKa₂", "HL⁻ ⇌ L²⁻ + H⁺")]
    out = []
    for (label, reaction), true, fitted, se, ci in zip(labels, recovery["true"], recovery["fitted"],
                                                       recovery["se"], recovery["ci95"]):
        lo, hi = float(ci[0]), float(ci[1])
        out.append({"label": label, "reaction": reaction, "true": float(true), "fitted": float(fitted),
                    "se": float(se), "ci_lo": lo, "ci_hi": hi, "contains": lo <= float(true) <= hi,
                    "z": (float(fitted) - float(true)) / float(se)})
    return out


def write_storyboard(out: Path, runs: dict[str, list[dict]], recovery: dict) -> Path:
    themes = list(runs)
    first = runs[themes[0]]
    cards = []
    for i, step in enumerate(first):
        imgs = "".join(f'<img class="t-{t}" src="{html.escape(runs[t][i]["file"])}" alt="{html.escape(step["caption"])}" loading="lazy">'
                       for t in themes)
        cards.append(f'<figure><div class="n">{i + 1}</div>{imgs}<figcaption><span class="j">{html.escape(step["journey"])}</span> '
                     f'{html.escape(step["caption"])}</figcaption></figure>')
    rows = ""
    for r in recovery_rows(recovery):
        inside = "sí" if r["contains"] else "no"
        rows += (f"<tr><td>{html.escape(r['label'])} · {html.escape(r['reaction'])}</td><td>{r['true']:.2f}</td>"
                 f"<td>{r['fitted']:.6f}</td><td>{r['se']:.6f}</td><td>{r['ci_lo']:.6f}</td><td>{r['ci_hi']:.6f}</td>"
                 f"<td>{inside}</td><td>{r['z']:+.2f}</td></tr>")
    table = (f"<section class='rec'><h2>Recuperación de pKa (datos sintéticos)</h2><table><thead><tr><th>Constante · equilibrio</th>"
             f"<th>Generador</th><th>Ajustado</th><th>SE (1σ)</th><th>IC 95 % inferior</th><th>IC 95 % superior</th>"
             f"<th>¿IC contiene el generador?</th><th>(ajustado − generador)/SE</th></tr></thead><tbody>{rows}</tbody></table>"
             f"<p>Límites del IC tal como los da el núcleo (sin redondear antes de comparar; se muestran con 6 decimales). "
             f"La columna de inclusión se calcula con esos valores: IC inferior ≤ generador ≤ IC superior.</p>"
             f"<p>RMS {recovery['rms']:.4f} {recovery['rms_unit']} · estabilidad {html.escape(str(recovery['stability']))} · "
             f"diseño: {html.escape(json.dumps(DESIGN, ensure_ascii=False))}</p></section>")
    buttons = "".join(f'<button data-t="{t}">{ {"light": "Claro", "dark": "Oscuro"}.get(t, t) }</button>' for t in themes)
    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>HM Fit · Ácido–base · recorrido</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ color-scheme: light dark; --bg:light-dark(#f4f5f7,#15171c); --fg:light-dark(#1b1d23,#e6e8ee);
  --muted:light-dark(#5f6673,#9aa1b0); --card:light-dark(#fff,#1e2129); --line:light-dark(#d9dce2,#323642);
  --accent:light-dark(#1f5fbf,#6ea2ff); }}
* {{ box-sizing:border-box; min-width:0; }}
body {{ margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--fg); }}
header {{ position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line); padding:14px 24px; display:flex; gap:16px; align-items:center; z-index:1; flex-wrap:wrap; }}
h1 {{ font-size:18px; margin:0; }} h2 {{ font-size:16px; margin:0 0 8px; }} header p {{ margin:0; color:var(--muted); flex:1; }}
button {{ font:inherit; padding:5px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }}
button.on {{ border-color:var(--accent); color:var(--accent); font-weight:600; }}
main {{ max-width:1400px; margin:0 auto; padding:20px 24px 60px; display:grid; gap:28px; }}
.rec {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; overflow-x:auto; }}
.rec p {{ color:var(--muted); font-size:13px; margin:8px 0 0; overflow-wrap:anywhere; }}
table {{ border-collapse:collapse; font-variant-numeric:tabular-nums; }}
th, td {{ padding:4px 14px 4px 0; text-align:right; border-bottom:1px solid var(--line); }} th:first-child, td:first-child {{ text-align:left; }}
figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; position:relative; }}
figure img {{ display:none; width:100%; height:auto; }}
body[data-t="light"] img.t-light, body[data-t="dark"] img.t-dark {{ display:block; }}
figcaption {{ padding:10px 16px 12px; }} .j {{ color:var(--muted); font-size:13px; margin-right:6px; }}
.n {{ position:absolute; top:10px; right:12px; background:var(--accent); color:#fff; border-radius:12px; padding:0 9px; font-weight:700; }}
@media (max-width:600px) {{ main {{ padding:12px; }} }}
</style></head>
<body data-t="{themes[0]}">
<header><h1>Ácido–base · pKa y especiación · recorrido real a 1366 × 768</h1>
<p>Titulación diprótica sintética de la importación a reabrir el ajuste, y simulación desde un proyecto vacío.</p>{buttons}</header>
<main>{table}{''.join(cards)}</main>
<script>
const bs=[...document.querySelectorAll('button')];
function set(t){{document.body.dataset.t=t;bs.forEach(b=>b.classList.toggle('on',b.dataset.t===t));}}
bs.forEach(b=>b.onclick=()=>set(b.dataset.t)); set(document.body.dataset.t);
</script></body></html>
"""
    path = out / "index.html"
    path.write_text(doc, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--size", default="1366x768")
    args = parser.parse_args()
    if not args.live:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import matplotlib

    matplotlib.use("QtAgg")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.style.theme import apply_theme
    from hmfit_gui_qt.version import APP_DOMAIN, APP_NAME, APP_ORGANIZATION

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    QCoreApplication.setOrganizationName(APP_ORGANIZATION + "-demo")
    QCoreApplication.setOrganizationDomain(APP_DOMAIN)
    QCoreApplication.setApplicationName(APP_NAME + "-demo")
    app = QApplication.instance() or QApplication(sys.argv)
    width, height = (int(v) for v in args.size.lower().split("x"))
    data_path = out / "diprotic_titration.csv"
    make_titration(data_path)
    project_path = out / "diprotic.hmab.json"
    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    runs: dict[str, list[dict]] = {}
    recovery: dict = {}
    for theme in themes:
        apply_theme(app, theme)
        walk = Walkthrough(app, out, theme, live=args.live, size=(width, height))
        walk.titration(data_path, project_path)
        walk.simulation()
        runs[theme] = walk.steps
        recovery = walk.recovery
        gif = write_gif(out, theme, walk.steps)
        if gif:
            print(f"GIF: {gif}")
    (out / "steps.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    recovery["rows"] = recovery_rows(recovery)
    (out / "recovery.json").write_text(json.dumps(recovery, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Recovery:", json.dumps(recovery))
    print(f"Storyboard: {write_storyboard(out, runs, recovery)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
