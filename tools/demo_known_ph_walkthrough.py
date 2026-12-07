# SPDX-License-Identifier: GPL-3.0-or-later
"""Scripted walkthrough of pKa by UV-Vis and by NMR at known pH, for design review.

Drives the real main window at 1366 × 768 (both themes) and saves one screenshot per step:

* UV-Vis, from the Acid–base start page: "Determine pKa by UV-Vis" → a titration file opened by
  mistake (volume and pH only: HM fit says what it found and offers "Open in Potentiometry", which
  is shown) → the synthetic UV-Vis file (26 wavelengths, pKa₁ 4.20, pKa₂ 8.10) → spectra →
  equilibria → parameters (shared pKa, per-wavelength responses) → fit → residuals → signals →
  another wavelength shown (the fit stays current) → species vs pH → plot and results exported →
  project saved and reopened;
* NMR, from the NMR tab with the data open: "Determine pKa with these data" → pD kept → three
  deprotonation steps → parameters → fit → residuals of one resonance → signals → species vs pD
  → plot exported.

Usage (repository root, project virtual environment)::

    python tools/demo_known_ph_walkthrough.py --out /path/to/folder [--titration-csv file.csv] [--live]

File dialogs are replaced by the methods they call (``load_known_ph_file``, ``export_png``,
``export_results``, ``save_project``, ``open_project``).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from demo_acid_base_walkthrough import Walkthrough, write_gif  # noqa: E402
from make_known_ph_examples import NMR_PKA, UV_PKA, nmr as make_nmr, uvvis as make_uvvis  # noqa: E402

REACTIONS = {
    "uvvis": ["H₂L ⇌ HL⁻ + H⁺", "HL⁻ ⇌ L²⁻ + H⁺"],
    "nmr": ["H₃L ⇌ H₂L⁻ + H⁺", "H₂L⁻ ⇌ HL²⁻ + H⁺", "HL²⁻ ⇌ L³⁻ + H⁺"],
}


def make_titration_csv(path: Path) -> Path:
    """Same shape as a potentiometric export: Volume_mL and pH only."""
    import numpy as np

    v = np.round(np.arange(0.0, 2.0001, 0.04), 2)
    ph = np.round(3.33 + 7.63 * (v / 2.0) ** 0.9, 6)
    path.write_text("Volume_mL,pH\n" + "".join(f"{a:.2f},{b:.6f}\n" for a, b in zip(v, ph)), encoding="utf-8")
    return path


class KnownWalk(Walkthrough):
    def tab(self, prefix: str):
        tabs = self.window.centralWidget()
        for i in range(tabs.count()):
            if tabs.tabText(i).startswith(prefix):
                tabs.setCurrentIndex(i)
                return tabs.widget(i)
        raise KeyError(prefix)

    def record(self, technique: str) -> None:
        rec = self.ws.project.constants
        m = self.ws._known()
        self.recovery[technique] = {
            "true": UV_PKA if technique == "uvvis" else NMR_PKA,
            "fitted": list(rec.pka_steps), "se": list(rec.se_steps), "ci95": list(rec.ci95_steps),
            "rms": rec.rms, "rms_unit": rec.rms_unit, "stability": rec.stability, "n": rec.n_points, "dof": rec.dof,
            "scale": m.scale, "signals": rec.fitted_signals, "samples": sum(m.included),
        }

    # ---- UV-Vis from the start page ----
    def uvvis(self, data: Path, titration: Path, project: Path) -> None:
        J = "UV-Vis"
        self.open_window()
        ws = self.ws
        self.shot("start", J, "Start page: four ways in, each described by what the user has; the classic editor stays for advanced and multicomponent cases.")
        self.click(ws.btn_start_uvvis)
        self.shot("uv_empty", J, "UV-Vis at known pH: common route Data and signals → Equilibria → Parameters → Fit and results; the banner asks for the spectra.")
        ws.load_known_ph_file("uvvis", str(titration))
        self.pump(200)
        self.shot("uv_titration_file", J, f"{titration.name} opened by the UV-Vis route: HM fit says it found Volume_mL (a titrant volume) and pH but no absorbance, offers Open in Potentiometry and lets the assignment be corrected. The volume is not taken as absorbance.")
        self.click(ws.known_panel.btn_potentiometry)
        self.shot("uv_to_potentiometry", J, "Open in Potentiometry: the same file as a titration (volume and pH already assigned).")
        ws.stack.setCurrentIndex(0)
        self.pump()
        self.click(ws.btn_start_uvvis)
        ws.load_known_ph_file("uvvis", str(data))
        self.pump(200)
        self.shot("uv_data", J, "Synthetic UV-Vis file: pH of each sample and 26 wavelengths recognised; editable assignment and samples; absorbance against pH at the wavelength shown.")
        ws.show_view("spectra")
        self.shot("uv_spectra", J, "Spectra of the samples coloured by pH; ticks mark the wavelengths included in the fit, the line the one shown.")
        ws._go_to_step("chemistry")
        self.shot("uv_equilibria", J, "Equilibria: deprotonation steps by hand or from an example; each pKa with its reaction.")
        ws._go_to_step("parameters")
        self.shot("uv_parameters", J, "Parameters: the pKa are shared by every wavelength included; each wavelength has its own absorbance per species, solved by the core.")
        self.click(ws.btn_process)
        self.wait_fit()
        self.record("uvvis")
        self.shot("uv_fit", J, "Fit: absorbance at the wavelength shown against pH, observations as markers and the prediction as a thin dashed line; pKa marked.")
        ws.show_view("residuals")
        self.shot("uv_residuals", J, "Residuals at that wavelength, with its RMS.")
        ws.bottom_tabs.setCurrentIndex(1)
        self.shot("uv_signals", J, "Signals tab: each wavelength's own responses (absorbance of H₂L, HL⁻, L²⁻) and residual RMS; a row shows that signal.")
        ws.combo_shown.setCurrentIndex(ws.combo_shown.findData(ws._known().channel_labels.index("320 nm")))
        ws.combo_shown.activated.emit(ws.combo_shown.currentIndex())
        ws.show_view("fit")
        self.shot("uv_fit_320", J, "Another wavelength shown (320 nm): the fit stays current; only data, signals included or equilibria mark it out of date.")
        ws.bottom_tabs.setCurrentIndex(0)
        ws.show_view("species")
        self.shot("uv_species", J, "Species distribution with the pH range of the samples shaded and the pKa marked.")
        ws.show_view("fit")
        ws.export_png(str(self.out / f"uvvis_fit_320nm_{self.theme}.png"))
        ws.export_results(str(self.out / f"uvvis_results_{self.theme}.xlsx"))
        ws.save_project(str(project))
        self.window.close()
        self.pump(100)
        self.open_window()
        self.ws.open_project(str(project))
        self.pump(200)
        self.shot("uv_reopen", J, "Project reopened in a new window: signals included, the wavelength shown, the model and the fit come back.")
        self.window.close()
        self.pump(100)

    # ---- NMR from the NMR tab ----
    def nmr(self, data: Path) -> None:
        J = "NMR"
        self.open_window()
        nmr = self.tab("NMR")
        nmr._set_file_path(str(data))
        nmr.combo_conc_sheet.setCurrentText("Conditions")
        nmr.combo_shift_sheet.setCurrentText("Shifts")
        self.pump(200)
        self.shot("nmr_tab", J, "NMR tab with the data open (Shifts and Conditions sheets): «Determine pKa with these data».")
        self.click(nmr.btn_determine_pka)
        ws = self.ws
        self.shot("nmr_data", J, "Acid–base opens with the same file, sheets and resonances; the pD column is recognised and the scale kept (pKa on the pD scale, no conversion).")
        ws._go_to_step("chemistry")
        ws.use_template("triprotic")      # "Start from an example" › Triprotic acid H₃L
        self.pump()
        self.shot("nmr_equilibria", J, "Equilibria from the example “Triprotic acid H₃L”: three deprotonation steps, each pKa with its reaction; editable.")
        ws._go_to_step("parameters")
        self.shot("nmr_parameters", J, "Parameters: three pKa shared by the four resonances; four limiting shifts per resonance.")
        self.click(ws.btn_process)
        self.wait_fit()
        self.record("nmr")
        ws.combo_shown.setCurrentIndex(ws.combo_shown.findData(ws._known().channel_labels.index("Hb")))
        ws.combo_shown.activated.emit(ws.combo_shown.currentIndex())
        ws.show_view("fit")
        self.shot("nmr_fit", J, "Fit: δ (ppm) of Hb against pD, markers and a thin dashed prediction.")
        ws.show_view("residuals")
        self.shot("nmr_residuals", J, "Residuals of Hb.")
        ws.bottom_tabs.setCurrentIndex(1)
        self.shot("nmr_signals", J, "Signals tab: limiting shift of each species at each resonance, and residuals per resonance.")
        ws.bottom_tabs.setCurrentIndex(0)
        ws.show_view("species")
        self.shot("nmr_species", J, "Species distribution against pD with the pD range of the samples shaded.")
        ws.show_view("fit")
        ws.export_png(str(self.out / f"nmr_fit_Hb_{self.theme}.png"))
        ws.export_results(str(self.out / f"nmr_results_{self.theme}.xlsx"))
        self.window.close()
        self.pump(100)


def recovery_rows(rec: dict, technique: str) -> list[dict]:
    """Generating vs fitted, deprotonation order; inclusion computed from the raw bounds."""
    rows = []
    for i, (true, fitted, se, ci) in enumerate(zip(rec["true"], rec["fitted"], rec["se"], rec["ci95"])):
        lo, hi = (float(ci[0]), float(ci[1])) if ci else (float("nan"), float("nan"))
        rows.append({"label": f"pKa{'₁₂₃₄'[i]}", "reaction": REACTIONS[technique][i], "true": float(true),
                     "fitted": float(fitted), "se": None if se is None else float(se), "ci_lo": lo, "ci_hi": hi,
                     "contains": bool(lo <= float(true) <= hi), "z": (float(fitted) - float(true)) / float(se) if se else None})
    return rows


def storyboard(out: Path, runs: dict[str, list[dict]], recovery: dict) -> Path:
    themes = list(runs)
    first = runs[themes[0]]
    tables = ""
    for tech, title in (("uvvis", "UV-Vis · 26 longitudes de onda · pH"), ("nmr", "RMN · 4 resonancias · pD")):
        rec = recovery[tech]
        body = ""
        for r in recovery_rows(rec, tech):
            body += (f"<tr><td>{html.escape(r['label'])} · {html.escape(r['reaction'])}</td><td>{r['true']:.2f}</td>"
                     f"<td>{r['fitted']:.6f}</td><td>{r['se']:.6f}</td><td>{r['ci_lo']:.6f}</td><td>{r['ci_hi']:.6f}</td>"
                     f"<td>{'sí' if r['contains'] else 'no'}</td><td>{r['z']:+.2f}</td></tr>")
        tables += (f"<section class='rec'><h2>{html.escape(title)}</h2><table><thead><tr><th>Constante · equilibrio</th>"
                   f"<th>Generador</th><th>Ajustado</th><th>SE (1σ)</th><th>IC 95 % inf.</th><th>IC 95 % sup.</th>"
                   f"<th>¿IC contiene el generador?</th><th>(ajustado − generador)/SE</th></tr></thead><tbody>{body}</tbody></table>"
                   f"<p>RMS {rec['rms']:.5f} {html.escape(rec['rms_unit'])} · N = {rec['n']} · dof = {rec['dof']} · "
                   f"estabilidad {html.escape(str(rec['stability']))} · escala {html.escape(rec['scale'])} · "
                   f"{rec['samples']} muestras · señales: {html.escape(', '.join(rec['signals'][:8]))}"
                   f"{' …' if len(rec['signals']) > 8 else ''}. Inclusión calculada con los límites sin redondear.</p></section>")
    cards = []
    for i, step in enumerate(first):
        imgs = "".join(f'<img class="t-{t}" src="{html.escape(runs[t][i]["file"])}" alt="{html.escape(step["caption"])}" loading="lazy">'
                       for t in themes)
        cards.append(f'<figure><div class="n">{i + 1}</div>{imgs}<figcaption><span class="j">{html.escape(step["journey"])}</span> '
                     f'{html.escape(step["caption"])}</figcaption></figure>')
    buttons = "".join(f'<button data-t="{t}">{ {"light": "Claro", "dark": "Oscuro"}.get(t, t) }</button>' for t in themes)
    exports = "".join(f'<figure class="exp"><img src="{n}" alt="{n}"><figcaption>{n}</figcaption></figure>'
                      for n in ("uvvis_fit_320nm_light.png", "nmr_fit_Hb_light.png") if (out / n).exists())
    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>HM Fit · pKa por UV-Vis y RMN · recorrido</title>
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
figure.exp img {{ display:block; background:#fff; }}
.exports {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:16px; }}
body[data-t="light"] img.t-light, body[data-t="dark"] img.t-dark {{ display:block; }}
figcaption {{ padding:10px 16px 12px; }} .j {{ color:var(--muted); font-size:13px; margin-right:6px; }}
.n {{ position:absolute; top:10px; right:12px; background:var(--accent); color:#fff; border-radius:12px; padding:0 9px; font-weight:700; }}
</style></head>
<body data-t="{themes[0]}">
<header><h1>pKa por UV-Vis y RMN a pH conocido · recorrido real a 1366 × 768</h1>
<p>UV-Vis desde Ácido–base; RMN desde su pestaña con los datos abiertos.</p>{buttons}</header>
<main>{tables}<section class='rec'><h2>Gráficas exportadas (estilo de publicación)</h2><div class="exports">{exports}</div></section>{''.join(cards)}</main>
<script>
const bs=[...document.querySelectorAll('header button')];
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
    parser.add_argument("--titration-csv", default="")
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
    size = tuple(int(v) for v in args.size.lower().split("x"))
    uv, nmr_path = make_uvvis(out), make_nmr(out)
    titration = Path(args.titration_csv) if args.titration_csv else make_titration_csv(out / "Diprotico_385_760.csv")
    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    runs: dict[str, list[dict]] = {}
    recovery: dict = {}
    for theme in themes:
        apply_theme(app, theme)
        walk = KnownWalk(app, out, theme, live=args.live, size=size)
        walk.uvvis(uv, titration, out / "uvvis.hmab.json")
        walk.nmr(nmr_path)
        runs[theme] = walk.steps
        recovery = walk.recovery
        gif = write_gif(out, theme, walk.steps)
        if gif:
            print(f"GIF: {gif}")
    for tech in recovery:
        recovery[tech]["rows"] = recovery_rows(recovery[tech], tech)
    (out / "steps.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "recovery.json").write_text(json.dumps(recovery, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("Recovery:", json.dumps(recovery, default=str)[:2000])
    print(f"Storyboard: {storyboard(out, runs, recovery)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
