# SPDX-License-Identifier: GPL-3.0-or-later
"""Scripted walkthrough of the Kinetics module, for design review.

Drives the real window (real buttons, import wizard and fits) through two journeys and
saves one screenshot per step:

* first time: open Kinetics, import ``run1``, write the mechanism, enter the
  concentrations, fit, read the warnings next to the result, inspect the residuals,
  refit with multi-start and inspect the residuals again;
* experienced user: open a complete configuration (saved by the first journey) and fit.

Usage (from the repository root, with the project's virtual environment)::

    python tools/demo_kinetics_walkthrough.py --out /path/to/folder            # both themes, offscreen
    python tools/demo_kinetics_walkthrough.py --out /path/to/folder --live     # watch it on screen

The output folder receives ``run1.csv`` (synthetic A -> B -> C data, the recipe of the
kinetics GUI tests), ``run1_kinetics.json`` (the complete configuration), the PNG steps
per theme, ``walkthrough_<theme>.gif`` and ``index.html`` (storyboard).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_run1(path: Path) -> None:
    import numpy as np

    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    model = KineticsModel(parse_mechanism("species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"))
    t = np.linspace(0.0, 600.0, 40)
    C = model.solve_concentrations(t, {"A": 1e-3, "B": 0.0, "C": 0.0}, {"k1": 0.05, "k2": 0.004})
    rng = np.random.default_rng(3)
    D = C @ ((rng.random((3, 6)) + 0.2) * 1000.0) + rng.normal(0.0, 2e-3, (40, 6))
    wavelengths = [320, 360, 400, 440, 480, 520]
    with open(path, "w", encoding="utf-8") as f:
        f.write("time," + ",".join(str(w) for w in wavelengths) + "\n")
        for i, ti in enumerate(t):
            f.write(f"{ti:.4g}," + ",".join(f"{v:.6f}" for v in D[i]) + "\n")


class Walkthrough:
    def __init__(self, app, out: Path, theme: str, *, live: bool, size: tuple[int, int]) -> None:
        self.app = app
        self.out = out
        self.theme = theme
        self.live = live
        self.size = size
        self.steps: list[dict] = []
        self.window = None
        self.tab = None

    # ---- helpers ----
    def pump(self, ms: int = 0) -> None:
        from PySide6.QtTest import QTest

        for _ in range(25):
            self.app.processEvents()
        if ms:
            QTest.qWait(ms)

    def pause(self) -> None:
        self.pump(1400 if self.live else 0)

    def click(self, widget) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        assert widget.isVisible() and widget.isEnabled(), f"cannot click {widget.text() if hasattr(widget, 'text') else widget}"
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
            if tabs.tabText(i) == "Kinetics":
                tabs.setCurrentIndex(i)
                self.tab = tabs.widget(i)
        self.window = win
        self.pump(300)
        return win

    def shot(self, key: str, journey: str, caption: str, *, dialog=None) -> None:
        from PySide6.QtGui import QColor, QPainter

        self.pump(150)
        image = self.window.grab().toImage()
        if dialog is not None:
            painter = QPainter(image)
            painter.fillRect(image.rect(), QColor(0, 0, 0, 90))
            dlg = dialog.grab().toImage()
            x = (image.width() - dlg.width()) // 2
            y = (image.height() - dlg.height()) // 2
            painter.drawImage(x, y, dlg)
            painter.end()
        name = f"{len(self.steps) + 1:02d}_{key}_{self.theme}.png"
        image.save(str(self.out / name))
        self.steps.append({"key": key, "journey": journey, "caption": caption, "file": name})
        print(f"[{self.theme}] {name}: {caption}")
        self.pause()

    def wait_fit(self, timeout: float = 180.0) -> None:
        t0 = time.time()
        self.pump(50)
        while (self.tab._is_running or self.tab._worker is not None) and time.time() - t0 < timeout:
            self.pump(30)
        self.pump(200)
        if self.tab._is_running:
            raise RuntimeError("fit did not finish in time")

    # ---- journeys ----
    def first_time(self, data_path: Path, config_path: Path) -> None:
        from PySide6.QtWidgets import QDialog

        from hmfit.kinetics.gui.import_wizard import ImportWizard

        journey = "Primera vez"
        self.open_window()
        tab = self.tab
        self.shot("open", journey, "Se abre Kinetics: las cinco etapas arriba, el aviso dice qué falta y la "
                  "gráfica invita a importar.")

        walk = self

        def scripted_exec(wizard):
            wizard.resize(780, 560)
            wizard.show()
            walk.pump(100)
            walk.shot("wizard_kind", journey, "Import data…: el asistente pregunta qué contiene cada columna "
                      "(paso 1 de 4).", dialog=wizard)
            walk.click(wizard._btn_next)
            wizard.load_paths([str(data_path)])
            walk.pump()
            walk.shot("wizard_file", journey, "Paso 2: se elige run1.csv y la tabla muestra cómo se lee "
                      "(tiempo y una señal por columna).", dialog=wizard)
            walk.click(wizard._btn_next)
            walk.shot("wizard_channels", journey, "Paso 3: canales a ajustar, todos marcados por defecto.",
                      dialog=wizard)
            walk.click(wizard._btn_next)
            wizard._metadata_editor.concentration_unit_edit.setText("M")
            walk.pump()
            walk.shot("wizard_details", journey, "Paso 4: nombre y unidades (aquí la unidad de concentración, M).",
                      dialog=wizard)
            walk.click(wizard._btn_finish)
            return QDialog.DialogCode.Accepted

        original_exec = ImportWizard.exec
        ImportWizard.exec = scripted_exec
        try:
            self.click(tab.btn_import_dataset)
        finally:
            ImportWizard.exec = original_exec
        self.shot("imported", journey, "Importado: la tarjeta resume run1 (40 tiempos × 6 canales, rangos y "
                  "unidades) y la gráfica ya muestra los datos. El aviso pide el mecanismo.")

        self.click(tab.banner.btn_action)  # "Go to mechanism"
        from hmfit_gui_qt.widgets.mechanism_builder import MECHANISM_TEMPLATES

        idx = next(i for i, (label, _t) in enumerate(MECHANISM_TEMPLATES) if label.startswith("Consecutive"))
        tab.model_opt_plots.use_template(idx)   # Use template ▾ > Consecutive (editable afterwards)
        self.pump()
        self.shot("mechanism", journey, "«Go to mechanism» lleva al editor; se parte del ejemplo A → B → C. "
                  "El aviso propone validarlo.")

        self.click(tab.banner.btn_action)  # "Validate now"
        self.shot("validated", journey, "Validado: aparecen las especies junto al dataset y la etapa 3 "
                  "señala que faltan las concentraciones iniciales.")

        self.click(tab.banner.btn_action)  # "Enter concentrations"
        spin = tab.model_opt_plots.y0_table.cellWidget(0, 1)
        spin.setValue(1.0e-3)
        self.pump()
        self.shot("ready", journey, "«Enter concentrations» pone el foco en [A]₀; con 0.001 M todo está "
                  "listo y Process Data se activa.")

        self.click(tab.btn_process)
        self.wait_fit()
        self.shot("result_warn", journey, "Primer ajuste: el resultado muestra métricas, parámetros con unidades "
                  "y los avisos importantes (detalle en Console).")

        self.click(tab.btn_inspect_residuals)
        self.shot("residuals_warn", journey, "Inspect residuals: residuos estructurados al inicio; el ajuste "
                  "cayó en un mínimo local.")

        self.click(tab.workflow.step_button("parameters"))
        mop = tab.model_opt_plots
        mop.chk_multistart.setChecked(True)
        mop.edit_multistart.setText("10")
        self.pump()
        self.shot("multistart", journey, "Etapa 4 (acceso directo): estimaciones iniciales y opciones; se "
                  "activa Multi-start con 10 arranques.")

        self.click(tab.btn_process)
        self.wait_fit()
        self.shot("result_ok", journey, "Nuevo ajuste: k1 ≈ 0.049 s⁻¹ y k2 ≈ 0.0041 s⁻¹, RMS al nivel del ruido.")

        self.click(tab.btn_inspect_residuals)
        self.shot("residuals_ok", journey, "Residuos sin estructura: fin del recorrido.")

        assert tab.save_config_to(str(config_path))
        self.window.close()
        self.pump()

    def experienced(self, config_path: Path) -> None:
        journey = "Usuario experto"
        self.open_window()
        tab = self.tab
        tab.open_config(str(config_path))  # what Open config… / Ctrl+O does after the file dialog
        self.pump()
        self.shot("config_open", journey, "Open config… (Ctrl+O) con la configuración completa: datos, "
                  "mecanismo, concentraciones y opciones. Todas las etapas en verde; Process Data listo.")
        self.click(tab.btn_process)
        self.wait_fit()
        self.shot("config_result", journey, "Un clic en Process Data: el mismo resultado.")
        self.click(tab.btn_inspect_residuals)
        self.shot("config_residuals", journey, "Residuos.")
        self.window.close()
        self.pump()


def write_gif(out: Path, theme: str, steps: list[dict]) -> Path | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None
    frames = []
    font = None
    for candidate in ("DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(candidate, 17)
            break
        except Exception:
            continue
    font = font or ImageFont.load_default()
    for i, step in enumerate(steps, 1):
        img = Image.open(out / step["file"]).convert("RGB")
        bar = 46
        canvas = Image.new("RGB", (img.width, img.height + bar), (24, 26, 32))
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        text = f"{i}/{len(steps)} · {step['journey']} — {step['caption']}"
        draw.text((14, img.height + 13), text, fill=(235, 237, 242), font=font)
        frames.append(canvas.quantize(colors=200, method=Image.Quantize.MEDIANCUT))
    path = out / f"walkthrough_{theme}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=3200, loop=0, optimize=True)
    return path


def write_storyboard(out: Path, runs: dict[str, list[dict]]) -> Path:
    import html

    themes = list(runs)
    first = runs[themes[0]]
    cards = []
    for i, step in enumerate(first):
        imgs = "".join(
            f'<img class="t-{t}" src="{html.escape(runs[t][i]["file"])}" alt="{html.escape(step["caption"])}" loading="lazy">'
            for t in themes
        )
        cards.append(
            f'<figure><div class="n">{i + 1}</div>{imgs}'
            f'<figcaption><span class="j">{html.escape(step["journey"])}</span> {html.escape(step["caption"])}'
            f"</figcaption></figure>"
        )
    buttons = "".join(f'<button data-t="{t}">{ {"light": "Claro", "dark": "Oscuro"}.get(t, t) }</button>' for t in themes)
    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>HM Fit · Kinetics · recorrido</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ color-scheme: light dark; --bg:light-dark(#f4f5f7,#15171c); --fg:light-dark(#1b1d23,#e6e8ee);
  --muted:light-dark(#5f6673,#9aa1b0); --card:light-dark(#fff,#1e2129); --line:light-dark(#d9dce2,#323642);
  --accent:light-dark(#1f5fbf,#6ea2ff); }}
:root[data-theme=light] {{ color-scheme:light; }} :root[data-theme=dark] {{ color-scheme:dark; }}
* {{ box-sizing:border-box; min-width:0; }}
@media (max-width:600px) {{ header {{ flex-wrap:wrap; }} main {{ padding:12px; }} }}
body {{ margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--fg); }}
header {{ position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line); padding:14px 24px; display:flex; gap:16px; align-items:center; z-index:1; }}
h1 {{ font-size:18px; margin:0; }} header p {{ margin:0; color:var(--muted); flex:1; }}
button {{ font:inherit; padding:5px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }}
button.on {{ border-color:var(--accent); color:var(--accent); font-weight:600; }}
main {{ max-width:1400px; margin:0 auto; padding:20px 24px 60px; display:grid; gap:28px; }}
figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; position:relative; }}
figure img {{ display:none; width:100%; height:auto; }}
body[data-t="light"] img.t-light, body[data-t="dark"] img.t-dark {{ display:block; }}
figcaption {{ padding:10px 16px 12px; }} .j {{ color:var(--muted); font-size:13px; margin-right:6px; }}
.n {{ position:absolute; top:10px; right:12px; background:var(--accent); color:#fff; border-radius:12px; padding:0 9px; font-weight:700; }}
</style></head>
<body data-t="{themes[0]}">
<header><h1>Kinetics · recorrido real a 1366 × 768</h1>
<p>De abrir el módulo a inspeccionar residuos, y apertura directa de una configuración completa.</p>{buttons}</header>
<main>{''.join(cards)}</main>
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
    parser.add_argument("--out", required=True, help="folder for screenshots, data and storyboard")
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    parser.add_argument("--live", action="store_true", help="show the window and pause between steps")
    parser.add_argument("--size", default="1366x768", help="window size, e.g. 1366x768")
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
    # Separate settings so the demo never touches the user's saved theme.
    QCoreApplication.setOrganizationName(APP_ORGANIZATION + "-demo")
    QCoreApplication.setOrganizationDomain(APP_DOMAIN)
    QCoreApplication.setApplicationName(APP_NAME + "-demo")
    app = QApplication.instance() or QApplication(sys.argv)
    width, height = (int(v) for v in args.size.lower().split("x"))

    data_path = out / "run1.csv"
    make_run1(data_path)
    config_path = out / "run1_kinetics.json"
    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    runs: dict[str, list[dict]] = {}
    for theme in themes:
        apply_theme(app, theme)
        walk = Walkthrough(app, out, theme, live=args.live, size=(width, height))
        walk.first_time(data_path, config_path)
        walk.experienced(config_path)
        runs[theme] = walk.steps
        gif = write_gif(out, theme, walk.steps)
        if gif:
            print(f"GIF: {gif}")
    (out / "steps.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Storyboard: {write_storyboard(out, runs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
