# SPDX-License-Identifier: GPL-3.0-or-later
"""Drives the real HM Fit window without a screen, for the pictures of the manual."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
MANUAL = ROOT / "docs/manual"
DATA = MANUAL / "data/tutorials"
# the pictures show this folder instead of the one of the person who builds the manual
WORK = Path(tempfile.gettempdir()) / "HMFit"
IMG = MANUAL / "images/gui"
SIZE = (1440, 1000)
MARK = "#b3261e"


#: made by the tutorials and not shown in the manual: the same settings as another picture, or a result given as a table
NOT_SHOWN = {"ui_ab_concentrations", "ui_full_report", "ui_kin_empty", "ui_kin_wizard_1", "ui_kin_wizard_3", "ui_kin_wizard_4", "ui_model_equations",
             "T04b_result", "T04b_steps", "T06_result", "T06b_steps", "T07_species", "T08_species", "T12_result", "T17f_result", "T17f_steps", "T17m_steps", "T17n_result",
             "T19n_steps", "T19p_result", "T19p_steps", "T20_result", "T20c_steps", "T22_species", "T22u_result", "T22u_species", "T22u_steps"}


class App:
    def __init__(self, size=SIZE):
        import shutil

        WORK.mkdir(exist_ok=True)
        for f in DATA.iterdir():
            shutil.copy(f, WORK / f.name)
        from PySide6.QtCore import QCoreApplication, QSettings
        from PySide6.QtWidgets import QApplication, QMessageBox

        QCoreApplication.setOrganizationName("HMFitManual")
        QCoreApplication.setApplicationName("HMFitManual")
        QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, tempfile.mkdtemp())
        self.app = QApplication.instance() or QApplication([])
        from hmfit_gui_qt.style import theme

        QSettings().setValue("ui/theme", "light")
        theme.apply_theme(self.app, "light")
        self.messages = []
        for kind in ("warning", "critical", "information", "question"):
            setattr(QMessageBox, kind, staticmethod(self._box(kind, QMessageBox.StandardButton.Ok)))
        from hmfit_gui_qt import main_window

        main_window.MainWindow.check_for_updates_on_startup = lambda self: None
        self.win = main_window.MainWindow()
        self.win.resize(*size)
        self.win.show()
        self.tabs = self.win._tabs
        self.pump(0.3)

    def _box(self, kind, ok):
        def box(_parent, title, text, *a, **k):
            self.messages.append((kind, str(title), str(text)))
            return ok
        return box

    def pump(self, seconds=0.15):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def module(self, index):
        self.tabs.setCurrentIndex(index)
        self.pump()
        return self.tabs.widget(index)

    def run(self, tab, timeout=300):
        """Press Process Data and wait."""
        n = len(self.messages)
        assert tab.btn_process.isEnabled(), tab.btn_process.toolTip()
        tab.btn_process.click()
        self.pump(0.2)
        t0 = time.monotonic()
        while (getattr(tab, "_worker", None) is not None or getattr(tab, "_is_running", False)) and time.monotonic() - t0 < timeout:
            self.pump(0.05)
        self.pump(0.6)
        bad = [m for m in self.messages[n:] if m[0] in ("warning", "critical")]
        assert not bad, bad

    def grab(self, widget=None, marks=(), pad=0, crop=None, start=1, scale=1.6):
        """Picture (PIL) of the window or of a widget. ``marks``: widgets framed and numbered from ``start``.
        ``crop``: widgets, or QRect of ``widget``, whose common rectangle is kept."""
        from PIL import Image
        from PySide6.QtCore import QPoint, QRect, QRectF, Qt
        from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap

        base = widget or self.win
        self.pump(0.25)
        pm = QPixmap(base.size() * scale)
        pm.setDevicePixelRatio(scale)
        pm.fill(QColor("white"))
        base.render(pm)
        rect = lambda w: QRect(w.mapTo(base, QPoint(0, 0)), w.size()) if not isinstance(w, QRect) else w
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, w in enumerate(marks, start):
            assert isinstance(w, QRect) or w.isVisibleTo(base), f"mark {i} is not visible"
            r = rect(w).adjusted(-3, -3, 3, 3).intersected(base.rect().adjusted(1, 1, -1, -1))
            p.setPen(QPen(QColor(MARK), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 4, 4)
            d = 22
            c = QRectF(min(max(r.left() - d / 2, 1), base.width() - d - 1), min(max(r.top() - d / 2, 1), base.height() - d - 1), d, d)
            p.setBrush(QColor(MARK))
            p.setPen(QPen(QColor("white"), 1.5))
            p.drawEllipse(c)
            f = QFont(self.app.font())
            f.setPixelSize(13)
            f.setBold(True)
            p.setFont(f)
            p.drawText(c, Qt.AlignmentFlag.AlignCenter, str(i))
        p.end()
        if crop:
            r = QRect()
            for w in crop:
                r = r.united(rect(w))
            r = r.adjusted(-pad, -pad, pad, pad).intersected(base.rect())
            pm = pm.copy(QRect(int(r.x() * scale), int(r.y() * scale), int(r.width() * scale), int(r.height() * scale)))
        im = pm.toImage().convertToFormat(QImage.Format.Format_RGB888)
        return Image.frombytes("RGB", (im.width(), im.height()), bytes(im.constBits()), "raw", "RGB", im.bytesPerLine())

    def write(self, name, im, out=None):
        from PIL import Image

        path = (out or IMG) / f"{name}.png"
        if name in NOT_SHOWN:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        im.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
        return path

    def shot(self, name, widget=None, marks=(), pad=0, crop=None, out=None):
        return self.write(name, self.grab(widget, marks, pad, crop), out)

    def sheet(self, name, *columns, gap=34, back=False):
        """Several pictures as one figure: ``columns`` are lists read from top to bottom, joined by arrows.
        ``back``: the last picture of the first column is the last step."""
        from PIL import Image, ImageDraw

        w = [max(i.width for i in c) for c in columns]
        h = [sum(i.height for i in c) + gap * (len(c) - 1) for c in columns]
        im = Image.new("RGB", (sum(w) + 2 * gap * (len(w) - 1) + 4, max(h) + 4), "white")
        d = ImageDraw.Draw(im)
        x = 2
        for k, c in enumerate(columns):
            y = 2
            for j, i in enumerate(c):
                im.paste(i, (x, y))
                d.rectangle((x - 1, y - 1, x + i.width, y + i.height), outline="#b9c1c9")
                if back and k == 0 and j == len(c) - 1:
                    m, r = y + i.height // 2, x + i.width
                    d.line((r + 20, m, x + w[0] + 2 * gap - 8, m), fill=MARK, width=4)
                    d.polygon(((r + 20, m - 9), (r + 20, m + 9), (r + 7, m)), fill=MARK)
                elif j:
                    m, t = x + i.width // 2, y - gap
                    d.line((m, t + 5, m, y - 12), fill=MARK, width=4)
                    d.polygon(((m - 9, y - 14), (m + 9, y - 14), (m, y - 3)), fill=MARK)
                y += i.height + gap
            x += w[k]
            if k + 1 < len(w):
                m = min(h[k], h[k + 1]) // 2
                d.line((x + 8, m, x + 2 * gap - 18, m), fill=MARK, width=4)
                d.polygon(((x + 2 * gap - 20, m - 9), (x + 2 * gap - 20, m + 9), (x + 2 * gap - 7, m)), fill=MARK)
            x += 2 * gap
        return self.write(name, im)

    def result(self, name, tab, height=780, plot=440, marks=()):
        """The plot and the results, without the panel of data, in a window small enough to be read on paper."""
        from PySide6.QtCore import QPoint, QRect

        old = self.win.size()
        self.win.resize(1180, height)
        self.pump(0.4)
        split = tab.canvas_main.parentWidget()
        while split is not None and not (type(split).__name__ == "QSplitter" and split.orientation().name == "Vertical"):
            split = split.parentWidget()
        if split is not None:
            split.setSizes([plot, height - plot])
        self.pump(0.5)
        x = min(w.mapTo(self.win, QPoint(0, 0)).x() for w in (tab.canvas_main, tab.diagnostics))
        y = tab._main_split.mapTo(self.win, QPoint(0, 0)).y()
        im = self.write(name, self.grab(crop=[QRect(x, y, self.win.width() - x, self.win.height() - y)], marks=marks))
        self.win.resize(old)
        self.pump(0.3)
        return im

    def save(self, tab, path):
        """Save results… with the file dialog answered."""
        tab._ask_results_save_path = lambda *a, **k: (str(path), "Excel (*.xlsx)")
        tab.btn_save.click()
        self.pump(0.3)
        assert Path(path).exists(), self.messages[-1:]


def equilibrium(file, comps, model, start, *, signals=None, silent=(), estimator="unconstrained", setting="Free", bounds=None, **extra):
    n = len(comps)
    free = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    cfg = {"file_path": str(WORK / file), "conc_sheet": "C", "column_names": list(comps), "receptor_label": comps[0],
           "guest_label": comps[1], "modelo": free + [list(map(float, m)) for m in model], "non_abs_species": list(silent),
           "algorithm": "Newton-Raphson", "model_settings": setting, "optimizer": "trf", "initial_k": list(start),
           "bounds": bounds or [{"min": -2.0, "max": 15.0}] * len(start), "fixed_mask": [False] * len(start), "multi_start_runs": 1}
    if signals is None:
        cfg.update(spectra_sheet="D", channels_mode="all", channels_raw="All", eps_solver_mode=estimator, weighting_mode="none")
    else:
        cfg.update(nmr_sheet="D", weights_mode="unit", signal_names=[s for s, _ in signals],
                   signal_data=[{"col_name": s, "parent": p} for s, p in signals])
    cfg.update(extra)
    return cfg
