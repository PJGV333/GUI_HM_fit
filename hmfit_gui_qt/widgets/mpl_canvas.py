from __future__ import annotations

import base64
import io

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT


EMPTY_MESSAGE = "No plot yet. Process Data to draw the results."


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, *, follow_theme: bool = True) -> None:
        # follow_theme is accepted for compatibility: every canvas follows the theme.
        self.figure = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)
        if parent is not None:
            self.setParent(parent)
        self._message: str | None = None
        from hmfit_gui_qt.style.theme import follow_theme

        follow_theme(self, self._on_theme_changed)
        self.clear()

    @staticmethod
    def _tokens():
        from hmfit_gui_qt.style.theme import current_tokens

        return current_tokens()

    def _on_theme_changed(self, _tokens) -> None:
        # Plots drawn by a PlotController are redrawn by it; messages and images here.
        from hmfit_gui_qt.style.plots import style_figure

        style_figure(self.figure, self._tokens())
        if self._message is not None:
            self.show_message(self._message)
        else:
            self.draw_idle()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        # Plots are laid out for the canvas size at draw time; lay them out again for the
        # new size so titles and tick labels are not clipped. Debounced: a splitter drag
        # or a window resize sends many events, and one layout + draw at the end suffices
        # (tight_layout never changes the widget size, so no resize/draw cycle is possible).
        timer = getattr(self, "_relayout_timer", None)
        if timer is None:
            from PySide6.QtCore import QTimer

            timer = self._relayout_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(120)
            timer.timeout.connect(self._relayout)
        timer.start()

    def _relayout(self) -> None:
        if self._message is None and self.ax.has_data() and self.ax.axison:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    self.figure.tight_layout(pad=1.2)
                except Exception:
                    pass
            self.draw_idle()

    def clear(self) -> None:
        """Empty state: a short message instead of blank 0-1 axes."""
        self.show_message(EMPTY_MESSAGE)

    def show_image_base64(self, png_base64: str, *, title: str | None = None) -> None:
        raw = base64.b64decode(str(png_base64))
        img = None
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(raw)).convert("RGBA")
        except Exception:
            import matplotlib.image as mpimg

            img = mpimg.imread(io.BytesIO(raw), format="png")

        from hmfit_gui_qt.style.plots import style_figure

        self._message = None
        self.ax.clear()
        style_figure(self.figure, self._tokens())
        self.ax.set_facecolor(self._tokens().plot_bg)
        self.ax.imshow(img)
        self.ax.axis("off")
        if title:
            self.ax.set_title(str(title), color=self._tokens().plot_text)
            self.figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92)
        else:
            self.figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
        self.draw_idle()

    def show_message(self, message: str) -> None:
        from hmfit_gui_qt.style.plots import style_figure

        t = self._tokens()
        self._message = str(message)
        self.ax.clear()
        style_figure(self.figure, t)
        self.ax.axis("off")
        self.ax.text(
            0.5,
            0.5,
            str(message),
            transform=self.ax.transAxes,
            ha="center",
            va="center",
            color=t.text_muted,
            fontsize=10,
        )
        self.draw_idle()


class NavigationToolbar(NavigationToolbar2QT):
    pass
