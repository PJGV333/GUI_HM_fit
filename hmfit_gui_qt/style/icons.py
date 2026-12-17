"""Monochrome line icons of HM fit, drawn from small inline SVG paths (no icon theme needed).

The icons are tinted with the theme's colours when they are created and again when the
theme changes (``refresh_icons``), so they read well in light and dark themes. They are
used next to the text of an action, never instead of it, except for the obvious
Prev / Next chevrons, which keep a tooltip.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from hmfit_gui_qt.style.tokens import ICON_SIZE

# 16 x 16 view box, round 1.4 px strokes. ``{c}`` is replaced by the colour.
_PATHS: dict[str, str] = {
    "import": '<path d="M8 2v8M5 7l3 3 3-3"/><path d="M2.5 10.5V13.5h11v-3"/>',
    "export": '<path d="M8 10V2M5 5l3-3 3 3"/><path d="M2.5 10.5V13.5h11v-3"/>',
    "reset": '<path d="M3.2 9.5a5 5 0 1 0 1.3-5.1"/><path d="M3.2 2.2v3h3"/>',
    "process": '<path d="M5 2.8l8.2 5.2L5 13.2z" fill="{c}"/>',
    "cancel": '<rect x="4" y="4" width="8" height="8" rx="1.2" fill="{c}"/>',
    "save": '<path d="M2.5 2.5h8.5l2.5 2.5v8.5h-11z"/><path d="M5 2.5V6h5.5V2.5"/><path d="M5 13.5V9.5h6v4"/>',
    "chart": '<path d="M2.5 2.5v11h11"/><path d="M5.5 10.5V8M8.5 10.5V4.5M11.5 10.5V6.5"/>',
    "folder": '<path d="M2 4V12.5h12V5.8H7.8L6.3 4z"/>',
    "image": '<rect x="2" y="3" width="12" height="10" rx="1"/><circle cx="5.6" cy="6.4" r="1.1"/>'
             '<path d="M2.6 12l3.4-3.3 2.4 2.3 2-2 3 3"/>',
    "table": '<rect x="2" y="3" width="12" height="10" rx="1"/><path d="M2 6.5h12M2 9.8h12M6.5 3v10"/>',
    "copy": '<rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1"/><path d="M3 10.6V3.5a1 1 0 0 1 1-1h6.8"/>',
    "clear": '<path d="M3 4.5h10M6.2 4.5V3h3.6v1.5M4.4 4.5l.7 9h5.8l.7-9"/>',
    "filter": '<path d="M2.5 3h11L9.2 8.2v4.4l-2.4 1.1V8.2z"/>',
    "prev": '<path d="M10 3L5 8l5 5"/>',
    "next": '<path d="M6 3l5 5-5 5"/>',
    "collapse": '<path d="M3 6l5 5 5-5"/>',
    "expand": '<path d="M9.5 2.5h4v4M13.5 2.5L9.2 6.8M6.5 13.5h-4v-4M2.5 13.5l4.3-4.3"/>',
    "lock": '<rect x="3.5" y="7" width="9" height="6.5" rx="1"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/>',
    "warning": '<path d="M8 2.2l6.2 11.3H1.8z"/><path d="M8 6.5v3.2M8 11.6v.2"/>',
    "error": '<circle cx="8" cy="8" r="6"/><path d="M5.9 5.9l4.2 4.2M10.1 5.9l-4.2 4.2"/>',
    "info": '<circle cx="8" cy="8" r="6"/><path d="M8 7.2V11M8 5v.2"/>',
    "finished": '<circle cx="8" cy="8" r="6"/><path d="M5.4 8.2l1.8 1.8 3.5-3.7"/>',
    "running": '<path d="M8 2a6 6 0 1 1-6 6"/><path d="M8 5v3l2 1.5"/>',
    "compute": '<path d="M12 3H4.5l4 5-4 5H12"/>',
    "validate": '<path d="M3 8.6l3.1 3L13 4.6"/>',
    "dataset": '<path d="M3 3.5h10M3 6.5h10M3 9.5h10M3 12.5h6"/>',
    "settings": '<circle cx="8" cy="8" r="2.2"/><path d="M8 1.8v2M8 12.2v2M1.8 8h2M12.2 8h2'
                'M3.6 3.6l1.4 1.4M11 11l1.4 1.4M3.6 12.4L5 11M11 5l1.4-1.4"/>',
    # module tabs
    "spectroscopy": '<path d="M1.5 11.5c1.4 0 2-7.5 3.4-7.5s2 9.5 3.4 9.5 1.9-6.5 3.3-6.5 1.6 3 2.9 3"/>',
    "nmr": '<path d="M1.5 13.5h13M4 13.5V9.5M6.5 13.5V3M9 13.5V7.5M11.5 13.5V5.5"/>',
    "potentiometry": '<path d="M2.5 2.5v11h11"/><path d="M4 12c3.5 0 3.8-1.2 4.6-4.2S10 4 13.5 4"/>',
    "kinetics": '<path d="M2.5 2.5v11h11"/><path d="M3.5 3.5c1.2 5 3.5 8.6 10 9"/>',
}

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="{c}" '
        'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')

ICON_NAMES = tuple(sorted(_PATHS))
_cache: dict[tuple[str, str, int, float], QPixmap] = {}


def _pixmap(name: str, color: str, size: int) -> QPixmap:
    app = QGuiApplication.instance()
    dpr = float(app.devicePixelRatio()) if app is not None else 1.0
    key = (name, color, size, dpr)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    body = _PATHS[name].replace("{c}", color)
    data = QByteArray(_SVG.format(c=color, body=body).encode("utf-8"))
    renderer = QSvgRenderer(data)
    pix = QPixmap(int(round(size * dpr)), int(round(size * dpr)))
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, pix.width(), pix.height()))
    painter.end()
    pix.setDevicePixelRatio(dpr)
    _cache[key] = pix
    return pix


def make_icon(name: str, color: str, disabled_color: str, size: int = ICON_SIZE) -> QIcon:
    icon = QIcon()
    for px_size in (size, size * 2):
        icon.addPixmap(_pixmap(name, color, px_size), QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(_pixmap(name, color, px_size), QIcon.Mode.Active, QIcon.State.Off)
        icon.addPixmap(_pixmap(name, disabled_color, px_size), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def icon(name: str, color_role: str = "text") -> QIcon:
    """Icon tinted with a colour of the current theme (``color_role`` is a token name)."""
    from hmfit_gui_qt.style.theme import current_tokens

    t = current_tokens()
    return make_icon(name, getattr(t, color_role), t.text_disabled)


def set_icon(widget, name: str, color_role: str = "text") -> None:
    """Give a button (or anything with ``setIcon``) a theme-following icon."""
    widget.setProperty("hmIcon", name)
    widget.setProperty("hmIconRole", color_role)
    widget.setIcon(icon(name, color_role))
    if hasattr(widget, "setIconSize"):
        widget.setIconSize(QSize(ICON_SIZE, ICON_SIZE))


def refresh_icons(widgets) -> None:
    """Re-tint the icons set with ``set_icon`` (called when the theme changes)."""
    from PySide6.QtWidgets import QWidget

    for widget in widgets:
        # QApplication.allWidgets() can hand back a stale wrapper whose address now holds
        # another object (seen as a QTableWidgetItem); only real widgets carry the icon.
        if not isinstance(widget, QWidget):
            continue
        name = widget.property("hmIcon")
        if name:
            widget.setIcon(icon(str(name), str(widget.property("hmIconRole") or "text")))


__all__ = ["ICON_NAMES", "icon", "make_icon", "set_icon", "refresh_icons"]
