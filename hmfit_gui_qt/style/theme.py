"""Theme of HM fit: palette, a small property-based style sheet and role helpers.

* ``apply_theme(app, mode)`` with ``mode`` in ``system`` / ``light`` / ``dark``.
  - The colours come from ``tokens.py``; the palette carries them to every native widget.
  - On KDE (Breeze) and macOS the native style is kept; elsewhere Fusion is used, because
    it follows the palette faithfully in both themes.
  - ``system`` follows the desktop colour scheme; on KDE it also keeps the desktop's own
    palette (Breeze integration) and only adds the semantic colours.
* The style sheet only styles what the palette cannot express: the primary / danger
  action buttons, status chips, semantic text labels, section headings and the splitter
  handles. Everything is selected through dynamic properties set by the helpers below,
  so no module carries its own colours.
* ``theme_manager().changed`` notifies widgets that draw with the tokens (console,
  plots) and icons are re-tinted automatically.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from hmfit_gui_qt.style.tokens import (
    ACTION_MIN_HEIGHT,
    DARK,
    LIGHT,
    LIGHT_TOKENS,
    RADIUS,
    Tokens,
    tokens_for,
)

SYSTEM = "system"
MODES = (SYSTEM, LIGHT, DARK)
SETTINGS_KEY = "ui/theme"
_NATIVE_STYLES_KEPT = ("breeze", "macos")


def build_palette(t: Tokens) -> QPalette:
    pal = QPalette()
    c = QColor
    roles = {
        QPalette.ColorRole.Window: t.window,
        QPalette.ColorRole.WindowText: t.text,
        QPalette.ColorRole.Base: t.base,
        QPalette.ColorRole.AlternateBase: t.alt_base,
        QPalette.ColorRole.ToolTipBase: t.panel,
        QPalette.ColorRole.ToolTipText: t.text,
        QPalette.ColorRole.PlaceholderText: t.text_muted,
        QPalette.ColorRole.Text: t.text,
        QPalette.ColorRole.Button: t.button,
        QPalette.ColorRole.ButtonText: t.text,
        QPalette.ColorRole.BrightText: t.error,
        QPalette.ColorRole.Highlight: t.accent,
        QPalette.ColorRole.HighlightedText: t.accent_text,
        QPalette.ColorRole.Link: t.info,
        QPalette.ColorRole.LinkVisited: t.diagnostic,
        QPalette.ColorRole.Light: t.base,
        QPalette.ColorRole.Midlight: t.panel,
        QPalette.ColorRole.Mid: t.border,
        QPalette.ColorRole.Dark: t.border_strong,
        QPalette.ColorRole.Shadow: "#000000",
    }
    for role, value in roles.items():
        pal.setColor(QPalette.ColorGroup.All, role, c(value))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, c(t.text_disabled))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, c(t.window))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, c(t.window))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, c(t.border_strong))
    pal.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, c(t.selection))
    pal.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.HighlightedText, c(t.selection_text))
    return pal


def build_stylesheet(t: Tokens) -> str:
    """The whole shared style sheet (kept short on purpose)."""
    r = RADIUS
    chips = ""
    for kind, fg, bg, border in (
        ("neutral", t.text, t.neutral_bg, t.border),
        ("running", t.info, t.info_bg, t.info),
        ("finished", t.text, t.neutral_bg, t.border_strong),
        ("warning", t.warning, t.warning_bg, t.warning),
        ("error", t.error, t.error_bg, t.error),
        ("note", t.diagnostic, t.diagnostic_bg, t.diagnostic),
    ):
        chips += (f'QFrame[hmChip="{kind}"] {{ background: {bg}; border: 1px solid {border}; '
                  f'border-radius: {r}px; }}\n'
                  f'QFrame[hmChip="{kind}"] QLabel {{ color: {fg}; background: transparent; border: none; }}\n')
    texts = "".join(
        f'QLabel[hmText="{kind}"] {{ color: {color}; }}\n'
        for kind, color in (("muted", t.text_muted), ("info", t.info), ("warning", t.warning),
                            ("error", t.error), ("diagnostic", t.diagnostic))
    )
    return f"""
/* HM fit shared style sheet: properties set by hmfit_gui_qt.style.theme helpers */
QPushButton[hmRole="primary"] {{
  color: {t.accent_text}; background: {t.accent}; border: 1px solid {t.accent_hover};
  border-radius: {r}px; padding: 4px 16px; font-weight: 600; min-height: {ACTION_MIN_HEIGHT - 10}px;
}}
QPushButton[hmRole="primary"]:hover {{ background: {t.accent_hover}; }}
QPushButton[hmRole="primary"]:disabled {{
  color: {t.text_disabled}; background: {t.window}; border: 1px solid {t.border}; font-weight: 600;
}}
QPushButton[hmRole="danger"]:enabled {{
  color: {t.accent_text}; background: {t.danger}; border: 1px solid {t.danger_border};
  border-radius: {r}px; padding: 4px 16px; font-weight: 600; min-height: {ACTION_MIN_HEIGHT - 10}px;
}}
QPushButton[hmRole="action"] {{ padding: 4px 10px; min-height: {ACTION_MIN_HEIGHT - 10}px; }}
QPushButton[hmRole="danger"]:disabled {{ padding: 4px 16px; min-height: {ACTION_MIN_HEIGHT - 10}px; }}
QGroupBox[hmActions="true"] {{
  border: none; border-top: 1px solid {t.border}; margin-top: 0px; padding-top: 6px; background: transparent;
}}
QLabel[hmHeading="panel"] {{ color: {t.heading}; font-weight: 600; padding: 2px 0px; }}
{chips}{texts}
QSplitter::handle {{ background: {t.window}; }}
QSplitter::handle:hover {{ background: {t.border}; }}
QSplitter::handle:horizontal {{ width: 5px; }}
QSplitter::handle:vertical {{ height: 5px; }}
QToolTip {{ color: {t.text}; background: {t.panel}; border: 1px solid {t.border_strong}; padding: 4px; }}
"""


class ThemeManager(QObject):
    changed = Signal(object)  # Tokens

    def __init__(self) -> None:
        super().__init__()
        self._mode = SYSTEM
        self._tokens: Tokens = LIGHT_TOKENS
        self._applied = False
        self._native_style: str | None = None
        self._native_palette: QPalette | None = None

    # ---- state ----
    def mode(self) -> str:
        return self._mode

    def tokens(self) -> Tokens:
        return self._tokens

    def is_dark(self) -> bool:
        return self._tokens.name == DARK

    def is_applied(self) -> bool:
        return self._applied

    # ---- resolution ----
    def _system_scheme(self, app) -> str:
        try:
            scheme = QGuiApplication.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return DARK
            if scheme == Qt.ColorScheme.Light:
                return LIGHT
        except Exception:
            pass
        base = self._native_palette or app.palette()
        return DARK if base.color(QPalette.ColorRole.Window).lightness() < 128 else LIGHT

    # ---- application ----
    def apply(self, app: QApplication | None = None, mode: str = SYSTEM) -> Tokens:
        app = app or QApplication.instance()
        mode = mode if mode in MODES else SYSTEM
        if self._native_style is None:
            self._native_style = app.style().name().lower() if app.style() is not None else ""
            self._native_palette = QPalette(app.palette())
        resolved = self._system_scheme(app) if mode == SYSTEM else mode
        tokens = tokens_for(resolved)
        keep_native = self._native_style in _NATIVE_STYLES_KEPT
        if not keep_native and (app.style() is None or app.style().name().lower() != "fusion"):
            app.setStyle("Fusion")
        if mode == SYSTEM and keep_native and self._native_palette is not None:
            app.setPalette(self._native_palette)       # the desktop's own palette (Breeze)
        else:
            app.setPalette(build_palette(tokens))
        app.setStyleSheet(build_stylesheet(tokens))
        self._mode, self._tokens, self._applied = mode, tokens, True
        from hmfit_gui_qt.style.icons import refresh_icons

        refresh_icons(QApplication.allWidgets())
        self.changed.emit(tokens)
        return tokens


_manager: ThemeManager | None = None


def theme_manager() -> ThemeManager:
    global _manager
    if _manager is None:
        _manager = ThemeManager()
    return _manager


def follow_theme(owner: QObject, callback) -> None:
    """Call ``callback(tokens)`` on every theme change while ``owner`` exists.

    The theme manager lives for the whole session, so its connection must not keep anything
    alive: it holds ``owner`` and a bound-method ``callback`` only weakly. A closed window that
    nobody references is then freed instead of staying alive (and being redrawn on every theme
    change) for the rest of the session. The connection is removed when ``owner`` is destroyed,
    or on the next theme change once ``owner`` or the callback's object is gone, and a callback
    whose owner is already gone is skipped, so deleted widgets are never touched.

    A bound method is held weakly: its object must be kept alive by something else (the owner
    itself, or an attribute of it), which is the case for every widget, plot controller and
    table styler in the application. Any other callable is held strongly; it must not capture
    the owner, or the owner can never be freed (pass a bound method instead of ``lambda: self.f()``).
    """
    import inspect
    import weakref

    import shiboken6

    signal = theme_manager().changed
    owner_ref = weakref.ref(owner)
    if inspect.ismethod(callback):
        callback_ref = weakref.WeakMethod(callback)
    else:
        callback_ref = lambda _cb=callback: _cb  # noqa: E731 - plain functions are kept

    def drop(*_args) -> None:
        try:
            signal.disconnect(slot)
        except (RuntimeError, TypeError):
            pass

    def slot(tokens) -> None:
        target = owner_ref()
        function = callback_ref()
        if target is None or function is None or not shiboken6.isValid(target):
            drop()
            return
        try:
            function(tokens)
        except RuntimeError:          # a child deleted in the middle of a teardown
            pass

    signal.connect(slot)
    owner.destroyed.connect(drop)


def apply_theme(app: QApplication | None = None, mode: str = SYSTEM) -> Tokens:
    return theme_manager().apply(app, mode)


def ensure_theme(app: QApplication | None = None, mode: str | None = None) -> Tokens:
    """Apply the saved (or given) theme once; later calls keep the current one."""
    manager = theme_manager()
    if manager.is_applied():
        return manager.tokens()
    if mode is None:
        from PySide6.QtCore import QSettings

        mode = str(QSettings().value(SETTINGS_KEY, SYSTEM) or SYSTEM)
    return manager.apply(app, mode)


def current_tokens() -> Tokens:
    return theme_manager().tokens()


# ---- helpers used by the shared components (never colours in the modules) ----
def repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def set_role(button: QWidget, role: str | None) -> None:
    """``primary`` (the main action), ``danger`` (Cancel while running), ``action`` or None."""
    if button.property("hmRole") != role:
        button.setProperty("hmRole", role)
        repolish(button)


def set_text_kind(label: QWidget, kind: str | None) -> None:
    """Semantic colour of a message label: muted, info, warning, error, diagnostic or None."""
    if label.property("hmText") != kind:
        label.setProperty("hmText", kind)
        repolish(label)


def set_chip(label: QWidget, kind: str | None) -> None:
    """Status chip: neutral, running, finished, warning, error, note or None."""
    if label.property("hmChip") != kind:
        label.setProperty("hmChip", kind)
        repolish(label)


def mark_section(group: QWidget) -> None:
    """Top-level section of a module panel (DATA / INPUT): bold title, normal contents."""
    group.setProperty("hmSection", True)
    title_font = group.font()
    title_font.setBold(True)
    group.setFont(title_font)
    for child in group.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
        normal = child.font()
        normal.setBold(False)
        child.setFont(normal)


__all__ = [
    "SYSTEM", "LIGHT", "DARK", "MODES", "SETTINGS_KEY", "ThemeManager", "theme_manager", "apply_theme",
    "ensure_theme", "current_tokens", "build_palette", "build_stylesheet", "repolish", "set_role",
    "set_text_kind", "set_chip", "mark_section",
]
