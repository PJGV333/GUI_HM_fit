"""Mechanism editor of the Kinetics module: a reaction table and the text, kept in step.

The text is what the core parses (``hmfit.kinetics.mechanism_editor.parser``); the
reaction table is another view of the same text:

* editing the table rewrites the text (incomplete rows are written as they are, so the
  validation points at them instead of dropping them);
* editing the text rebuilds the table when the table is shown again; lines the table
  cannot show (temperature models, comments, unrecognised lines) are kept verbatim.

Only what the core supports is offered: mass-action steps, irreversible (``->``) or
reversible (``<->``), integer stoichiometric coefficients, constant ("fixed") species,
and the Arrhenius / Eyring temperature models, which are edited in the text.

``describe_model`` reads a validated :class:`KineticsModel` - the object the optimizer
integrates - and states every elementary rate law and species balance, so what HM fit
understood can be checked against what was meant.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.style.theme import current_tokens, follow_theme, set_text_kind

MECHANISM_TEMPLATES = [
    ("First order: A -> B", "species: A, B\nA -> B ; k1\n"),
    ("Consecutive: A -> B -> C", "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"),
    ("Reversible: A <-> B", "species: A, B\nA <-> B ; kf, kr\n"),
    ("Second order: A + B -> P", "species: A, B, P\nA + B -> P ; k\n"),
    ("Pseudo-first order (B constant): A + B -> P", "species: A, B, P\nfixed: B\nA + B -> P ; k\n"),
    ("Binding: H + G <-> HG", "species: H, G, HG\nH + G <-> HG ; k_on, k_off\n"),
    ("Binding then reaction: A + B <-> C -> D", "species: A, B, C, D\nA + B <-> C ; kf, kr\nC -> D ; k2\n"),
    ("Michaelis-Menten: E + S <-> ES -> E + P",
     "species: E, S, ES, P\nE + S <-> ES ; k1, km1\nES -> E + P ; kcat\n"),
    ("Arrhenius (datasets at several temperatures)",
     "species: A, B\nA -> B ; k1\narrhenius: k1(A=A1, Ea=Ea1)\n"),
]

SYNTAX_EXAMPLE = (
    "species: H, G, HG        # every species, in order\n"
    "H + G <-> HG ; k_on, k_off   # reversible: two constants\n"
    "HG -> P ; k2             # irreversible: one constant\n"
    "fixed: S                 # constant concentration (optional)"
)

_TERM_RE = re.compile(r"^\s*(\d+)?\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")
_LINE_RE = re.compile(r"\bline (\d+)", re.IGNORECASE)
ARROW_IRREVERSIBLE = "->"
ARROW_REVERSIBLE = "<->"


# ---------------------------------------------------------------------------------------
# Draft: a lenient reading of the mechanism text, and its writing back
# ---------------------------------------------------------------------------------------
@dataclass
class ReactionRow:
    reactants: str = ""
    products: str = ""
    reversible: bool = False
    k_forward: str = ""
    k_reverse: str = ""

    def is_empty(self) -> bool:
        return not any(s.strip() for s in (self.reactants, self.products, self.k_forward, self.k_reverse))

    def to_line(self) -> str:
        arrow = ARROW_REVERSIBLE if self.reversible else ARROW_IRREVERSIBLE
        ks = [self.k_forward.strip()]
        if self.reversible:
            ks.append(self.k_reverse.strip())
        k_text = ", ".join(ks) if any(ks) else ""
        left = _normalize_side(self.reactants)
        right = _normalize_side(self.products)
        return f"{left} {arrow} {right} ; {k_text}".replace("  ", " ").strip()


@dataclass
class MechanismDraft:
    species: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    rows: list[ReactionRow] = field(default_factory=list)
    # Lines the table does not show, kept verbatim: temperature models, comments, others.
    kept_lines: list[str] = field(default_factory=list)
    unrecognized: list[tuple[int, str]] = field(default_factory=list)


def _normalize_side(side: str) -> str:
    parts = [p.strip() for p in str(side or "").split("+")]
    parts = [" ".join(p.split()) for p in parts if p]
    return " + ".join(parts)


def _split_list(raw: str) -> list[str]:
    return [item.strip() for item in str(raw or "").split(",") if item.strip()]


def side_species(side: str) -> list[str]:
    """Species names of one side ('2 A + B' -> ['A', 'B']); incomplete terms are skipped."""
    out = []
    for part in str(side or "").split("+"):
        match = _TERM_RE.match(part)
        if match and match.group(2) not in out:
            out.append(match.group(2))
    return out


def draft_from_text(text: str) -> MechanismDraft:
    draft = MechanismDraft()
    in_temp_block = False
    for line_num, raw in enumerate(str(text or "").splitlines(), start=1):
        stripped = raw.split("#", 1)[0].strip()
        lower = stripped.lower()
        if not stripped:
            if raw.strip():                    # a comment line
                draft.kept_lines.append(raw.rstrip())
            in_temp_block = False
            continue
        if lower.startswith("species:"):
            draft.species = _split_list(stripped.split(":", 1)[1])
            in_temp_block = False
            continue
        if lower.startswith("fixed:"):
            draft.fixed += [s for s in _split_list(stripped.split(":", 1)[1]) if s not in draft.fixed]
            in_temp_block = False
            continue
        if lower.startswith(("arrhenius:", "eyring:")):
            draft.kept_lines.append(raw.rstrip())
            in_temp_block = not stripped.split(":", 1)[1].strip()
            continue
        if "->" in stripped:
            in_temp_block = False
            body, _, ks = stripped.partition(";")
            reversible = "<->" in body
            left, _, right = body.partition(ARROW_REVERSIBLE if reversible else ARROW_IRREVERSIBLE)
            k_list = _split_list(ks)
            draft.rows.append(ReactionRow(
                reactants=_normalize_side(left), products=_normalize_side(right), reversible=reversible,
                k_forward=k_list[0] if k_list else "", k_reverse=k_list[1] if len(k_list) > 1 else "",
            ))
            continue
        if in_temp_block:
            draft.kept_lines.append(raw.rstrip())
            continue
        draft.kept_lines.append(raw.rstrip())
        draft.unrecognized.append((line_num, raw.strip()))
    return draft


def text_from_draft(draft: MechanismDraft) -> str:
    """Mechanism text for ``draft``; the species line lists the species the rows use."""
    used: list[str] = []
    for row in draft.rows:
        for name in side_species(row.reactants) + side_species(row.products):
            if name not in used:
                used.append(name)
    fixed = [s for s in draft.fixed if s]
    for name in fixed:
        if name not in used:
            used.append(name)
    # Keep the declared order of the species that are still used, then the new ones.
    ordered = [s for s in draft.species if s in used] + [s for s in used if s not in draft.species]
    lines = []
    if ordered:
        lines.append("species: " + ", ".join(ordered))
    if fixed:
        lines.append("fixed: " + ", ".join(fixed))
    for row in draft.rows:
        if not row.is_empty():
            lines.append(row.to_line())
    lines += [line for line in draft.kept_lines]
    return "\n".join(lines) + ("\n" if lines else "")


def error_line(message: str) -> int | None:
    match = _LINE_RE.search(str(message or ""))
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------------------
# What the engine understood
# ---------------------------------------------------------------------------------------
_SUB = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def _conc(name: str, fixed: set[str]) -> str:
    return f"[{name}]" + ("<sub>fixed</sub>" if name in fixed else "")


def _side_text(side: Mapping[str, int]) -> str:
    return " + ".join((f"{c} " if c != 1 else "") + s for s, c in side.items())


def describe_model(model: Any, units: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Elementary steps, rate laws and balances of a validated ``KineticsModel``.

    Everything is read from the model object the optimizer integrates (``reactions`` after
    the reversible steps are expanded, the stoichiometric matrix ``S`` and the temperature
    models), not from the text.
    """
    raw_units = [str(v) for v in dict(units or {}).values() if v]
    units = {k: _short_unit(v) for k, v in dict(units or {}).items()}
    unit_notes = []
    if any("concentration unit unspecified" in v for v in raw_units):
        unit_notes.append("conc = the concentration unit of the runs (not set yet: Edit units).")
    if any("time unit unspecified" in v for v in raw_units):
        unit_notes.append("time = the time unit of the runs (not set yet: Edit units).")
    fixed = set(getattr(model, "fixed_species", set()) or set())
    mechanism = model.mechanism
    temp_models = dict(getattr(mechanism, "temp_models", {}) or {})
    steps = []
    expanded = list(model.reactions)
    pos = 0
    for number, reaction in enumerate(mechanism.reactions, start=1):
        directions = [("forward", number)]
        if reaction.k_reverse:
            directions.append(("reverse", -number))
        for direction, idx in directions:
            elementary = expanded[pos]
            pos += 1
            factors = []
            for species, coeff in elementary.reactants.items():
                factors.append(_conc(species, fixed) + (f"<sup>{coeff}</sup>" if coeff != 1 else ""))
            order = sum(elementary.reactants.values())
            k = elementary.k_name
            temp = temp_models.get(k)
            if temp is None:
                k_def = ""
            elif temp.kind == "arrhenius":
                k_def = f"{k} = {temp.params.get('A')}·exp(−{temp.params.get('Ea')}/RT)"
            else:
                k_def = f"{k} = (k<sub>B</sub>T/h)·exp({temp.params.get('dS')}/R)·exp(−{temp.params.get('dH')}/RT)"
            steps.append({
                "step": number,
                "direction": direction,
                "symbol": "v" + str(idx).translate(_SUB),
                "equation": f"{_side_text(elementary.reactants)} → {_side_text(elementary.products)}",
                "rate": f"{k}·" + "·".join(factors) if factors else k,
                "order": order,
                "k": k,
                "k_definition": k_def,
                "units": units.get(k, ""),
            })
    balances = []
    symbols = [s["symbol"] for s in steps]
    for i, species in enumerate(model.dynamic_species):
        terms = []
        for j, symbol in enumerate(symbols):
            coeff = float(model.S[i, j])
            if coeff == 0:
                continue
            sign = "−" if coeff < 0 else "+"
            mag = abs(coeff)
            mag_text = "" if mag == 1 else (f"{int(mag)} " if mag.is_integer() else f"{mag:g} ")
            terms.append(f"{sign} {mag_text}{symbol}")
        rhs = " ".join(terms).lstrip("+ ").strip() if terms else "0"
        if rhs.startswith("− "):
            rhs = "−" + rhs[2:]
        balances.append({"species": species, "equation": f"d[{species}]/dt = {rhs}"})
    extra_units = {name: u for name, u in units.items() if name not in {s["k"] for s in steps}}
    return {
        "steps": steps,
        "balances": balances,
        "fixed": sorted(fixed),
        "dynamic": list(model.dynamic_species),
        "extra_units": extra_units,
        "unit_notes": unit_notes,
    }


def _short_unit(unit: str) -> str:
    """Readable placeholders when the runs carry no unit (the values are not changed)."""
    return (str(unit or "").replace("concentration unit unspecified", "conc")
            .replace("time unit unspecified", "time"))


def interpretation_html(description: Mapping[str, Any], *, muted: str = "#5a6371") -> str:
    rows = []
    for s in description["steps"]:
        unit = html.escape(s["units"]) if s["units"] else "—"
        rows.append(
            "<tr>"
            f"<td style='padding:1px 8px 1px 0;'>{s['symbol']}</td>"
            f"<td style='padding:1px 8px 1px 0;'>{html.escape(s['equation'])}</td>"
            f"<td style='padding:1px 8px 1px 0;'>{s['rate']}</td>"
            f"<td style='padding:1px 0; color:{muted};'>{s['k']}: {unit}</td>"
            "</tr>"
        )
        if s["k_definition"]:
            rows.append(f"<tr><td></td><td colspan='3' style='color:{muted};'>{s['k_definition']}</td></tr>")
    balance = "<br>".join(html.escape(b["equation"]) for b in description["balances"])
    extra = "".join(
        f"<br><span style='color:{muted};'>{html.escape(n)}: {html.escape(u)}</span>"
        for n, u in description["extra_units"].items()
    )
    extra += "".join(f"<br><span style='color:{muted};'>{html.escape(n)}</span>"
                     for n in description.get("unit_notes") or [])
    fixed = description.get("fixed") or []
    fixed_note = (
        f"<br><span style='color:{muted};'>Constant concentration (not integrated): "
        f"{html.escape(', '.join(fixed))}</span>" if fixed else ""
    )
    return (
        "<table cellspacing='0' cellpadding='0'>"
        f"<tr style='color:{muted};'><td style='padding:0 8px 2px 0;'>rate</td>"
        "<td style='padding:0 8px 2px 0;'>elementary step</td>"
        "<td style='padding:0 8px 2px 0;'>rate law (mass action)</td><td style='padding:0 0 2px 0;'>units</td></tr>" + "".join(rows) + "</table>"
        f"<div style='margin-top:4px;'>{balance}</div>{fixed_note}{extra}"
    )


# ---------------------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------------------
class MechanismBuilder(QWidget):
    """Create / template entries, a reaction table and the text, kept in step."""

    text_changed = Signal()
    validate_requested = Signal()

    COL_REACTANTS, COL_ARROW, COL_PRODUCTS, COL_KF, COL_KR, COL_REMOVE = range(6)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing = False
        self._table_stale = False
        self._draft = MechanismDraft()
        self._row_lines: list[int] = []
        self._error_row: int | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Two visible ways in: build your own, or start from a template (still editable).
        entry = QHBoxLayout()
        entry.setSpacing(6)
        self.btn_create = QPushButton("Create mechanism", self)
        self.btn_create.setToolTip("Start an empty mechanism and add its reactions one by one.")
        self.btn_create.clicked.connect(self.create_mechanism)
        entry.addWidget(self.btn_create)
        self.btn_template = QToolButton(self)
        self.btn_template.setText("Use template")
        self.btn_template.setToolTip("Start from a common mechanism; it stays fully editable.")
        self.btn_template.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_template.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.btn_template.setMinimumHeight(self.btn_create.sizeHint().height())
        menu = QMenu(self.btn_template)
        for index, (label, _text) in enumerate(MECHANISM_TEMPLATES):
            menu.addAction(label, lambda i=index: self.use_template(i))
        self.btn_template.setMenu(menu)
        entry.addWidget(self.btn_template)
        entry.addStretch(1)
        # The two views of the same model.
        self.btn_view_table = QToolButton(self)
        self.btn_view_table.setText("Reactions")
        self.btn_view_text = QToolButton(self)
        self.btn_view_text.setText("Text")
        self._view_group = QButtonGroup(self)
        for i, btn in enumerate((self.btn_view_table, self.btn_view_text)):
            btn.setCheckable(True)
            btn.setAutoRaise(True)
            btn.setObjectName("mechanismView")
            self._view_group.addButton(btn, i)
        self.btn_view_table.setToolTip("One row per step: reactants, products, direction and rate constants.")
        self.btn_view_text.setToolTip("The mechanism as text (the same model).")
        self._view_group.idClicked.connect(self.set_view)
        entry.addWidget(self.btn_view_table)
        entry.addWidget(self.btn_view_text)
        layout.addLayout(entry)

        self.lbl_empty = QLabel(
            "<b>Create mechanism</b> to write the steps of your own hypothesis, or "
            "<b>Use template</b> to start from a common one and adapt it.", self)
        self.lbl_empty.setWordWrap(True)
        set_text_kind(self.lbl_empty, "muted")
        layout.addWidget(self.lbl_empty)

        self.stack = QStackedWidget(self)
        layout.addWidget(self.stack)

        # --- reaction table view ---
        table_page = QWidget(self.stack)
        tl = QVBoxLayout(table_page)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(4)
        self.table = QTableWidget(0, 6, table_page)
        self.table.setHorizontalHeaderLabels(["Reactants", "", "Products", "k forward", "k reverse", ""])
        for col, tip in (
            (self.COL_REACTANTS, "Species consumed, e.g. 'H + G' or '2 A' (integer coefficients)."),
            (self.COL_ARROW, "→ irreversible (one constant) or ⇌ reversible (two constants)."),
            (self.COL_PRODUCTS, "Species formed, e.g. 'HG'."),
            (self.COL_KF, "Name of the forward rate constant (letters, digits, _)."),
            (self.COL_KR, "Name of the reverse rate constant (reversible steps only)."),
        ):
            item = self.table.horizontalHeaderItem(col)
            if item is not None:
                item.setToolTip(tip)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(self.COL_REACTANTS, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self.COL_PRODUCTS, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self.COL_ARROW, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(self.COL_REMOVE, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnWidth(self.COL_KF, 74)
        self.table.setColumnWidth(self.COL_KR, 74)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
            | QAbstractItemView.EditTrigger.SelectedClicked
        )
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        tl.addWidget(self.table)
        add_row = QHBoxLayout()
        self.btn_add_reaction = QPushButton("Add reaction", table_page)
        self.btn_add_reaction.setToolTip("Add a step to the mechanism.")
        self.btn_add_reaction.clicked.connect(lambda: self.add_reaction(focus=True))
        add_row.addWidget(self.btn_add_reaction)
        add_row.addSpacing(10)
        lbl_fixed = QLabel("Constant species", table_page)
        lbl_fixed.setToolTip("Species whose concentration stays constant (entered per run, not integrated).")
        add_row.addWidget(lbl_fixed)
        self.edit_fixed = QLineEdit(table_page)
        self.edit_fixed.setPlaceholderText("none (e.g. H2O)")
        self.edit_fixed.setToolTip(lbl_fixed.toolTip())
        self.edit_fixed.editingFinished.connect(self._write_text_from_table)
        add_row.addWidget(self.edit_fixed, 1)
        tl.addLayout(add_row)
        self.lbl_kept = QLabel("", table_page)
        self.lbl_kept.setWordWrap(True)
        set_text_kind(self.lbl_kept, "muted")
        tl.addWidget(self.lbl_kept)
        self.stack.addWidget(table_page)

        # --- text view ---
        text_page = QWidget(self.stack)
        xl = QVBoxLayout(text_page)
        xl.setContentsMargins(0, 0, 0, 0)
        xl.setSpacing(4)
        self.lbl_syntax = QLabel(SYNTAX_EXAMPLE, text_page)
        mono = self.lbl_syntax.font()
        mono.setStyleHint(mono.StyleHint.Monospace)
        mono.setFamilies(["DejaVu Sans Mono", "Consolas", "Menlo", "monospace"])
        self._mono = mono
        self.lbl_syntax.setFont(mono)
        self.lbl_syntax.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        set_text_kind(self.lbl_syntax, "muted")
        xl.addWidget(self.lbl_syntax)
        self.text_edit = QPlainTextEdit(text_page)
        self.text_edit.setFont(mono)
        self.text_edit.setPlaceholderText("species: H, G, HG\nH + G <-> HG ; k_on, k_off")
        self.text_edit.setMinimumHeight(96)
        self.text_edit.setMaximumHeight(170)
        self.text_edit.setTabChangesFocus(True)
        self.text_edit.textChanged.connect(self._on_text_changed)
        xl.addWidget(self.text_edit)
        self.stack.addWidget(text_page)

        # Validation row and messages.
        vrow = QHBoxLayout()
        self.btn_validate = QPushButton("Validate", self)
        self.btn_validate.setToolTip("Check the mechanism and create its species and rate constants (Ctrl+Enter).")
        self.btn_validate.clicked.connect(self.validate_requested.emit)
        vrow.addWidget(self.btn_validate)
        self.lbl_state = QLabel("", self)
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_state.linkActivated.connect(self._on_state_link)
        vrow.addWidget(self.lbl_state, 1)
        layout.addLayout(vrow)

        # What HM fit understood (from the engine's model).
        self.interpretation_title = QLabel("What HM fit will integrate", self)
        self.interpretation_title.setProperty("hmHeading", "panel")
        layout.addWidget(self.interpretation_title)
        self.interpretation = QTextBrowser(self)
        self.interpretation.setOpenLinks(False)
        self.interpretation.setFrameShape(QFrame.Shape.StyledPanel)
        self.interpretation.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.interpretation)
        self.set_interpretation(None)

        self.btn_view_table.setChecked(True)
        self.set_view(0)
        self._refresh_entry_state()
        self._fit_table_height()
        follow_theme(self, self._restyle)
        self._restyle()

    # ---- public API ----
    def text(self) -> str:
        return self.text_edit.toPlainText()

    def set_text(self, text: str) -> None:
        self._set_text(str(text or ""))
        self._rebuild_table_from_text()
        self._refresh_entry_state()

    def view(self) -> str:
        return "table" if self.stack.currentIndex() == 0 else "text"

    def set_view(self, which: int | str) -> None:
        index = which if isinstance(which, int) else (0 if which == "table" else 1)
        if index == 0 and self._table_stale:
            self._rebuild_table_from_text()
        self.stack.setCurrentIndex(index)
        # The stack takes the height of the page shown, not of the tallest page.
        for i in range(self.stack.count()):
            page = self.stack.widget(i)
            policy = QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored
            page.setSizePolicy(QSizePolicy.Policy.Preferred, policy)
            page.adjustSize()
        self.stack.updateGeometry()
        (self.btn_view_table if index == 0 else self.btn_view_text).setChecked(True)
        self._fit_table_height()

    def create_mechanism(self) -> None:
        if self.text().strip():
            answer = QMessageBox.question(
                self, "Create mechanism",
                "Start a new, empty mechanism?\n\nThe current mechanism text is replaced. To keep it, "
                "duplicate the hypothesis first.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._draft = MechanismDraft()
        self._set_text("")
        self._rebuild_table_from_text()
        self.set_view("table")
        self.add_reaction(focus=True)
        self._refresh_entry_state()

    def use_template(self, index: int) -> None:
        if not 0 <= index < len(MECHANISM_TEMPLATES):
            return
        label, text = MECHANISM_TEMPLATES[index]
        if self.text().strip() and self.text() != text:
            answer = QMessageBox.question(
                self, "Use template",
                f"Replace the current mechanism with the template '{label}'?\n\n"
                "The template can be edited afterwards.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.set_text(text)

    def add_reaction(self, *, focus: bool = False, row: ReactionRow | None = None) -> int:
        self._syncing = True
        try:
            index = self.table.rowCount()
            self.table.insertRow(index)
            self._fill_row(index, row or ReactionRow())
        finally:
            self._syncing = False
        self._fit_table_height()
        if focus:
            self.table.setCurrentCell(index, self.COL_REACTANTS)
            self.table.editItem(self.table.item(index, self.COL_REACTANTS))
        self._refresh_entry_state()
        return index

    def set_row(self, index: int, row: ReactionRow) -> None:
        """Programmatic edit of one table row (the text follows)."""
        while self.table.rowCount() <= index:
            self.add_reaction()
        self._syncing = True
        try:
            self._fill_row(index, row)
        finally:
            self._syncing = False
        self._write_text_from_table()

    def table_rows(self) -> list[ReactionRow]:
        rows = []
        for r in range(self.table.rowCount()):
            combo = self.table.cellWidget(r, self.COL_ARROW)
            rows.append(ReactionRow(
                reactants=self._cell(r, self.COL_REACTANTS),
                products=self._cell(r, self.COL_PRODUCTS),
                reversible=bool(combo is not None and combo.currentIndex() == 1),
                k_forward=self._cell(r, self.COL_KF),
                k_reverse=self._cell(r, self.COL_KR),
            ))
        return rows

    def set_state(self, kind: str | None, text: str) -> None:
        """``kind``: None, 'ok', 'warning' or 'error' (the message names a line when it can)."""
        self.lbl_state.setText(text)
        set_text_kind(self.lbl_state, {"warning": "warning", "error": "error"}.get(kind or "", None))
        self.highlight_error(text if kind == "error" else "")

    def highlight_error(self, message: str) -> None:
        line = error_line(message)
        selections = []
        if line is not None:
            block = self.text_edit.document().findBlockByLineNumber(line - 1)
            if block.isValid():
                sel = QTextEdit.ExtraSelection()
                sel.format.setBackground(QColor(current_tokens().error_bg))
                sel.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
                sel.cursor = QTextCursor(block)
                selections.append(sel)
        self.text_edit.setExtraSelections(selections)
        self._mark_error_row(self._row_lines.index(line) if line in self._row_lines else None)

    def go_to_line(self, line: int) -> None:
        self.set_view("text")
        block = self.text_edit.document().findBlockByLineNumber(max(0, line - 1))
        cursor = QTextCursor(block)
        cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.setFocus()

    def set_interpretation(self, description: Mapping[str, Any] | None, *, stale: bool = False) -> None:
        self._interpretation = description
        self._interpretation_stale = stale
        t = current_tokens()
        if description is None:
            self.interpretation.setHtml(
                f"<span style='color:{t.text_muted};'>After Validate: every elementary step with its rate "
                "law and units, read from the model the fit uses.</span>")
            self._fit_interpretation_height()
            return
        body = interpretation_html(description, muted=t.text_muted)
        if stale:
            body = (f"<div style='color:{t.warning};'>Shown for the last validated version: the "
                    "mechanism was edited since.</div>" + body)
        self.interpretation.setHtml(body)
        self._fit_interpretation_height()

    def _fit_interpretation_height(self) -> None:
        """Show the whole interpretation when it is short (no inner scroll bar)."""
        doc = self.interpretation.document()
        width = max(200, self.interpretation.viewport().width())
        doc.setTextWidth(width)
        frame = 2 * self.interpretation.frameWidth() + 6
        self.interpretation.setFixedHeight(int(min(260, max(70, doc.size().height() + frame))))

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if hasattr(self, "interpretation"):
            self._fit_interpretation_height()

    # ---- internals ----
    def _restyle(self, _tokens=None) -> None:
        t = current_tokens()
        style = (
            f"QToolButton#mechanismView {{ padding: 3px 9px; border: 1px solid transparent; border-radius: 4px; }}"
            f"QToolButton#mechanismView:checked {{ border: 1px solid {t.accent}; color: {t.accent}; font-weight: 600; }}"
        )
        if self.styleSheet() != style:
            self.setStyleSheet(style)
        if hasattr(self, "_interpretation"):
            self.set_interpretation(self._interpretation, stale=self._interpretation_stale)
        self._mark_error_row(self._error_row)

    def _cell(self, row: int, col: int) -> str:
        item = self.table.item(row, col)
        return item.text().strip() if item is not None else ""

    def _fill_row(self, index: int, row: ReactionRow) -> None:
        for col, text in ((self.COL_REACTANTS, row.reactants), (self.COL_PRODUCTS, row.products),
                          (self.COL_KF, row.k_forward), (self.COL_KR, row.k_reverse)):
            item = self.table.item(index, col)
            if item is None:
                item = QTableWidgetItem()
                self.table.setItem(index, col, item)
            item.setText(text)
        item = self.table.item(index, self.COL_KR)
        flags = item.flags()
        if row.reversible:
            item.setFlags(flags | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip("")
        else:
            item.setFlags(flags & ~Qt.ItemFlag.ItemIsEditable & ~Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip("Irreversible step: no reverse constant.")
        combo = self.table.cellWidget(index, self.COL_ARROW)
        if combo is None:
            combo = QComboBox(self.table)
            combo.addItem("→", False)
            combo.addItem("⇌", True)
            combo.setItemData(0, "Irreversible: one rate constant", Qt.ItemDataRole.ToolTipRole)
            combo.setItemData(1, "Reversible: forward and reverse rate constants", Qt.ItemDataRole.ToolTipRole)
            combo.currentIndexChanged.connect(lambda _i, c=combo: self._on_arrow_changed(c))
            self.table.setCellWidget(index, self.COL_ARROW, combo)
        combo.blockSignals(True)
        combo.setCurrentIndex(1 if row.reversible else 0)
        combo.blockSignals(False)
        remove = self.table.cellWidget(index, self.COL_REMOVE)
        if remove is None:
            remove = QToolButton(self.table)
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip("Remove this step")
            remove.clicked.connect(lambda _c=False, b=remove: self._remove_row_of(b))
            self.table.setCellWidget(index, self.COL_REMOVE, remove)

    def _row_of_widget(self, widget: QWidget, col: int) -> int:
        for r in range(self.table.rowCount()):
            if self.table.cellWidget(r, col) is widget:
                return r
        return -1

    def _on_arrow_changed(self, combo: QComboBox) -> None:
        row = self._row_of_widget(combo, self.COL_ARROW)
        if row < 0:
            return
        current = self.table_rows()[row]
        current.reversible = combo.currentIndex() == 1
        number = row + 1
        if current.reversible and not current.k_reverse:
            current.k_reverse = f"k{number}r" if current.k_forward in ("", f"k{number}") else f"{current.k_forward}_r"
        self._syncing = True
        try:
            self._fill_row(row, current)
        finally:
            self._syncing = False
        self._write_text_from_table()

    def _remove_row_of(self, button: QToolButton) -> None:
        row = self._row_of_widget(button, self.COL_REMOVE)
        if row < 0:
            return
        self.table.removeRow(row)
        self._fit_table_height()
        self._write_text_from_table()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._syncing:
            return
        row = item.row()
        if item.column() in (self.COL_REACTANTS, self.COL_PRODUCTS) and not self._cell(row, self.COL_KF):
            # Suggest a rate-constant name once the step has a side; it stays editable.
            if self._cell(row, self.COL_REACTANTS) and self._cell(row, self.COL_PRODUCTS):
                self._syncing = True
                try:
                    self.table.item(row, self.COL_KF).setText(f"k{row + 1}")
                finally:
                    self._syncing = False
        self._write_text_from_table()

    def _write_text_from_table(self) -> None:
        if self._syncing:
            return
        draft = MechanismDraft(
            species=list(self._draft.species),
            fixed=_split_list(self.edit_fixed.text()),
            rows=self.table_rows(),
            kept_lines=list(self._draft.kept_lines),
        )
        text = text_from_draft(draft)
        self._draft = draft
        self._set_text(text)
        self._row_lines = _reaction_line_numbers(text)
        self._table_stale = False
        self._refresh_entry_state()

    def _set_text(self, text: str) -> None:
        if self.text_edit.toPlainText() == text:
            return
        self._syncing = True
        try:
            cursor = self.text_edit.textCursor()
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(text)          # one undoable edit
        finally:
            self._syncing = False
        self.text_changed.emit()

    def _on_text_changed(self) -> None:
        if self._syncing:
            return
        self._table_stale = True
        if self.stack.currentIndex() == 0:
            self._rebuild_table_from_text()
        self._refresh_entry_state()
        self.text_changed.emit()

    def _rebuild_table_from_text(self) -> None:
        text = self.text()
        self._draft = draft_from_text(text)
        self._row_lines = _reaction_line_numbers(text)
        self._syncing = True
        try:
            self.table.setRowCount(0)
            for row in self._draft.rows:
                index = self.table.rowCount()
                self.table.insertRow(index)
                self._fill_row(index, row)
            self.edit_fixed.setText(", ".join(self._draft.fixed))
        finally:
            self._syncing = False
        self._table_stale = False
        kept = [line for line in self._draft.kept_lines if line.strip()]
        if self._draft.unrecognized:
            first_line, first_text = self._draft.unrecognized[0]
            self.lbl_kept.setText(
                f"Line {first_line} ('{html.escape(first_text[:40])}') is not a reaction; it is kept in the "
                "Text view, where it can be corrected.")
        elif kept:
            self.lbl_kept.setText(
                f"{len(kept)} more line{'s' if len(kept) != 1 else ''} (temperature models or comments) "
                "are kept as written: see the Text view.")
        else:
            self.lbl_kept.setText("")
        self.lbl_kept.setVisible(bool(self.lbl_kept.text()))
        self._fit_table_height()

    def _fit_table_height(self) -> None:
        rows = max(self.table.rowCount(), 1)
        row_h = self.table.verticalHeader().defaultSectionSize()
        header_h = self.table.horizontalHeader().sizeHint().height()
        height = header_h + min(rows, 6) * row_h + 2 * self.table.frameWidth() + 2
        self.table.setFixedHeight(height)

    def _mark_error_row(self, row: int | None) -> None:
        self._error_row = row
        t = current_tokens()
        # Painting a cell emits itemChanged: it must not rewrite the text.
        was_syncing, self._syncing = self._syncing, True
        try:
            for r in range(self.table.rowCount()):
                for c in (self.COL_REACTANTS, self.COL_PRODUCTS, self.COL_KF, self.COL_KR):
                    item = self.table.item(r, c)
                    if item is not None:
                        item.setBackground(QColor(t.error_bg) if r == row else QColor(0, 0, 0, 0))
        finally:
            self._syncing = was_syncing

    def _refresh_entry_state(self) -> None:
        empty = not self.text().strip() and self.table.rowCount() == 0
        self.lbl_empty.setVisible(empty)
        self.stack.setVisible(not empty)
        for btn in (self.btn_view_table, self.btn_view_text):
            btn.setVisible(not empty)

    def _on_state_link(self, link: str) -> None:
        if link.startswith("line:"):
            try:
                self.go_to_line(int(link.split(":", 1)[1]))
            except ValueError:
                pass


def _reaction_line_numbers(text: str) -> list[int]:
    lines = []
    for num, raw in enumerate(str(text or "").splitlines(), start=1):
        body = raw.split("#", 1)[0]
        if "->" in body:
            lines.append(num)
    return lines


__all__ = [
    "MECHANISM_TEMPLATES", "MechanismBuilder", "MechanismDraft", "ReactionRow", "SYNTAX_EXAMPLE",
    "describe_model", "draft_from_text", "error_line", "interpretation_html", "side_species",
    "text_from_draft",
]
