# Responsive GUI

## Why the window locked

Measured offscreen at 1366×768 on the NMR module with the Roelens/Vacca/Venturi 2009
case B, before this branch:

| Cause | Effect |
|---|---|
| After a fit, the three status chips (fit 458 px, stability 306 px, uncertainty 236 px) had unwrappable labels in one row. | The Diagnostics panel minimum went from 583 to 1012 px. The window was forced to 1390 px, wider than the screen. The left/right divider refused drags (it stayed at 373 px when asked for 70 %). |
| A hidden page of a QStackedWidget still counts toward the stack's minimum width. | The Errors page (8-column grid of 641 px, a 267 px combo, a 505 px flags row) widened the left panel. In Spectroscopy, the ε-solver row (527 px), baseline row and model-definition radios added to it. An unwrapped hint on the equation-editor page added 478 px. |
| The action buttons had a 492 px minimum. | The left panel could not be narrower than 498 px. |
| `_LeftPanelFitter` re-applied max(needed, user width) on every layout request. | A divider the user had moved was pushed back. |
| `MplCanvas.resizeEvent` ran `tight_layout` and drew on every resize event. | Splitter drags were slow. |

## What changed

* **Splitters:**
  * The left/right and plot/results splitters are independent.
  * Once the user moves the left divider, or a stored preference is applied, the fitter no
    longer changes it.
  * The results pane can shrink to its tab bar.
* **Controls follow the width** (`hmfit_gui_qt/widgets/layout_utils.py`):
  * `FlowLayout`: wrapping rows. Its minimum width is the widest item, and hidden widgets
    take no space.
  * `ElidedLabel` for long one-line texts. The full text is in the tooltip.
  * `relax_combos` lets combo boxes shrink while their popups show the full items.
  * `fit_hidden_pages` stops hidden sub-tab pages from widening the panel.
  * `reflow_label_grid` turns the Errors grid into two label/field pairs per row.
  * `row_to_flow` turns the Spectroscopy pre-processing rows and the model-definition row into
    wrapping rows. A label and its field wrap together.
  * The ActionsBar groups wrap as well.
* **Canvas:** the layout pass runs once, 120 ms after the last resize. `tight_layout` never
  changes the widget size, so no resize/draw cycle can occur.
* **Results page** scrolls vertically when the area under the plot is short.

Minimum width of the left panel, after vs before:

| Module | Before | After |
|---|---|---|
| Spectroscopy | 681 px | 320 px |
| NMR | 518 px | 353 px |
| Kinetics | 367 px | 367 px |

The left container (scroll area plus action buttons) went from 498 to 145 px.

## Maximize and persistence

* The corner of the workspace tab bar has three buttons:
  * **Plot** maximizes the plot.
  * **Results** maximizes the results.
  * **Restore layout** applies a default layout and forgets the stored preferences.
* Pressing Plot or Results again restores the previous proportions.
* `ModuleLayout` stores two fractions per module in QSettings:
  * `layout/<module>/left_fraction`
  * `layout/<module>/plot_fraction`
* Fractions are clamped to [0.05, 0.95] and applied to the current window, so a layout saved
  on one monitor fits another.
* The keys are `spectroscopy`, `nmr`, `acid_base` (workspace), `acid_base_classic` and
  `kinetics`.
* Reset Calculation does not touch these keys. During the test session, QSettings are
  isolated in a temporary folder (`tests/conftest.py`).

## Checked sizes

* `tests/test_results_workspace.py::test_window_fits_the_screen_and_splitters_follow_the_user`
  runs at 1280×720, 1366×768, 1600×900, 1920×1080 and 2560×1440. At each size it checks:
  * the window fits the screen;
  * the left panel can be narrowed to ≤ 420 px;
  * a drag to 30 % or 60 % is honoured;
  * a later layout request does not move the divider.
* Screenshots at the five sizes are kept locally for review and are not committed.
