# HM fit — Phase 4.2: visual refinement and user experience

Branch `feat/phase4-ui`, from `17fde33` (Phase 4.1 accepted). This phase changes only the presentation. It does not touch the mathematical core, estimators, algorithms, tolerances, weighting, chemical conventions, `main` or the consolidation branch. Nothing is released.

The scientific records are unchanged. `compare_snapshots` gives **PASS** against the Phase 4.1 reference (`docs/ui/phase4/homogenization/after/snapshot.json`) in all four modules, for configs, results and Errors (floats as `float.hex`). It passes for the light and the dark captures.

## 1. Commits

| # | Commit | Content |
|---|--------|---------|
| 1 | `bd6aa95` | Preliminary checks: `.gitignore` exception and published Phase 4.1 captures; Reset confirmation; stricter comparator; capture tool (`--theme`, `--details`, 2560×1440); "before" captures |
| 2 | `fe9bae7` | Shared visual system: tokens, light / dark / system themes, icons, roles |
| 3 | `e33c4cb` | Panel layout: fitted left panel, pinned actions, foldable DATA / INPUT |
| 4 | `87b4007` | Tables and results: one table style, parameter states |
| 5 | `098525c` | Console and diagnostics; English editorial pass |
| 6 | `4a28445` | Plots: theme on screen, publication-style export, colour-blind-safe pairs |
| 7 | this commit | Final review: plot re-layout on resize, comparator test, after captures, this document |

## 2. Preliminary checks

- **847 vs 830 passed.** The consolidation checkpoint ran `pytest` from the repository root, which collects the 26 tests in `hmfit/kinetics/tests`. Phase 4.1 ran `pytest tests`, which leaves those 26 out. Both counts were correct for their own command. This phase reports the root run (section 9).
- **Captures.** `.gitignore` had `*.png`. The exception `!docs/ui/phase4/**/*.png` publishes the Phase 4.1 captures, which are still the functional reference, and the new ones.
- **Reset Calculation.** One rule in the four modules:
  - If data, a model or results would be lost (`_has_work()`), a confirmation is asked. Cancel is the default button.
  - With nothing to lose, the module resets at once.
  - `reset_tab` itself never asks, so the programmatic resets and the tests are unaffected.
- **Comparator.** `compare_snapshots` fails on:
  - a missing module;
  - a module that recorded an error;
  - a fit that did not finish;
  - a missing configuration, result or Errors output.

  A PASS means the serialized scientific records are equal. It does not claim universal binary identity. `tests/test_phase4_snapshot_compare.py` covers the failure cases.

## 3. Aesthetic direction and decisions (for the author's review)

The intent is a sober, dense desktop application for scientific work. It is not a web page, a dashboard or a wizard. The references (OriginPro, GraphPad Prism, VS Code, KDE Breeze) were used only as concepts. Nothing was copied from them.

| Decision | Choice | Why |
|---|---|---|
| Identity | Slate neutrals with a slate-blue accent (`#2a62a8` light, `#3570b8` dark) | Follows the HM fit icon. One accent, used only for the primary action, focus and selection |
| "Finished" | Neutral grey with a circle-check icon, **never green** (tested on every token) | A completed optimizer is not a proof of validity |
| Stability | Neutral chip with an *info* mark. The core's ✅ is not shown in the chip | Good conditioning is a diagnostic, not a validation |
| Warnings / errors | Amber / red, always with an icon and words | Readable without colour (WCAG ≥ 4.5:1, tested) |
| Technical diagnostics | Violet (`DIAG`) | Kept apart from warnings, so they do not read as problems |
| Primary action | Process Data filled with the accent and a play icon | The one action to find at a glance |
| Cancel while running | Filled red, with a stop icon; the label reads "Processing..." | Stands out only when it is usable |
| Style engine | Fusion with a QPalette from tokens. Breeze and macOS are kept native. In *system* mode on KDE the desktop palette is kept | Native feel; no large QSS (about 60 rules keyed on properties) |
| Icons | Own 16 px monochrome line icons (inline SVG), tinted per theme | Next to the text, never instead of it, except the Prev / Next chevrons |
| Density | Font sizes unchanged; 6 / 10 px spacing; 30 px action buttons | Information density without cramping |
| Series colours | Okabe–Ito without yellow and black | Distinguishable with the common forms of colour blindness, in both themes |
| Observed vs fitted | Same colour per signal: markers for observed, solid line for fitted | The pairing is visible; the shape tells them apart |
| Export | Always light, publication style on a white page | Screen theme never leaks into figures |
| Console | Theme-following, monospace, time + tag + text columns, run headers and footers | A log that reads like a lab notebook |

Points the author may want to decide:

1. The accent colour.
2. Whether the default theme should be *System*, the current default, or *Light*.
3. Whether the console starts with *Times* on.
4. The `Status` column wording in Errors: fitted / fixed / at bound / undefined.

## 4. Shared visual system (`hmfit_gui_qt/style/`)

- **`tokens.py`**:
  - Frozen `Tokens` for the light and dark themes: surfaces, text, accent, the semantic pairs (info, warning, error, danger, diagnostic), parameter-state backgrounds, console and plot colours.
  - Spacing, radius, control and icon sizes.
  - `CONTRAST_PAIRS` with a WCAG contrast function.
- **`theme.py`**:
  - `ThemeManager` with three modes (system, light, dark), saved as `ui/theme`, and a `changed` signal.
  - The palette is built from the tokens. The short property-based style sheet covers `hmRole`, `hmChip`, `hmText` and `hmHeading`.
  - Helpers: `set_role`, `set_text_kind`, `set_chip` and `mark_section`.
  - Menu: *View → Theme*.
- **`icons.py`**: SVG line icons, re-tinted on theme change.
- **`tables.py`**: the table style, the numeric alignment delegate and the parameter states.
- **`plots.py`**: the Matplotlib presentation.

## 5. Layout and actions

- **Horizontal scroll bars.**
  - Before: Spectroscopy had a horizontal bar in the left panel at every size (1366, 1920, 2560).
  - After: none in any module, at any size, in either theme. Measured by `phase4_capture --details` (`left_panel` in the snapshots).
- **Left panel width.**
  - The panel follows its content, at least 30 % and at most 55 % of the window.
  - It is re-checked when the content changes or the window is resized.
  - A splitter drag by the user becomes the new floor.
- **ActionsBar.**
  - It is pinned below the scroll area, so Process Data and Cancel are always visible.
  - The *files* group (Import / Export Config, Save results) and the *calculation* group (Reset, Process Data, Cancel, + Render graphs) share one row, or wrap into two on narrow panels.
  - Names, connections and enable rules are those of Phase 4.1.
- **DATA / INPUT** folds from its title line (Hide / Show). Nothing is disabled or lost.
- **File paths** keep the file name visible and give the full path as a tooltip.
- **Tabs.** The main tabs are in document mode with module icons. The sub-tabs are unchanged.

## 6. Tables

- **One style for every table:**
  - alternating rows, a bold header, compact rows and a grid in the theme's border colour;
  - numbers right-aligned by a display-only delegate;
  - columns fitted to their contents, with a minimum of about 7 digits.
- **Unchanged.** The cell text, the values read back and every export are as before. Significant figures and units are those of the existing formatters.
- **Parameter states.** One vocabulary, never shown by colour alone:

  | State | Shown as |
  |---|---|
  | fitted | plain |
  | fixed | grey background, italic, lock icon |
  | at bound | amber background, warning icon |
  | undefined | warning background, warning icon |

  Every state also has a tooltip.

  - **Input parameter tables** (Spectroscopy / NMR, Kinetics, Acid-base): fixed rows are marked live as the user toggles *Fixed* (or *Fit*, inverted).
  - **Errors (four modules)**: a `Status` column built only from the core's flags (`param_status`, `fixed_mask`, `active_bound_mask`). Undefined standard errors stay `—`; none is invented. The exported workbook is unchanged.
  - **Kinetics Fit Summary**: fixed rows are marked from the result's `fixed_mask`. The columns are no longer stretched across the panel.

## 7. Console and diagnostics

- **Layout of each entry.** `LogConsole` renders typed entries (`MessageKind`): a time, a text tag and the message:

  | Kind | Tag |
  |---|---|
  | info | `INFO` |
  | progress | `RUN` |
  | warning | `WARN` |
  | error | `ERROR` |
  | result | `RESULT` |
  | diagnostic | `DIAG` |

  Tag colours come from the theme. Multi-line results and wrapped lines hang under the text column. Horizontal scrolling only remains for lines that cannot wrap.
- **Runs.** Each calculation has a header (`Fit #n · module · started hh:mm:ss`) and a short configuration summary built only from keys present in the config. Its footer gives:
  - the outcome from `summarize_fit` (*finished*, *finished with warnings*, *failed*), which is never turned into a claim of convergence;
  - the RMS, when the result has one;
  - the real elapsed time.

  Warnings and uncertainty notes become their own entries, unless the core's report already states them. Uncertainty notes are kept separate from the fit status.
- **Filters.** *Progress*, *Technical details* and *Times* change only the view. Warnings, errors and results are always shown. *Copy* and *Save…* export the whole record, with times and tags, whatever the filters. *Clear log* and *Autoscroll* are kept.
- **Bounded memory.** At most 5000 entries are kept. The oldest 500 are dropped at once, a notice says so, and the view is rebuilt from the record, so the view and the record agree.
- **Typing.**
  - The modules use explicit calls (`info`, `progress`, `warning`, `error`, `result`, `diagnostic`).
  - Worker streams use `stream`: progress, unless the text reads as a warning or an error.
  - The keyword classifier is only a fallback for the legacy `append_text`.
- **Status chips.** *Fit* (running, finished, warnings, failed), *Stability* and *Uncertainty: conditional* (only when the core gives notes). Each chip has an icon, words and a tooltip.
- **Safeguards.** The IRLS, HC2 / HC3 and one-step LM safeguards are untouched: all of that is core code or Phase 3 logic in the Errors tab.
- **Editorial pass.** UI text and HM fit-generated messages are in English:
  - ready, start and finish messages;
  - the Help menu and the updater dialogs;
  - the model-mode radio buttons, placeholders and preprocessing tooltips;
  - the Errors "parameter at a bound" note. A Phase 3.1 test that looked for the Spanish word was updated.

  Chemical names, user data and the original exception texts are unchanged.

## 8. Plots

- **On screen.** The figure follows the theme: background, text, spines, grid and legend. It is redrawn when the theme changes.
- **Export PNG.** The figure is redrawn in publication style (light colours, white page, no on-screen hints), saved, and then the screen view is restored. The data drawn and the CSV export are unchanged.
- **Series.**
  - Okabe–Ito colours.
  - The observed and fitted series of one signal share a colour, through a key that strips `obs` / `fit` / `data`.
  - Observed data use light-filled markers; fitted curves use solid lines.
  - The spectra overlay keeps its grey experimental lines, now theme-following, with a vermillion fit.
  - Residual plots get a zero line.
- **Empty canvas.** "No plot yet. Process Data to draw the results." replaces the blank 0–1 axes.
- **Resize.** The figure is laid out again when the canvas is resized. Before, titles were clipped at 1366×768; this defect predates Phase 4.2.
- **Kept.** The title, axis-label and trace-name editing and the Matplotlib toolbar (navigation, zoom, save) are unchanged.

## 9. Validation

- **Comparator.** `compare_snapshots` against the Phase 4.1 reference gives PASS for `refinement/after`, the light theme at 1366×768, 1920×1080 and 2560×1440, and PASS for `refinement/after_dark`.
- **Left panel.** No horizontal scroll bar in any module, at any size, in either theme.
- **Interface checks covered by the new tests:**
  - themes and contrast;
  - "finished" is never green;
  - theme switching (palette, icons, roles, signal);
  - the ActionsBar primary button and running Cancel;
  - the fitted left panel and pinned actions at 1366×768;
  - collapse and expand;
  - the Reset confirmation rule;
  - parameter states from the core flags;
  - the live fixed marks;
  - console filters, export, size limit and hanging indent;
  - the diagnostics run lifecycle, including Save log;
  - the plot colour pairs, theme following and publication export;
  - the comparator failure modes.
- **Test results:** section 12, recorded after the final commit on a clean tree.

## 10. Captures (`docs/ui/phase4/refinement/`)

- `before/`: light theme, 1366×768, 1920×1080 and 2560×1440, with close-ups.
- `before_dark/`: the old look under a generic dark desktop palette, 2 sizes.
- `after/`: light theme, 3 sizes. For each module:
  - `01` initial;
  - `02` loaded (Model / Optimization);
  - `03` running;
  - `04` result and plots;
  - `05` Errors;
  - close-ups `06` console, `07` Errors panel and tables, `08` Optimization and parameter table.
- `after_dark/`: dark theme, 1366×768 and 1920×1080, the same set.

The four modules, the console, the tables, the plots and both themes are covered in before / after pairs. Each folder holds its `snapshot.json`.

## 11. Limitations and what is left

- **Core messages.** The core's progress and report texts are core code and stay as they are (`hmfit_core/processors/*` and `results_text`). Some are in Spanish ("Estadísticas", "Diferencia en C total"), and the report contains the core's "Stability: ✅ Stable" line. The GUI chips do not repeat the ✅.
- **Acid-base plots.** They are PNGs rendered by the core, so on screen they stay light in the dark theme. Only the surrounding canvas follows the theme.
- **Matplotlib toolbar.** Its icons are Matplotlib's own. They adapt to the palette but are not the HM fit icon set.
- **Display scaling.** It was checked with the 16 / 32 px icon pixmaps and the window sizes above. A 200 % desktop scale was not tried on a physical display; the offscreen captures run at 1×.
- **Not done.** IRLS was not resumed, and the cross-provenance check was not run, as instructed.

## 12. Test results (recorded on a clean tree at `0994f38`)

Command: `pytest` from the repository root, default markers (`not slow and not scientific_acceptance`), single process, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `QT_QPA_PLATFORM=offscreen`.

| Run | Result |
|---|---|
| Regression suite (root, default markers) | **871 passed**, 3 skipped, 16 xfailed, 8 deselected (6 min 56 s). No tracebacks on stderr |
| Scientific acceptance (`-m scientific_acceptance`) | **3 failed**: the three known `test_spectro_golden_scientific_fit_quality` cases (`[1-0.0]`, `[2-0.0]`, `[3-0.0015]`), unchanged since Phase 4.1 |

How the count was reached:

- The comparable root count at the end of Phase 4.1 was 856 (847 + 9).
- Phase 4.2 adds 15 tests: the Reset rule, 12 visual-system, table, console, diagnostics, plot and theme-teardown tests, and the 2 comparator tests.
- Total: 856 + 15 = 871.

Two defects found by the root run were fixed before these numbers were recorded:

- Widgets deleted with earlier tabs stayed connected to the theme signal (`follow_theme`).
- Table model signals arrived during a table's teardown.
