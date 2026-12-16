# Lazy plotting

Measurements: `validation/lazy_plotting_benchmark.py` →
`validation/results/pre_merge/lazy_plotting_benchmark.json`. Tests: `tests/test_lazy_plotting.py`.

## Finding

Profiling (docs/NUMERICAL_PERFORMANCE.md) put matplotlib at 55–60 % of a full run. The cause was
not the GUI drawing but **PNG copies rendered in the fit worker** and then discarded:

* Spectroscopy rendered 5 PNGs (fit, concentrations, absorptivities, EFA eigenvalues, EFA
  components) per fit; the tab draws every page natively from `plot_data["numerics"]` through its
  plot registry and used the PNGs only to decide which pages exist.
* NMR rendered 3 PNGs per fit; all its pages are native.
* Acid-base rendered 3–4 PNGs per fit, and its tab shows those PNGs: all were drawn although the
  user sees one page at a time.

## Change

* **Spectroscopy**: pages are listed from the data (fit, absorptivities, EFA arrays present), no
  longer from the PNGs; the tab asks for `render_graphs: False`. Pages are drawn natively when
  opened (already the case: the controller builds only the active page; `draw_idle`).
* **NMR**: `process_nmr_data(render_graphs=...)` (default `True`); the tab sends `False`.
* **Acid-base**: with `defer_graphs` (sent by the tab) the worker records each figure's drawing
  call and data (`result["graph_specs"]`) and returns empty PNGs. `graph_png(result, key)` draws a
  page the first time it is shown or exported, with the same function and data as before, and
  stores it in `result["graphs"]` — the cache, bounded by the result's pages and replaced with
  the result (new fit, new data, model or parameter change, import, Reset all replace or clear
  `_last_result`). Drawing happens in the main thread (Agg `Figure`, no pyplot state).
* The API is unchanged: `run_spectroscopy`, `run_nmr` and `run_acid_base` render PNGs by default;
  `graphs`/`legacy_graphs` keep their keys. Saved results with PNGs open as before; results with
  `graph_specs` draw on demand. The "Render graphs" button of Spectroscopy stays for old results
  without native pages.
* Excel export never used the PNGs (unchanged); "Export PNG" of a deferred acid-base page draws it
  first; Spectroscopy/NMR export the canvas as before. EFA, interactivity, hover, presets and
  overrides are untouched.

## Measured (offscreen Qt, Ryzen 9 7950X, median of 5)

| | Time to numeric results, eager PNG → lazy | First page drawn | Secondary page first open | Reopen |
|---|---|---|---|---|
| Spectroscopy (21 pts, EFA on) | 0.292 s → 0.036 s (8.1×) | 0.042 s (native) | 0.032 s | 0.030 s (native redraw) |
| NMR (minimal workbook, Powell) | 0.253 s → 0.083 s (3.1×) | native (unchanged) | native | native |
| Acid-base UV-Vis (21 pH, 30 ch) | 0.174 s → 0.007 s (25×) | 0.056 s (on display) | ≈0.05 s | 1 µs (cached) |

Excel export of a deferred acid-base result: 0.031 s (no figures involved).

Not done: caching of native spectroscopy/NMR builds across page switches (a redraw costs ~30 ms and
depends on the page's controls and overrides; caching it would add invalidation risk for no
perceptible gain). Kinetics draws natively already and was not changed.
