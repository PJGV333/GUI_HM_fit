# Contributing to HM Fit

## Before you start

- Python 3.11 to 3.14. `python -m pip install -r requirements_qt.txt -r requirements-dev.txt -c constraints.txt`
- Run the tests with `QT_QPA_PLATFORM=offscreen python -m pytest -q`. The slow campaigns are not part of a normal change. Use a clone: the source archives of the releases do not include the measurements transcribed from articles (`tests/data/literature`) nor the raw results of the campaigns.
- Read [docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md](docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md) before changing a calculation, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the structure of the code.
- Work on a branch and open a pull request. Merge only when all the checks are green.
- Golden values and tolerances of the tests are not changed to make a test pass. If a result changes, explain why in the pull request.

## The manual

**The manual is a permanent part of the program. A pull request that changes something a user can see changes the manual too**, in English and in Spanish. This includes controls, defaults, units, messages, formulas, results, files and limitations. Building the manual again is not updating it: the text, the pictures and the numbers must describe the new behaviour.

What belongs to the manual, all in `docs/manual/`:

| What | Where |
|---|---|
| English text (the source) | `*.md`, `tutorials/*.md` |
| Spanish text | `locale/es/LC_MESSAGES/**/*.po` |
| Pictures of the program and of the workbook | `images/gui/`, made by `tools/tutorials.py`, `tools/captures.py`, `tools/workbook_images.py` |
| Scientific figures (vector) | `images/fig/`, made by `tools/figures.py`; Spanish words in `tools/figures_es.json` |
| Data, templates, reference results | `data/`, origin and licence of each file in `data/PROVENANCE.md` |
| Which code, chapter, tutorial and test belong together | `traceability.yml` and `coverage.md` |

### Steps

1. Find the function in `docs/manual/traceability.yml`. It gives the tests and the tutorials; `coverage.md` gives the chapter and the figure. A new function gets a row in both.
2. Change the English text.
3. If a window or a result changed, run the tutorials again and make the pictures: `python docs/manual/tools/tutorials.py T10` and the scripts listed in [docs/manual/README.md](docs/manual/README.md). `python docs/manual/tools/check_results.py` tells which numbers changed. Look at every new picture.
4. Get the new texts and translate them: `python docs/manual/tools/build.py gettext`, then edit the `.po` files.
5. Check:

   ```bash
   python docs/manual/tools/check_change.py origin/main
   python docs/manual/tools/check_translation.py --fresh
   python docs/manual/tools/build.py html --lang es --strict
   python docs/manual/tools/build.py html --strict
   python docs/manual/tools/build.py pdf --lang es
   python docs/manual/tools/build.py pdf
   python docs/manual/tools/check_manual.py
   python docs/manual/tools/check_pdf.py
   ```

### When the manual needs no change

An internal change (speed, structure, a test) may touch a file of a documented function. Say so with one line in the description of the pull request or in a commit message:

```text
Manual-Not-Needed: the change only moves code to another module
```

The reviewer reads the reason. Do not use it to postpone the manual.

### Style

Simple, precise language: short sentences, one idea in each, an example for each concept. Names of controls exactly as on the screen, in italics, also in Spanish. No generated images for data, equations, structures or windows. Every number comes from a run or from a calculation that can be repeated. Every reference is checked, and data that may not be redistributed are not included.

## Releases

The authors decide the version, the tag and the publication. See [docs/manual/RELEASE_CHECKLIST.md](docs/manual/RELEASE_CHECKLIST.md) and [build_all.md](build_all.md). Both editions of the manual are built from the same commit as the program.

## AI-assisted contributions

[OpenAI Codex](https://github.com/codex) assisted with the layout of the initial parameter estimates table and independently checked uncertainty estimates for reconstructed spectra in tutorial 20.
