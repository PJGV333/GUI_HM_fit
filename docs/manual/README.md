# HM Fit manual: sources

Readers: open the manual from the *Help* menu of HM Fit, or start at [index.md](index.md). It has 13 parts and [16 tutorials](tutorials/index.md).

## Building it

```bash
python -m venv .venv-docs && . .venv-docs/bin/activate
pip install -r docs/manual/requirements-docs.txt
python docs/manual/tools/build.py html     # docs/manual/_build/html, the folder the Help menu opens
python docs/manual/tools/build.py pdf      # HMFit_Manual.pdf in the same folder; needs Chromium or Chrome
```

HM Fit itself does not need these packages.

## What is where

| Path | Contents |
|---|---|
| `*.md`, `tutorials/*.md` | text (MyST Markdown), in English |
| `locale/es/` | Spanish translation (gettext). `build.py gettext` updates it after a change of the text |
| `images/gui/` | pictures of the real window, made by `tools/tutorials.py`, `tools/captures.py` and `tools/workbook_images.py` |
| `images/fig/` | scientific figures, made by `tools/figures.py` |
| `data/tutorials/`, `data/templates/` | downloadable data; origin and licences in [PROVENANCE.md](data/PROVENANCE.md) |
| `data/results/` | results of the tutorials; the tables of the manual are written from them |
| `tools/check_manual.py` | checks links, pictures, numbers and names of controls |

After a change in the program run, in this order, with the environment of HM Fit:

```bash
python docs/manual/tools/tutorials.py && python docs/manual/tools/evidence.py
python docs/manual/tools/figures.py && python docs/manual/tools/captures.py
python docs/manual/tools/workbook_images.py          # needs LibreOffice and pdftoppm
python docs/manual/tools/check_manual.py
```

`check_manual.py` names the numbers of the text that no longer agree with the results.

## For the maintainers

[VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md), [READINESS_AUDIT.md](READINESS_AUDIT.md) and [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) are not part of the manual for users.
