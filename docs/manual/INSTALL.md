# Installation

## Packages

Installers for Linux (AppImage, Flatpak) and Windows (installer, portable) are attached to the [releases](https://github.com/PJGV333/GUI_HM_fit/releases). They contain Python and every library. A release may be older than the code described in this manual: check its changelog.

## From source

You need Python 3.11 to 3.14 and about 1 GB of disk space.

```bash
git clone https://github.com/PJGV333/GUI_HM_fit.git
cd GUI_HM_fit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements_qt.txt -c constraints.txt
python -m hmfit_gui_qt
```

`constraints.txt` holds the exact versions the test suite passes with. Without it `pip` may choose newer ones that have not been tested; the limits of `requirements_qt.txt` still apply.

On a Linux system without a desktop, Qt also needs `libegl1 libgl1 libxkbcommon0 libxkbcommon-x11-0 libdbus-1-3 libfontconfig1 libglib2.0-0`.

## Check the installation

```bash
python examples/run_examples.py
```

Five short fits print the true and the fitted values. The command ends with an error if one differs.

## Working offline

HM Fit fits, opens and saves without a network. The only connection it makes is to the public GitHub API, to look for a new version when it starts. Without a network that check fails silently. No data or results are sent.

## What has been tested

| System | Python | How |
|---|---|---|
| Ubuntu 24.04 | 3.11, 3.14 | full test suite, in every change |
| Windows (GitHub runner) | 3.11, 3.14 | test suite without the interface, in every change |
| Linux, clean environment | 3.11, 3.13 | installation and start without network, 21 December 2026 |
| macOS | — | not tested |
