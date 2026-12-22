# Third-party licences

HM Fit is distributed under the GNU General Public License, version 3 (see `LICENSE`). The packages contain the following components, each under its own licence. The full texts are inside each package, in the folder `third-party` or `third-party-licenses` beside this file: in the AppImage, `usr/share/licenses/hmfit`; in the Flatpak, `/app/share/licenses/org.hmfit.HMFit`; in the installed Windows program, `_internal`. `scripts/collect_licenses.py` collects them. The source of each component is on the web page of its project, and the source of HM Fit is at <https://github.com/PJGV333/GUI_HM_fit>.

| Component | Version tested | Licence |
|---|---|---|
| Python | 3.11 | PSF-2.0 |
| PySide6, Shiboken6 and Qt | 6.10.2 | LGPL-3.0-only, or GPL-2.0-only, or GPL-3.0-only |
| NumPy | 2.4.2 | BSD-3-Clause, with parts under 0BSD, MIT, Zlib and CC0-1.0 |
| SciPy | 1.17.1 | BSD-3-Clause |
| pandas | 3.0.1 | BSD-3-Clause |
| Matplotlib | 3.10.8 | Matplotlib licence (PSF-based) |
| openpyxl, et_xmlfile | 3.1.5, 2.0.0 | MIT |
| Pillow | 12.1.1 | MIT-CMU |
| contourpy, kiwisolver, cycler | 1.3.3, 1.4.9, 0.12.1 | BSD-3-Clause |
| fontTools, pyparsing, six | 4.61.1, 3.3.2, 1.17.0 | MIT |
| MathJax, in the HTML manual (`docs/manual/_static/tex-svg.js`) | 3.2.2 | Apache-2.0 |
| Furo and Sphinx styles, in the HTML manual | 2025.12.19, 9.2 | MIT, BSD-2-Clause |
| python-dateutil | 2.9.0.post0 | Apache-2.0 or BSD-3-Clause |
| packaging | 26.0 | Apache-2.0 or BSD-2-Clause |
| PyInstaller bootloader (AppImage and Windows) | at build time | GPL-2.0 with an exception for the packaged program |

The binary wheels of NumPy and SciPy also contain OpenBLAS (BSD-3-Clause) and the GCC runtime libraries (GPL-3.0 with the GCC Runtime Library Exception).

Qt also contains parts of others, under permissive licences: <https://doc.qt.io/qt-6/licenses-used-in-qt.html>. The Windows packages contain the Microsoft Visual C++ runtime, OpenSSL (Apache-2.0), SQLite (public domain) and libffi (MIT).

The AppImage also contains shared libraries of Ubuntu 22.04 that the window needs (X11 and xcb, xkbcommon, GLib, GTK, Cairo, Pango, fontconfig, FreeType, OpenSSL and others), under LGPL, MIT, Apache-2.0 and similar licences. The copyright file of each package is in the folder `third-party/system`. Their source is in the Ubuntu archive.

The tutorial data of third parties, with their licences, are listed in [docs/manual/data/PROVENANCE.md](docs/manual/data/PROVENANCE.md).
