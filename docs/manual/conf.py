# Sphinx configuration of the HM Fit manual. Build with tools/build.py.
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_ext"))

project = "HM Fit"
author = "The HM Fit authors"
copyright = "2026, the HM Fit authors. GPL-3.0-or-later"
# the version printed in the manual is the one of the program it documents
version = release = os.getenv("HMFIT_MANUAL_VERSION") or re.search(r'VERSION\s*=\s*"([^"]+)"', (HERE.parents[1] / "hmfit_gui_qt/version.py").read_text()).group(1)
extensions = ["myst_parser", "sphinx.ext.mathjax", "sphinx_copybutton", "hmfit_manual"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "attrs_inline"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "_ext", "locale", "data", "tools", "README.md", "READINESS_AUDIT.md", "RELEASE_CHECKLIST.md", "VALIDATION_PROTOCOL.md", "MANUAL_TEST_CHECKLIST.md"]
numfig = True
math_number_all = False
math_eqref_format = "({number})"
language = "en"
figure_language_filename = "{path}{language}/{basename}{ext}"      # images/fig/es holds the figures with Spanish words
locale_dirs = ["locale/"]
gettext_compact = False
gettext_additional_targets = ["index"]

html_theme = "furo"
html_title = f"HM Fit manual · {version}"
html_static_path = ["_static"]
html_css_files = ["manual.css"]
html_show_sourcelink = False
html_copy_source = False
# local copy: the equations need no network
mathjax_path = "tex-svg.js"
mathjax3_config = {"svg": {"fontCache": "global"}}
html_theme_options = {"light_css_variables": {"color-brand-primary": "#0b4f7c", "color-brand-content": "#0b4f7c"},
                      "dark_css_variables": {"color-brand-primary": "#7cc4ee", "color-brand-content": "#7cc4ee"}}
nitpicky = False
