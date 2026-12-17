# SPDX-License-Identifier: GPL-3.0-or-later
"""Results presentation and reproducible reports (no Qt dependency).

* ``run_record``  - ``RunRecord``: structured snapshot of one calculation;
* ``formatting``  - display formatting of scientific numbers;
* ``project``     - the reproducible HM Fit project embedded in the XLSX workbook;
* ``xlsx_report`` - the results workbook (report + project);
* ``full_report`` - the on-demand full report (TXT / HTML).
"""
from .formatting import format_number  # noqa: F401
from .run_record import RunRecord, build_run_record  # noqa: F401
