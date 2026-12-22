"""The rule "a change of the program changes the manual": the check that a pull request must pass."""
import importlib.util
from fnmatch import fnmatch
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_change", ROOT / "docs/manual/tools/check_change.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
TABLE = yaml.safe_load((ROOT / "docs/manual/traceability.yml").read_text(encoding="utf-8"))
UNITS = "hmfit/kinetics/data/units.py"
PAGE, SPANISH = "docs/manual/08-kinetics.md", "docs/manual/locale/es/LC_MESSAGES/08-kinetics.po"


def test_a_documented_function_needs_the_manual():
    problems, notes = cc.judge([UNITS], TABLE, [])
    assert problems and any("units.py" in n for n in notes)
    assert not cc.judge([UNITS, PAGE, SPANISH], TABLE, [])[0]


def test_a_reason_is_accepted_and_the_spanish_text_is_not_optional():
    assert not cc.judge([UNITS], TABLE, ["only moves code to another module"])[0]
    assert cc.judge([UNITS, PAGE], TABLE, ["only moves code to another module"])[0]


def test_changing_only_maintenance_files_of_the_manual_does_not_count():
    assert cc.judge([UNITS, "docs/manual/README.md", "docs/manual/images/gui/T10_steps.png"], TABLE, [])[0]


def test_new_controls_must_be_named():
    assert cc.judge([PAGE, SPANISH], TABLE, [], ["Smooth spectra"])[0]


def test_internal_changes_are_free():
    assert not cc.judge(["tests/test_acid_base.py", "hmfit_core/run_nmr.py"], TABLE, [])[0]


def test_every_source_file_is_classified():
    globs = [g for d in TABLE["functions"].values() for g in d["source"]] + TABLE["internal"]
    files = [p.relative_to(ROOT).as_posix() for d in ("hmfit", "hmfit_core", "hmfit_gui_qt") for p in (ROOT / d).rglob("*.py")]
    assert not [f for f in files if not f.endswith("__init__.py") and not any(fnmatch(f, g) for g in globs)]
