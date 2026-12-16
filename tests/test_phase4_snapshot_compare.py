"""The UI snapshot comparator fails on incomplete records, not only on different values."""
import copy
import json

from tools.ui_audit.compare_snapshots import main


def _record():
    return {"fit_finished": True, "core_configs": [{"config": {"modelo": [[1]]}}],
            "result": {"k": "0x1.0p+0"}, "errors_output": {"se": ["0x1.0p-3"]}}


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_equal_records_pass(tmp_path, capsys):
    ref = {m: _record() for m in ("spectro", "nmr", "acid", "kinetics")}
    assert main([_write(tmp_path, "a.json", ref), _write(tmp_path, "b.json", copy.deepcopy(ref))]) == 0
    assert "RESULT: PASS" in capsys.readouterr().out


def test_incomplete_or_different_records_fail(tmp_path, capsys):
    ref = {m: _record() for m in ("spectro", "nmr", "acid", "kinetics")}
    cases = {
        "module missing": lambda s: s.pop("nmr"),
        "fit did not finish": lambda s: s["acid"].update(fit_finished=False),
        "no Errors output": lambda s: s["kinetics"].update(errors_output={}),
        "1 differences": lambda s: s["spectro"]["result"].update(k="0x1.0000000000001p+0"),
    }
    for expected, mutate in cases.items():
        new = copy.deepcopy(ref)
        mutate(new)
        assert main([_write(tmp_path, "a.json", ref), _write(tmp_path, "b.json", new)]) == 1, expected
        out = capsys.readouterr().out
        assert expected in out and "RESULT: FAIL" in out
