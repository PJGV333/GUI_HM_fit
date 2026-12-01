"""Research-only full IRLS replay must use the production estimator."""
import numpy as np
import pytest

from validation import literature_benchmark as lit


def _case(tmp_path):
    case = lit.load_case('r09a-r1-11-3n')
    concentrations, shifts = lit.numeric_table(case)
    cfg = lit.gui_config(case, str(tmp_path / 'nmr.xlsx'), concentrations, shifts)
    cfg.update(weights_mode='irls', weights_schema_version=1)
    return cfg, shifts


def test_replay_of_original_data_matches_real_irls_fit(tmp_path, monkeypatch):
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import refit_irls

    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    original = run_nmr_fit(cfg, progress_cb=lambda _: None)
    replay = refit_irls(cfg, shifts)
    assert original['success'] and replay['ok'], replay
    assert replay['irls_diagnostics']['cycles'] >= 2
    a, b = original['export_data'], replay['fit']['export_data']
    np.testing.assert_allclose(a['k'], b['k'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(a['weights_used_for_fit'], b['weights_used_for_fit'], rtol=1e-9)
    np.testing.assert_allclose(np.asarray(a['Calculated_Chemical_Shifts'], float),
                               np.asarray(b['Calculated_Chemical_Shifts'], float),
                               atol=1e-10, equal_nan=True)
    assert a['fixed_mask'] == b['fixed_mask']


def test_replay_rejects_changed_observation_mask_and_unseeded_multistart(tmp_path):
    from validation.nmr_irls_full_refit import refit_irls
    cfg, shifts = _case(tmp_path)
    bad = shifts.copy()
    idx = np.argwhere(np.isfinite(bad))[0]
    bad[tuple(idx)] = np.nan
    with pytest.raises(ValueError, match='mask'):
        refit_irls(cfg, bad)
    with pytest.raises(ValueError, match='seed'):
        refit_irls(dict(cfg, multi_start_runs=2), shifts)


def test_replay_reestimates_weights_and_is_reproducible(tmp_path, monkeypatch):
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import refit_irls
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    original = refit_irls(cfg, shifts)
    perturb = shifts.copy()
    valid = np.isfinite(perturb[:, 0])
    perturb[valid, 0] += np.linspace(-.02, .02, valid.sum())
    first = refit_irls(cfg, perturb)
    second = refit_irls(cfg, perturb)
    assert original['ok'] and first['ok'] and second['ok']
    old = original['fit']['export_data']
    one, two = first['fit']['export_data'], second['fit']['export_data']
    assert not np.allclose(old['weights_used_for_fit'], one['weights_used_for_fit'])
    np.testing.assert_array_equal(one['weights_used_for_fit'], two['weights_used_for_fit'])
    np.testing.assert_array_equal(one['k'], two['k'])
    assert one['irls_diagnostics']['cycles'] >= 2


def test_replay_preserves_fixed_values_and_does_not_modify_input(tmp_path, monkeypatch):
    from hashlib import sha256
    from pathlib import Path
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import refit_irls
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    cfg.update(k_fixed=[True], fixed_mask=[True])
    path = Path(cfg['file_path'])
    before = sha256(path.read_bytes()).digest()
    out = refit_irls(cfg, shifts)
    assert out['ok']
    assert out['fit']['export_data']['k'] == cfg['initial_k']
    assert out['fit']['export_data']['fixed_mask'] == [True]
    assert sha256(path.read_bytes()).digest() == before


def test_replay_reports_failed_optimizer_instead_of_accepting_result(tmp_path, monkeypatch):
    from validation import nmr_irls_full_refit as replay
    cfg, shifts = _case(tmp_path)
    monkeypatch.setattr(replay, 'run_nmr_fit', lambda *_a, **_kw: {
        'success': True, 'irls_diagnostics': {'optimizer_success': False, 'cycles': 1},
    })
    out = replay.refit_irls(cfg, shifts)
    assert not out['ok']
    assert out['failure_reason'] == 'optimizer_failed'
