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
    assert replay['optimizer_success'] is True
    assert replay['irls_convergence_verified'] is False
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
    assert out['irls_convergence_verified'] is False


def test_memory_fit_matches_file_fit_without_reading_excel(tmp_path, monkeypatch):
    import pandas as pd
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.processors import nmr_processor
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, _ = _case(tmp_path)
    signals = pd.read_excel(cfg['file_path'], sheet_name=cfg['nmr_sheet'])
    concentrations = pd.read_excel(cfg['file_path'], sheet_name=cfg['conc_sheet'])
    captured = []
    calculate_errors = nmr_processor.compute_errors_nmr_varpro
    def capture(*args, **kwargs):
        value = calculate_errors(*args, **kwargs)
        captured.append(value['coef'])
        return value
    monkeypatch.setattr(nmr_processor, 'compute_errors_nmr_varpro', capture)
    original = run_nmr_fit(cfg, progress_cb=lambda _: None)
    def reject_read(*_args, **_kwargs):
        raise AssertionError('memory fit attempted Excel read')
    monkeypatch.setattr(pd, 'read_excel', reject_read)
    memory_cfg = dict(cfg)
    del memory_cfg['file_path']
    # without explicit seeds a run draws and records its own; the replay uses those
    memory_cfg['multi_start_seeds'] = original['export_data']['multistart']['seeds_used']
    memory_cfg['multi_start_seed_source'] = 'generated'
    result = run_nmr_fit(memory_cfg, progress_cb=lambda _: None, data_frames=(signals, concentrations))
    assert original['success'] and result['success']
    a, b = original['export_data'], result['export_data']
    for key in ['k', 'weights_used_for_fit', 'Calculated_Chemical_Shifts', 'Chemical_Shifts']:
        np.testing.assert_allclose(np.asarray(a[key], float), np.asarray(b[key], float), rtol=0, atol=1e-12, equal_nan=True)
    assert a['fixed_mask'] == b['fixed_mask']
    np.testing.assert_allclose(captured[0], captured[1], rtol=0, atol=1e-12, equal_nan=True)
    assert a['weighted_ssq_fit'] == pytest.approx(b['weighted_ssq_fit'], abs=1e-18)
    assert original['irls_diagnostics'] == result['irls_diagnostics']


def test_prepared_refitter_never_reads_or_writes_xlsx_per_replica(tmp_path, monkeypatch):
    import pandas as pd
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    refitter = IRLSRefitter(cfg)
    def reject_io(*_args, **_kwargs):
        raise AssertionError('replica performed Excel I/O')
    monkeypatch.setattr(pd, 'read_excel', reject_io)
    monkeypatch.setattr(pd.DataFrame, 'to_excel', reject_io)
    one = refitter.refit(shifts)
    two = refitter.refit(shifts)
    assert one['ok'] and two['ok']
    np.testing.assert_array_equal(one['fit']['export_data']['k'], two['fit']['export_data']['k'])


def test_memory_refit_12_two_free_with_missing_signals_and_seeded_starts(tmp_path, monkeypatch):
    import pandas as pd
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.processors import nmr_processor
    from tests.test_phase2_invariants_matrix import _nmr_case
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    ctx, _ = _nmr_case('none_fixed')
    data = np.asarray(ctx['dq'], float)
    data[0,0] = np.nan
    data[3,1] = np.nan
    shifts = pd.DataFrame(data, columns=['s1','s2'])
    conc = pd.DataFrame(ctx['C_T'], columns=['H','G'])
    path = tmp_path / 'nmr-12.xlsx'
    with pd.ExcelWriter(path) as writer:
        shifts.to_excel(writer, sheet_name='shifts', index=False)
        conc.to_excel(writer, sheet_name='conc', index=False)
    # Compare identical floating-point inputs, not pre/post XLSX rounding.
    shifts = pd.read_excel(path, sheet_name='shifts')
    conc = pd.read_excel(path, sheet_name='conc')
    data = shifts.to_numpy(dtype=float)
    cfg = {'file_path':str(path), 'nmr_sheet':'shifts', 'conc_sheet':'conc',
           'column_names':['H','G'], 'signal_names':['s1','s2'], 'receptor_label':'H', 'guest_label':'G',
           'modelo':np.asarray(ctx['modelo_solver']).T.tolist(), 'non_abs_species':ctx['non_abs_species'],
           'algorithm':'Newton-Raphson', 'model_settings':'Free', 'optimizer':'powell',
           'initial_k':[3.4,6.2], 'bounds':[(2.,5.),(5.,8.)], 'k_fixed':[False,False],
           'weights_mode':'irls', 'weights_schema_version':1, 'multi_start_runs':2,
           'multi_start_seeds':[23,24], 'signal_parents':['H','H']}
    baseline = run_nmr_fit(cfg, progress_cb=lambda _:None)
    memory = run_nmr_fit(cfg, progress_cb=lambda _:None, data_frames=(shifts,conc))
    replica = IRLSRefitter(cfg, (shifts,conc)).refit(data)
    assert baseline['success'] and memory['success'] and replica['ok']
    for candidate in [memory, replica['fit']]:
        a, b = baseline['export_data'], candidate['export_data']
        for key in ['k','weights_used_for_fit','Chemical_Shifts','Calculated_Chemical_Shifts']:
            np.testing.assert_allclose(np.asarray(a[key],float),np.asarray(b[key],float),
                                       rtol=1e-9,atol=1e-11,equal_nan=True)
        # The replica skips only the non-destructive local-optimality diagnostic.
        strip = lambda d: {k: v for k, v in d.items() if k != 'local_optimality'}
        assert strip(a['irls_diagnostics']) == strip(b['irls_diagnostics'])
        assert a['weighted_ssq_fit'] == pytest.approx(b['weighted_ssq_fit'], rel=1e-10)
    assert replica['irls_diagnostics']['local_optimality'] == {'status': 'not_run'}


@pytest.mark.parametrize('bounds,initial,edge', [((1.0,2.0),2.0,2.0), ((4.0,5.0),4.0,4.0)])
def test_memory_refit_preserves_active_bounds(tmp_path, monkeypatch, bounds, initial, edge):
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    cfg.update(initial_k=[initial], bounds=[bounds])
    original = run_nmr_fit(cfg, progress_cb=lambda _: None)
    replay = IRLSRefitter(cfg).refit(shifts)
    assert original['success'] and replay['ok']
    # Powell's bounded solution is numerically close to the limiting edge.
    assert abs(original['export_data']['k'][0] - edge) < 1e-4
    assert original['export_data']['active_bound_mask'] == [True]
    assert replay['fit']['export_data']['active_bound_mask'] == [True]
    assert original['export_data']['SE_log10K'] == [None]
    np.testing.assert_allclose(original['export_data']['k'], replay['fit']['export_data']['k'], atol=1e-10)


def test_failed_earlier_optimizer_cycle_is_not_hidden_by_later_success(tmp_path, monkeypatch):
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    optimizer = nmr_processor.optimize.minimize
    calls = []
    def fail_first(*args, **kwargs):
        result = optimizer(*args, **kwargs)
        calls.append(result)
        if len(calls) == 1:
            result.success = False
        return result
    monkeypatch.setattr(nmr_processor.optimize, 'minimize', fail_first)
    result = IRLSRefitter(cfg).refit(shifts)
    assert len(calls) >= 2 and calls[-1].success
    assert result['irls_diagnostics']['optimizer_success'] is True
    assert result['irls_diagnostics']['all_optimizer_cycles_success'] is False
    assert not result['ok']
    assert result['failure_reason'] == 'optimizer_failed'


def test_real_powell_evaluation_limit_is_a_failed_replica(tmp_path, monkeypatch):
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    optimizer = nmr_processor.optimize.minimize
    def limited(*args, **kwargs):
        kwargs['options'] = {'maxfev': 1}
        return optimizer(*args, **kwargs)
    monkeypatch.setattr(nmr_processor.optimize, 'minimize', limited)
    result = IRLSRefitter(cfg).refit(shifts)
    assert not result['ok']
    assert result['failure_reason'] in ('optimizer_failed', 'fit_failed')
    assert not result['optimizer_success']


def test_multistart_records_discarded_exception_and_success(tmp_path, monkeypatch):
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    cfg.update(multi_start_runs=2, multi_start_seeds=[23, 24], multi_start_parallel=False)
    optimizer = nmr_processor.optimize.minimize
    calls = []
    def fail_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('injected start failure')
        return optimizer(*args, **kwargs)
    monkeypatch.setattr(nmr_processor.optimize, 'minimize', fail_first)
    result = IRLSRefitter(cfg).refit(shifts)
    assert result['ok']
    records = result['irls_diagnostics']['optimizer_start_records']
    assert any(x['cycle'] == 1 and x['start'] == 1 and x['status'] == 'exception'
               and 'injected start failure' in x['message'] for x in records)
    assert any(x['cycle'] == 1 and x['start'] == 2 and x['optimizer_success'] for x in records)


def test_parallel_infrastructure_failure_keeps_records_and_sequential_fallback(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    from hmfit_core.processors import nmr_processor
    from validation.nmr_irls_full_refit import IRLSRefitter
    monkeypatch.setattr(nmr_processor, 'generate_figure_base64', lambda *a, **kw: '')
    monkeypatch.setattr(nmr_processor, 'generate_figure2_base64', lambda *a, **kw: '')
    cfg, shifts = _case(tmp_path)
    cfg.update(multi_start_runs=2, multi_start_seeds=[23, 24], multi_start_parallel=False)
    reference = IRLSRefitter(cfg).refit(shifts)
    assert reference['ok']

    class BrokenOnShutdownExecutor:
        """Runs starts in-process, then the pool breaks on shutdown."""
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def submit(self, fn, payload):
            fut = Future()
            fut.set_result(fn(payload))
            return fut
        def __exit__(self, *exc):
            raise BrokenProcessPool('injected pool failure')

    monkeypatch.setattr(nmr_processor, 'ProcessPoolExecutor', BrokenOnShutdownExecutor)
    cfg.update(multi_start_parallel=True, multi_start_max_workers=2)
    result = IRLSRefitter(cfg).refit(shifts)
    assert result['ok'] and result['optimizer_success']
    diag = result['irls_diagnostics']
    fallbacks = diag['multistart_parallel_fallbacks']
    assert [f['cycle'] for f in fallbacks] == list(range(1, diag['cycles'] + 1))
    assert all('BrokenProcessPool' in f['reason'] and 'injected pool failure' in f['reason']
               and f['parallel_starts_recorded'] == 2 for f in fallbacks)
    records = diag['optimizer_start_records']
    for cycle in range(1, diag['cycles'] + 1):
        for mode in ('parallel', 'sequential'):
            keys = [(x['start'], x['status']) for x in records
                    if x['cycle'] == cycle and x['execution_mode'] == mode]
            assert sorted(keys) == [(1, 'completed'), (2, 'completed')]
    assert len(records) == 4 * diag['cycles']  # no duplicates beyond the effective attempts
    # Selection, weights and constants are unaffected by the fallback.
    a, b = reference['fit']['export_data'], result['fit']['export_data']
    np.testing.assert_allclose(a['k'], b['k'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(a['weights_used_for_fit'], b['weights_used_for_fit'], rtol=1e-12)
    assert reference['irls_diagnostics']['cycles'] == diag['cycles']
    assert reference['irls_diagnostics']['stop_reason'] == diag['stop_reason']
