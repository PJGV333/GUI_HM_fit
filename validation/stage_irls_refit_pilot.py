"""Small preregistered IRLS full-refit pilot; not a coverage validation."""
import contextlib
import io
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from hmfit_core.api import run_nmr_fit
from hmfit_core.processors import nmr_processor
from hmfit_core.utils.errors import bootstrap_full_refit, make_wild_data_star_fn
from tests.test_phase2_invariants_matrix import _nmr_case
from validation.nmr_irls_full_refit import refit_irls


def run():
    ctx, _ = _nmr_case('mixed')
    truth = np.array([3.5, 6.5])
    clean = np.asarray(ctx['y_fit_hat'], float)
    totals = np.asarray(ctx['C_T'], float)
    records = []
    old_graphs = nmr_processor.generate_figure_base64, nmr_processor.generate_figure2_base64
    nmr_processor.generate_figure_base64 = lambda *a, **kw: ''
    nmr_processor.generate_figure2_base64 = lambda *a, **kw: ''
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='hmfit-irls-pilot-') as td:
            for scenario, sigma in [('homoscedastic', [.002, .002]), ('heteroscedastic', [.001, .004])]:
                for index, seed in enumerate(range(310, 314)):
                    rng = np.random.default_rng(seed)
                    dq = clean + rng.normal(size=clean.shape)*np.asarray(sigma)[None, :]
                    dq[0, 0] = np.nan
                    dq[3, 1] = np.nan
                    path = Path(td) / f'{scenario}-{seed}.xlsx'
                    df = pd.DataFrame(np.column_stack((totals, dq)), columns=['H','G','s1','s2'])
                    df.to_excel(path, sheet_name='data', index=False)
                    cfg = {'file_path': str(path), 'nmr_sheet':'data', 'conc_sheet':'data',
                           'column_names':['H','G'], 'signal_names':['s1','s2'], 'receptor_label':'H',
                           'guest_label':'G', 'modelo':np.asarray(ctx['modelo_solver']).T.tolist(),
                           'non_abs_species':ctx['non_abs_species'], 'algorithm':'Newton-Raphson',
                           'model_settings':'Free', 'optimizer':'powell', 'initial_k':[3.4, 6.5],
                           'bounds':[(0., 10.), (0., 10.)], 'k_fixed':[False, True],
                           'weights_mode':'irls', 'weights_schema_version':1, 'multi_start_runs':1,
                           'signal_parents':['H','H']}
                    row = {'scenario':scenario, 'seed':seed, 'sigma':sigma, 'truth':truth.tolist(),
                           'replicates_requested':4, 'bootstrap_seed':20261201+index}
                    with contextlib.redirect_stdout(io.StringIO()):
                        fit = run_nmr_fit(cfg, progress_cb=lambda _: None)
                    if not fit.get('success') or not (fit.get('irls_diagnostics') or {}).get('optimizer_success'):
                        row.update(status='primary_failed', error=fit.get('error'),
                                   irls_diagnostics=fit.get('irls_diagnostics'))
                        records.append(row)
                        continue
                    ed = fit['export_data']
                    fitted = np.asarray(ed['Calculated_Chemical_Shifts'], float)
                    maker = make_wild_data_star_fn(fitted, dq, block='element', n_params_total=0,
                                                  mask=np.isfinite(dq), kind_default='rademacher')
                    attempts = []
                    def call(data, theta0, max_iter=30, tol=1e-8):
                        try:
                            with contextlib.redirect_stdout(io.StringIO()):
                                replay = refit_irls(cfg, data)
                            info = {'failure_reason':replay.get('failure_reason'),
                                    'irls_diagnostics':replay.get('irls_diagnostics')}
                            if not replay['ok']:
                                attempts.append(info)
                                return theta0, False, info
                            e = replay['fit']['export_data']
                            info['weights_used_for_fit'] = e['weights_used_for_fit']
                            attempts.append(info)
                            return np.asarray(e['k'], float), True, info
                        except Exception as exc:
                            info = {'failure_reason':'exception', 'error':str(exc)}
                            attempts.append(info)
                            return theta0, False, info
                    boot = bootstrap_full_refit(ed['k'], maker, call, 4, seed=20261201+index,
                                                wild='rademacher', fail_policy='skip')
                    samples = np.asarray(boot['samples'], float)
                    interval = None if not len(samples) else [float(np.quantile(samples[:, 0], .025)),
                                                               float(np.quantile(samples[:, 0], .975))]
                    row.update(status='ok', estimate=ed['k'], weights=ed['weights_used_for_fit'],
                               irls_diagnostics=ed['irls_diagnostics'],
                               at_bound=bool(abs(ed['k'][0]) < 1e-7 or abs(ed['k'][0]-10.) < 1e-7),
                               bootstrap_attempted=boot['n_attempted'], bootstrap_success=boot['n_success'],
                               bootstrap_fail=boot['n_fail'], bootstrap_failure_reasons=boot['failure_reasons'],
                               conditional_interval=interval,
                               conditional_contains_truth=None if interval is None else bool(interval[0] <= truth[0] <= interval[1]),
                               samples=samples.tolist(), attempts=attempts)
                    records.append(row)
    finally:
        nmr_processor.generate_figure_base64, nmr_processor.generate_figure2_base64 = old_graphs
    return {'design':'exploratory; four outer fits per scenario; not calibrated',
            'python':platform.python_version(), 'numpy':np.__version__, 'scipy':scipy.__version__,
            'seconds':time.perf_counter()-t0, 'records':records}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
