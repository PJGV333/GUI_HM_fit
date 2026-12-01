"""Bounded comparison of pre-E.5 and current golden spectral fits."""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np


def worker():
    from hmfit_core import run_spectroscopy
    from tests.test_spectro_golden_regression import _base_config, _build_dataset
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for seed in (1, 2, 3):
            path = Path(td) / f'g{seed}.xlsx'
            _build_dataset(path, seed=seed, tail_noise=.0015 if seed == 3 else 0.)
            basic = _base_config(path)
            basic['render_graphs'] = False
            advanced = dict(basic, baseline_mode='range', baseline_start=450., baseline_end=600.,
                            baseline_auto_quantile=.20, weighting_mode='std', weighting_power=1.,
                            weighting_normalize=True, eps_solver_mode='soft_bound', mu=.01,
                            delta_mode='relative', delta_rel=.005, alpha_smooth=.02)
            variants = [('basic', basic), ('advanced', advanced)]
            if seed == 1:
                variants += [
                    ('basic_baseline', dict(basic, baseline_mode='range', baseline_start=450., baseline_end=600.)),
                    ('basic_weights', dict(basic, weighting_mode='std', weighting_power=1., weighting_normalize=True)),
                    ('advanced_no_baseline', dict(advanced, baseline_mode='off')),
                    ('advanced_no_weights', dict(advanced, weighting_mode='none')),
                    ('advanced_no_bound', dict(advanced, eps_solver_mode='soft_penalty', delta_mode='off')),
                    ('advanced_no_smooth', dict(advanced, alpha_smooth=0.)),
                ]
            for name, cfg in variants:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_spectroscopy(cfg)
                if not result.get('success'):
                    rows.append({'seed': seed, 'variant': name, 'error': result.get('error')})
                    continue
                e = result['export_data']
                C, G, A = (np.asarray(e[k], float) for k in ('C', 'abs_group_map', 'A_solver'))
                actual = (C @ G @ A.T).T
                observed = np.asarray(e['Y'], float)
                r = actual - observed
                weights = np.asarray(e['weights'], float)
                rows.append({'seed': seed, 'variant': name, 'k': e['k'], 'A_solver': e['A_solver'],
                    'actual_prediction': actual.tolist(), 'actual_rms': float(np.sqrt(np.mean(r*r))),
                    'actual_mae': float(np.mean(np.abs(r))), 'actual_weighted_rms': float(np.sqrt(np.mean((r.T*weights)**2))),
                    'reported_rms': result['statistics']['RMS'], 'reported_mae': result['statistics']['MAE'],
                    'outer_objective': result['optimizer_result']['objective_rms'],
                    'inner_status': result['inner_optimality']['status']})
    return rows


def compare():
    root = Path(__file__).resolve().parents[1]
    script = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as td:
        old = Path(td) / 'old'
        old.mkdir()
        archive = subprocess.check_output(['git', 'archive', '4967989'], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(old, filter='data')
        def invoke(repo):
            env = os.environ.copy()
            env['PYTHONPATH'] = str(repo)
            return json.loads(subprocess.check_output([sys.executable, script, '--worker'], cwd=repo, env=env, text=True))
        before, after = invoke(old), invoke(root)
    summaries = []
    for a, b in zip(before, after, strict=True):
        assert (a['seed'], a['variant']) == (b['seed'], b['variant'])
        if 'error' in a or 'error' in b:
            summaries.append({'seed': a['seed'], 'variant': a['variant'], 'before_error': a.get('error'), 'after_error': b.get('error')})
            continue
        summaries.append({'seed': a['seed'], 'variant': a['variant'],
            'before_k': a['k'], 'after_k': b['k'],
            'max_abs_k_change': float(np.max(np.abs(np.asarray(a['k'])-b['k']))),
            'max_abs_absorptivity_change': float(np.max(np.abs(np.asarray(a['A_solver'])-b['A_solver']))),
            'max_abs_prediction_change': float(np.max(np.abs(np.asarray(a['actual_prediction'])-b['actual_prediction']))),
            'before_reported_rms': a['reported_rms'], 'after_reported_rms': b['reported_rms'],
            'actual_rms': b['actual_rms'], 'actual_mae': b['actual_mae'],
            'actual_weighted_rms': b['actual_weighted_rms'], 'outer_objective': b['outer_objective'],
            'inner_status': b['inner_status']})
    return {'reference_commit': '4967989', 'head': subprocess.check_output(['git','rev-parse','HEAD'], cwd=root, text=True).strip(),
            'worktree_modified': bool(subprocess.check_output(['git','status','--porcelain'], cwd=root, text=True).strip()),
            'records': summaries}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    print(json.dumps(worker() if args.worker else compare(), indent=2, allow_nan=False))
