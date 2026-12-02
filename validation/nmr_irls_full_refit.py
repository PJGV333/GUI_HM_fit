"""Experimental full-IRLS replay through the production NMR processor.

Not connected to Errors or coverage claims. A prepared refitter keeps original
data in memory and reruns the original fit configuration for each replicate.
"""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd

from hmfit_core.api import run_nmr_fit


class IRLSRefitter:
    """Load once and rerun the production estimator with the original starts."""
    def __init__(self, config, data_frames=None):
        self.config = copy.deepcopy(dict(config))
        cfg = self.config
        # The local-optimality diagnostic never changes the estimate; skip its cost per replica.
        cfg['local_optimality_check'] = False
        if cfg.get('weights_mode') != 'irls':
            raise ValueError('Explicit IRLS weight mode required.')
        if str(cfg.get('optimizer', 'powell')).strip().lower() != 'powell':
            raise ValueError('Experimental replay currently supports deterministic Powell only.')
        count = int(cfg.get('multi_start_runs', 1) or 1)
        seeds = cfg.get('multi_start_seeds')
        if count > 1 and (seeds is None or len(seeds) != count or any(seed is None for seed in seeds)):
            raise ValueError('All multistart seeds must be explicitly specified.')
        self.signals = list(cfg['signal_names'])
        if not self.signals or len(self.signals) != len(set(self.signals)):
            raise ValueError('Signal names must be nonempty and unique.')
        if data_frames is None:
            data_frames = (pd.read_excel(cfg['file_path'], sheet_name=cfg['nmr_sheet'], header=0),
                           pd.read_excel(cfg['file_path'], sheet_name=cfg['conc_sheet'], header=0))
        if (not isinstance(data_frames, (tuple, list)) or len(data_frames) != 2
                or not all(isinstance(frame, pd.DataFrame) for frame in data_frames)):
            raise ValueError('data_frames must contain shift and concentration DataFrames')
        self.shifts, self.concentrations = (frame.copy(deep=True) for frame in data_frames)
        if not self.shifts.columns.is_unique or not self.concentrations.columns.is_unique:
            raise ValueError('DataFrame column names must be unique.')
        self.observed = self.shifts[self.signals].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)

    def refit(self, data_star):
        """Run one replica; reject a changed observation mask."""
        replica = np.asarray(data_star, dtype=float)
        if replica.shape != self.observed.shape:
            raise ValueError('Replica shape differs from original observations.')
        if np.isinf(replica).any() or not np.array_equal(np.isfinite(replica), np.isfinite(self.observed)):
            raise ValueError('Replica observation mask differs from original observations.')
        shifts = self.shifts.copy(deep=True)
        for j, name in enumerate(self.signals):
            shifts[name] = replica[:, j]
        fit = run_nmr_fit(self.config, progress_cb=lambda _: None,
                          data_frames=(shifts, self.concentrations))
        if not fit.get('success'):
            return {'ok': False, 'failure_reason': 'fit_failed', 'error': fit.get('error'), 'fit': fit,
                    'optimizer_success': False, 'irls_convergence_verified': False}
        diag = fit.get('irls_diagnostics') or {}
        if not diag.get('optimizer_success', False) or not diag.get('all_optimizer_cycles_success', False):
            return {'ok': False, 'failure_reason': 'optimizer_failed', 'irls_diagnostics': diag, 'fit': fit,
                    'optimizer_success': False, 'irls_convergence_verified': False}
        change = diag.get('max_relative_weight_change')
        return {'ok': True, 'irls_diagnostics': diag, 'fit': fit, 'optimizer_success': True,
                'weights_within_5_percent': bool(change is not None and change < .05),
                'irls_convergence_verified': False}


def refit_irls(config, data_star):
    """Compatibility helper; prepare once with IRLSRefitter for multiple replicas."""
    return IRLSRefitter(config).refit(data_star)
