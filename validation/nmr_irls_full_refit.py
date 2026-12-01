"""Experimental full-IRLS replay through the production NMR processor.

Not connected to Errors or coverage claims. Each replicate copies the original
workbook, replaces only observed chemical shifts and reruns the original fit
configuration, including its original starting values and IRLS weight updates.
"""
from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from hmfit_core.api import run_nmr_fit


def refit_irls(config, data_star):
    """Run one research replica. Reject changed masks and unseeded restarts."""
    cfg = copy.deepcopy(dict(config))
    if cfg.get('weights_mode') != 'irls':
        raise ValueError('Explicit IRLS weight mode required.')
    if str(cfg.get('optimizer', 'powell')).strip().lower() != 'powell':
        raise ValueError('Experimental replay currently supports deterministic Powell only.')
    count = int(cfg.get('multi_start_runs', 1) or 1)
    seeds = cfg.get('multi_start_seeds')
    if count > 1 and (seeds is None or len(seeds) != count or any(seed is None for seed in seeds)):
        raise ValueError('All multistart seeds must be explicitly specified.')
    source = Path(cfg['file_path'])
    if source.suffix.lower() != '.xlsx':
        raise ValueError('Experimental replay supports .xlsx workbooks only.')
    sheet = cfg['nmr_sheet']
    signals = list(cfg['signal_names'])
    if not signals or len(signals) != len(set(signals)):
        raise ValueError('Signal names must be nonempty and unique.')
    original = pd.read_excel(source, sheet_name=sheet, header=0)
    observed = original[signals].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    replica = np.asarray(data_star, dtype=float)
    if replica.shape != observed.shape:
        raise ValueError('Replica shape differs from original observations.')
    if np.isinf(replica).any() or not np.array_equal(np.isfinite(replica), np.isfinite(observed)):
        raise ValueError('Replica observation mask differs from original observations.')
    with tempfile.TemporaryDirectory(prefix='hmfit-irls-refit-') as td:
        target = Path(td) / 'replicate.xlsx'
        shutil.copyfile(source, target)
        book = load_workbook(target)
        try:
            ws = book[sheet]
            headers = [cell.value for cell in ws[1]]
            if any(headers.count(signal) != 1 for signal in signals):
                raise ValueError('Workbook signal headers must be unique.')
            columns = [headers.index(signal) + 1 for signal in signals]
            for i in range(replica.shape[0]):
                for j, column in enumerate(columns):
                    value = replica[i, j]
                    ws.cell(row=i + 2, column=column, value=float(value) if np.isfinite(value) else None)
            book.save(target)
        finally:
            book.close()
        cfg['file_path'] = str(target)
        fit = run_nmr_fit(cfg, progress_cb=lambda _: None)
    if not fit.get('success'):
        return {'ok': False, 'failure_reason': 'fit_failed', 'error': fit.get('error'), 'fit': fit}
    diag = fit.get('irls_diagnostics') or {}
    if not diag.get('optimizer_success', False):
        return {'ok': False, 'failure_reason': 'optimizer_failed', 'irls_diagnostics': diag, 'fit': fit}
    return {'ok': True, 'irls_diagnostics': diag, 'fit': fit}
