"""Bounded reproducibility and equivalent-scaling controls for E.4 candidates."""
import json
from pathlib import Path
import numpy as np
from hmfit_core.utils.nnls_utils import WeightedLinearSolveError
from validation.stage_e4_newton_candidate import _solve_weighted_penalty_newton_verified
from validation.stage_e4_reference_audit import run as reference_audit


def run():
    rows = json.loads((Path(__file__).parent / 'results/stage_e4_failure_trace.json').read_text())['records']
    out = []
    for row in rows:
        p = row['system']
        C, Y, W, lb = (np.asarray(p[k], float) for k in ('C', 'Y', 'W', 'lower'))
        L = np.asarray(p['L'], float) if p['L'] is not None else None
        for scale in (0.1, 1., 10.):
            for budget in (5, 60, 300):
                # A'=scale*A, Y'=scale*Y, lower'=scale*lower: objective scales by scale².
                # No alteration of relative penalty strength or KKT tolerance.
                try:
                    A, info = _solve_weighted_penalty_newton_verified(C, scale*Y, W, p['ridge'], p['mu'],
                        scale*lb, p['alpha'], L, budget, return_info=True)
                    record = {'status': 'verified', 'iterations': info['iterations'], 'max_abs_A_unscaled': float(np.max(np.abs(A/scale)))}
                except WeightedLinearSolveError as exc:
                    record = {'status': 'failed_explicitly', 'reason': str(exc).split(':')[0]}
                    if hasattr(exc, 'diagnostics'):
                        record['kkt'] = exc.diagnostics['projected_gradient_normalized']
                out.append({'case': row['case'], 'scale': scale, 'max_iters': budget, **record})
    first, second = reference_audit(), reference_audit()
    return {'controls': out, 'repeated_audit_exactly_equal': first == second,
            'note': 'KKT tolerances unchanged; iteration budget is not a KKT tolerance.'}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
