"""Compare the E.4 B iterates under identical diagnostics; research only."""
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import lstsq

from hmfit_core.processors.spectroscopy_processor import spectral_inner_optimality
from hmfit_core.utils.nnls_utils import WeightedLinearSolveError
from validation.stage_e4_newton_candidate import _solve_weighted_penalty_newton_verified
from validation.stage_e4_newton_candidate_probe import high_precision_gradient
from validation.stage_e_golden_reference import refine_reference


def run():
    path = Path(__file__).resolve().parent / 'results/stage_e4_failure_trace.json'
    row = next(r for r in json.loads(path.read_text())['records'] if r['case'] == 'historical')
    p = row['system']
    C, Y, W, lower, L = (np.asarray(p[k], dtype=float) for k in ('C', 'Y', 'W', 'lower', 'L'))
    mu, alpha = p['mu'], p['alpha']
    assert np.array_equal(W, np.ones_like(W)) and p['ridge'] == 0
    D = np.diff(np.eye(Y.shape[1]), n=2, axis=0)
    reference = refine_reference(C, Y, L, lower[:, None], np.linalg.pinv(C) @ Y, mu=mu, alpha=alpha)
    try:
        candidate = _solve_weighted_penalty_newton_verified(C, Y, W, 0., mu, lower, alpha, L, p['max_iters'])
        candidate_status = 'returned'
    except WeightedLinearSolveError as exc:
        candidate = exc.last_iterate
        candidate_status = str(exc).split(':')[0]

    # One fixed-region iterative-refinement strategy: solve augmented residuals
    # by SVD, scaled by column norms.  Do not cross sign or bound regions.
    n, channels = reference.shape
    negative = reference.ravel() < 0
    design = np.vstack((np.kron(C, np.eye(channels)),
                        np.sqrt(mu) * np.diag(negative.astype(float)),
                        np.sqrt(alpha) * np.kron(np.eye(n), D)))
    rhs = np.concatenate((Y.ravel(), np.zeros(design.shape[0] - Y.size)))
    x = reference.ravel().copy()
    scale = np.linalg.norm(design, axis=0)
    corrections = []
    for _ in range(3):
        delta = lstsq(design / scale, rhs - design @ x, lapack_driver='gelsd')[0] / scale
        trial = x + delta
        if np.any(trial < np.broadcast_to(lower[:, None], reference.shape).ravel()) or np.any((trial < 0) != negative):
            corrections.append('region_or_bound_change_rejected')
            break
        x = trial
        corrections.append(float(np.linalg.norm(delta)))
    refined = x.reshape(reference.shape)

    def metrics(A):
        diagnostic = spectral_inner_optimality(C, Y, A, eps_solver_mode='soft_bound',
            weight_regularization_mode='absolute', mu=mu, alpha_smooth=alpha,
            smooth_matrix=L, lower_bound=lower, weights_row=W)
        precise = high_precision_gradient(C, Y, A, L, mu, alpha)
        terms = (C.T @ (C @ A), C.T @ Y, mu * np.minimum(A, 0.), alpha * (A @ L))
        denom = np.maximum(np.maximum.reduce([np.abs(v) for v in terms]), np.finfo(float).tiny)
        stable = C.T @ (C @ A - Y) + mu * np.minimum(A, 0.) + alpha * ((A @ D.T) @ D)
        residual = C @ A - Y
        return {'diagnostic': diagnostic, 'decimal_gradient_max': float(np.max(np.abs(precise))),
                'decimal_stationarity_normalized_unprojected': float(np.max(np.abs(precise) / denom)),
                'stable_gradient_max_abs_error': float(np.max(np.abs(stable - precise))),
                'objective': float(.5 * (np.sum(residual**2) + mu*np.sum(np.minimum(A, 0.)**2) + alpha*np.sum((A @ D.T)**2))),
                'min_slack': float(np.min(A - lower[:, None]))}
    return {'provenance': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
            'candidate_status': candidate_status, 'candidate': metrics(candidate), 'reference': metrics(reference),
            'scaled_svd_refined_reference': metrics(refined), 'refinement_correction_norms': corrections,
            'condition_C': float(np.linalg.cond(C)), 'condition_augmented_region': float(np.linalg.cond(design)),
            'condition_scaled_augmented_region': float(np.linalg.cond(design / scale)),
            'candidate_reference_absorptivity_difference_norm': float(np.linalg.norm(candidate-reference)),
            'candidate_reference_absorptivity_difference_max': float(np.max(np.abs(candidate-reference))),
            'candidate_reference_prediction_difference_norm': float(np.linalg.norm(C @ (candidate-reference)))}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
