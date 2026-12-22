# errors.py
import time
import numpy as _onp
from .np_backend import xp as np
from ..solvers.lm_conc import pinv_cs  # complex-step-safe

# ============================================================================
# DEEP DIAGNOSTICS: Análisis de identificabilidad y correlación
# ============================================================================

def compute_condition_from_psd_eigs(eigs, threshold=1e-16):
    """
    Calcula kappa = max(eigs)/min(eigs) para una matriz PSD.
    Si el mínimo es <= threshold * max, se considera singular (inf).
    """
    eigs = _onp.asarray(eigs)
    if eigs.size == 0:
        return 1.0
    wmax = _onp.max(eigs)
    if wmax <= 0:
        return float('inf')
    wmin = _onp.min(eigs)
    if wmin <= threshold * wmax:
        return float('inf')
    return float(wmax / wmin)

def classify_stability(cond, maxcorr, rank_eff, p_free,
                      cond_warn=1e4, cond_crit=1e8,
                      corr_warn=0.95, corr_crit=0.99):
    """
    Classifies stability using WORST case of cond, rank, and max correlation.
    """
    is_singular = (p_free > 0 and rank_eff < p_free)
    not_identifiable = (not _onp.isfinite(cond)) or (not _onp.isfinite(maxcorr))
    
    if is_singular:
        return "critical", "Ill-conditioned (Singular)"
    if not_identifiable or cond > cond_crit or maxcorr >= corr_crit:
        return "critical", "Ill-conditioned"
    if cond >= cond_warn or maxcorr >= corr_warn:
        return "warn", "Warning"
    return "excellent", "Stable"

def build_identifiability_report(JJT, Cov_free, param_names=None, thresholds=(1e4, 1e8)):
    """
    In-depth diagnostic: condition number, rank, and correlations.
    Returns a dict with metadata and text representations (English).
    """
    # 1. Eigenvalues
    try:
        eigs, vecs = _onp.linalg.eigh(JJT)
        eigs = _onp.sort(eigs)
    except Exception as e:
        return {"status": "error", "diag_summary": f"Error calculating eigenvalues: {e}"}

    cond = compute_condition_from_psd_eigs(eigs)
    
    # Effective rank calculation (eigs > 1e-16 * max_eig)
    wmax = _onp.max(eigs) if eigs.size > 0 else 0.0
    rank_eff = _onp.sum(eigs > 1e-16 * wmax) if wmax > 0 else 0
    p_free = eigs.size

    # 2. Correlation Matrix analysis
    # Use clip to avoid sqrt of negative or extremely small values
    d = _onp.sqrt(_onp.clip(_onp.diag(Cov_free), 1e-30, None))
    Corr = Cov_free / _onp.outer(d, d)
    Corr = _onp.clip(Corr, -1.0, 1.0)
    
    # Calculate max absolute off-diagonal correlation
    maxcorr = 0.0
    rows, cols = Corr.shape
    if rows > 1:
        off_diag = _onp.abs(Corr - _onp.eye(rows))
        # Use nanmax to handle any residual NaNs safely
        maxcorr = float(_onp.nanmax(off_diag))

    # 3. Final Combined Status
    warn_thr, crit_thr = thresholds
    status, label = classify_stability(cond, maxcorr, rank_eff, p_free, cond_warn=warn_thr, cond_crit=crit_thr)
    
    icon = "✅" if status == "excellent" else ("⚠️" if status == "warn" else "❌")
    
    # Reason flags for UI
    reasons = []
    if rank_eff < p_free: reasons.append("singular")
    if maxcorr >= 0.95: reasons.append("high correlation")
    if cond >= warn_thr: reasons.append("poor conditioning")

    # stability_indicator for the UI
    indicator = {
        "status": status,
        "label": label,
        "icon": icon,
        "cond": float(cond),
        "max_abs_corr": maxcorr,
        "rank_eff": int(rank_eff),
        "p_free": int(p_free),
        "reasons": reasons
    }

    # 4. Short summary
    summary = f"Stability: {icon} {label} (cond={cond:.2e}, max|r|={maxcorr:.3f})"

    # 5. Detailed report (full_text)
    lines = []
    lines.append("--- STABILITY DIAGNOSTICS ---")
    lines.append(f"Eigenvalues (min -> max):\n{eigs}")
    lines.append(f"Effective rank: {rank_eff} / {p_free}")
    lines.append(f"Condition number (κ): {cond:.2e}")
    lines.append(f"Max abs correlation: {maxcorr:.4f}")
    
    # Weakest mode
    if param_names and len(param_names) == eigs.size:
        weakest = vecs[:, 0]
        comps = [f"{param_names[i]}: {weakest[i]:.2f}" for i in range(len(weakest))]
        lines.append("\nWeakest mode (direction of highest uncertainty):")
        lines.append(", ".join(comps))

    # 6. Correlation Matrix
    lines.append("\n--- CORRELATION MATRIX ---")
    # Header with param names if possible, else indices
    col_labels = param_names if (param_names and len(param_names) == cols) else [str(i) for i in range(cols)]
    header = "      " + "  ".join([f"{str(l)[:5]:>5}" for l in col_labels])
    lines.append(header)
    
    for i in range(rows):
        row_label = col_labels[i]
        row_str = f"{str(row_label)[:4]:>4} |"
        for j in range(cols):
            val = Corr[i, j]
            mark = "*" if abs(val) > 0.95 and i != j else " "
            row_str += f"{val:6.2f}{mark}"
        lines.append(row_str)

    # High correlation pairs
    high_pairs = []
    lines.append("\nHighly correlated pairs (|r| > 0.95):")
    found = False
    for i in range(rows):
        for j in range(i+1, cols):
            if abs(Corr[i, j]) > 0.95:
                name_i = param_names[i] if (param_names and len(param_names) > i) else f"P{i}"
                name_j = param_names[j] if (param_names and len(param_names) > j) else f"P{j}"
                lines.append(f"  {name_i} <--> {name_j} : {Corr[i, j]:.4f}")
                high_pairs.append((name_i, name_j, float(Corr[i, j])))
                found = True
    
    if not found:
        lines.append("  None detected.")
    else:
        # Actionable suggestion only when high pairs exist
        lines.append("\nSuggestion: Check for components without signals (e.g., non-absorbing/non-observable species), fix one constant, or simplify the model.")
    
    lines.append("-----------------------------\n")

    return {
        "cond_jjt": float(cond),
        "eigs_jjt": eigs.tolist(),
        "status": status,
        "stability_indicator": indicator,
        "diag_summary": summary,
        "diag_full": "\n".join(lines),
        "high_corr_pairs": high_pairs,
        "max_abs_corr": maxcorr,
        "rank_eff": int(rank_eff),
        "p_free": int(p_free)
    }

def analyze_identifiability(Hess, param_names=None):
    """Legacy wrapper for console printing if debug is on."""
    # We'll see if we still need this. The processor should handle it now.
    report = build_identifiability_report(Hess, _onp.linalg.pinv(Hess), param_names)
    print(report["diag_full"])

def print_correlation_matrix(Cov, param_names=None):
    """Legacy wrapper."""
    report = build_identifiability_report(_onp.linalg.pinv(Cov), Cov, param_names)
    print(report["diag_full"])


# ============================================================================

def jacobian_cs(fun, x, delta=1e-20):
    x = np.asarray(x)
    rows = []
    for i in range(len(x)):
        h = np.zeros_like(x, dtype=np.complex128)
        h[i] = 1j * delta
        rows.append(np.imag(fun(x + h)) / delta)
    return np.asarray(rows)  # (p, m)

def sigma2_reduced(r, p, dof=None):
    """Varianza residual SSE/dof; NaN si no hay grados de libertad positivos."""
    r = np.asarray(r).ravel()
    m = r.size
    dof = int((m - p) if dof is None else dof)
    return np.sum(r*r) / dof if dof > 0 else float("nan")

def cov_params(J, s2, weights=None, rcond=1e-12):
    """
    Cov(θ) ≈ s^2 (J W^{1/2})(J W^{1/2})^+  con J de forma (p, m).
    weights: None, vector (m,) o matriz diagonal (m,m) con 1/σ_i^2.
    """
    if weights is None:
        JW = J
    else:
        if weights.ndim == 1:
            JW = J * np.sqrt(weights)[None, :]
        else:  # matriz (m,m)
            JW = J @ np.sqrt(weights)
    G = JW @ JW.T                     # (p,p)
    return s2 * pinv_cs(G, rcond=rcond)

def se_from_cov(C):
    return np.sqrt(np.clip(np.diag(C), 0, np.inf))

def percent_error_log10K(k_log10, se_log10):
    """
    %error en K (no en log10 K) por delta method:
    Var(K) = (ln10 * K)^2 Var(log10 K).
    Devuelve (perc_K, se_K, K).
    """
    K = 10.0**np.asarray(k_log10)
    se_K = np.log(10.0) * K * np.asarray(se_log10)
    perc = 100.0 * se_K / np.maximum(np.abs(K), 1e-300)
    return perc, se_K, K


# --- NUEVO: util para pasar de SE_log10K a métricas en K ---

def percent_metrics_from_log10K(log10K, SE_log10K):
    """
    Devuelve SE(K), %Error lineal (delta method) y % asimétrico log-normal.
    Entradas y salidas vectoriales.
    """
    log10K = _onp.asarray(log10K, dtype=float)
    SE     = _onp.asarray(SE_log10K, dtype=float)

    # K y SE(K) por delta method (linealización)
    K      = _onp.power(10.0, log10K)
    rel_SE = _onp.log(10.0) * SE              # SE(K)/K
    SE_K   = K * rel_SE
    perc_linear = 100.0 * rel_SE              # %Error (K) lineal

    # Banda asimétrica 1σ de una lognormal exacta
    m      = _onp.power(10.0, SE)             # factor multiplicativo 1σ
    perc_hi = 100.0 * (m - 1.0)               # % por arriba
    perc_lo = 100.0 * (1.0 - 1.0/m)           # % por abajo

    # (opcional) % relativo en escala log10 (sólo para diagnóstico)
    with _onp.errstate(divide='ignore', invalid='ignore'):
        perc_log10 = 100.0 * SE / _onp.maximum(_onp.abs(log10K), 1e-12)

    return {
        "K": K, "SE_K": SE_K,
        "perc_linear": perc_linear,
        "perc_hi": perc_hi, "perc_lo": perc_lo,
        "perc_log10K": perc_log10
    }

def basic_metrics(y_obs, y_cal, r):
    sse = np.sum(r*r)
    mae = np.mean(np.abs(r))
    rms = np.sqrt(np.mean(r*r))
    lof = 100.0 * np.sqrt(sse / np.maximum(np.sum(y_obs*y_obs), 1e-300))
    return {"SSE": sse, "RMS": rms, "MAE": mae, "LoF%": lof}


def param_errors_cs(residuals, k):
    """Linearized unweighted errors; residuals must support complex-step derivatives.

    Returns undefined uncertainties for nonpositive degrees of freedom or
    parameters affected by numerical rank deficiency.
    """
    r = residuals(k).ravel()
    J = jacobian_cs(residuals, k)      # (p, m)
    lin = linearized_covariance(J.T, float(r @ r), r.size)
    s2 = lin["s2"]
    Cov = lin["cov"]
    SE_log10K = np.sqrt(np.clip(np.diag(Cov), 0, np.inf))
    K_num = 10.0**np.asarray(k)
    SE_K  = np.log(10.0) * K_num * SE_log10K
    percK = 100.0 * np.log(10.0) * SE_log10K  # % en K (delta)
    return SE_log10K, SE_K, percK, s2, Cov



def sensitivities_wrt_logK(c_spec, modelo, param_idx=None, rcond=1e-12):
    """
    Devuelve dCspec/d(log10 K) por diferenciación implícita.
    Acepta 'modelo' en cualquiera de las dos orientaciones:
      - (nspec, n_comp)  ó
      - (n_comp, nspec)
    """
    c = np.asarray(c_spec, dtype=float)           # (nspec,)
    M_in = np.asarray(modelo, dtype=float)

    nspec = c.size

    # --- Normalizar orientación de M ---
    # Ms: (nspec, n_comp), MT: (n_comp, nspec)
    if M_in.shape[0] == nspec:
        Ms = M_in
        MT = Ms.T
    elif M_in.shape[1] == nspec:
        Ms = M_in.T
        MT = Ms.T
    else:
        raise ValueError(
            f"modelo incompatible con c_spec: c:{c.shape}, modelo:{M_in.shape} "
            "(se espera (nspec, n_comp) o (n_comp, nspec))"
        )

    # --- Jacobiano respecto a u = ln c ---
    # Ju = M^T diag(c) M   -> (n_comp, n_comp)
    Ju = MT @ (c[:, None] * Ms)

    # RHS = M^T diag(c)    -> (n_comp, nspec)
    RHS = MT * c

    # Resolver Ju * (du/dlnK) = RHS
    # A component whose species are all exactly zero (zero total, removed by the
    # speciation solver) has a zero row and column in Ju. Those species are zero
    # for every K, so their derivative is exactly zero; the derivative of the
    # other species is that of the reduced system. Solve on the active block.
    diag = _onp.asarray(Ju).diagonal() if not hasattr(Ju, "aval") else None
    active = None if diag is None else diag > 0.0
    if active is not None and not active.all():
        idx = _onp.flatnonzero(active)
        du_dlnK = np.zeros((Ju.shape[0], nspec), dtype=float)
        if idx.size:
            Ja = Ju[_onp.ix_(idx, idx)]
            try:
                sub = np.linalg.solve(Ja, RHS[idx, :])
            except np.linalg.LinAlgError:
                sub = np.linalg.pinv(Ja, rcond=rcond) @ RHS[idx, :]
            du_dlnK[idx, :] = sub
    else:
        try:
            du_dlnK = np.linalg.solve(Ju, RHS)          # (n_comp, nspec)
        except np.linalg.LinAlgError:
            du_dlnK = np.linalg.pinv(Ju, rcond=rcond) @ RHS

    dCspec_dlnK = (c[:, None]) * (np.eye(nspec) - Ms @ du_dlnK)

    # Pasar a log10: d/d(log10 K) = ln(10) * d/d(ln K)
    dCspec_dlog10K = np.log(10.0) * dCspec_dlnK

    # Seleccionar columnas si sólo un subconjunto de especies está parametrizado
    if param_idx is not None:
        dCspec_dlog10K = dCspec_dlog10K[:, param_idx]  # (nspec, p)

    return dCspec_dlog10K


# --- errors.py (añadir al final) ---
# Usaremos tu sensitivities_wrt_log10K ya existente:
_sens = sensitivities_wrt_logK

def _pinv_backend(A, rcond=1e-10):
    # pinv compatible con JAX/NumPy
    return np.linalg.pinv(A, rcond=rcond)

def _projector(C, rcond=1e-10):
    return C @ _pinv_backend(C, rcond=rcond)

def _stack_rows(lst):
    # stack que funcione en ambos backends
    return np.stack(lst, axis=0)

def _as_onp(x):
    # NumPy converts concrete foreign arrays directly.  Do not import JAX as a
    # side effect of ordinary equilibrium/uncertainty calculations.
    return _onp.array(x)


class _FixedPointConcentrations:
    """Wrap a speciation solver so that ``concentraciones(k)`` is solved once per distinct
    ``k``. The one-step bootstraps re-evaluate the metrics at the same k_hat for every
    replicate (only the data change), so the speciation, ~50 % of their time, is reused.
    The solver is deterministic and stateless between calls, hence results are identical;
    copies are returned so callers cannot alter the cached arrays."""

    def __init__(self, solver):
        self._solver = solver
        self._key = None
        self._value = None

    def concentraciones(self, k):
        key = _onp.asarray(k, dtype=float).tobytes()
        if key != self._key:
            self._value = self._solver.concentraciones(k)
            self._key = key
        return tuple(_onp.array(v, copy=True) if isinstance(v, _onp.ndarray) else v for v in self._value)

    def __getattr__(self, name):
        return getattr(self._solver, name)

def _normalize_modelo(modelo, nspec):
    Min = _as_onp(modelo)
    if Min.shape[0] == nspec:
        Ms = Min
        n_comp = Ms.shape[1]
    elif Min.shape[1] == nspec:
        Ms = Min.T
        n_comp = Ms.shape[1]
    else:
        raise ValueError(f"modelo incompatible con nspec={nspec}, shape={Min.shape}")
    return Ms, n_comp

def _jac_varpro(C, A, dC_all, use_projector=True, rcond=1e-10):
    """
    C      : (m × s)
    A      : (s × nw)
    dC_all : (m × s × p)
    Devuelve J (p × m*nw) con la forma proyectada (I-P) dC A
    """
    m, s = C.shape
    nw    = A.shape[1]
    p     = dC_all.shape[2]

    if use_projector:
        P = _projector(C, rcond=rcond)
        IminusP = np.eye(m) - P

    # V: (m × p × nw)
    V = np.tensordot(dC_all, A, axes=(1, 0))
    if use_projector:
        V = (IminusP @ V.reshape(m, p * nw)).reshape(m, p, nw)

    # J: (p × m*nw)
    J = V.transpose(1, 0, 2).reshape(p, m * nw)
    return J

def _weighted_column_lstsq(C, YT, W, rcond=1e-10):
    """
    Per-wavelength weighted least-squares projection.

    C  : (m, s)    concentration/design matrix (rows = titration points)
    YT : (m, nw)   observed data matrix (columns = wavelengths)
    W  : (m, nw)   residual weights (the data term is sum_i W[i,j]^2 (C a - y_j)^2)

    W holds residual multipliers (the data term is sum_i (W[i,j] r_ij)^2), so
    each column system has its rows scaled by W[:, j] and a plain
    least-squares problem is solved; this is the exact weighted solution and
    reduces to the unweighted projection when the column of W is constant
    (positive scaling cancels in the argmin). Zero-weight rows drop out of the
    column problem entirely.

    Returns (A, n_linear_per_lambda):
      A (s, nw) coefficients; n_linear_per_lambda[j] = rank of the effective
      design for wavelength j (used for the residual degrees of freedom).
    """
    C = _onp.asarray(C, dtype=float)
    YT = _onp.asarray(YT, dtype=float)
    W = _onp.asarray(W, dtype=float)
    m, nw = YT.shape
    s = C.shape[1]
    A = _onp.zeros((s, nw), dtype=float)
    n_lin = _onp.zeros(nw, dtype=int)
    for j in range(nw):
        f = W[:, j]
        valid = f > 0.0
        if not _onp.any(valid):
            continue
        Cs = C[valid] * f[valid, None]
        ys = YT[valid, j] * f[valid]
        A[:, j] = _onp.linalg.lstsq(Cs, ys, rcond=rcond)[0]
        n_lin[j] = int(_onp.linalg.matrix_rank(Cs, tol=None))
    return np.asarray(A), n_lin


def _jac_varpro_weighted(C, A, dC_all, W, rcond=1e-10):
    """
    Variable-projection Jacobian consistent with per-wavelength weighted columns.

    Same sign/shape convention as ``_jac_varpro`` (J is (p, m*nw) over the
    row-major flattening of the residual matrix, J = +(I - P_j) applied to the
    scaled column derivative). W holds residual multipliers; for each
    wavelength j (with f = W[:, j]):
        r_j = f * (C a_j - y_j)   (the exact weighted residual),
        J_j = (I - P_j) diag(f) dC a_j,   P_j = projector of col(diag(f) C),
    so J_j = d r_j / d theta up to sign. For constant f this equals the
    unweighted projector result multiplied by f, i.e. identical to the flat
    ``_jac_varpro(...) * W.ravel()`` convention.
    """
    C = _onp.asarray(C, dtype=float)
    A = _onp.asarray(A, dtype=float)
    dC_all = _onp.asarray(dC_all, dtype=float)
    W = _onp.asarray(W, dtype=float)
    m, nw = W.shape
    p = dC_all.shape[2]
    J = _onp.zeros((p, m * nw), dtype=float)
    for j in range(nw):
        f = W[:, j]
        valid = f > 0.0
        if not _onp.any(valid):
            continue
        idx = _onp.flatnonzero(valid)
        V = _onp.einsum("isp,s->ip", dC_all[idx], A[:, j])  # (nv, p)
        V = V * f[idx, None]
        Cs = C[idx] * f[idx, None]
        P = Cs @ _onp.linalg.pinv(Cs, rcond=rcond)
        Vp = V - P @ V
        J[:, idx * nw + j] = Vp.T
    return np.asarray(J)


def _build_dC_all(Co, Ms, nas, param_idx):
    """
    Co      : (m × nspec) todas las especies
    Ms      : (nspec × n_comp)
    nas     : lista de NO absorbentes
    param_idx: columnas de especies (en nspec) que están parametrizadas
    """
    nspec = Co.shape[1]
    abs_idx = [j for j in range(nspec) if j not in nas]  # especies absorbentes
    rows = []
    for i in range(Co.shape[0]):
        # dCspec/dlog10K en TODAS las especies (nspec × p)
        dC_dlog = _sens(Co[i], Ms, param_idx=param_idx)
        # Sólo absorbentes:
        rows.append(dC_dlog[abs_idx, :])   # (n_abs × p)
    return _stack_rows(rows)               # (m × n_abs × p)


def model_settings_log_beta_jacobian(res, n_complex, n_params):
    """d(log10 beta of each complex)/d(solver parameter) implied by ``res.model_sett``.

    The equilibrium solvers map their parameters to cumulative log10 beta according to
    the model setting ('Step by step': cumulative sum; 'Non-cooperative' with one
    parameter: stage order j times log10 K1, plus constants).  Uncertainties must use
    this chain rule; without it the covariance of the cumulative constants would be
    reported under the labels of the solver parameters.  Returns None for the identity
    ('Free', or an unknown legacy setting that the solver also treats as identity).
    """
    mode = str(getattr(res, "model_sett", "Free") or "Free").strip()
    n_complex, n_params = int(n_complex), int(n_params)
    if mode == "Step by step" or (mode in ("Non-cooperative", "Statistical") and n_params == n_complex and n_params > 1):
        if n_params != n_complex:
            raise ValueError("Step-by-step parameter count does not match the complexes.")
        return _onp.tril(_onp.ones((n_complex, n_complex), dtype=float))
    if mode in ("Non-cooperative", "Statistical") and n_params == 1:
        from .noncoop_utils import infer_noncoop_series

        _, orders, columns = infer_noncoop_series(_onp.asarray(getattr(res, "modelo"), dtype=float))
        B = _onp.zeros((n_complex, 1), dtype=float)
        n_comp = int(_onp.asarray(getattr(res, "modelo")).shape[1]) - n_complex
        B[_onp.asarray(columns, dtype=int) - n_comp, 0] = _onp.asarray(orders, dtype=float)
        return B
    return None


def _coerce_spectro_group_map(group_map, n_abs):
    n_abs = int(max(n_abs, 0))
    if n_abs == 0:
        return _onp.zeros((0, 0), dtype=float)
    if group_map is None:
        return _onp.eye(n_abs, dtype=float)
    arr = _onp.asarray(group_map, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"group_map must be 2D, got shape={arr.shape}")
    if arr.shape[0] != n_abs:
        raise ValueError(f"group_map row mismatch: expected {n_abs}, got {arr.shape[0]}")
    if arr.shape[1] <= 0:
        raise ValueError("group_map must contain at least one group.")
    return arr

def _percent_errors_from_cov(k, Cov_log10K):
    SE_log10K = _onp.sqrt(_onp.clip(_onp.diag(_as_onp(Cov_log10K)), 0.0, _onp.inf))
    # use local percent_error_log10K
    percK, SE_K, _ = percent_error_log10K(_as_onp(k), SE_log10K)
    return _onp.array(percK), _onp.array(SE_K), _onp.array(SE_log10K)

def pinv_psd_eigh(A, xp=_onp, rcond=1e-10, ridge=0.0):
    """
    Pseudo-inversa para matrices simetricas/hermiticas PSD via eigh con truncamiento.
    """
    A = xp.asarray(A)
    A = 0.5 * (A + A.T.conj())
    if ridge is not None and float(ridge) > 0.0:
        A = A + float(ridge) * xp.eye(A.shape[0], dtype=A.dtype)
    w, V = xp.linalg.eigh(A)
    wmax = xp.max(w)
    thr = rcond * wmax
    w_inv = xp.where(w > thr, 1.0 / w, 0.0)
    return (V * w_inv) @ V.T.conj()

def compute_errors_spectro_varpro(
    k,
    res,
    Y,
    modelo,
    nas,
    rcond=1e-10,
    use_projector=True,
    param_names=None,
    weights=None,
    group_map=None,
    param_transform=None,
    count_linear_dof=True,
    fixed_mask=None,
    experimental=None,
):
    """
    Cálculo robusto (variable projection) para espectroscopía.

    experimental : optional dict {"Y_exp", "Y_raw", "rank"} for data ``Y`` reconstructed with a
                   truncated SVD (EFA): the experimental spectra in the scale of ``Y`` (n_wl x m),
                   the matrix that was decomposed and the rank kept. The constants are those of
                   ``Y``; the residual variance and the covariance are those of the experimental
                   data (hmfit_core.utils.svd_reconstruction).

    fixed_mask : optional (p,) bool. Fixed parameters are excluded from the covariance
                 (SE = 0 by definition) and from the degrees of freedom.
    k       : (p,)
    res     : solver con .concentraciones(k) -> (C_abs, Co_all)
    Y       : (m × nw)  datos (filas: puntos de titulación; cols: longitudes de onda)
    modelo  : M (nspec×n_comp) o (n_comp×nspec)
    nas     : lista[int] índices NO absorbentes
    weights : None, vector (nw,) o matriz (m,nw) para ponderar residuo/Jacobiano.
    """
    C, Co = res.concentraciones(k)    # C: (m × n_abs), Co: (m × nspec)
    nspec = Co.shape[1]
    Ms, n_comp = _normalize_modelo(modelo, nspec)

    p = len(k)
    param_transform_onp = None
    base_param_idx = list(range(n_comp, nspec))
    n_solver = len(base_param_idx) if param_transform is not None else p
    settings_jac = model_settings_log_beta_jacobian(res, len(base_param_idx), n_solver)
    if settings_jac is not None:
        if param_transform is not None:
            # user transform maps fit parameters to solver parameters; the setting
            # maps solver parameters to cumulative log10 beta.
            param_transform = settings_jac @ _onp.asarray(param_transform, dtype=float)
        else:
            param_transform = settings_jac
    if param_transform is not None:
        param_transform_onp = _onp.asarray(param_transform, dtype=float)
        if param_transform_onp.ndim != 2:
            raise ValueError(
                f"param_transform must be 2D, got shape={param_transform_onp.shape}"
            )
        if param_transform_onp.shape[0] != len(base_param_idx):
            raise ValueError(
                "param_transform row mismatch: "
                f"expected {len(base_param_idx)}, got {param_transform_onp.shape[0]}"
            )
        if param_transform_onp.shape[1] != p:
            raise ValueError(
                "param_transform column mismatch: "
                f"expected {p}, got {param_transform_onp.shape[1]}"
            )
        param_idx = base_param_idx
    else:
        param_idx = base_param_idx
        if len(param_idx) != p:
            if p <= nspec:
                param_idx = list(range(nspec - p, nspec))
            else:
                raise ValueError(f"p={p} > nspec={nspec}")

    G_map_onp = _coerce_spectro_group_map(group_map, C.shape[1])
    G_map = np.asarray(G_map_onp, dtype=float)
    C_eff = np.asarray(_as_onp(C) @ G_map_onp, dtype=float)

    # Ajuste lineal y residuo (se resuelve abajo, una vez conocidos los pesos;
    # aquí solo se necesitan las formas para construir la matriz de pesos).
    m_obs, nw = int(Y.shape[1]), int(Y.shape[0])   # Y: (nw × m) -> R: (m × nw)

    # Pesos espectrales (por lambda) o por punto.
    W_onp = _onp.ones((m_obs, nw), dtype=float)
    if weights is not None:
        w_in = _onp.asarray(weights, dtype=float)
        w_in = _onp.nan_to_num(_onp.abs(w_in), nan=0.0, posinf=0.0, neginf=0.0)
        if w_in.ndim == 1 and w_in.size == nw:
            W_onp = _onp.broadcast_to(w_in.reshape(1, nw), (m_obs, nw)).copy()
        elif w_in.shape == (m_obs, nw):
            W_onp = w_in
        else:
            try:
                W_onp = _onp.broadcast_to(w_in, (m_obs, nw)).copy()
            except ValueError:
                W_onp = _onp.ones((m_obs, nw), dtype=float)
    W = np.asarray(W_onp, dtype=float)
    # Phase 2: when the weights vary along the titration points (per-point
    # matrix m x nw), the linear projection must be the weighted one: for each
    # wavelength the rows are scaled by the residual multiplier W (the square
    # root of the corresponding statistical weight) and solved column by column.
    # With weights constant per wavelength, weighted and unweighted projections
    # coincide (positive column scaling
    # cancels in the argmin), so the fast global-pinv path is kept.
    per_point_weights = bool(np.any(W != W[0:1, :]))
    if per_point_weights:
        A_group, n_lin_per_lambda = _weighted_column_lstsq(
            np.asarray(C_eff, dtype=float), np.asarray(Y, dtype=float).T, W, rcond=rcond
        )
    else:
        A_group = _pinv_backend(C_eff, rcond=rcond) @ Y.T      # (n_group × nw)
        n_lin_per_lambda = None
    A_species = G_map @ A_group                            # (n_abs × nw)
    R   = (C_eff @ A_group - Y.T)                          # (m × nw)
    R_w = R * W
    r = R_w.reshape(-1)
    # Linear parameters (pure spectra, rank(C_eff) per wavelength) also consume dof.
    # Only observations with positive weight are data; a wavelength with zero weight
    # everywhere contributes neither observations nor fitted linear coefficients.
    used = W > 0.0
    n_obs_used = int(np.count_nonzero(used))
    n_wl_used = int(np.count_nonzero(np.any(used, axis=0)))
    if per_point_weights:
        # Per-wavelength rank of the effective design restricted to the rows
        # with positive weight (row scaling does not change rank).
        n_linear = int(np.sum(np.asarray(n_lin_per_lambda)))
    else:
        try:
            rank_c = int(_onp.linalg.matrix_rank(_as_onp(C_eff), tol=None))
        except Exception:
            rank_c = int(C_eff.shape[1])
        n_linear = int(rank_c * n_wl_used)

    fixed = _onp.zeros(p, dtype=bool)
    if fixed_mask is not None:
        fm = _onp.asarray(fixed_mask, dtype=bool).ravel()
        if fm.size == p:
            fixed = fm
        elif fm.size != 0:
            raise ValueError(f"fixed_mask has {fm.size} entries for {p} parameters.")
    free_idx = _onp.where(~fixed)[0]

    # Jacobiano proyectado
    dC_all = _build_dC_all(Co, Ms, nas, param_idx)
    if param_transform_onp is not None:
        dC_all = np.tensordot(dC_all, np.asarray(param_transform_onp, dtype=float), axes=(2, 0))
    dC_eff = np.transpose(np.tensordot(dC_all, G_map, axes=(1, 0)), (0, 2, 1))
    if per_point_weights:
        J = _jac_varpro_weighted(C_eff, A_group, dC_eff, W, rcond=rcond)
    else:
        J_raw = _jac_varpro(C_eff, A_group, dC_eff, use_projector=use_projector, rcond=rcond)
        W_flat = W.reshape(-1)
        J = J_raw * W_flat[None, :]

    # Covariance of the free parameters (fixed ones: exactly zero, by definition)
    J_onp = _as_onp(J)
    J_free = J_onp[free_idx, :]
    r_noise, J_noise, R_exp = _as_onp(r), None, None
    if experimental is not None:
        R_exp = _onp.asarray(C_eff @ A_group, dtype=float) - _onp.asarray(experimental["Y_exp"], dtype=float).T
        r_noise = (R_exp * W_onp).reshape(-1)
    lin = linearized_covariance(
        J_free.T, float(r_noise @ r_noise), n_obs_used,
        n_linear if count_linear_dof else 0,
    )
    dof = lin["dof"]
    s2 = lin["s2"]
    rank_insufficient, diag_cov = False, lin["cov"]
    if experimental is not None:
        from .svd_reconstruction import experimental_covariance

        n_profiles = int(_onp.linalg.matrix_rank(_as_onp(C_eff)))
        rank_insufficient = int(experimental["rank"]) < n_profiles
        J_noise = J_onp.copy()
        if free_idx.size and _onp.isfinite(s2) and s2 > 0 and not _onp.any(lin["nonidentifiable"]):
            H, unit = experimental_covariance(J_free, W_onp, lin["cov"] / s2, _onp.asarray(experimental["Y_raw"]).T,
                                              int(experimental["rank"]), R_exp)
            J_noise[free_idx, :] = H
            lin["cov"] = s2 * unit
        diag_cov = lin["cov"]
        if rank_insufficient:
            lin["cov"] = _onp.full_like(lin["cov"], _onp.nan)
            lin["notes"].append(
                f"EFA keeps fewer singular values ({int(experimental['rank'])}) than independently absorbing species "
                f"or groups ({n_profiles}): the constants can be shifted or lose precision and no standard error is reported.")
    Cov_log10K = _onp.zeros((p, p), dtype=float)
    Cov_log10K[_onp.ix_(free_idx, free_idx)] = lin["cov"]

    param_names_free = None
    if param_names is not None:
        names_all = list(param_names)
        param_names_free = [names_all[i] for i in free_idx] if len(names_all) == p else None
    JJT = J_free @ J_free.T
    if free_idx.size:
        diag = build_identifiability_report(JJT, _onp.nan_to_num(diag_cov), param_names=param_names_free)
    else:
        diag = {"status": "warn", "diag_summary": "All parameters are fixed; nothing estimated."}
    if lin["notes"]:
        diag = dict(diag)
        diag["notes"] = list(lin["notes"])

    d = _onp.diag(Cov_log10K)
    SE_log10K = _onp.where(_onp.isfinite(d), _onp.sqrt(_onp.clip(d, 0.0, _onp.inf)), _onp.nan)
    not_located, loose_notes = not_located_log10(SE_log10K, dof, names=param_names, exclude=fixed)
    SE_log10K = _onp.where(not_located, _onp.nan, SE_log10K)
    pm = percent_metrics_from_log10K(_as_onp(k), SE_log10K)

    percK      = pm["perc_linear"]      # %Error (K) por delta method (simétrico)
    SE_K       = pm["SE_K"]
    perc_hi    = pm["perc_hi"]          # % asimétrico (arriba)
    perc_lo    = pm["perc_lo"]      # % asimétrico (abajo)

    RMS = float(np.sqrt(np.mean(R_w * R_w)))
    RMS_raw = float(np.sqrt(np.mean(R * R)))
    return {
        "percK": percK, "SE_K": SE_K, "SE_log10K": SE_log10K,
        "Cov_log10K": _as_onp(Cov_log10K), "RMS": RMS, "s2": s2,
        "A": _as_onp(A_group),
        "A_species": _as_onp(A_species),
        "group_map": _as_onp(G_map),
        "J": _as_onp(J), "yfit": _as_onp((C_eff @ A_group).T),
        "r": _as_onp(r), "dof": int(dof), "nobs": n_obs_used, "n_linear": int(n_linear),
        "RMS_raw": RMS_raw,
        "stability_diag": diag,
        "fixed_mask": fixed, "free_idx": free_idx,
        "nonidentifiable": _onp.isin(_onp.arange(p), free_idx[lin["nonidentifiable"]]),
        "not_located": not_located,
        "notes": list(lin["notes"]) + loose_notes, "variance_valid": bool(lin["valid"]),
        # noise model: with EFA, residuals and influence of the experimental data (otherwise r, J)
        "J_noise": _as_onp(J) if J_noise is None else J_noise, "r_noise": r_noise,
        "RMS_noise": float(_onp.sqrt(_onp.mean(r_noise ** 2))), "rank_insufficient": bool(rank_insufficient),
    }


def compute_errors_nmr_varpro(
    k,
    res,
    dq,
    H,
    modelo,
    nas,
    stoichiometry=None,
    rcond=1e-10,
    use_projector=True,
    mask=None,
    fixed_mask=None,
    weights=None,  # NEW argument: (nP,) or (m, nP)
    ridge=1e-8,
    rcond_cov=None, ridge_cov=0.0, debug=False,
    param_names=None,
    count_linear_dof=True,
):
    """
    NMR version with missing data support and Weighted Covariance (IRLS).
    If 'mask' is None, uses all finite dq values.
    If 'mask' is bool (m x nP), ignores unobserved rows per column.

    Now supports 'fixed_mask' to correctly account for degrees of freedom.
    Now supports 'weights' for IRLS (Signal-based weighting).
    Optional 'stoichiometry' enables per-signal fractions for Xi (HypNMR-like).
    """
    C, Co = res.concentraciones(k)    # C: (m × n_abs), Co: (m × nspec)
    nspec = Co.shape[1]
    Ms, n_comp = _normalize_modelo(modelo, nspec)

    k = _as_onp(k)
    p_total = len(k)
    
    if fixed_mask is None:
        fixed_mask = _onp.zeros(p_total, dtype=bool)
    else:
        fixed_mask = _onp.asarray(fixed_mask, dtype=bool)
        
    free_idx = _onp.where(~fixed_mask)[0]
    p_free = free_idx.size

    if p_free == 0:
        import warnings
        warnings.warn("All parameters are fixed (p_free=0). SE/log10K and %error will be zero by definition.")

    param_idx = list(range(n_comp, nspec))
    settings_jac = model_settings_log_beta_jacobian(res, len(param_idx), p_total)
    if settings_jac is None and len(param_idx) != p_total:
        if p_total <= nspec:
            param_idx = list(range(nspec - p_total, nspec))
        else:
            raise ValueError(f"p={p_total} > nspec={nspec}")

    # Xi calculation is now handled per-signal or per-block to avoid global inf/nan
    # when some parent concentrations are zero (e.g. at the start of titration).
    H = _as_onp(H)
    dq = _as_onp(dq)
    m, n_abs = C.shape

    if mask is None:
        # usar todo como observado; el filtrado real lo hace Hj_all>1e-12 y finitud
        mask = _onp.isfinite(dq)

    # ---------- CAMINO CON MÁSCARA (ignora huecos por columna) ----------
    mask = _onp.asarray(mask, dtype=bool)
    nP = dq.shape[1]
    
    # Process weights
    # If weights is None, use 1.0
    # weights can be shape (nP,) -> per signal
    # or (m, nP) -> per point
    w_mat = _onp.ones_like(dq)
    if weights is not None:
        weights = _onp.asarray(weights, dtype=float)
        if weights.shape == (nP,):
            w_mat = w_mat * weights[None, :]
        elif weights.shape == dq.shape:
            w_mat = weights
        else:
            # Fallback or error? Assuming broadcastable or scalar
            try:
                w_mat = w_mat * weights
            except:
                pass

    coef = _onp.zeros((n_abs, nP), dtype=float)
    R_blocks = []   # lista de residuales por columna, sólo filas observadas
    J_cols   = []   # lista de J (p × m_j) por columna
    W_blocks = []   # lista de pesos (sqrt) correspondientes a R_blocks
    n_linear = 0    # coeficientes lineales efectivamente estimados (desplazamientos límite)
    row_blocks = [] # índice de punto de titulación de cada residual (para bootstrap por bloques)

    S = None
    if stoichiometry is not None:
        try:
            S = _onp.asarray(stoichiometry, dtype=float)
            if S.size == 0 or S.ndim != 2:
                S = None
            else:
                # Canonical orientation is species x signals (as in the processor). Only
                # transpose a map that is NOT already in that orientation: with as many
                # signals as species the old order transposed a correct square map.
                if S.shape not in ((n_abs, nP), (nspec, nP)) and S.shape in ((nP, n_abs), (nP, nspec)):
                    S = S.T
                if S.shape == (nspec, nP):
                    nas_idx = []
                    try:
                        if nas is not None:
                            nas_idx = [i for i in list(nas) if 0 <= int(i) < nspec]
                    except Exception:
                        nas_idx = []
                    if nas_idx:
                        S = _onp.delete(S, nas_idx, axis=0)
                if S.shape != (n_abs, nP):
                    raise ValueError(f"Stoichiometry map shape {S.shape} does not match "
                                     f"({n_abs} species x {nP} signals).")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid stoichiometry map for the NMR errors: {exc}") from exc

    # Precompute dC_all_abs (m × n_abs × p)
    dC_all_abs = _build_dC_all(Co, Ms, nas, param_idx)
    if settings_jac is not None:  # chain rule to the solver parameters (e.g. step-by-step K)
        dC_all_abs = np.tensordot(dC_all_abs, np.asarray(settings_jac, dtype=float), axes=(2, 0))

    for j in range(nP):
        mj_obs = mask[:, j]
        if S is not None:
            S_j = S[:, j]
            D_all = C @ S_j
            mj = mj_obs & _onp.isfinite(D_all) & (_onp.abs(D_all) > 1e-12)
        else:
            # Signal-specific parent concentration
            Hj_all = H[:, j] if H.ndim == 2 else H
            # Point is valid for signal j if:
            # 1. It is observed (mask)
            # 2. Parent concentration > threshold
            mj = mj_obs & (_onp.abs(Hj_all) > 1e-12)
        
        if not mj.any():
            continue

        # Calculate Xi_m LOCALLY to avoid global inf
        if S is not None:
            D = D_all[mj]
            Xi_m = (C[mj, :] * S_j[None, :]) / D[:, None]  # (m_j × n_abs)
        else:
            Xi_m = C[mj, :] / Hj_all[mj, None]      # (m_j × n_abs)
        y    = dq[mj, j]                        # (m_j,)
        w_j  = w_mat[mj, j]                     # (m_j,)
        sq_w = _onp.sqrt(w_j)                   # (m_j,)

        # Finiteness guard
        if not _onp.isfinite(Xi_m).all() or not _onp.isfinite(y).all():
            import warnings
            warnings.warn(f"Signal {j}: Non-finite values in basis or data. Skipping.")
            continue

        # Weighted Least Squares for coeffs:
        # min || W^(1/2) * (Xi * beta - y) ||^2
        # equivalent to OLS on (sq_w * Xi, sq_w * y)
        Xi_w = Xi_m * sq_w[:, None]
        y_w  = y * sq_w
        
        try:
            delta, _, rank_j, _ = _onp.linalg.lstsq(Xi_w, y_w, rcond=rcond)
            n_linear += int(rank_j)
        except _onp.linalg.LinAlgError:
            n_linear += int(Xi_w.shape[1])
            if ridge is not None and float(ridge) > 0.0:
                XtX = Xi_w.T @ Xi_w
                delta = _onp.linalg.solve(XtX + float(ridge) * _onp.eye(XtX.shape[0]), Xi_w.T @ y_w)
            else:
                delta = _onp.linalg.pinv(Xi_w, rcond=rcond) @ y_w

        Aj = delta.reshape(-1, 1)
        coef[:, j] = Aj[:, 0]

        # residuales de la señal j (original scale)
        yfit = (Xi_m @ Aj).ravel()              # (m_j,)
        # Note: 'r' for covariance calculation uses weighted residuals?
        # Standard approach: Cov = inv(J.T * W * J) * sigma_sq
        # Where sigma_sq is reduced chi-squared generally. 
        # But 'R_blocks' is returned as 'residuals_vec'. Often users want raw residuals.
        # We will store RAW residuals in R_blocks for output, 
        # but apply weights for J and singular value calculation if needed.
        R_blocks.append(yfit - y)
        W_blocks.append(sq_w)
        row_blocks.append(_onp.where(mj)[0])

        # Jacobiano para la señal j: dXi en filas observadas
        if S is not None:
            dC_m = dC_all_abs[mj, :, :]
            dD_m = _onp.tensordot(dC_m, S_j, axes=(1, 0))
            dXi_m = (dC_m * S_j[None, :, None]) / D[:, None, None]
            dXi_m = dXi_m - Xi_m[:, :, None] * dD_m[:, None, :] / D[:, None, None]
        else:
            dXi_m = (dC_all_abs[mj, :, :] / Hj_all[mj].reshape(-1, 1, 1))   # (m_j × n_abs × p)
        Jj = _jac_varpro(Xi_m, Aj, dXi_m, use_projector=use_projector, rcond=rcond)  # (p × m_j)
        J_cols.append(Jj)

    if not J_cols:
        raise ValueError("No valid observed data to compute the errors (parent concentration ~0 or empty mask).")

    r_raw   = _onp.concatenate([_as_onp(rb) for rb in R_blocks], axis=0)       # (M_eff,)
    J_full  = _onp.concatenate([_as_onp(Jc) for Jc in J_cols], axis=1)         # (p_total × M_eff)
    w_full  = _onp.concatenate([_as_onp(wb) for wb in W_blocks], axis=0)       # (M_eff,)
    
    # Weighted Jacobian for Covariance: J_w = J * W^(1/2) (broadcast over columns M_eff)
    # J_full is (p x M_eff). w_full is (M_eff,)
    J_w = J_full * w_full[None, :]

    # Observations actually used: finite, unmasked and with positive weight.
    nobs = int(_onp.count_nonzero(w_full > 0.0))
    chi2 = float(_onp.sum((r_raw * w_full) ** 2))
    # Degrees of freedom: the limiting shifts / linear coefficients solved by variable
    # projection are fitted parameters too (n_linear = sum of the effective ranks of the
    # per-signal design matrices). No silent clamp: dof <= 0 -> variance undefined (NaN).
    nonid_full = _onp.zeros(p_total, dtype=bool)
    notes = []

    if p_free == 0:
        dof = nobs - (int(n_linear) if count_linear_dof else 0)
        s2 = chi2 / dof if dof > 0 else float("nan")
        SE_log10K_full = _onp.zeros(p_total)
        Cov_free = _onp.zeros((0, 0))
        stability_diag = {
            "cond_jjt": 1.0, 
            "status": "fixed", 
            "stability_indicator": {
                "status": "excellent",
                "label": "Fixed",
                "icon": "✅",
                "cond": 1.0
            },
            "diag_summary": "Stability: ✅ Fixed (all parameters are fixed)", 
            "diag_full": ""
        }
    else:
        # Use Weighted Jacobian for Fisher Info Matrix
        J = J_w[free_idx, :]   # (p_free x M_eff)
        JJT = J @ J.T          # (p_free x p_free)
        JJT = 0.5 * (JJT + JJT.T.conj())

        lin = linearized_covariance(J.T, chi2, nobs, int(n_linear) if count_linear_dof else 0)
        dof = lin["dof"]
        s2 = lin["s2"]
        Cov_free = lin["cov"]
        notes.extend(lin["notes"])
        nonid_full[free_idx] = lin["nonidentifiable"]

        # --- Stability Diagnostics ---
        param_names_free = None
        if param_names is not None:
            param_names_free = [param_names[i] for i in free_idx]
            
        stability_diag = build_identifiability_report(JJT, _onp.nan_to_num(Cov_free), param_names=param_names_free)
        if notes:
            stability_diag = dict(stability_diag)
            stability_diag["notes"] = list(notes)

        if debug:
            print(stability_diag["diag_full"])

        d_free = _onp.diag(_as_onp(Cov_free))
        SE_log10K_free = _onp.where(_onp.isfinite(d_free), _onp.sqrt(_onp.clip(d_free, 0.0, _onp.inf)), _onp.nan)

        SE_log10K_full = _onp.zeros(p_total)
        SE_log10K_full[free_idx] = SE_log10K_free
    
    not_located, loose_notes = not_located_log10(SE_log10K_full, dof, names=param_names, exclude=fixed_mask)
    SE_log10K_full = _onp.where(not_located, _onp.nan, SE_log10K_full)
    notes = list(notes) + loose_notes
    pm = percent_metrics_from_log10K(k, SE_log10K_full)

    return {
        "percK": pm["perc_linear"], "SE_K": pm["SE_K"], "SE_log10K": SE_log10K_full,
        "Cov_log10K_free": _as_onp(Cov_free), "rms": float(_onp.sqrt(_onp.mean(r_raw**2))), "covfit": s2,
        "coef": _as_onp(coef), "xi": None, "J": _as_onp(J_full),
        "dof": dof, "nobs": nobs, "n_linear": int(n_linear),
        "row_index": _onp.concatenate(row_blocks) if row_blocks else _onp.zeros(0, dtype=int),
        "residuals_vec": _as_onp(r_raw), "r": _as_onp(r_raw),
        "stability_diag": stability_diag,
        "fixed_mask": _onp.asarray(fixed_mask, dtype=bool), "free_idx": free_idx,
        "nonidentifiable": nonid_full, "not_located": not_located, "notes": notes,
        "variance_valid": bool(_onp.isfinite(s2)),
    }


# === Bootstrap utilities ===

def wild_multipliers(rng, n, kind="rademacher"):
    n = int(n)
    if n < 0:
        raise ValueError("n must be >= 0.")
    kind = str(kind or "rademacher").strip().lower()
    if kind.startswith("mam"):
        sqrt5 = _onp.sqrt(5.0)
        a = (1.0 - sqrt5) / 2.0
        b = (1.0 + sqrt5) / 2.0
        p = b / sqrt5
        u = rng.random(n)
        return _onp.where(u < p, a, b)
    # default: Rademacher (+/-1)
    return rng.choice(_onp.array([-1.0, 1.0]), size=n)


def _wild_weights(rng, shape, wild="rademacher"):
    size = int(_onp.prod(shape))
    if size == 0:
        return _onp.empty(shape, dtype=float)
    v = wild_multipliers(rng, size, kind=wild)
    return _onp.asarray(v, dtype=float).reshape(shape)


class BootstrapCancelled(RuntimeError):
    """Bootstrap stopped; ``reason``: "cancelled" or "change_strategy"."""

    def __init__(self, message="Bootstrap cancelled.", reason="cancelled"):
        super().__init__(message)
        self.reason = reason


# --- Statistical helpers shared by every module -----------------------------

def linearized_covariance(J_free, sse, n_obs, n_linear=0, *, rank_tol=None):
    """
    Linearized covariance of the *free* nonlinear parameters, s^2 (J^T J)^-1.

    J_free  : (n_obs, p_free) Jacobian of the (weighted) residual vector w.r.t. the free
              parameters (rows = observations).
    sse     : weighted residual sum of squares.
    n_linear: number of linear coefficients estimated by variable projection.

    Returns a dict with
      dof, s2           : n_obs - p_free - n_linear and SSE/dof. If dof <= 0 the variance
                          cannot be estimated: s2 = NaN and ``valid`` is False (no silent
                          clamp of dof to 1).
      cov               : (p_free, p_free) covariance; NaN rows/cols for non-identifiable
                          parameters, i.e. those with a non-negligible component in the
                          numerical null space of the column-scaled Jacobian.
      rank, nonidentifiable (bool mask), notes (list of str), valid (bool).
    A standard error of zero is therefore never used to mean "not identifiable".
    """
    J = _onp.asarray(J_free, dtype=float)
    if J.ndim != 2:
        raise ValueError("J_free must be 2-D (n_obs, p_free).")
    n_obs = int(n_obs)
    p = int(J.shape[1])
    n_linear = int(n_linear or 0)
    notes = []
    dof = n_obs - p - n_linear
    if dof <= 0:
        s2 = float("nan")
        notes.append(
            f"Insufficient degrees of freedom (n_obs={n_obs}, nonlinear={p}, linear={n_linear}, "
            f"dof={dof}): the residual variance and the uncertainties cannot be estimated."
        )
    else:
        s2 = float(sse) / float(dof)
    cov = _onp.full((p, p), _onp.nan, dtype=float)
    nonid = _onp.zeros(p, dtype=bool)
    rank = 0
    if p == 0:
        return {"cov": _onp.zeros((0, 0)), "dof": dof, "s2": s2, "rank": 0,
                "nonidentifiable": nonid, "notes": notes, "valid": dof > 0}
    if not _onp.all(_onp.isfinite(J)):
        notes.append("Jacobian contains non-finite values; covariance not available.")
        return {"cov": cov, "dof": dof, "s2": s2, "rank": 0,
                "nonidentifiable": _onp.ones(p, dtype=bool), "notes": notes, "valid": False}
    norms = _onp.linalg.norm(J, axis=0)
    zero_col = norms <= 0.0
    scale = _onp.where(zero_col, 1.0, norms)
    Js = J / scale[None, :]
    # For a wide matrix, the reduced SVD omits p - n_obs right-null vectors.
    # Request the complete right basis only in that case (avoids an n_obs² U
    # allocation for the usual tall Jacobian).
    U, sv, Vt = _onp.linalg.svd(Js, full_matrices=J.shape[0] < p)
    if rank_tol is None:
        rank_tol = max(J.shape) * _onp.finfo(float).eps * (sv[0] if sv.size else 0.0)
    keep = sv > rank_tol
    rank = int(_onp.count_nonzero(keep))
    if rank < p:
        V_null = Vt[rank:, :].T  # (p, p-rank), including implicit wide nullspace
        nonid = (_onp.linalg.norm(V_null, axis=1) > 1e-6) | zero_col
        names = ", ".join(str(i + 1) for i in _onp.where(nonid)[0])
        notes.append(
            f"Jacobian is rank deficient (rank {rank} < {p} free parameters): parameter(s) "
            f"#{names} are not identifiable from these data; their uncertainty is undefined (NaN)."
        )
    V_ident = Vt[:sv.size, :][keep, :]
    inv = V_ident.T @ _onp.diag(1.0 / sv[keep] ** 2) @ V_ident
    cov_s = s2 * inv
    cov = cov_s / scale[:, None] / scale[None, :]
    cov[nonid, :] = _onp.nan
    cov[:, nonid] = _onp.nan
    return {"cov": cov, "dof": dof, "s2": s2, "rank": rank, "nonidentifiable": nonid,
            "notes": notes, "valid": bool(dof > 0 and rank > 0)}


def t_quantile(dof, prob=0.975):
    """Student-t quantile for ``dof`` degrees of freedom (normal if dof is huge/invalid)."""
    try:
        dof = float(dof)
    except Exception:
        dof = float("inf")
    if not _onp.isfinite(dof) or dof <= 0:
        dof = float("inf")
    try:
        from scipy.stats import t as _t, norm as _norm
        if _onp.isinf(dof):
            return float(_norm.ppf(prob))
        return float(_t.ppf(prob, dof))
    except Exception:  # pragma: no cover - scipy is a hard dependency
        return 1.959963984540054 if prob == 0.975 else 1.0


def nonidentifiable_parameters(J_rows_params):
    """Boolean mask of parameters lying in the numerical null space of J (rows = params)."""
    J = _onp.asarray(J_rows_params, dtype=float)
    if J.ndim != 2 or J.shape[0] == 0:
        return _onp.zeros(J.shape[0] if J.ndim == 2 else 0, dtype=bool)
    return linearized_covariance(J.T, 0.0, J.shape[1] + J.shape[0] + 1)["nonidentifiable"]


def lm_damped_step(J, r, lam=1e-3, rcond=1e-10):
    """
    One Levenberg-Marquardt step with *scale-invariant* (Marquardt) damping.

    J : (p, m) Jacobian (rows = parameters), r : (m,) residual vector.
    Solves (G + lam*diag(G)) dk = -J r with G = J J^T.

    A plain ``lam*I`` damping depends on the units of the parameters and of the
    signal: when ``diag(G)`` is small (e.g. rate constants in M^-1 s^-1 or weak
    absorbances) it dominates G and shrinks every bootstrap step towards zero,
    which silently underestimates the uncertainty by orders of magnitude.
    """
    J = _onp.asarray(J, dtype=float)
    r = _onp.asarray(r, dtype=float).ravel()
    G = J @ J.T
    d = _onp.diag(G).copy()
    d_floor = 1e-15 * (float(_onp.max(d)) if d.size and _onp.max(d) > 0 else 1.0)
    d = _onp.maximum(d, d_floor)
    A = G + float(lam) * _onp.diag(d)
    g = J @ r
    try:
        return -_onp.linalg.solve(A, g)
    except _onp.linalg.LinAlgError:
        return -_onp.linalg.pinv(A, rcond=rcond) @ g


def sample_correlation(samples):
    """
    Correlation matrix of bootstrap samples. Columns with zero spread (fixed parameters)
    or non-finite values (non-identifiable) get NaN correlations (undefined), diagonal 1
    for the others. Always 2-D, also for a single parameter.
    """
    X = _onp.atleast_2d(_onp.asarray(samples, dtype=float))
    p = X.shape[1]
    corr = _onp.full((p, p), _onp.nan)
    if X.shape[0] < 2:
        return corr
    ok = _onp.all(_onp.isfinite(X), axis=0) & (_onp.std(X, axis=0) > 0)
    idx = _onp.where(ok)[0]
    if idx.size:
        sub = _onp.atleast_2d(_onp.corrcoef(X[:, idx], rowvar=False))
        corr[_onp.ix_(idx, idx)] = sub
        corr[idx, idx] = 1.0
    return corr


def correlation_from_covariance(cov, undefined=None):
    """
    Correlation matrix from a covariance matrix under the HM fit convention: rows and
    columns whose variance is zero (fixed parameters) or non-finite (non-identifiable),
    or that are flagged in ``undefined``, are NaN; the diagonal of the rest is 1.
    """
    C = _onp.atleast_2d(_onp.asarray(cov, dtype=float))
    p = C.shape[0]
    var = _onp.diag(C).copy() if p else _onp.zeros(0)
    ok = _onp.isfinite(var) & (var > 0)
    if undefined is not None:
        ok &= ~_onp.asarray(undefined, dtype=bool).reshape(-1)
    corr = _onp.full((p, p), _onp.nan)
    idx = _onp.where(ok)[0]
    if idx.size:
        sd = _onp.sqrt(var[idx])
        sub = C[_onp.ix_(idx, idx)] / _onp.outer(sd, sd)
        corr[_onp.ix_(idx, idx)] = _onp.clip(sub, -1.0, 1.0)
        corr[idx, idx] = 1.0
    return corr


def enforce_uncertainty_convention(estimate, se, ci_lo, ci_hi, corr, *, fixed_mask=None,
                                   nonidentifiable=None, dof=None, extra_ci=()):
    """
    Apply the reporting convention shared by every technique and error method:

    * fixed parameter: SE = 0, every interval bound = estimate, correlations NaN;
    * non-identifiable parameter: SE and intervals NaN, correlations NaN;
    * dof <= 0: SE and intervals of every free parameter NaN, all correlations NaN.

    Returns new arrays ``(se, ci_lo, ci_hi, corr, extra_ci, notes)``; ``extra_ci`` are
    additional interval arrays (e.g. 16/84 %) treated like ``ci_lo``/``ci_hi``.
    """
    est = _onp.asarray(estimate, dtype=float).reshape(-1)
    p = est.size
    se = _onp.array(se, dtype=float).reshape(-1)
    lo = _onp.array(ci_lo, dtype=float).reshape(-1)
    hi = _onp.array(ci_hi, dtype=float).reshape(-1)
    extra = [None if a is None else _onp.array(a, dtype=float).reshape(-1) for a in extra_ci]
    corr = _onp.array(corr, dtype=float) if corr is not None else _onp.full((p, p), _onp.nan)
    corr = _onp.atleast_2d(corr)
    if corr.shape != (p, p):
        corr = _onp.full((p, p), _onp.nan)
    fixed = _onp.zeros(p, dtype=bool) if fixed_mask is None else _onp.asarray(fixed_mask, dtype=bool).reshape(-1)
    if fixed.size != p:
        fixed = _onp.zeros(p, dtype=bool)
    nonid = _onp.zeros(p, dtype=bool) if nonidentifiable is None else _onp.asarray(nonidentifiable, dtype=bool).reshape(-1)
    if nonid.size != p:
        nonid = _onp.zeros(p, dtype=bool)
    nonid &= ~fixed
    notes = []
    undefined = nonid.copy()
    try:
        dof_bad = dof is not None and float(dof) <= 0
    except (TypeError, ValueError):
        dof_bad = False
    if dof_bad:
        undefined |= ~fixed
        notes.append(
            f"Insufficient degrees of freedom (dof={dof}): uncertainties and correlations are undefined (NaN)."
        )
    for arr in [se, lo, hi] + [a for a in extra if a is not None]:
        arr[undefined] = _onp.nan
    se[fixed] = 0.0
    for arr in [lo, hi] + [a for a in extra if a is not None]:
        arr[fixed] = est[fixed]
    bad = fixed | undefined
    corr[bad, :] = _onp.nan
    corr[:, bad] = _onp.nan
    if dof_bad:
        corr[:, :] = _onp.nan
    good = _onp.where(~bad)[0]
    if not dof_bad:
        corr[good, good] = 1.0
    return se, lo, hi, corr, extra, notes


#: Practical limit for a constant refined as log10: a linearized 95 % interval wider than this
#: many decades on each side does not fix even the order of magnitude, and the quadratic
#: approximation behind the interval does not hold over such a distance. A convention for
#: reporting, not a test of identifiability.
LOG10_HALF_WIDTH_LIMIT = 3.0


def not_located_log10(se_log10, dof=None, *, names=None, exclude=None):
    """Mask of log10 constants whose linearized 95 % half-width exceeds LOG10_HALF_WIDTH_LIMIT,
    and one note per constant with that half-width (the fitted value itself is kept)."""
    se = _onp.asarray(se_log10, dtype=float).reshape(-1)
    half = t_quantile(dof) * se
    mask = _onp.isfinite(half) & (half > LOG10_HALF_WIDTH_LIMIT)
    if exclude is not None:
        mask &= ~_onp.asarray(exclude, dtype=bool).reshape(-1)
    labels = list(names) if names is not None and len(list(names)) == se.size else [f"#{i + 1}" for i in range(se.size)]
    notes = [f"{labels[i]} is not located by these data: its linearized 95 % interval would be ±{half[i]:.3g} decades "
             f"(practical limit ±{LOG10_HALF_WIDTH_LIMIT:g}). The fitted value is one of many compatible with the "
             "data; its uncertainty is not reported." for i in _onp.flatnonzero(mask)]
    return mask, notes


PARAM_STATUS_NOTES = {
    "fixed": "fixed parameter (not estimated; SE = 0)",
    "nonidentifiable": "not identifiable from these data (uncertainty undefined)",
    "not_located": "not located by these data (practical criterion; uncertainty not reported)",
    "dof": "insufficient degrees of freedom (dof <= 0; uncertainty undefined)",
    "efa_rank": "EFA keeps fewer singular values than absorbing species (uncertainty not reported)",
    "failed": "the error analysis could not compute this value",
}


def parameter_status_codes(se, *, fixed_mask=None, nonidentifiable=None, dof=None, not_located=None,
                           efa_rank=False):
    """
    Per-parameter reason code for the reported uncertainty: "" (defined), "fixed",
    "nonidentifiable" (rank or no sensitivity), "not_located" (identifiable in principle, but
    the data do not place it: practical criterion), "dof" (dof <= 0) or "failed" (undefined for any other reason).
    Used by the GUI to explain undefined values and by exports for the "Note" column.
    """
    se = _onp.asarray(se, dtype=float).reshape(-1)
    p = se.size
    fixed = _onp.zeros(p, bool) if fixed_mask is None else _onp.asarray(fixed_mask, bool).reshape(-1)
    nonid = _onp.zeros(p, bool) if nonidentifiable is None else _onp.asarray(nonidentifiable, bool).reshape(-1)
    fixed = fixed if fixed.size == p else _onp.zeros(p, bool)
    nonid = nonid if nonid.size == p else _onp.zeros(p, bool)
    loose = _onp.zeros(p, bool) if not_located is None else _onp.asarray(not_located, bool).reshape(-1)
    loose = loose if loose.size == p else _onp.zeros(p, bool)
    try:
        dof_bad = dof is not None and float(dof) <= 0
    except (TypeError, ValueError):
        dof_bad = False
    codes = []
    for i in range(p):
        if fixed[i]:
            codes.append("fixed")
        elif nonid[i]:
            codes.append("nonidentifiable")
        elif loose[i]:
            codes.append("not_located")
        elif dof_bad:
            codes.append("dof")
        elif efa_rank and not _onp.isfinite(se[i]):
            codes.append("efa_rank")
        elif not _onp.isfinite(se[i]):
            codes.append("failed")
        else:
            codes.append("")
    return codes


def hc1_rescale_factor(n_obs, n_params_total):
    """
    Global HC1-type degrees-of-freedom correction sqrt(n / (n - p_total)).

    Raw least-squares residuals are on average smaller than the errors because the fitted
    parameters (nonlinear *and* linear) absorb part of the noise: E[sum r^2] = (n - p) s^2.
    Multiplying every residual by sqrt(n/(n-p)) restores the average variance before wild
    or residual resampling. It is a single global factor: it does NOT correct the
    leverage of individual observations (that would be HC2, r_i / sqrt(1 - h_ii), or HC3,
    r_i / (1 - h_ii), which require the diagonal of the hat matrix).
    Returns 1.0 when n - p_total <= 0 (no correction is possible).
    """
    n = int(n_obs)
    p = int(max(n_params_total, 0))
    if n <= 0 or n - p <= 0:
        return 1.0
    return float(_onp.sqrt(n / float(n - p)))


# Backwards-compatible alias (the factor was previously called a "leverage" correction,
# which is inaccurate: it is a global HC1-type correction).
leverage_rescale_factor = hc1_rescale_factor


#: Below these numbers of effective resampling units the notes warn that block intervals are short.
#: A reporting convention that changes no interval. It comes from simulated 1:2 titrations with
#: independent noise: the nominal 95 % interval by points contained the constant in about 94, 93,
#: 91, 86, 85, 73 and 59 % of the cases with 54, 27, 14, 7, 4, 2 and 2 effective points (96, 48,
#: 24, 12, 48, 24 and 12 samples). Three of these designs: docs/manual/tools/bootstrap_validation.py.
VERY_FEW_EFFECTIVE_UNITS = 5
FEW_EFFECTIVE_UNITS = 20


def effective_units(J, groups):
    """Effective number of independent units behind each constant, (sum q)^2 / sum q^2, with q the
    share of each unit in the variance of the constant for independent errors.

    J: (p_free, n) Jacobian of the (weighted) residuals; groups: unit of each residual. It is the
    first-order (Satterthwaite) number of degrees of freedom of a variance estimated from blocks:
    24 titration points of which only a few inform about K count as those few."""
    J = _onp.atleast_2d(_onp.asarray(J, dtype=float))
    groups = _onp.asarray(groups).ravel()
    if J.size == 0 or groups.size != J.shape[1] or not _onp.all(_onp.isfinite(J)):
        return _onp.full(J.shape[0] if J.size else 0, _onp.nan)
    L = _onp.linalg.pinv(J @ J.T) @ J
    _, inv = _onp.unique(groups, return_inverse=True)
    q = _onp.zeros((J.shape[0], int(inv.max()) + 1))
    for j in range(J.shape[0]):
        q[j] = _onp.bincount(inv.ravel(), weights=L[j] ** 2, minlength=q.shape[1])
    with _onp.errstate(divide="ignore", invalid="ignore"):
        n_eff = q.sum(axis=1) ** 2 / (q ** 2).sum(axis=1)
    n_eff[nonidentifiable_parameters(J)] = _onp.nan
    return n_eff


def resampling_notes(n_blocks, block="row", n_params_free=None, n_effective=None):
    """
    Statistical caveats of the wild bootstrap given the number of independent units.

    n_blocks: independent resampling units (titration points / spectra for block="row";
    individual residuals for block="element"); n_effective: :func:`effective_units`, if known.
    """
    notes = []
    n_blocks = int(n_blocks)
    if str(block).lower().startswith("row"):
        eff = None if n_effective is None or not _onp.isfinite(n_effective) else float(n_effective)
        if n_blocks < 20 or (eff is not None and eff < FEW_EFFECTIVE_UNITS):
            about = "" if eff is None else f", equivalent to about {eff:.0f} for the least supported constant"
            head = f"Only {n_blocks} independent blocks (titration points / spectra){about}: "
            advice = ("Compare it with the analytical error, keep the larger one, and repeat the experiment for an "
                      "important constant.")
            if eff is not None and eff < VERY_FEW_EFFECTIVE_UNITS:
                notes.append(head + "very few points decide the constant and this bootstrap underestimates its error. "
                             "In simulations of such designs its nominal 95 % interval contained the constant in only "
                             "60 to 85 % of the cases. Do not report it as a 95 % interval. " + advice)
            else:
                notes.append(head + "the interval of a bootstrap by blocks tends to be too short. In simulations its "
                             "nominal 95 % interval contained the constant in 86 to 92 % of the cases. " + advice)
        if n_params_free is not None and n_blocks <= 2 * int(n_params_free):
            notes.append(
                f"The number of blocks ({n_blocks}) is small relative to the free parameters "
                f"({int(n_params_free)})."
            )
    else:
        notes.append(
            "Element-wise resampling assumes independent errors between channels of the "
            "same spectrum / titration point; correlated errors (baseline drift, dilution) "
            "make it optimistic."
        )
    return notes


def describe_resampling(*, block="row", n_units, point_name="titration point", J=None, groups=None,
                        n_params_free=None, kind="wild", scalar=False):
    """What a bootstrap resampled, for every module and report: ``resample_by``, ``n_resampling_units``,
    ``n_effective_units`` (the smallest among the constants; None for data elements), ``text``, ``notes``.

    kind="residual": residuals drawn with replacement one by one (the unit is always the element).
    scalar: one value per point, where point and element are the same thing."""
    row = (scalar or str(block or "row").lower().startswith("row")) and kind != "residual"
    eff = None
    if row and J is not None and groups is not None:
        values = effective_units(J, groups)
        values = values[_onp.isfinite(values)]
        eff = float(values.min()) if values.size else None
    unit = point_name if row else "data element"
    text = (f"Resampling unit={unit} ({int(n_units)} units" + (f", about {eff:.0f} effective" if eff is not None else "")
            + "); " + ("residuals drawn with replacement, 'Resample by' does not apply; " if kind == "residual" else "")
            + "residuals rescaled by the global HC1-type factor sqrt(n/(n-p_total))")
    return {"resample_by": unit, "n_resampling_units": int(n_units), "n_effective_units": eff, "text": text,
            "notes": resampling_notes(n_units, "row" if row else "element", n_params_free, eff)}


def block_wild_multipliers(rng, shape, kind="rademacher", block="row"):
    """
    Wild multipliers for a residual matrix.

    block="row"     -> one multiplier per row (titration point / spectrum / time),
                       shared across all channels. Preserves correlation between
                       wavelengths or NMR signals measured in the same sample.
    block="element" -> independent multiplier per element (assumes i.i.d. noise).
    """
    shape = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    if len(shape) <= 1 or str(block or "row").lower().startswith("elem"):
        return _wild_weights(rng, shape, wild=kind)
    v = wild_multipliers(rng, shape[0], kind=kind).reshape((shape[0],) + (1,) * (len(shape) - 1))
    return _onp.broadcast_to(v, shape).astype(float)


def _side_notes(side):
    return [f"failed replicates concentrate on one side of parameter {r['parameter'] + 1} "
            f"({100 * r['fraction_above']:.0f}% above the valid median, sign test p = {r['p_value']:.2g}): "
            "excluding them biases the interval" for r in side if r.get("concentrated")]


IDENTIFIABILITY_UNCERTAINTY_WARNING = (
    "Parameter identifiability or competing solutions may affect uncertainty estimates. "
    "Consider Robust Bootstrap or profile likelihood analysis.")
#: percentile intervals: number of valid replicates recommended (informative; never imposed)
PERCENTILE_RECOMMENDED_REPLICATES = 1000


def bootstrap_quality_notes(n_success, n_fail, B, max_fail_fraction=0.05, min_success=30):
    """Human readable warnings about the reliability of a bootstrap run."""
    notes = []
    B = max(int(B), 1)
    frac = float(n_fail) / B
    if n_fail and frac > max_fail_fraction:
        notes.append(
            f"{n_fail}/{B} replicates ({100*frac:.1f}%) failed and were discarded; "
            "failed replicates are usually the extreme ones, so the reported intervals may be too narrow."
        )
    if n_success < min_success:
        notes.append(
            f"Only {n_success} successful replicates; percentile intervals (2.5/97.5) need "
            "several hundred replicates to be stable. Treat them as indicative."
        )
    elif n_success < PERCENTILE_RECOMMENDED_REPLICATES:
        notes.append(
            f"{n_success} valid replicates: the standard error is usable, but the 2.5/97.5 percentile "
            f"interval carries Monte Carlo uncertainty; {PERCENTILE_RECOMMENDED_REPLICATES} or more "
            "replicates are recommended for percentile intervals."
        )
    return notes


class WildDataStar:
    """``make_data_star_fn(rng, wild=...)`` for full-refit bootstraps (picklable: it can be
    sent to worker processes). See :func:`make_wild_data_star_fn`."""

    def __init__(self, fitted, observed, valid, moved, point_axis, block, kind_default):
        self.fitted, self.observed, self.valid, self.moved = fitted, observed, valid, moved
        self.point_axis, self.block, self.kind_default = point_axis, block, kind_default

    def __call__(self, rng, wild=None):
        wild = self.kind_default if wild is None else wild
        v = block_wild_multipliers(rng, self.moved.shape, kind=wild, block=self.block)
        r_star = (_onp.moveaxis(self.moved * v, 0, self.point_axis) if self.fitted.ndim > 1
                  else self.moved * v)
        out = self.fitted + r_star
        return _onp.where(self.valid, out, self.observed)


def make_wild_data_star_fn(fitted, observed, *, point_axis=0, block="row",
                           n_params_total=0, mask=None, kind_default="rademacher"):
    """
    Build ``make_data_star_fn(rng, wild=...)`` for full-refit bootstraps.

    fitted/observed : arrays of identical shape.
    point_axis      : axis that indexes titration points / spectra / times.
    block           : "row" (one multiplier per point, keeps channel correlation) or "element".
    n_params_total  : nonlinear + linear fitted parameters, for the global HC1-type correction.
    mask            : optional boolean array; unobserved entries are copied from ``observed``.
    """
    fitted = _onp.asarray(fitted, dtype=float)
    observed = _onp.asarray(observed, dtype=float)
    if fitted.shape != observed.shape:
        raise ValueError(f"fitted shape {fitted.shape} does not match observed {observed.shape}.")
    resid = observed - fitted
    valid = _onp.isfinite(resid) if mask is None else (_onp.asarray(mask, dtype=bool) & _onp.isfinite(resid))
    resid = _onp.where(valid, resid, 0.0)
    resid = resid * hc1_rescale_factor(int(_onp.count_nonzero(valid)), n_params_total)
    moved = _onp.moveaxis(resid, point_axis, 0) if resid.ndim > 1 else resid
    return WildDataStar(fitted, observed, valid, moved, point_axis, block, kind_default)


BOOTSTRAP_STRATEGIES = ("standard", "robust")
#: starts of the Robust strategy: the original solution, the guided start when available,
#: and deterministic perturbations of the original solution
ROBUST_N_STARTS = 5
ROBUST_PERTURBATION = 1.0
#: two converged refits of one replicate are different minima when a constant differs by more
ALTERNATIVE_MINIMUM_TOL = 1e-2


class _ReplicateTask:
    """One full-refit bootstrap replicate (picklable when its data and refit functions are).

    Data: ``make_data_star_fn(rng, wild=...)`` with the replicate's own generator (stream 0).
    Standard: one refit from the selected minimum theta_hat. Robust: refits from theta_hat,
    the guided start (if given) and perturbations of theta_hat drawn from stream 1 (free
    parameters only, clipped to the bounds); the best converged, valid refit (lowest objective
    reported by the refit as ``objective`` / ``final_rms``) is kept and the other minima are
    recorded. Neither strategy is a guarantee of the global minimum.
    """

    def __init__(self, theta_hat, make_data_star_fn, refit_fn, entropy, wild, max_iter, tol, strategy="standard",
                 n_starts=ROBUST_N_STARTS, guided_start=None, bounds=None, fixed_mask=None,
                 perturbation=ROBUST_PERTURBATION):
        self.theta_hat = _onp.asarray(theta_hat, dtype=float).ravel()
        self.make_data_star_fn = make_data_star_fn
        self.refit_fn = refit_fn
        self.entropy = entropy
        self.wild = wild
        self.max_iter = max_iter
        self.tol = tol
        self.strategy = strategy
        self.n_starts = int(n_starts)
        self.guided_start = None if guided_start is None else _onp.asarray(guided_start, dtype=float).ravel()
        p = self.theta_hat.size
        lo = _onp.full(p, -_onp.inf)
        hi = _onp.full(p, _onp.inf)
        if bounds is not None:
            for k, b in enumerate(list(bounds)[:p]):
                if b is None:
                    continue
                a, c = b
                lo[k] = -_onp.inf if a is None or not _onp.isfinite(float(a)) else float(a)
                hi[k] = _onp.inf if c is None or not _onp.isfinite(float(c)) else float(c)
        self.lo, self.hi = lo, hi
        fm = _onp.zeros(p, bool) if fixed_mask is None or len(fixed_mask) != p else _onp.asarray(fixed_mask, bool)
        self.fixed = fm | (_onp.isfinite(lo) & (lo == hi))
        self.perturbation = float(perturbation)

    def starts(self, b):
        from hmfit_core.compute.replicates import replicate_rng
        out = [("theta_hat", self.theta_hat.copy())]
        if self.strategy != "robust":
            return out
        if self.guided_start is not None and self.guided_start.size == self.theta_hat.size:
            g = _onp.where(self.fixed, self.theta_hat, _onp.clip(self.guided_start, self.lo, self.hi))
            out.append(("guided", g))
        rng = replicate_rng(self.entropy, b, stream=1)
        free = ~self.fixed
        k = 0
        while len(out) < self.n_starts:
            x = self.theta_hat.copy()
            x[free] = x[free] + rng.uniform(-self.perturbation, self.perturbation, int(free.sum()))
            out.append((f"perturbation_{k + 1}", _onp.clip(x, self.lo, self.hi)))
            k += 1
        return out

    def _refit(self, data_star, x0):
        theta, ok, info = self.refit_fn(data_star, x0, max_iter=self.max_iter, tol=self.tol)
        theta = _onp.asarray(theta, dtype=float).ravel()
        info = info if isinstance(info, dict) else {}
        if ok and (theta.size != self.theta_hat.size or not _onp.all(_onp.isfinite(theta))):
            ok = False
            info = dict(info, failure_reason="nonfinite_result", error="Invalid refit parameters")
        obj = info.get("objective", info.get("final_rms"))
        obj = float(obj) if obj is not None and _onp.isfinite(float(obj)) else None
        return theta, bool(ok), info, obj

    def __call__(self, b):
        from hmfit_core.compute.replicates import replicate_rng
        t0 = time.perf_counter()
        data_star = self.make_data_star_fn(replicate_rng(self.entropy, b, stream=0), wild=self.wild)
        runs = []
        for label, x0 in self.starts(b):
            theta, ok, info, obj = self._refit(data_star, x0)
            runs.append({"label": label, "theta": theta, "ok": ok, "info": info, "objective": obj})
        good = [r for r in runs if r["ok"]]
        if self.strategy == "robust":
            ranked = [r for r in good if r["objective"] is not None] or good
            best = min(ranked, key=lambda r: r["objective"]) if ranked and ranked[0]["objective"] is not None else (
                ranked[0] if ranked else runs[0])
        else:
            best = runs[0]
        rec = {"theta": best["theta"], "ok": best["ok"] if best in good else False, "info": best["info"],
               "selected_start": best["label"], "seconds": time.perf_counter() - t0}
        if self.strategy == "robust":
            distinct = [r for r in good if r is not best
                        and _onp.max(_onp.abs(r["theta"] - best["theta"])) > ALTERNATIVE_MINIMUM_TOL]
            hat = runs[0]
            rec["starts"] = [{"label": r["label"], "ok": r["ok"], "objective": r["objective"],
                              "theta": r["theta"].tolist()} for r in runs]
            rec["n_converged_starts"] = len(good)
            rec["alternative_minima"] = len(distinct)
            rec["conditional_start_worse"] = bool(
                hat["ok"] and best is not hat and hat["objective"] is not None and best["objective"] is not None
                and hat["objective"] > best["objective"] * (1 + 1e-9)
                and _onp.max(_onp.abs(hat["theta"] - best["theta"])) > ALTERNATIVE_MINIMUM_TOL)
        return rec


def bootstrap_full_refit(
    theta_hat,
    make_data_star_fn,
    refit_fn,
    B,
    seed=None,
    wild="rademacher",
    max_iter=None,
    tol=None,
    fail_policy="skip",
    progress_cb=None,
    cancel_cb=None,
    gc_collect=False,
    gc_every=1,
    refit_strategy=None,
    strategy="standard",
    strategy_options=None,
    execution=None,
    confirm_cb=None,
):
    """
    Full-refit bootstrap: regenerate dataset via wild residuals and refit each replicate.
    Returns dict with samples (n_success x p), percentiles, and corr (or None if n_success < 2),
    plus the replicate accounting: requested, executed, converged, valid, discarded (with
    reasons), failure fraction, seed, optimizers requested/used, refit strategy, one record
    per replicate and a check of whether the failed replicates sit on one side of the valid
    distribution (a sign of exclusion bias).

    strategy: 'standard' (one refit from the selected minimum: a bootstrap conditional on that
    minimum) or 'robust' (several starts per replicate, best converged refit kept, other
    minima recorded; ``strategy_options``: n_starts, guided_start, bounds, fixed_mask,
    perturbation). A replicate whose refit did not converge is discarded and counted, never
    replaced.

    Random numbers: replicate b uses SeedSequence(seed, spawn_key=(b, 0)) for its data and
    (b, 1) for its Robust starts, so a seed gives the same replicates whatever the execution.
    execution: {"policy": "auto" | "sequential" | "manual", "workers": n}
    (hmfit_core.compute); worker processes are used only when the data and refit functions
    can be sent to them. confirm_cb: see hmfit_core.compute.replicates.run_replicates.
    """
    theta_hat = _onp.asarray(theta_hat, dtype=float).ravel()
    B = int(B)
    if B <= 0:
        raise ValueError("B must be > 0.")
    if fail_policy not in ("skip", "stop"):
        raise ValueError("fail_policy must be 'skip' or 'stop'.")
    gc_every = int(gc_every)
    if gc_every <= 0:
        raise ValueError("gc_every must be >= 1.")
    strategy = str(strategy or "standard").lower()
    if strategy not in BOOTSTRAP_STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(BOOTSTRAP_STRATEGIES)}")
    from hmfit_core.compute.replicates import RunCancelled, resolve_entropy, run_replicates

    entropy = resolve_entropy(seed)
    sopts = dict(strategy_options or {})
    task = _ReplicateTask(theta_hat, make_data_star_fn, refit_fn, entropy, wild, max_iter, tol, strategy,
                          n_starts=int(sopts.get("n_starts", ROBUST_N_STARTS)),
                          guided_start=sopts.get("guided_start"), bounds=sopts.get("bounds"),
                          fixed_mask=sopts.get("fixed_mask"),
                          perturbation=float(sopts.get("perturbation", ROBUST_PERTURBATION)))
    execution = dict(execution or {})
    force_seq = None
    if fail_policy == "stop":
        force_seq = "fail_policy='stop' runs in order"
    elif gc_collect:
        force_seq = "gc_collect runs in this process"

    def status(records):
        fails = sum(1 for r in records.values() if not r["ok"])
        return {"n_success": len(records) - fails, "n_fail": fails}

    calls = {"n": 0}

    def _task_with_gc(b):
        rec = task(b)
        calls["n"] += 1
        if gc_collect and calls["n"] % gc_every == 0:
            import gc
            gc.collect()
        if fail_policy == "stop" and not rec["ok"]:
            raise RuntimeError(f"Bootstrap full-refit failed at replicate {b + 1}: {rec['info']}")
        return rec

    # Replicas share totals and model and revisit identical constants: reuse exact
    # equilibrium solutions (bitwise-identical results; see hmfit_core/solvers/nr_conc.py).
    from hmfit_core.solvers.nr_conc import equilibrium_solution_cache

    t0 = time.perf_counter()
    try:
        with equilibrium_solution_cache():
            records, run_report = run_replicates(
                task if force_seq is None else _task_with_gc, B,
                policy=execution.get("policy", "auto"), manual_workers=execution.get("workers"),
                progress_cb=progress_cb, cancel_cb=cancel_cb, confirm_cb=confirm_cb, status_fn=status,
                force_sequential_reason=force_seq)
    except RunCancelled as exc:
        raise BootstrapCancelled(str(exc), reason=exc.reason) from exc
    out = _aggregate_full_refit(theta_hat, records, B)
    out["seconds_total"] = time.perf_counter() - t0
    out["seconds_per_replicate"] = out["seconds_total"] / max(len(records), 1)
    out["execution"] = run_report
    out["n_requested"] = int(run_report.get("completed", B))
    if out["n_requested"] != B:
        out["n_requested_initially"] = B
        out["quality_notes"].append(f"Replicates reduced from {B} to {out['n_requested']} by the user "
                                    "(the first replicates of the same seed).")
    out["refit_limits_requested"] = {"max_iter": max_iter, "tol": tol,
                                     "meaning": "optimizer defaults" if max_iter is None and tol is None
                                     else "custom (see refit_settings of each replicate)"}
    settings = [r.get("refit_settings") for r in out["replicates"] if r.get("refit_settings")]
    out["refit_settings"] = settings[0] if settings else None
    out["strategy"] = strategy
    out["n_starts"] = 1 if strategy == "standard" else int(task.n_starts)
    out["seed"] = seed
    out["seed_entropy"] = entropy
    out["seed_policy"] = ("numpy SeedSequence(seed, spawn_key=(replicate, stream)): stream 0 draws the "
                          "replicate's data, stream 1 its Robust starts; independent of workers, blocks "
                          "and completion order")
    out["wild"] = wild
    out["refit_strategy"] = refit_strategy or (
        "local refit of every replicate from the selected minimum (bootstrap conditional on the "
        "selected minimum; the search for other minima is not repeated)" if strategy == "standard" else
        f"Robust: {out['n_starts']} starts per replicate (selected minimum"
        + (", guided start" if task.guided_start is not None else "")
        + f", perturbations of +/-{task.perturbation:g}); best converged refit kept")
    return out


def failure_side_test(samples, failed_thetas, min_failures=5, alpha=0.05):
    """Do the failed replicates (their last iterate) fall on one side of the valid replicates?
    Two-sided sign test against the valid median, per parameter. Returns a list of
    {parameter, n_failed, fraction_above, p_value, concentrated}."""
    from math import comb
    samples = _onp.asarray(samples, dtype=float)
    failed = _onp.asarray(failed_thetas, dtype=float)
    out = []
    if samples.ndim != 2 or failed.ndim != 2 or failed.shape[0] < min_failures or samples.shape[0] < 2:
        return out
    med = _onp.median(samples, axis=0)
    for j in range(samples.shape[1]):
        col = failed[:, j]
        col = col[_onp.isfinite(col) & (col != med[j])]
        n = col.size
        if n < min_failures:
            continue
        k = int(_onp.sum(col > med[j]))
        tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
        p = min(1.0, 2.0 * tail)
        out.append({"parameter": j, "n_failed": int(n), "fraction_above": k / n, "p_value": float(p),
                    "concentrated": bool(p < alpha)})
    return out



ACCOUNTING_KEYS = ("strategy", "n_starts", "refit_limits_requested", "refit_settings", "n_requested", "n_requested_initially", "n_executed", "n_converged",
                   "n_valid", "n_discarded", "discard_reasons", "failure_fraction", "n_valid_unconverged",
                   "optimizers_requested", "optimizers_used", "seed", "seed_entropy", "seed_policy", "wild",
                   "refit_strategy", "seconds_total", "seconds_per_replicate", "n_replicates_with_alternative_minima",
                   "n_conditional_start_worse", "failure_side_test")


def bootstrap_accounting(summary):
    """The replicate accounting of a full-refit bootstrap (no samples, no per-replicate records),
    plus the execution (workers, plan, pilot, time estimates)."""
    if not summary:
        return None
    out = {k: summary.get(k) for k in ACCOUNTING_KEYS if k in summary}
    ex = summary.get("execution") or {}
    plan = ex.get("plan") or {}
    out["execution"] = {"workers": ex.get("workers"), "policy": ex.get("policy"), "reason": plan.get("reason"),
                        "chunk_size": plan.get("chunk_size"), "pilot_replicates": ex.get("pilot"),
                        "estimates": ex.get("estimates"), "decision": ex.get("decision"),
                        "parallel_startup_seconds": ex.get("parallel_startup_seconds")}
    return out


def bootstrap_accounting_lines(summary):
    """Compact human-readable accounting lines."""
    acc = bootstrap_accounting(summary)
    if not acc:
        return []
    reasons = ", ".join(f"{k} {v}" for k, v in sorted((acc.get("discard_reasons") or {}).items()))
    lines = [f"Strategy: {acc.get('strategy', 'standard')} ({acc.get('n_starts', 1)} start"
             f"{'s' if (acc.get('n_starts') or 1) != 1 else ''} per replicate); "
             f"requested {acc.get('n_requested')}, executed {acc.get('n_executed')}, optimizer converged "
             f"{acc.get('n_converged')}, valid {acc.get('n_valid')}, discarded {acc.get('n_discarded')}"
             + (f" ({reasons})" if reasons else "")]
    ex = acc.get("execution") or {}
    rs = acc.get("refit_settings")
    if rs:
        lines.append("Refit settings (" + str(rs.get("source")) + "): " + ", ".join(
            f"{k}={v}" for k, v in rs.items() if k not in ("source",)))
    if acc.get("seconds_total") is not None:
        lines.append(f"Time: {acc['seconds_total']:.1f} s ({1e3 * (acc.get('seconds_per_replicate') or 0):.1f} ms "
                     f"per replicate); workers {ex.get('workers')} ({ex.get('reason')}); seed {acc.get('seed')} "
                     f"(entropy {acc.get('seed_entropy')})")
    if acc.get("n_replicates_with_alternative_minima") is not None:
        lines.append(f"Alternative minima: {acc['n_replicates_with_alternative_minima']} replicates; refit from the "
                     f"selected minimum worse than the best start in {acc.get('n_conditional_start_worse')}")
    return lines


def _aggregate_full_refit(theta_hat, records, B):
    samples_list = []
    n_fail = 0
    fail_info = []
    failure_reasons = {}
    n_fallback = 0
    fallback_methods = set()
    replicates = []
    failed_thetas = []
    n_converged = 0
    optimizers_requested = {}
    optimizers_used = {}
    n_alt = 0
    n_cond_worse = 0
    robust = False
    for b, r in enumerate(records):
        theta_star, ok, info = r["theta"], r["ok"], r["info"]
        info_d = info if isinstance(info, dict) else {}
        converged = info_d.get("optimizer_success", info_d.get("success", ok))
        n_converged += bool(converged)
        for key, counter in (("optimizer_requested", optimizers_requested), ("optimizer_used", optimizers_used)):
            name = info_d.get(key)
            if name:
                counter[str(name)] = counter.get(str(name), 0) + 1
        at_failure = info_d.get("theta_at_failure")
        rec = {"replicate": b, "status": "valid" if ok else "discarded",
               "reason": None if ok else str(info_d.get("failure_reason") or "unspecified"),
               "detail": info_d.get("failure_detail"),
               "optimizer_converged": None if converged is None else bool(converged),
               "optimizer_requested": info_d.get("optimizer_requested"),
               "optimizer_used": info_d.get("optimizer_used"),
               "theta": (theta_star.tolist() if ok else
                         (None if at_failure is None else _onp.asarray(at_failure, float).ravel().tolist())),
               "selected_start": r.get("selected_start"), "seconds": r.get("seconds"),
               "refit_settings": info_d.get("refit_settings"),
               "acceptance_checks": info_d.get("acceptance_checks")}
        if "starts" in r:
            robust = True
            rec["starts"] = r["starts"]
            rec["alternative_minima"] = r["alternative_minima"]
            rec["conditional_start_worse"] = r["conditional_start_worse"]
            n_alt += bool(r["alternative_minima"])
            n_cond_worse += bool(r["conditional_start_worse"])
        replicates.append(rec)
        if not ok and at_failure is not None:
            failed_thetas.append(_onp.asarray(at_failure, float).ravel())
        if ok:
            samples_list.append(theta_star)
            used = info_d.get("optimizer_used")
            requested = info_d.get("optimizer_requested")
            if bool(info_d.get("fallback_used")) or (used and requested and used != requested):
                n_fallback += 1
                if used:
                    fallback_methods.add(str(used))
        else:
            n_fail += 1
            reason = str(info_d.get("failure_reason") or "unspecified")
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            if info is not None and len(fail_info) < 3:
                fail_info.append(info)

    samples = (
        _onp.vstack(samples_list)
        if samples_list
        else _onp.zeros((0, theta_hat.size), dtype=float)
    )
    n_success = samples.shape[0]

    if n_success > 0:
        median = _onp.median(samples, axis=0)
        p2_5 = _onp.percentile(samples, 2.5, axis=0)
        p97_5 = _onp.percentile(samples, 97.5, axis=0)
        p16 = _onp.percentile(samples, 16.0, axis=0)
        p84 = _onp.percentile(samples, 84.0, axis=0)
    else:
        median = p2_5 = p97_5 = p16 = p84 = None

    corr = None
    if n_success >= 2:
        corr = sample_correlation(samples)
    side = failure_side_test(samples, failed_thetas) if failed_thetas else []
    n_valid_unconverged = sum(1 for r in replicates if r["status"] == "valid" and r["optimizer_converged"] is False)
    notes = bootstrap_quality_notes(n_success, n_fail, len(records)) + _side_notes(side) + (
        [f"{n_valid_unconverged} valid replicates come from refits whose optimizer did not report "
         "convergence."] if n_valid_unconverged else [])
    if robust and (n_alt or n_cond_worse):
        notes.append(f"Robust bootstrap: {n_alt} of {len(records)} replicates had other converged minima; in "
                     f"{n_cond_worse} the refit from the selected minimum ended in a worse one. "
                     + IDENTIFIABILITY_UNCERTAINTY_WARNING)

    out = {
        "samples": samples,
        "n_attempted": int(n_success + n_fail),
        "n_success": int(n_success),
        "n_fail": int(n_fail),
        "failure_reasons": failure_reasons,
        "median": median,
        "p2_5": p2_5,
        "p97_5": p97_5,
        "p16": p16,
        "p84": p84,
        "corr": corr,
        "fail_info": fail_info,
        "quality_notes": notes,
        "n_valid_unconverged": int(n_valid_unconverged),
        "n_fallback": int(n_fallback),
        "fallback_methods": sorted(fallback_methods),
        "n_requested": int(B),
        "n_executed": int(len(replicates)),
        "n_converged": int(n_converged),
        "n_valid": int(n_success),
        "n_discarded": int(n_fail),
        "discard_reasons": dict(failure_reasons),
        "failure_fraction": float(n_fail) / max(len(replicates), 1),
        "optimizers_requested": optimizers_requested,
        "optimizers_used": optimizers_used,
        "replicates": replicates,
        "failure_side_test": side,
    }
    if robust:
        out["n_replicates_with_alternative_minima"] = int(n_alt)
        out["n_conditional_start_worse"] = int(n_cond_worse)
    return out


def bootstrap_linearized_wild(
    k_hat,
    J,
    r,
    B,
    seed=None,
    wild="rademacher",
    rcond=1e-10,
    ridge=0.0,
    groups=None,
    n_linear=0,
    leverage_correction=True,
    J_noise=None,
):
    """
    Fast bootstrap via linearized covariance and wild residuals.

    J_noise : optional influence of the noise in ``r`` when it is not J itself (spectra
              reconstructed by a truncated SVD: see svd_reconstruction).

    groups : optional (m,) integer labels (e.g. titration-point / spectrum index of each
             residual). When given, one wild multiplier is drawn per group so residuals of
             the same spectrum keep their mutual correlation (block wild bootstrap).
    n_linear : number of linear (variable-projection) parameters, used together with p
             for the global HC1-type sqrt(n/(n-p_total)) correction of the residuals.
    Returns dict with samples (B x p).
    """
    k_hat = _onp.asarray(k_hat, dtype=float).ravel()
    J = _onp.asarray(J, dtype=float)
    r = _onp.asarray(r, dtype=float).ravel()
    B = int(B)
    if B <= 0:
        raise ValueError("B must be > 0.")
    if J.shape[1] != r.size:
        raise ValueError(f"J and r size mismatch: J has {J.shape[1]} cols, r has {r.size} elems.")

    rng = _onp.random.default_rng(seed)
    G = J @ J.T
    G_inv = pinv_psd_eigh(G, xp=_onp, rcond=rcond, ridge=ridge)
    if leverage_correction:
        r = r * hc1_rescale_factor(r.size, k_hat.size + int(n_linear or 0))
    inv = None
    n_groups = 0
    if groups is not None:
        groups = _onp.asarray(groups).ravel()
        if groups.size != r.size:
            raise ValueError("groups must have one label per residual.")
        _, inv = _onp.unique(groups, return_inverse=True)
        n_groups = int(inv.max()) + 1 if inv.size else 0

    samples = _onp.zeros((B, k_hat.size), dtype=float)
    for b in range(B):
        if inv is not None:
            v = wild_multipliers(rng, n_groups, kind=wild)[inv]
        else:
            v = _wild_weights(rng, r.size, wild=wild)
        eps = r * v
        g = (J if J_noise is None else J_noise) @ eps
        dk = G_inv @ g
        samples[b, :] = k_hat + dk

    # The pseudo-inverse gives zero movement along null-space directions, which would
    # look like a (spuriously small) uncertainty. Non-identifiable parameters -> NaN.
    nonid = nonidentifiable_parameters(J)
    samples[:, nonid] = _onp.nan
    return {
        "samples": samples,
        "nonidentifiable": nonid,
    }


def bootstrap_one_step_spectro(
    k_hat,
    res,
    Y,
    modelo,
    nas,
    B,
    seed=None,
    wild="rademacher",
    lam=1e-3,
    rcond=1e-10,
    use_projector=True,
    weights=None,
    group_map=None,
    param_transform=None,
    wild_block="row",
    leverage_correction=True,
    fixed_mask=None,
    experimental=None,
):
    """
    One-step LM bootstrap (spectroscopy): dataset perturbation + recompute J,r at k_hat + 1 LM step.

    experimental: as in compute_errors_spectro_varpro, plus "preprocessing" (dict of
    SpectralPreprocessing): each replicate perturbs the experimental spectra and repeats the SVD
    reconstruction and the baseline.

    Y is (n_lambda x m_points); with ``wild_block="row"`` one multiplier is drawn per
    titration point (column of Y) so the spectral correlation of each spectrum is kept.
    """
    k_hat = _onp.asarray(k_hat, dtype=float).ravel()
    B = int(B)
    if B <= 0:
        raise ValueError("B must be > 0.")

    res = _FixedPointConcentrations(res)  # same k_hat for every replicate
    metrics0 = compute_errors_spectro_varpro(
        k_hat,
        res,
        Y,
        modelo,
        nas,
        rcond=rcond,
        use_projector=use_projector,
        weights=weights,
        group_map=group_map,
        param_transform=param_transform,
        fixed_mask=fixed_mask,
        experimental=experimental,
    )
    free_idx = _onp.asarray(metrics0["free_idx"], dtype=int)
    yfit = _onp.asarray(metrics0["yfit"], dtype=float)
    Y_obs = _onp.asarray(Y if experimental is None else experimental["Y_exp"], dtype=float)
    prepare = None
    if experimental is not None:
        from .svd_reconstruction import SpectralPreprocessing

        prepare = SpectralPreprocessing.from_dict(experimental["preprocessing"])
        offset = prepare.baseline(_onp.asarray(experimental["Y_raw"]).T)[None, :]
    if yfit.shape != Y_obs.shape:
        raise ValueError(f"yfit shape {yfit.shape} does not match Y {Y_obs.shape}.")

    R = yfit - Y_obs
    if leverage_correction:
        n_lin = int(metrics0.get("n_linear", 0) or 0)
        R = R * hc1_rescale_factor(int(metrics0["nobs"]), free_idx.size + n_lin)
    rng = _onp.random.default_rng(seed)
    samples = _onp.tile(k_hat, (B, 1)).astype(float)

    for b in range(B):
        # rows of R.T are titration points
        v = block_wild_multipliers(rng, R.T.shape, kind=wild, block=wild_block).T
        Y_star = yfit - R * v
        if prepare is not None:                 # noise in the experiment, then SVD and baseline again
            Y_star = prepare((Y_star + offset).T).T

        metrics_star = compute_errors_spectro_varpro(
            k_hat,
            res,
            Y_star,
            modelo,
            nas,
            rcond=rcond,
            use_projector=use_projector,
            weights=weights,
            group_map=group_map,
            param_transform=param_transform,
        )
        if free_idx.size == 0:
            continue
        J = _onp.asarray(metrics_star["J"], dtype=float)[free_idx, :]
        r_star = _onp.asarray(metrics_star["r"], dtype=float).ravel()

        # fixed parameters never move
        samples[b, free_idx] = k_hat[free_idx] + lm_damped_step(J, r_star, lam=lam, rcond=rcond)

    nonid = _onp.asarray(metrics0["nonidentifiable"], dtype=bool)
    samples[:, nonid] = _onp.nan
    if metrics0["rank_insufficient"]:
        samples[:, free_idx] = _onp.nan
    return {
        "samples": samples,
        "nonidentifiable": nonid,
    }


def bootstrap_one_step_nmr(
    k_hat,
    res,
    dq,
    dq_fit,
    D_cols,
    modelo,
    nas,
    B,
    stoichiometry=None,
    seed=None,
    wild="rademacher",
    lam=1e-3,
    rcond=1e-10,
    use_projector=True,
    mask=None,
    fixed_mask=None,
    rcond_cov=None,
    ridge=1e-8,
    ridge_cov=0.0,
    wild_block="row",
    leverage_correction=True,
):
    """
    One-step LM bootstrap (NMR): dataset perturbation + recompute J,r at k_hat + 1 LM step.

    dq is (m_points x n_signals); ``wild_block="row"`` shares the multiplier among all
    signals of the same titration point.
    """
    k_hat = _onp.asarray(k_hat, dtype=float).ravel()
    B = int(B)
    if B <= 0:
        raise ValueError("B must be > 0.")

    dq_obs = _onp.asarray(dq, dtype=float)
    dq_fit = _onp.asarray(dq_fit, dtype=float)
    if dq_obs.shape != dq_fit.shape:
        raise ValueError(f"dq_fit shape {dq_fit.shape} does not match dq {dq_obs.shape}.")

    if mask is None:
        mask = _onp.isfinite(dq_obs)
    mask = _onp.asarray(mask, dtype=bool)

    if fixed_mask is None:
        fixed_mask = _onp.zeros(k_hat.size, dtype=bool)
    else:
        fixed_mask = _onp.asarray(fixed_mask, dtype=bool)
    free_idx = _onp.where(~fixed_mask)[0]

    res = _FixedPointConcentrations(res)  # same k_hat for every replicate
    metrics0 = compute_errors_nmr_varpro(
        k_hat, res, dq_obs, D_cols, modelo, nas, stoichiometry=stoichiometry,
        mask=mask, fixed_mask=fixed_mask, rcond=rcond,
        rcond_cov=rcond_cov if rcond_cov is not None else rcond,
        ridge=ridge, ridge_cov=ridge_cov, use_projector=use_projector,
    )
    R = dq_fit - dq_obs
    R = _onp.where(mask, R, 0.0)
    if leverage_correction:
        n_obs = int(_onp.count_nonzero(mask))
        n_lin = int(metrics0.get("n_linear", 0) or 0)
        R = R * hc1_rescale_factor(n_obs, free_idx.size + n_lin)
    rng = _onp.random.default_rng(seed)
    samples = _onp.zeros((B, k_hat.size), dtype=float)

    for b in range(B):
        v = block_wild_multipliers(rng, R.shape, kind=wild, block=wild_block)
        dq_star = dq_fit - R * v
        dq_star[~mask] = dq_obs[~mask]

        metrics_star = compute_errors_nmr_varpro(
            k_hat,
            res,
            dq_star,
            D_cols,
            modelo,
            nas,
            stoichiometry=stoichiometry,
            mask=mask,
            fixed_mask=fixed_mask,
            rcond=rcond,
            rcond_cov=rcond_cov if rcond_cov is not None else rcond,
            ridge=ridge,
            ridge_cov=ridge_cov,
            use_projector=use_projector,
        )

        if free_idx.size == 0:
            samples[b, :] = k_hat
            continue

        J_full = _onp.asarray(metrics_star["J"], dtype=float)
        r_star = _onp.asarray(metrics_star["r"], dtype=float).ravel()
        J = J_full[free_idx, :]

        dk = lm_damped_step(J, r_star, lam=lam, rcond=rcond)

        k1 = k_hat.copy()
        k1[free_idx] = k1[free_idx] + dk
        samples[b, :] = k1

    if free_idx.size:
        J_original = _onp.asarray(metrics0["J"], dtype=float)[free_idx, :]
        nonid_free = nonidentifiable_parameters(J_original)
        samples[:, free_idx[nonid_free]] = _onp.nan
    return {
        "samples": samples,
    }
