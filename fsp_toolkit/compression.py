"""Fixed-budget protection of task coordinates in whitened activation space."""
import numpy as np
import scipy.linalg as la
from .core import _array, _calibration, _factor, _task


def task_sensitivity_factor(H_task, G_task):
    """Return F with 2n rows such that F.T @ F is the paired task matrix S."""
    return _factor(*_task(H_task, G_task))


def standardized_weight(H_cal, S=None, task_factor=None, mu=0.5, *, covariance=False):
    """Standardize the task weight using channel shares in C and S.

    H_cal contains calibration rows or a symmetric uncentered moment.
    Supply one symmetric task moment S or a factor F satisfying S = F.T @ F.
    Inactive channels contribute zero to both sums. No task energy gives 0.
    """
    H = _array(H_cal, "H_cal")
    if H.ndim != 2 or np.ndim(mu) or not np.isfinite(mu) or mu < 0:
        raise ValueError("Expected calibration matrix and finite nonnegative scalar mu")
    m = H.shape[1]
    _, c = _calibration(H, m, covariance)
    if (S is None) == (task_factor is None):
        raise ValueError("Supply exactly one of S and task_factor")
    if S is not None:
        _, t = _calibration(S, m, True)
    else:
        F = _array(task_factor, "task_factor")
        if F.ndim != 2 or F.shape[1] != m:
            raise ValueError("Require task_factor[n,m]")
        t = np.einsum("ij,ij->j", F, F)
    # Divide each pair by its maximum first to avoid overflow in c + t.
    peak = np.maximum(c, t)
    active = peak > 0
    if not np.isfinite(peak).all():
        raise ValueError("Non-finite channel energies")
    x, y = c[active] / peak[active], t[active] / peak[active]
    den = np.sum(y / (x+y))
    if den == 0:
        return 0.0
    alpha = float(mu * np.sum(x / (x+y)) / den)
    if not np.isfinite(alpha):
        raise ValueError("Unrepresentable task coefficient")
    return alpha


def weighted_factors(W, C, target_rank, S=None, mu=1., task_factor=None,
                     base_gram=None, *, covariance=True, scale="standardized"):
    """Leading rank-K factors under C + alpha S. C and S are uncentered PSD moments.

    Supply S or task_factor F with S = F.T @ F. Pass base_gram = W @ C @ W.T
    for a sweep over mu with fixed W,C. This optional cache is caller-validated.
    The left and right factors are ordered, permitting nested smaller ranks.
    A tied cutoff can give several optimal subspaces. Keep mu fixed when
    transporting a gauge, because a ratio of traces can change under scaling.
    """
    W = _array(W, "W")
    K = target_rank
    if W.ndim != 2 or not isinstance(K, (int, np.integer)) or not 1 <= K <= min(W.shape):
        raise ValueError("Require W[d,m] and integer 1 <= target_rank <= min(d,m)")
    d, m = W.shape
    if not np.isfinite(mu) or mu < 0 or (S is not None and task_factor is not None):
        raise ValueError("Require nonnegative mu and at most one of S and task_factor")
    if scale not in ("standardized", "raw"):
        raise ValueError("scale must be standardized or raw")
    C, _ = _calibration(C, m, covariance)
    if scale == "standardized" and (S is not None or task_factor is not None):
        mu = standardized_weight(C, S=S, task_factor=task_factor, mu=mu, covariance=covariance)
    if base_gram is None:
        if covariance:
            gram = (W @ C) @ W.T
        else:
            Y = W @ C.T
            gram = Y @ Y.T / len(C)
    else:
        gram = _array(base_gram, "base_gram").copy()
        if gram.shape != (d, d):
            raise ValueError("Require base_gram[d,d]")
    if S is not None:
        S, _ = _calibration(S, m, True)
        if mu:
            gram += mu * ((W @ S) @ W.T)
    elif task_factor is not None:
        F = _array(task_factor, "task_factor")
        if F.ndim != 2 or F.shape[1] != m:
            raise ValueError("Require task_factor[n,m]")
        if mu:
            Y = W @ F.T
            gram += mu * (Y @ Y.T)
    elif mu:
        raise ValueError("Provide S or task_factor for mu > 0")
    _, P = la.eigh((gram + gram.T)*.5, subset_by_index=[d-K, d-1],
                   check_finite=False)
    P = P[:, ::-1]
    return P, P.T @ W


def fsp_protected_compress(W, H_cal, pencil=None, target_rank=None, protect_rank=16,
                           *, covariance=False, return_factors=False,
                           mode="exact_protect", S=None, mu=1.,
                           task_factor=None, base_gram=None, scale="standardized"):
    """Return compressed d-by-m weights or the two d-by-K and K-by-m factors.

    For mode="weighted" use C + alpha S with alpha = standardized_weight(...).
    Set scale="raw" to recover alpha=mu from v2.1.0 (old default mu=1).
    For mode="exact_protect" and moment C and protected subspace U, preserve
    W C U exactly. The other K-r columns give optimal rank K-r reconstruction
    of the residual in expected squared output error. With r=0 this is
    activation-weighted low-rank approximation. Works with semidefinite C
    when the selected protected subspace has full calibration support.
    """
    W = _array(W, "W")
    K, r = target_rank, protect_rank
    if scale not in ("standardized", "raw"):
        raise ValueError("Unknown scale")
    if mode == "weighted":
        left, right = weighted_factors(W, H_cal, K, S=S, mu=mu,
                                       task_factor=task_factor, base_gram=base_gram,
                                       covariance=covariance, scale=scale)
        return (left, right) if return_factors else left @ right
    if mode != "exact_protect" or any(x is not None for x in (S, task_factor, base_gram)):
        raise ValueError("Use mode='weighted' for S, task_factor or base_gram")
    if W.ndim != 2 or not all(isinstance(x, (int, np.integer)) for x in (K, r)):
        raise ValueError("Expected a matrix and two integer ranks")
    if not 0 <= r <= K <= min(W.shape) or K == 0:
        raise ValueError("Require 0 <= protect_rank <= target_rank <= min(d,m)")
    d, m = W.shape
    C, _ = _calibration(H_cal, m, covariance)
    if not covariance:
        C = C.T @ C / len(C)
    if r:
        if pencil is None:
            raise ValueError("A pencil is required for protect_rank > 0")
        U = _array(pencil.U, "pencil.U")
        if U.ndim != 2 or U.shape[0] != m or U.shape[1] < r:
            raise ValueError("Insufficient protected modes or incorrect orientation")
        U = U[:, :r]
        CU = C @ U
        T = U.T @ CU
        # Q = U L^{-T} for L L^T = U^T C U. Thus Q^T C Q = I.
        L = la.cholesky((T+T.T)*.5, lower=True, check_finite=False)
        right = la.solve_triangular(L, U.T, lower=True, check_finite=False)
        left = la.solve_triangular(L, (W @ CU).T, lower=True, check_finite=False).T
        residual = W - left @ right
    else:
        left = np.empty((d, 0))
        right = np.empty((0, m))
        residual = W
    if K > r:
        # Take the leading left directions of residual @ sqrt(C), avoiding
        # an explicit inverse square root or artificial floor on dead channels.
        gram = (residual @ C) @ residual.T
        _, P = la.eigh((gram + gram.T)*.5, subset_by_index=[d-K+r, d-1],
                       check_finite=False)
        P = P[:, ::-1]
        left = np.hstack([left, P])
        right = np.vstack([right, P.T @ residual])
    if return_factors:
        return left, right
    return left @ right
