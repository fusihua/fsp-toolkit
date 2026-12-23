"""Signed rank-constrained edits and regularized multi-key writes.

All returned arrays are deltas or factors of a delta. Inputs are not mutated.
"""
import numpy as np
import scipy.linalg as la
from .core import _array, _task, _calibration


def _factor_metric(rows, calibration, covariance, gamma, beta, tau_min):
    """Factor B on supported rows as D L L.T D, with dense or implicit L."""
    gamma, beta = float(gamma), float(beta)
    if not 0 < gamma <= 1 or not np.isfinite(beta) or beta <= 0 or not 0 <= tau_min <= 1:
        raise ValueError("Require 0 < gamma <= 1, beta > 0 and tau_min in [0, 1]")
    C, c = _calibration(calibration, rows.shape[1], covariance)
    t = np.einsum('ij,ij->j', rows, rows) / len(rows)
    support = np.divide(c, c+t, out=np.zeros_like(c), where=c+t > 0)
    active = (support >= tau_min) & (c+t > 0)
    if not np.any(active):
        raise ValueError("No supported channels")
    c, t = c[active], t[active]
    if covariance:
        C = C if np.all(active) else C[np.ix_(active, active)]
    else:
        X = C[:, active]
        if len(X) * 3 < len(c):
            # A thin calibration factor needs just O(m L) extra storage.
            # L is the symmetric root of I+Z.T Z. Its inverse can be
            # applied directly to any narrow right-hand side by a thin SVD.
            D = np.sqrt(gamma*c + beta*t)
            Z = X * np.sqrt((1-gamma)/len(X)) / D
            _, vals, qt = la.svd(Z, full_matrices=False, check_finite=False)
            return active, D, (qt, (1 + vals*vals)**(-.5)-1)
        C = X.T @ X / len(X)
    D = np.sqrt(c + beta*t)
    M = C.copy(order="F")
    M *= 1 - gamma
    M /= D
    M /= D[:, None]
    M.flat[::len(M)+1] += (gamma*c + beta*t) / D**2
    L = la.cholesky(M, lower=True, check_finite=False, overwrite_a=True)
    return active, D, L


def _whiten(L, rhs, transpose=False):
    if isinstance(L, tuple):
        qt, coeff = L
        return rhs + qt.T @ (coeff[:, None] * (qt @ rhs))
    return la.solve_triangular(L, rhs, lower=True, trans="T" if transpose else "N",
                               check_finite=False)


def _restore(white, active, D, L):
    out = np.zeros((len(active), white.shape[1]))
    out[active] = _whiten(L, white, transpose=True) / D[:, None]
    return out


def direct_factors(H, G, C, gamma=.15, beta=.05, rank=1, *, tau_min=.001,
                   covariance=True):
    """Return (U,V) for an unnormalized rank-at-most-r signed update V @ U.T.

    Use paired states H [n,2,m], signed gradients G [n,2,d], and uncentered
    moment C [m,m], or calibration tokens [L,m] if covariance=False. The
    columns of U are B-orthonormal. The budget norm is ||V||_F. At a tie
    across the rank boundary a particular optimizer need not be unique.
    """
    H, G = _task(H, G)
    h, g = H.reshape(-1, H.shape[2]), G.reshape(-1, G.shape[2])
    active, D, L = _factor_metric(h, C, covariance, gamma, beta, tau_min)
    if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= min(len(h), active.sum(), g.shape[1]):
        raise ValueError("Invalid rank for the supported gradient")
    # Abar (D L)^-T = G.T @ (L^-1 D^-1 H.T).T / N.
    X = _whiten(L, h[:, active].T / D[:, None])
    Qg, Rg = la.qr(g.T, mode="economic", check_finite=False)
    Qx, Rx = la.qr(X, mode="economic", check_finite=False)
    P, s, Qt = la.svd((Rg @ Rx.T) / len(h), full_matrices=False, check_finite=False)
    if s[0] == 0:
        raise ValueError("Zero signed gradient on active support")
    V = (Qg @ P[:, :rank]) * s[:rank]
    U = _restore(Qx @ Qt[:rank].T, active, D, L)
    return U, V


def batch_knowledge_edit(W, H_edit, dY_target, H_cal, *, gamma=.15,
                         beta=.05, lam=1., tau_min=.001, covariance=False,
                         return_factors=False):
    """Solve ||delta H_edit - dY_target||_F^2 + lam tr(delta B delta.T).

    W [d,m], H_edit [m,K] and desired residual changes dY_target [d,K] use
    column-oriented edit keys. The support test uses the edit keys for the
    task second moment. B is restricted to the accepted channels. H_cal is
    [L,m] unless covariance=True for a precomputed uncentered moment [m,m].
    Returns the delta or, with return_factors=True, (left, right) with
    dimensions [d,K] and [K,m]. With lam>0, repeated keys are permitted.
    """
    W = _array(W, "W")
    H = _array(H_edit, "H_edit")
    Y = _array(dY_target, "dY_target")
    if W.ndim != 2 or H.ndim != 2 or H.shape[0] != W.shape[1] or Y.shape != (W.shape[0], H.shape[1]):
        raise ValueError("Require W[d,m], H_edit[m,K] and dY_target[d,K]")
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("Require a positive regularization coefficient")
    active, D, L = _factor_metric(H.T, H_cal, covariance, gamma, beta, tau_min)
    T = _whiten(L, H[active] / D[:, None])
    gram = T.T @ T
    gram.flat[::len(gram)+1] += lam
    # Solve in K dimensions. No explicit inverse and no identity in channel space.
    coef = la.cho_solve(la.cho_factor(gram, check_finite=False), T.T, check_finite=False)
    right = _restore(coef.T, active, D, L).T
    return (Y.copy(), right) if return_factors else Y @ right
