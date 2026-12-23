"""Double-precision paired sensitivity pencils on active channel support."""
from dataclasses import dataclass
from itertools import product
import numpy as np
import scipy.linalg as la

GRID = tuple(product((.05, .15, .30, .50), (.02, .05, .15)))


@dataclass(frozen=True)
class Pencil:
    """Mode columns with decreasing eigenvalues, zero-padded off support."""
    U: np.ndarray
    V: np.ndarray
    values: np.ndarray
    native_residual: np.ndarray
    scaled_residual: np.ndarray
    active: np.ndarray
    support: np.ndarray
    gamma: float
    beta: float
    solver: str
    condition_bound: float
    orthogonality_error: float
    selection: tuple
    attempts: tuple


def _array(x, name):
    a = np.asarray(x, dtype=np.float64)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain nonempty finite data")
    return a


def _calibration(H_cal, m, covariance):
    c = _array(H_cal, "H_cal")
    if c.ndim != 2 or c.shape[1] != m:
        raise ValueError("Calibration must be L by m or a square second moment")
    if covariance:
        if c.shape[0] != m or not np.allclose(c, c.T, rtol=1e-9, atol=1e-12):
            raise ValueError("Expected a symmetric m by m population second moment")
        if np.min(c.diagonal()) < 0:
            raise ValueError("Negative channel energy")
        return c, c.diagonal()
    return c, np.einsum("ij,ij->j", c, c) / len(c)


def _task(H_task, G_task):
    H = _array(H_task, "H_task")
    G = _array(G_task, "G_task")
    if H.ndim == G.ndim == 2 and len(H) % 2 == 0:
        H, G = (a.reshape(len(a)//2, 2, a.shape[-1]) for a in (H, G))
    if H.ndim != 3 or G.ndim != 3 or H.shape[:2] != G.shape[:2] or H.shape[1] != 2:
        raise ValueError("H_task and G_task require complete matching pairs")
    return H, G


def _factor(H, G):
    """F.T F = sum A_i.T A_i / (n d) with signed pair mean A_i."""
    n, _, d = G.shape
    val, vec = np.linalg.eigh(G @ G.swapaxes(1, 2))
    factor = (vec.swapaxes(1, 2) @ H) * np.sqrt(val.clip(min=0))[..., None]
    return factor.reshape(2*n, -1) / np.sqrt(4*n*d)


def _principal(whitened, rank, method):
    """Use the sample-space eigensystem, avoiding squared conditioning if weak."""
    if method != "svd":
        gram = whitened @ whitened.T
        val, left = la.eigh(gram, subset_by_index=[len(gram)-rank, len(gram)-1],
                            check_finite=False)
        if val[0] > 1.e-8 * val[-1]:
            return val[::-1], whitened.T @ (left[:, ::-1] / np.sqrt(val[::-1]))
    _, s, vt = la.svd(whitened, full_matrices=False, check_finite=False)
    if not s[0]:
        raise ValueError("Task derivatives vanish on the supported channels")
    k = min(rank, int(np.sum(s > s[0] * max(whitened.shape) * np.finfo(float).eps)))
    return s[:k] ** 2, vt[:k].T


def _solve(H, G, C, covariance, c, t, support, active, gamma, beta, rank, solver):
    # B = D M D where D is the diagonal of metric standard deviations.
    # Standardize only surviving coordinates, preserving gauge covariance.
    h = H[:, :, active]
    n, _, m = h.shape
    rank = min(rank, 2*n, m)
    c, t = c[active], t[active]
    diag = gamma*c + beta*t
    scale = np.sqrt(c + beta*t)
    if not (np.all(scale > 0) and np.all(diag > 0)):
        raise ValueError("The active metric is not positive on this support")
    f = _factor(h, G)
    A = f / scale
    if solver == "auto":
        solver = "woodbury" if not covariance and len(C)*2 < m else "cholesky"
    if covariance:
        C = C if np.all(active) else C[np.ix_(active, active)]
    else:
        C = C[:, active]
    if solver == "woodbury":
        if covariance:
            raise ValueError("Woodbury requires raw calibration rows")
        # B = E + X.T X. Use Woodbury in sample space for the inverse action.
        # Whiten by the SVD of the thin standardized X for a stable fallback.
        root = np.sqrt(diag)
        X = C * np.sqrt((1-gamma)/len(C)) / root
        Y = f / root
        M = X @ X.T
        M.flat[::len(M)+1] += 1
        aux = la.cho_solve(la.cho_factor(M, check_finite=False), X @ Y.T,
                           check_finite=False)
        R = (Y.T - X.T @ aux) / root[:, None]
        Z = f @ R
        val, vec = la.eigh((Z + Z.T)*.5, subset_by_index=[2*n-rank, 2*n-1],
                           check_finite=False)
        if val[0] > 1.e-8 * val[-1]:
            values = val[::-1]
            u = R @ (vec[:, ::-1] / np.sqrt(values))
        else:
            _, s, vt = la.svd(X, full_matrices=False, check_finite=False)
            def invroot(a):
                return a + ((a @ vt.T) * ((1+s*s)**(-.5)-1)) @ vt
            values, q = _principal(invroot(Y), rank, "svd")
            u = invroot(q.T).T / root[:, None]
            solver = "woodbury-svd"
    else:
        # M is formed once. Cholesky and triangular solves are faster than
        # eigendecomposing a dense feature-space task operator.
        M = (C.copy(order="F") if covariance else C.T @ C / len(C))
        M *= (1-gamma)
        M /= scale
        M /= scale[:, None]
        M.flat[::m+1] += diag / scale**2
        L = la.cholesky(M, lower=True, overwrite_a=True, check_finite=False)
        Y = la.solve_triangular(L, A.T, lower=True, check_finite=False).T
        values, q = _principal(Y, rank, solver)
        u = la.solve_triangular(L, q, lower=True, trans="T", check_finite=False)
        u /= scale[:, None]
    # Orient with a training activation. Under a change of gauge the projection
    # is the same, even though the largest coordinate of u may change.
    proj = h @ u
    obs = proj.reshape(2*n, -1)
    signs = np.sign(obs[np.argmax(abs(obs), axis=0), np.arange(len(values))])
    u *= signs
    proj *= signs
    V = G.reshape(2*n, -1).T @ proj.reshape(2*n, -1) / (2*n)
    norm = np.linalg.norm(V, axis=0)
    for j in np.flatnonzero(norm == 0):
        # Equal first-order mean in both directions. Pick the largest
        # individual pair contribution without consulting held-out data.
        y = (G * proj[:, :, j, None]).mean(1)
        V[:, j] = y[np.argmax(np.linalg.norm(y, axis=1))]
    V /= np.linalg.norm(V, axis=0)
    # Independently apply the original paired Jacobian, avoiding F in the check.
    adj = (G @ G.swapaxes(1, 2)) @ proj
    left = h.reshape(2*n, m).T @ adj.reshape(2*n, -1) / (4*n*G.shape[-1])
    BG = C @ u if covariance else C.T @ (C @ u) / len(C)
    Bu = (1-gamma)*BG + diag[:, None]*u
    error = left - Bu * values
    def relative(diff, ref):
        return np.linalg.norm(diff, axis=0) / np.linalg.norm(ref, axis=0)
    native = relative(error, left)
    standardized = relative(error / scale[:, None], left / scale[:, None])
    orth = float(np.max(np.abs(u.T @ Bu - np.eye(len(values)))))
    U = np.zeros((len(active), len(values)))
    U[active] = u
    # Trace(M)=m and lambda_min(M)>=min(diag / scale**2).
    bound = float(m / np.min(diag / scale**2))
    return dict(U=U, V=V, values=values, native_residual=native,
                scaled_residual=standardized, active=active, support=support,
                gamma=gamma, beta=beta, solver=solver, condition_bound=bound,
                orthogonality_error=orth)


def fit_safe_fsp(H_task, G_task, H_cal, gamma=.15, beta=.05, tau_min=.001,
                 rank=16, *, covariance=False, solver="auto", validation=None,
                 residual_tol=1.e-8):
    """Fit B-orthonormal modes, ordered by average squared paired sensitivity.

    H_task and G_task have shapes (n,2,m) and (n,2,d). Gradients are signed
    separately for the correct option on each side. H_cal contains all training
    calibration tokens (L,m), or their uncentered moment if covariance=True.
    In automatic tuning, validation(pencil) must return (held-out RMS, KL)
    from validation groups and independent language-model validation text.
    Supply only inner training rows to this call, then refit using selected
    coefficients on the outer training fold. Actual test data never enter.
    """
    H, G = _task(H_task, G_task)
    C, c = _calibration(H_cal, H.shape[-1], covariance)
    if solver not in {"auto", "cholesky", "woodbury", "svd"}:
        raise ValueError("Unknown solver")
    if not isinstance(rank, (int, np.integer)) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if not 0 <= tau_min <= 1 or not 0 < residual_tol < 1:
        raise ValueError("Invalid gate or tolerance")
    if gamma == "auto" or beta == "auto":
        if not callable(validation):
            raise ValueError("Automatic selection needs a validation(pencil) callback")
        scores = []
        best = None
        for g, b in GRID:
            if gamma not in ("auto", g) or beta not in ("auto", b):
                continue
            model = fit_safe_fsp(H, G, H_cal, g, b, tau_min, rank, covariance=covariance,
                                 solver=solver, residual_tol=residual_tol)
            rms, kl = map(float, validation(model))
            if not np.isfinite([rms, kl]).all() or rms < 0 or kl <= 0:
                raise ValueError("Validation must give finite RMS>=0 and KL>0")
            scores.append((g, b, rms, kl, rms / np.sqrt(kl)))
            if best is None or scores[-1][-1] > best[0]:
                best = scores[-1][-1], model
        if best is None:
            raise ValueError("Fixed parameter outside automatic tuning grid")
        from dataclasses import replace
        return replace(best[1], selection=tuple(scores))
    gamma, beta = float(gamma), float(beta)
    if not 0 < gamma <= 1 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("Require 0 < gamma <= 1 and beta > 0")
    t = np.mean(H*H, axis=(0, 1))
    support = np.divide(c, c+t, out=np.zeros_like(c), where=(c+t)>0)
    active = (support >= tau_min) & ((c+t) > 0)
    if not np.any(active):
        raise ValueError("No supported channels")
    attempts = []
    for b in [beta] + [x for x in (.05, .15, .25) if x > beta]:
        methods = [solver] if solver == "svd" else [solver, "svd"]
        for method in methods:
            out = _solve(H, G, C, covariance, c, t, support, active, gamma, b, rank, method)
            err = np.maximum(out["native_residual"], out["scaled_residual"])
            attempts.append((b, out["solver"], float(err[0]), float(np.max(err))))
            if np.all(err < residual_tol) and out["orthogonality_error"] < residual_tol:
                return Pencil(**out, attempts=tuple(attempts), selection=())
    raise ArithmeticError(f"Residual or orthogonality tolerance unmet: {attempts}")


def audit_perturbation_budget(H_task, G_task, H_cal, U, I):
    """Compare two collections of row directions under two linear budgets.

    U and I have shape (directions, m). All rows are normalized first. Each
    budget gives the RMS calibration, domain transfer, single-readout and
    paired-cancellation factors whose product is the linear response ratio.
    The harmonic cost ratio is (norm/ matched)^2. Zero denominators raise.
    """
    H, G = _task(H_task, G_task)
    C, _ = _calibration(H_cal, H.shape[-1], False)
    gg = (G @ G.swapaxes(1, 2))/G.shape[2]
    def energies(directions):
        directions = _array(directions, "directions")
        if directions.ndim != 2 or directions.shape[1] != H.shape[-1]:
            raise ValueError("Directions should have shape (k,m)")
        length = np.linalg.norm(directions, axis=1, keepdims=True)
        if not np.all(length):
            raise ValueError("Zero direction")
        u = directions / length
        cost = np.mean((C @ u.T)**2, axis=0)
        x = H @ u.T
        task = np.mean(x*x, axis=(0,1))
        one = np.mean(x*x*np.diagonal(gg, axis1=1, axis2=2)[..., None], axis=(0,1))
        pair = np.sum(x * (gg @ x), axis=1).mean(axis=0)/4
        q = np.stack([cost, task, one, pair])
        if np.any(cost <= 0) or np.any(q.mean(axis=1) <= 0):
            raise ValueError("Undefined budget or response on these directions")
        return q.mean(axis=1), (q/cost).mean(axis=1)
    out = {}
    for name, x, y in zip(("norm", "matched"), energies(U), energies(I)):
        ratios = np.sqrt(x/y)
        f = ratios / np.r_[1., ratios[:-1]]
        out[name] = dict(cal=f[0], transfer=f[1], single=f[2], cancel=f[3],
                         linear=ratios[-1])
    a, b = out["norm"]["linear"], out["matched"]["linear"]
    out["reversal"] = bool(a > 1 > b)
    out["cost_ratio"] = float((a / b)**2)
    return out
