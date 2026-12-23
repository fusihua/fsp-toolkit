"""Budget root finding and rank-constrained weight updates."""
import numpy as np
import warnings
from scipy.optimize import brentq
from .core import _array
from .directed import direct_factors


def match_kl(callback, budget, *, initial=1., max_steps=40, rtol=1e-7):
    """Return a nonnegative root of callback(dose) = budget.

    The caller supplies actual deterministic mean per-token KL, measured on
    calibration passages. A first geometric bracket is used. No monotonicity
    guarantee is made outside the bracket. Infeasible matches are errors.
    """
    if not np.isfinite([budget, initial, rtol]).all() or budget <= 0 or initial <= 0:
        raise ValueError("Positive finite budget and initial dose required")
    if not 0 < rtol < 1 or max_steps <= 0:
        raise ValueError("Invalid tolerance or step limit")
    seen = {}
    def objective(x):
        if x not in seen:
            y = float(callback(x))
            if not np.isfinite(y) or y < -1.e-10:
                raise ValueError("Expected finite nonnegative KL")
            seen[x] = y-budget
        return seen[x]
    if abs(objective(0.) + budget) > max(rtol*budget, 1.e-10):
        raise ValueError("KL at dose zero must vanish")
    lo, hi = 0., float(initial)
    for _ in range(max_steps):
        if objective(hi) >= 0:
            break
        lo, hi = hi, hi*2
    else:
        raise ValueError("KL budget could not be bracketed")
    root = brentq(objective, lo, hi, xtol=np.finfo(float).tiny, rtol=1.e-12,
                  maxiter=200)
    if abs(objective(root))/budget >= rtol:
        raise ArithmeticError("Discontinuous or imprecise KL callback")
    return float(root)


def surgical_edit(W, pencil=None, rank=4, direction="enhance", kl_budget=1e-3,
                  *, kl_fn=None, dose=None, initial=1., mode="direct",
                  H_task=None, G_task=None, H_cal=None, covariance=False,
                  gamma=.15, beta=.05, tau_min=.001, metric_budget=None):
    """Return a d-by-m weight *delta*, never modifying the supplied matrix.

    kl_fn accepts an entire signed delta and must return true full-sequence
    forward KL(base || edited) on independent calibration text. Alternatively,
    pass a fixed dose, skipping calibration. With mode="direct" supply H_task,
    G_task and H_cal. For the Theorem 4B constrained optimum use metric_budget
    for the norm of delta in B. A dose multiplies the unnormalized update.
    With mode="pencil" supply a fitted pencil. Use signed gradients of the
    desired score in G_task. Suppression negates the enhancement direction.
    """
    W = _array(W, "W")
    if direction not in ("enhance", "suppress"):
        raise ValueError("direction must be enhance or suppress")
    if mode == "direct" and pencil is not None and H_task is G_task is H_cal is None:
        warnings.warn('For a fitted pencil use mode="pencil"', DeprecationWarning,
                      stacklevel=2)
        mode = "pencil"
    if mode == "direct":
        if pencil is not None or any(x is None for x in (H_task, G_task, H_cal)):
            raise ValueError("Supply H_task, G_task and H_cal for direct edits")
        U, V = direct_factors(H_task, G_task, H_cal, gamma, beta, rank,
                              tau_min=tau_min, covariance=covariance)
        if metric_budget is not None:
            if (dose is not None or kl_fn is not None or
                    not np.isfinite(metric_budget) or metric_budget < 0):
                raise ValueError("Use a nonnegative metric_budget alone")
            dose = metric_budget / np.linalg.norm(V)
    elif mode == "pencil":
        if pencil is None or any(x is not None for x in (H_task, G_task, H_cal, metric_budget)):
            raise ValueError("Supply a fitted pencil and either dose or kl_fn")
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= pencil.U.shape[1]:
            raise ValueError("rank exceeds the fitted positive modes or is not positive")
        U, V = pencil.U[:, :rank], pencil.V[:, :rank]
    else:
        raise ValueError("mode must be direct or pencil")
    if W.shape != (len(V), len(U)):
        raise ValueError("W must have shape (output, input)")
    update = V @ U.T
    if direction == "suppress":
        update = -update
    if dose is None:
        if not callable(kl_fn):
            raise ValueError("Provide kl_fn(delta) or an explicit nonnegative dose")
        dose = match_kl(lambda a: kl_fn(a*update), kl_budget, initial=initial)
    elif kl_fn is not None or not np.isfinite(dose) or dose < 0:
        raise ValueError("Use either nonnegative dose or kl_fn, not both")
    return dose*update
