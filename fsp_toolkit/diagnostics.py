"""Gauge diagnostics for user-supplied editors, independent of fitting code."""
import numpy as np
from .core import _array, _calibration


def verify_gauge_invariance(editor, W, H, H_cal, *, scale=None, permutation=None,
                            span=30., seed=20261222, covariance=False, atol=1e-11):
    """Check equivariance of editor(W, H, H_cal) -> delta with a random gauge.

    H has channel axis last. For a batch editor pass edit keys as rows, then
    transpose the second argument inside editor. H_cal contains rows [L,m] or
    an uncentered calibration moment when covariance=True. The caller controls
    the editor's seed, targets and hyperparameters. The default transform is a
    simultaneous permutation and log-spaced positive rescaling of span 30.
    Supply an identity permutation or all-one scales to isolate the other test.

    The diagnostic pulls the second update back to original coordinates.
    The angle uses a half-angle formula stable near zero. Passing requires
    both angle (degrees) and relative Frobenius error at most atol. A zero
    update paired with a nonzero update always fails and has undefined angle.
    """
    W = _array(W, "W")
    H = _array(H, "H")
    if W.ndim != 2 or H.ndim < 2 or H.shape[-1] != W.shape[1]:
        raise ValueError("Expect W[d,m] and task channels on last axis")
    if not callable(editor) or not np.isfinite(atol) or atol < 0:
        raise ValueError("Require a callable editor and nonnegative tolerance")
    m = W.shape[1]
    C, _ = _calibration(H_cal, m, covariance)
    rng = np.random.default_rng(seed)
    p = rng.permutation(m) if permutation is None else np.asarray(permutation)
    if p.dtype.kind not in "iu" or not np.array_equal(np.sort(p), np.arange(m)):
        raise ValueError("Invalid channel permutation")
    if scale is None:
        if not np.isfinite(span) or span < 1:
            raise ValueError("Use span >= 1")
        scale = rng.permutation(np.geomspace(1 / np.sqrt(span), np.sqrt(span), m))
    s = _array(scale, "scale")
    if s.shape != (m,) or np.any(s <= 0):
        raise ValueError("Require one positive scale per transformed channel")
    transformed = C[np.ix_(p, p)] * s * s[:, None] if covariance else C[:, p] * s
    delta = _array(editor(W.copy(), H.copy(), C.copy()), "delta")
    moved = _array(editor(W[:, p] / s, H[..., p] * s, transformed), "transformed delta")
    if delta.shape != W.shape or moved.shape != W.shape:
        raise ValueError("Editor must return a delta shaped like W")
    back = np.empty_like(delta)
    back[:, p] = moved * s
    err = back - delta
    a, b = np.linalg.norm(delta), np.linalg.norm(back)
    if a and b:
        x, y = delta/a, back/b
        angle = float(2*np.degrees(np.arctan2(np.linalg.norm(x-y), np.linalg.norm(x+y))))
    else:
        angle = 0. if a == b == 0 else None
    rel = float(np.linalg.norm(err)/max(a, b)) if max(a, b) else 0.
    return dict(angle_deg=angle, relative_error=rel, max_abs=float(np.max(np.abs(err))),
                max_output_error=float(np.max(np.abs(H.reshape(-1, m) @ err.T))),
                scale_span=float(s.max()/s.min()),
                passed=bool(angle is not None and max(angle, rel) <= atol))
