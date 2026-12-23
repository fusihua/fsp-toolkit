"""Dense-reference tests for the 2.2.0 public API."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose as close
from scipy.linalg import eigh
from scipy.special import log_softmax

if __import__("os").environ.get("FSP_INSTALLED") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fsp_toolkit as fsp
from fsp_toolkit.compression import weighted_factors


def metric(C, rows, gamma=.15, beta=.05):
    diag = gamma*C.diagonal() + beta*np.mean(rows**2, axis=0)
    return (1-gamma)*C + np.diag(diag)


class TestEdits(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261222)
        self.W = rng.normal(size=(10, 24))
        self.H = rng.normal(size=(7, 2, 24))
        self.G = rng.normal(size=(7, 2, 10))
        self.X = rng.normal(size=(68, 24))
        self.C = self.X.T @ self.X / len(self.X)
        self.keys = rng.normal(size=(24, 6))
        self.Y = rng.normal(size=(10, 6))
        self.A = self.G.reshape(-1, 10).T @ self.H.reshape(-1, 24) / 14
        self.B = metric(self.C, self.H.reshape(-1, 24))
        self.args = dict(H_task=self.H, G_task=self.G, H_cal=self.X)

    def test_truncated_signed_svd_versus_symmetric_root(self):
        z, Q = eigh(self.B)
        invsqrt = (Q/z**.5) @ Q.T
        l, values, rt = np.linalg.svd(self.A @ invsqrt, full_matrices=False)
        for r in (1, 4, 10):
            U, V = fsp.direct_factors(self.H, self.G, self.C, rank=r)
            expected = (l[:, :r]*values[:r]) @ rt[:r] @ invsqrt
            close(V @ U.T, expected, atol=3e-14)
            close(U.T @ self.B @ U, np.eye(r), atol=3e-14)
            close(np.linalg.norm(V, axis=0), values[:r], atol=3e-14)

    def test_direct_joint_norm_and_objective(self):
        z, Q = eigh(self.B)
        s = np.linalg.svd(self.A @ (Q / z**.5), compute_uv=False)
        for eps in (0., .025, 1.):
            delta = fsp.surgical_edit(self.W, **self.args, rank=4, metric_budget=eps)
            close(np.sum((delta @ self.B)*delta), eps**2, atol=1e-14)
            close(np.sum(self.A*delta), eps*np.linalg.norm(s[:4]), atol=1e-14)
            self.assertLessEqual(np.linalg.matrix_rank(delta), 4)

    def test_direction_dose_and_immutability(self):
        w0 = self.W.copy()
        U, V = fsp.direct_factors(self.H, self.G, self.C, rank=2)
        for sign, name in ((1., "enhance"), (-1., "suppress")):
            got = fsp.surgical_edit(self.W, **self.args, rank=2, mode="direct",
                                    dose=.02, direction=name)
            close(got, sign*.02*(V @ U.T), atol=1e-14)
        np.testing.assert_array_equal(self.W, w0)

    def test_direct_kl_matching(self):
        p = log_softmax(self.X @ self.W.T, axis=-1)
        def kl(dw):
            q = log_softmax(self.X @ (self.W + dw).T, axis=-1)
            return np.sum(np.exp(p)*(p-q))/len(p)
        goal = .005
        patch = fsp.surgical_edit(self.W, **self.args, kl_fn=kl, kl_budget=goal)
        self.assertLess(abs(kl(patch)/goal - 1), 1e-7)

    def test_tied_boundary_compares_scores_only(self):
        h = np.eye(2).reshape(1, 2, 2)
        for p in ([0, 1], [1, 0]):
            delta = fsp.surgical_edit(np.eye(2), rank=1, H_task=h[:, :, p],
                G_task=h, H_cal=np.eye(2), covariance=True, metric_budget=1.)
            close(np.trace(delta[:, p])*.5, .5/np.sqrt(1+.05*.5))
            self.assertEqual(np.linalg.matrix_rank(delta), 1)

    def test_gauge_diagnostic_for_direct_and_batch(self):
        for covariance, cal in ((False, self.X), (True, self.C)):
            def direct(w, h, x):
                return fsp.surgical_edit(w, H_task=h, G_task=self.G, H_cal=x,
                    covariance=covariance, metric_budget=.5, rank=4)
            def batch(w, h, x):
                return fsp.batch_knowledge_edit(w, h.T, self.Y, x, covariance=covariance)
            for callback, rows in ((direct, self.H), (batch, self.keys.T)):
                for span in (1., 30., 100.):
                    report = fsp.verify_gauge_invariance(callback, self.W, rows, cal,
                        span=span, covariance=covariance)
                    self.assertTrue(report["passed"], report)
                    self.assertLess(report["max_output_error"], 1e-11)
                    close(report["scale_span"], span)

    def test_diagnostic_detects_coordinate_dependence(self):
        def euclidean(w, h, x):
            return self.G.reshape(-1, 10).T @ h.reshape(-1, 24)
        report = fsp.verify_gauge_invariance(euclidean, self.W, self.H, self.X)
        self.assertFalse(report["passed"])
        self.assertGreater(report["angle_deg"], 1.)
        passed = fsp.verify_gauge_invariance(euclidean, self.W, self.H, self.X, span=1.)
        self.assertTrue(passed["passed"])

    def test_dead_channels_receive_no_update(self):
        self.X[:, 0] = 0.
        self.X[:, 1] *= 1e-10
        edit = fsp.surgical_edit(self.W, **self.args, dose=1.)
        batch = fsp.batch_knowledge_edit(self.W, self.keys, self.Y, self.X)
        for patch in (edit, batch):
            np.testing.assert_array_equal(patch[:, :2], 0.)
            self.assertGreater(np.linalg.norm(patch[:, 2:]), 0.)

    def test_batch_normal_equation_and_factorization(self):
        for lam in (.05, 1., 8.):
            k = self.keys
            B = metric(self.C, k.T)
            solution = np.linalg.solve(k@k.T + lam*B, k@self.Y.T).T
            patch = fsp.batch_knowledge_edit(self.W, k, self.Y, self.X, lam=lam)
            left, right = fsp.batch_knowledge_edit(self.W, k, self.Y, self.C,
                covariance=True, lam=lam, return_factors=True)
            close(patch, solution, atol=2e-13)
            close(left @ right, patch, atol=1e-14)
            self.assertEqual(right.shape, (6, 24))

    def test_repeated_edit_key_and_inconsistent_targets(self):
        k = self.keys
        k[:, 0] = k[:, 1]
        r = fsp.batch_knowledge_edit(self.W, k, self.Y, self.X)
        close((r @ k - self.Y) @ k.T + r @ metric(self.C, k.T), 0., atol=1e-13)
        close((r @ k)[:, 0], (r @ k)[:, 1], atol=1e-13)

    def test_thin_calibration_inverse_action(self):
        X = self.X[:5]
        C = X.T @ X / len(X)
        for gamma in (.05, .15, 1.):
            refs = []
            for covariance, cal in ((True, C), (False, X)):
                opts = dict(gamma=gamma, covariance=covariance)
                u, v = fsp.direct_factors(self.H, self.G, cal, rank=4, **opts)
                b = fsp.batch_knowledge_edit(self.W, self.keys, self.Y, cal, **opts)
                refs.append((v @ u.T, b))
            close(refs[0], refs[1], atol=3e-12)

    def test_pencil_compatibility_and_explicit_mode(self):
        pencil = fsp.fit_safe_fsp(self.H, self.G, self.X, rank=3)
        explicit = fsp.surgical_edit(self.W, pencil, mode="pencil", rank=2, dose=1.)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            legacy = fsp.surgical_edit(self.W, pencil, rank=2, dose=1.)
        self.assertTrue(any(w.category is DeprecationWarning for w in notices))
        close(legacy, explicit, atol=1e-14)

    def test_invalid_direction_budget_and_shapes(self):
        for bad in (dict(rank=0), dict(mode="other"), dict(direction="other"),
                    dict(beta=0.), dict(tau_min=1.5), dict(metric_budget=.1)):
            self.assertRaises(ValueError, fsp.surgical_edit, self.W, **self.args, **bad, dose=1.)
        for bad in (dict(lam=0.), dict(lam=np.nan), dict(gamma=-1.)):
            self.assertRaises(ValueError, fsp.batch_knowledge_edit,
                              self.W, self.keys, self.Y, self.X, **bad)
        self.assertRaises(ValueError, fsp.batch_knowledge_edit, self.W,
                          self.keys.T, self.Y, self.X)
        self.assertRaises(ValueError, fsp.verify_gauge_invariance, lambda w,h,x: w,
                          self.W, self.H, self.X, scale=np.zeros(24))


class TestWeighted(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(33)
        self.W = rng.normal(size=(12, 24))
        self.H = rng.normal(size=(6, 2, 24))
        self.G = rng.normal(size=(6, 2, 12))
        self.X = rng.normal(size=(58, 24))
        self.C = self.X.T @ self.X / len(self.X)
        self.F = fsp.task_sensitivity_factor(self.H, self.G)
        self.S = self.F.T @ self.F

    def test_task_factor_from_paired_outer_products(self):
        A = self.G.transpose(0, 2, 1) @ self.H / 2
        close(self.S, (A.transpose(0, 2, 1) @ A).mean(0)/12, atol=1e-14)
        self.assertEqual(self.F.shape, (12, 24))

    def test_weighted_optimality_and_storage(self):
        for mu in (0., .1, 2., 10.):
            k = 5
            left, right = fsp.fsp_protected_compress(self.W, self.X,
                mode="weighted", scale="raw", S=self.S, mu=mu, target_rank=k, return_factors=True)
            M = self.C + mu*self.S
            root = np.linalg.cholesky(M)
            s = np.linalg.svd(self.W @ root, compute_uv=False)
            residual = (self.W-left@right) @ root
            close(np.sum(residual**2), np.sum(s[k:]**2), rtol=1e-13)
            self.assertEqual(left.size+right.size, k*sum(self.W.shape))
            close(left.T @ left, np.eye(k), atol=1e-14)

    def test_raw_precomputed_and_cached_gram(self):
        ref = fsp.fsp_protected_compress(self.W, self.X, mode="weighted",
            task_factor=self.F, target_rank=4, mu=.5)
        P, R = weighted_factors(self.W, self.C, 7, S=self.S, mu=.5,
            base_gram=(self.W @ self.C) @ self.W.T)
        close(P[:, :4] @ R[:4], ref, atol=5e-14)

    def test_singular_moment_preserves_supported_action(self):
        x = self.X[:4]
        Y = fsp.fsp_protected_compress(self.W, x, target_rank=4, mode="weighted", mu=0.)
        close(x @ Y.T, x @ self.W.T, atol=1e-13)

    def test_zero_weight_matches_calibration_only(self):
        ref = fsp.fsp_protected_compress(self.W, self.X, target_rank=6,
            mode="exact_protect", protect_rank=0)
        got = fsp.fsp_protected_compress(self.W, self.X, target_rank=6, mode="weighted", mu=0.)
        close(got, ref, atol=1e-13)

    def test_fixed_mu_covariance_under_rescaling_and_permutation(self):
        def reconstruct(w, f, x):
            return fsp.fsp_protected_compress(w, x, mode="weighted",
                task_factor=f, target_rank=6, mu=2.)
        report = fsp.verify_gauge_invariance(reconstruct, self.W, self.F, self.X)
        self.assertTrue(report["passed"], report)

    def test_weighted_invalid_options(self):
        for opts in (dict(mu=-.1), dict(mu=1.), dict(S=self.S, task_factor=self.F)):
            self.assertRaises(ValueError, fsp.fsp_protected_compress, self.W,
                self.X, mode="weighted", target_rank=3, **opts)


if __name__ == "__main__":
    unittest.main()
