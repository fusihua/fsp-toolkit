"""Offline CPU conformance tests. No model downloads, Torch or pytest needed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np
from numpy.testing import assert_allclose as close
from scipy.linalg import eigh
from scipy.special import log_softmax

if __import__("os").environ.get("FSP_INSTALLED") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsp_toolkit import (fit_safe_fsp, audit_perturbation_budget,
                         surgical_edit, match_kl, fsp_protected_compress)
from fsp_toolkit import hf_adapter as hf


class TestToolkit(unittest.TestCase):
    def setUp(self):
        self.rng = r = np.random.default_rng(146)
        self.H = r.standard_normal((36,2,32))
        self.G = r.standard_normal((36,2,12))
        self.C = r.standard_normal((110,32))
        self.W = r.standard_normal((12,32))
        self.p = fit_safe_fsp(self.H, self.G, self.C)

    def test_against_direct_generalized_pencil(self):
        A = np.einsum("nid,nim->ndm", self.G, self.H)/2
        S = np.einsum("ndm,ndk->mk", A, A) / (len(self.H)*self.G.shape[2])
        C = self.C.T @ self.C/len(self.C)
        T = np.mean(self.H**2, axis=(0,1))
        B = .85*C + np.diag(.15*C.diagonal()+.05*T)
        p = self.p
        close(p.values, eigh(S, B, eigvals_only=True)[::-1][:16], atol=1e-13, rtol=1e-13)
        close(p.U.T @ B @ p.U, np.eye(16), atol=1e-12)
        close(S @ p.U, B @ p.U * p.values, atol=1e-12)
        self.assertLess(max(p.native_residual), 1e-11)
        self.assertLess(max(p.scaled_residual), 1e-11)
        self.assertLess(p.orthogonality_error, 1e-11)
        self.assertGreaterEqual(p.condition_bound, 1)

    def gauge(self, perm, scale):
        C = self.C[:,perm] * scale
        H = self.H[:,:,perm] * scale
        p = fit_safe_fsp(H, self.G, C)
        close(p.values, self.p.values, atol=1e-11, rtol=0)
        close(p.support, self.p.support[perm], atol=1e-14)
        close(C @ p.U, self.C @ self.p.U, atol=1e-11, rtol=0)
        W = self.W[:,perm] / scale
        delta = surgical_edit(W, p, mode="pencil", dose=.5)
        ref = surgical_edit(self.W, self.p, mode="pencil", dose=.5)
        close(C @ (W + delta).T, self.C @ (self.W + ref).T, atol=1e-11, rtol=0)
        Z, Z0 = (fsp_protected_compress(w,c,q,8,3) for w,c,q in
                 ((W,C,p),(self.W,self.C,self.p)))
        close(C @ Z.T, self.C @ Z0.T, atol=1e-11, rtol=0)

    def test_gelu_permutation(self):
        self.gauge(self.rng.permutation(32), np.ones(32))

    def test_swiglu_rescaling(self):
        self.gauge(np.arange(32), np.geomspace(.1,10,32))

    def test_permutation_and_rescaling(self):
        self.gauge(self.rng.permutation(32), np.geomspace(.01,100,32))

    def test_gate_and_both_zero(self):
        self.C[:,0] *= 1e-25
        self.C[:,1] = self.H[:,:,1] = 0
        scale = np.geomspace(1e-4,1e4,32)
        p = fit_safe_fsp(self.H, self.G, self.C)
        z = fit_safe_fsp(self.H * scale, self.G, self.C * scale)
        self.assertFalse(np.any(p.active[:2]))
        self.assertFalse(np.any(p.U[:2]))
        self.assertTrue(np.all(p.active[2:]))
        np.testing.assert_array_equal(p.active,z.active)
        close(p.values,z.values,rtol=1e-11)
        self.assertTrue(np.isfinite(z.values).all())

    def test_woodbury_dense_and_svd(self):
        for C in (self.C, self.C[:8]):
            p, q, z = (fit_safe_fsp(self.H, self.G, C, solver=x)
                       for x in ("cholesky","woodbury","svd"))
            for trial in (q,z):
                close(trial.values,p.values,rtol=0,atol=1e-11)
                close(trial.U,p.U,rtol=0,atol=1e-11)
                close(trial.V,p.V,rtol=0,atol=1e-11)

    def test_covariance_and_interleaved(self):
        p = fit_safe_fsp(self.H.reshape(-1,32),self.G.reshape(-1,12),
                         self.C.T@self.C/len(self.C),covariance=True)
        close(p.U,self.p.U,atol=1e-11)
        close(p.values,self.p.values,rtol=1e-11)

    def test_direction_matches_positive_first_variation(self):
        before = self.W.copy()
        delta = surgical_edit(self.W, self.p, mode="pencil", rank=4, dose=.5)
        minus = surgical_edit(self.W, self.p, mode="pencil", rank=4, dose=.5, direction="suppress")
        self.assertGreater(np.sum((self.H @ delta.T) * self.G),0.)
        np.testing.assert_array_equal(delta,-minus)
        np.testing.assert_array_equal(before,self.W)
        self.assertEqual(np.linalg.matrix_rank(delta),4)

    def test_continuous_kl_including_all_logits(self):
        x = log_softmax(self.C @ self.W.T,axis=-1)
        def cost(delta):
            y = log_softmax(self.C @ (self.W+delta).T,axis=-1)
            return np.mean(np.sum(np.exp(x)*(x-y),axis=-1))
        for goal in (5e-4,1e-3,5e-3):
            delta = surgical_edit(self.W,self.p,mode="pencil",kl_fn=cost,kl_budget=goal)
            self.assertLess(abs(cost(delta)/goal-1),1e-7)
        self.assertAlmostEqual(match_kl(lambda x: x*x,.01,initial=.001),.1)
        self.assertRaises(ValueError,match_kl,lambda x: 0.,.001)

    def test_compression_fixed_rank_and_exact_protection(self):
        C = self.C.T @ self.C/len(self.C)
        for K, r in ((6,0),(8,2),(9,3),(6,6)):
            A,B = fsp_protected_compress(self.W,self.C,self.p,K,r,return_factors=True)
            self.assertEqual(A.shape,(12,K))
            self.assertEqual(B.shape,(K,32))
            self.assertEqual(A.size+B.size,K*(12+32))
            out = fsp_protected_compress(self.W,C,self.p,K,r,covariance=True)
            self.assertEqual(np.linalg.matrix_rank(out),K)
            close(out,A@B,atol=1e-12)
            close((self.W-out) @ C @ self.p.U[:,:r],0,atol=1e-12)
            if not r:
                s = np.linalg.svd(self.C@self.W.T,compute_uv=False)
                close(np.linalg.norm(self.C@(self.W-out).T)**2,s[K:]@s[K:],rtol=1e-12)

    def test_degenerate_task_rank(self):
        H = np.tile(self.H[:1],(10,1,1))
        G = np.tile(self.G[:1],(10,1,1))
        p = fit_safe_fsp(H,G,self.C)
        self.assertEqual(len(p.values),2)
        self.assertLess(max(p.native_residual),1e-11)

    def test_validation_grid(self):
        p = fit_safe_fsp(self.H,self.G,self.C,"auto","auto",
                         validation=lambda p:(1.,1+(p.gamma-.30)**2+(p.beta-.05)**2))
        self.assertEqual((p.gamma,p.beta),(.30,.05))
        self.assertEqual(len(p.selection),12)
        self.assertRaises(ValueError,fit_safe_fsp,self.H,self.G,self.C,"auto","auto")

    def test_exact_harmonic_reversal(self):
        H = np.array([[[2.,1.],[-2.,-1.]]])
        G = np.array([[[1.],[-1.]]])
        u,v = np.eye(2)
        x = audit_perturbation_budget(H,G,np.diag([3.,1.]),u[None],v[None])
        self.assertTrue(x["reversal"])
        self.assertAlmostEqual(x["norm"]["linear"],2.)
        self.assertAlmostEqual(x["matched"]["linear"],2./3.)
        self.assertAlmostEqual(x["cost_ratio"],9.)
        for key in ("norm","matched"):
            y=x[key]
            self.assertAlmostEqual(y["linear"],y["cal"]*y["transfer"]*y["single"]*y["cancel"])

    def test_invalid_inputs(self):
        for kwargs in (dict(beta=0.),dict(tau_min=2.),dict(solver="invalid")):
            with self.assertRaises(ValueError):
                fit_safe_fsp(self.H,self.G,self.C,**kwargs)
        self.assertRaises(ValueError,fit_safe_fsp,self.H,self.G,self.C*0)
        self.assertRaises(ValueError,fit_safe_fsp,self.H,self.G*0,self.C)
        self.assertRaises(ValueError,fit_safe_fsp,self.H,self.G,self.C*np.nan)
        self.assertRaises(ValueError,fit_safe_fsp,self.H,self.G,self.C,covariance=True)
        self.assertRaises(ValueError,surgical_edit,self.W,self.p,mode="pencil")
        self.assertRaises(ValueError,fsp_protected_compress,self.W,self.C,self.p,3,4)


class MockProjection:
    def __init__(self):
        self.hook = None

    def register_forward_hook(self, hook):
        self.hook = hook
        return NS(remove=lambda:setattr(self,"hook",None))


class TestAdapter(unittest.TestCase):
    def test_five_families_and_exception_cleanup(self):
        for family, (root, seq, down) in hf._PATHS.items():
            module = MockProjection()
            layer = NS(mlp=NS(**{down:module}))
            model = NS(config=NS(model_type=family), **{root:NS(**{seq:[layer]})})
            self.assertEqual(hf.projection(model),(module,family=="gpt2"))
            with self.assertRaisesRegex(RuntimeError,"intentional"):
                with hf.capture(model) as cap:
                    module.hook(module,("input",),"output")
                    self.assertEqual(cap,dict(h="input",y="output"))
                    raise RuntimeError("intentional")
            self.assertIsNone(module.hook)

    def test_missing_optional_dependency(self):
        with patch.dict(sys.modules, {"torch":None}):
            self.assertRaises(ImportError,hf._torch)
        self.assertRaises(ValueError,hf.projection,NS(config=NS(model_type="unknown")))


if __name__ == "__main__":
    unittest.main()
