"""Numerical and adapter regression tests without a torch dependency."""
import unittest, contextlib, os, sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
from numpy.testing import assert_allclose as close
if os.environ.get("FSP_INSTALLED") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fsp_toolkit as f
from fsp_toolkit import hf_adapter as hf

class Standardized(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(513)
        self.X=r.normal(size=(60,18))
        self.W=r.normal(size=(11,18))
        self.C=self.X.T@self.X/60
        self.F=r.normal(size=(5,18))*np.geomspace(.1,10,18)
        self.S=self.F.T@self.F
        self.p=r.permutation(18)
        self.s=np.geomspace(1,30,18)
        self.a=f.standardized_weight(self.X,self.S)

    def test_weight_equation(self):
        c=self.C.diagonal();t=self.S.diagonal()
        close(self.a,.5*(c/(c+t)).sum()/(t/(c+t)).sum(),rtol=2e-15)
    def test_factor(self):
        close(f.standardized_weight(self.X, task_factor=self.F),self.a,rtol=2e-15)
    def test_covariance(self):
        close(f.standardized_weight(self.C, self.S, covariance=True),self.a,rtol=2e-15)
    def test_zero_task(self):
        self.assertEqual(f.standardized_weight(self.X,0*self.S),0.)
    def test_both_dead(self):
        self.assertEqual(f.standardized_weight(0*self.X,0*self.S),0.)
    def test_inactive(self):
        close(f.standardized_weight(np.pad(self.X,((0,0),(0,1))),np.pad(self.S,((0,1),(0,1)))),self.a)
    def test_raw_trace_drift(self):
        x,y=self.X,self.F
        raw=lambda a,b:(a*a).sum()/len(a)/(b*b).sum()
        self.assertGreater(abs(raw(x*self.s,y*self.s)/raw(x,y)-1),.1)
    def test_thirty(self):
        close(f.standardized_weight(self.X*self.s,task_factor=self.F*self.s),self.a,rtol=3e-15)
    def test_permute(self):
        close(f.standardized_weight(self.X[:,self.p],task_factor=self.F[:,self.p]),self.a,rtol=3e-15)
    def test_covariance_congruence(self):
        d=self.s;p=self.p
        g=lambda m:m[np.ix_(p,p)]*d*d[:,None]
        close(f.standardized_weight(g(self.C),g(self.S),covariance=True),self.a,rtol=3e-15)
    def test_projector(self):
        w=self.W
        M=self.C+self.a*self.S
        U=np.linalg.eigh(w@M@w.T)[1][:,-4:]
        L,R=f.weighted_factors(w,self.C,4,task_factor=self.F,mu=.5)
        close(L@R,U@U.T@w,atol=1e-12)
    def test_raw_replay(self):
        w=self.W
        y=f.fsp_protected_compress(w,self.C,covariance=True,mode='weighted',S=self.S,
                                  target_rank=4,scale='raw',mu=self.a)
        z=f.fsp_protected_compress(w,self.X,mode='weighted',task_factor=self.F,target_rank=4,mu=.5)
        close(y,z,atol=1e-12)
    def test_gauge(self):
        def run(w,h,x):
            return f.fsp_protected_compress(w,x,mode="weighted",task_factor=h,
                                           target_rank=4,mu=.5,scale='standardized')
        q=f.verify_gauge_invariance(run,self.W,self.F,self.X)
        self.assertTrue(q['passed'])
        self.assertLess(q['max_output_error'],1e-11)
    def test_weight_rejects_bad_inputs(self):
        for kw in [dict(),dict(S=self.S,task_factor=self.F),dict(task_factor=self.F.T),
                   dict(S=self.S,mu=-1),dict(S=self.S,mu=np.nan),dict(S=-self.S)]:
            with self.assertRaises(ValueError):f.standardized_weight(self.X,**kw)
    def test_bad_scale(self):
        with self.assertRaises(ValueError):f.weighted_factors(self.W,self.C,2,S=self.S,scale="trace")

class Adapter(unittest.TestCase):
    def test_linear(self):
        a=np.arange(12.).reshape(6,2);b=np.arange(18.).reshape(2,9)
        z,m=hf.factorized_linear_weights(a,b)
        close(z["1.weight"]@z["0.weight"],a@b)
        self.assertEqual((m['original_parameters'],m['macs']),(54,30))
        self.assertAlmostEqual(m['savings_fraction'],1-30/54)
        z["1.weight"][:]=0
        self.assertNotEqual(a.sum(),0)
    def test_transposed(self):
        a=np.eye(5,2);b=np.ones((2,6))
        z,m=hf.factorized_linear_weights(a,b,transposed=True)
        close(z['0.weight']@z['1.weight'],(a@b).T)
    def test_invalid_factors(self):
        with self.assertRaises(ValueError):hf.factorized_linear_weights(np.ones((3,2)),np.eye(4))
    def test_capture_left_right_and_holes(self):
        class T(np.ndarray):
            device='cpu'
            def bool(self):return self.astype(bool)
            def any(self,dim=0,**kw):return np.asarray(self).any(axis=dim)
            def amax(self,dim):return np.asarray(self).max(axis=dim)
        torch=NS(arange=lambda n,device:np.arange(n).view(T),no_grad=contextlib.nullcontext)
        mask=np.array([[1,1,0],[0,1,1],[1,0,1]]).view(T)
        x=np.arange(9).reshape(3,3).view(T)
        cap={}
        def forward(model,x,mask):cap['h']=np.stack([x,2*x],axis=-1)
        with patch.object(hf,'_torch',return_value=torch),patch.object(hf,'_forward',forward), \
             patch.object(hf,'capture',return_value=contextlib.nullcontext(cap)),patch.object(hf,'_numpy',np.array):
            batch=dict(input_ids=x,attention_mask=mask)
            keys=hf.last_token_keys(NS(training=False),[batch,batch])
            close(keys,[[1,5,8]*2,[2,10,16]*2])
            with self.assertRaises(ValueError):hf.last_token_keys(NS(),[])
            with self.assertRaises(ValueError):hf.last_token_keys(NS(),[dict(input_ids=x,attention_mask=0*mask)])
def route(key):
    def test(self):
        block=NS(mlp=NS(down_proj=object()))
        m=NS(config=NS(model_type=key),model=NS(layers=[block]))
        self.assertEqual(hf.projection(m),(block.mlp.down_proj,False))
    return test
for k in ('qwen3','gemma','gemma2','phi3','olmo2','internlm2'):
    setattr(Adapter,'test_'+k,route(k))
if __name__=='__main__':unittest.main()

