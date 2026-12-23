"""NumPy CPU evaluator for native SmolLM2-135M. Full shared down-projection writes.

All callers supply zero-based block indices. Unmasked right padding is causal
and does not affect the valid prefix. There is no implicit token insertion.
"""
import json,os,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'support'))
from neox import read_state

def rms(x,gamma,eps=1.e-5):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*gamma

def vrms(x,grad,gamma,eps=1.e-5):
    s=np.mean(x*x,axis=-1,keepdims=True)+eps
    g=grad*gamma
    return (g-x*(np.mean(g*x,axis=-1,keepdims=True)/s))/np.sqrt(s)

def active_weights():
    return Path(os.environ.get('MODEL_ROOT',ROOT.parent/'models'))/'smollm2-135m'

def linear(x,w):
    return (x.reshape(-1,x.shape[-1])@w.T).reshape(x.shape[:-1]+(len(w),))

def rotate(x,c,s):
    a,b=np.split(x,2,-1)
    return np.concatenate([a*c-b*s,a*s+b*c],axis=-1)

def softmax_(x):
    x-=np.max(x,-1,keepdims=True)
    np.exp(x,out=x)
    x/=np.sum(x,-1,keepdims=True)
    return x

class LlamaSwiGLUEngine:
    def __init__(self,dtype=np.float32,folder=None):
        path=active_weights() if folder is None else Path(folder)
        self.cfg=cfg=json.loads((path/'config.json').read_bytes())
        assert [cfg[q] for q in ('model_type','hidden_size','intermediate_size','num_hidden_layers',
            'num_attention_heads','num_key_value_heads','tie_word_embeddings','hidden_act','rope_theta',
            'rms_norm_eps','rope_interleaved')]==['llama',576,1536,30,9,3,True,'silu',100000,1e-5,False]
        self.name='smol';self.dtype=np.dtype(dtype)
        assert self.dtype in (np.dtype('float32'),np.dtype('float64'))
        self.d=576;self.m=1536;self.eps=cfg['rms_norm_eps'];self.L=30;self.theta=cfg['rope_theta']
        self.head=64;self.scale=1/8
        self.freq=self.theta**(-np.arange(32,dtype=float)/32)
        raw=read_state(path/'model.safetensors')
        def take(k):return raw.pop(k+'.weight').astype(self.dtype,copy=False)
        self.E=self.D=take('model.embed_tokens')
        assert self.E.shape==(49152,576)
        self.finish=(take('model.norm'),np.zeros(self.d,self.dtype))
        self.blocks=[]
        for j in range(30):
            def get(key):return take(f'model.layers.{j}.'+key)
            qkv=np.concatenate([get('self_attn.'+u+'_proj') for u in 'qkv'])
            gateup=np.concatenate([get('mlp.'+u+'_proj') for u in ('gate','up')])
            down=get('mlp.down_proj')
            assert qkv.shape==(960,576) and gateup.shape==(3072,576) and down.shape==(576,1536)
            self.blocks.append((get('input_layernorm'),qkv,get('self_attn.o_proj'),
                                get('post_attention_layernorm'),gateup,down))
        assert not raw
    def W(self,j):return self.blocks[j][-1]
    def coords(self,t,dtype=None):
        phase=np.arange(t)[:,None]*self.freq
        typ=dtype or self.dtype
        return np.cos(phase).astype(typ)[:,None,:],np.sin(phase).astype(typ)[:,None,:]
    def attention(self,x,j,c,s,mask):
        b,t=x.shape[:2]
        g,w,o=self.blocks[j][:3]
        z=linear(rms(x,g,self.eps),w).reshape(b,t,15,64)
        qk=rotate(z[:,:,:12],c,s)
        q=qk[:,:,:9].transpose(0,2,1,3).reshape(b,3,3*t,64)
        k=qk[:,:,9:].transpose(0,2,3,1)
        v=z[:,:,12:].transpose(0,2,1,3)
        a=(q@k).reshape(b,9,t,t)
        a*=self.scale
        a+=mask
        out=(softmax_(a).reshape(b,3,3*t,t)@v).reshape(b,9,t,64).transpose(0,2,1,3)
        return linear(out.reshape(b,t,self.d),o)
    def forward(self,ids,start=0,stop=30,x=None,weights=None,capture=()):
        if x is None:
            assert start==0
            x=self.E[ids]
        assert x.ndim==3 and x.shape[-1]==self.d and 0<=start<=stop<=30
        t=x.shape[1];c,s=self.coords(t,x.dtype)
        mask=np.triu(np.full((t,t),-np.inf,x.dtype),1)
        weights={} if weights is None else weights
        rec={}
        for j in range(start,stop):
            old=x
            x=x+self.attention(x,j,c,s,mask)
            g,w,down=self.blocks[j][3:]
            gate,up=np.split(linear(rms(x,g,self.eps),w),2,axis=-1)
            h=(gate*expit(gate))*up
            x=x+linear(h,weights.get(j,down))
            if j in capture:rec[j]=(old,h,x)
        return x,rec
    def logits(self,x):
        return linear(rms(x,self.finish[0],self.eps),self.D)

def last_grad(net,ids,lens,rec,read,start=0,stop=30):
    """Last valid position sensitivities with fixed earlier tokens.

    The returned map supports local interventions or proposal fitting.
    It does not estimate covariance with changes at earlier positions.
    """
    lens=np.asarray(lens);b=len(lens);end=(np.arange(b),lens-1)
    x=rec[stop-1][2]
    t=x.shape[1]
    assert np.all((lens>0)&(lens<=t)) and read.shape==(b,net.d)
    c,s=net.coords(t,x.dtype)
    pad=np.arange(t)[None,:]>=lens[:,None]
    grad=vrms(x[end],read,net.finish[0],net.eps)
    result={}
    for j in range(stop-1,start-1,-1):
        result[j]=grad
        if j==start:break
        before,hidden,after=rec[j]
        n1,qkv,Wo,n2,gu,down=net.blocks[j]
        base=before[end]
        z=linear(rms(before,n1,net.eps),qkv).reshape(b,t,15,64)
        qk=rotate(z[:,:,:12],c,s)
        q=qk[end][:,:9].reshape(b,3,3,64)
        k=qk[:,:,9:].transpose(0,2,1,3)
        v=z[:,:,12:].transpose(0,2,1,3)
        logits=(q@k.swapaxes(-1,-2))*net.scale
        a=softmax_(np.where(pad[:,None,None,:],-np.inf,logits))
        post=base+linear((a@v).reshape(b,576),Wo)
        gate,up=np.split(linear(rms(post,n2,net.eps),gu),2,axis=-1)
        f=expit(gate)
        dh=grad@down
        dgu=np.concatenate((dh*up*f*(1+gate*(1-f)),dh*gate*f),axis=-1)
        dpost=grad+vrms(post,dgu@gu,n2,net.eps)
        dy=(dpost@Wo).reshape(b,3,3,64)
        da=dy@v.swapaxes(-1,-2)
        ds=a*(da-(da*a).sum(axis=-1,keepdims=True))*net.scale
        dq=(ds@k).reshape(b,9,64)
        indices=(np.arange(b),lens-1)
        da_end=ds.transpose(0,3,1,2)[indices]
        a_end=a.transpose(0,3,1,2)[indices]
        dk=(da_end[...,None]*q).sum(axis=2)
        dv=(a_end[...,None]*dy).sum(axis=2)
        dqk=rotate(np.concatenate([dq,dk],axis=1),c[lens-1],-s[lens-1])
        dz=np.concatenate([dqk,dv],axis=1).reshape(b,960)
        grad=dpost+vrms(base,dz@qkv,n1,net.eps)
    return result

