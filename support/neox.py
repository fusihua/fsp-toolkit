"""Small GPT-NeoX/Pythia inference engine. CPU, float32, no downloaded code.

Supports the parallel-residual GELU NeoX checkpoints used in this experiment.
Prompts must be ASCII and padding must be on the right. No BOS is inserted.
Indices in layer arguments are zero-based. The output matrix uses HF layout.
"""
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr, softmax


def read_state(path):
    """Read dense Safetensors data, explicitly rejecting pickle and unsupported dtypes."""
    dt = {'F32':'<f4', 'F16':'<f2', 'BF16':'<u2', 'F64':'<f8',
          'BOOL':'?', 'I64':'<i8', 'U8':'u1'}
    size = path.stat().st_size
    w = {}
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        if n <= 1 or n > min(100_000_000, size-8):
            raise ValueError('Invalid safetensors header')
        h = json.loads(f.read(n))
        end = 0
        for name, spec in sorted(((name, rec) for name, rec in h.items()
                                  if name != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0]):
            start, stop = spec['data_offsets']
            shape = tuple(spec['shape'])
            dtype = np.dtype(dt[spec['dtype']])
            if (start != end or stop > size - n - 8 or any(j < 0 for j in shape)
                    or stop - start != math.prod(shape) * dtype.itemsize):
                raise ValueError('Invalid tensor span for '+name)
            a = np.fromfile(f, dtype, count=math.prod(shape)).reshape(shape)
            if spec['dtype'] == 'BF16':
                a = (a.astype('<u4') << 16).view('<f4')
            w[name] = a.astype(np.float32, copy=False)
            end = stop
        if end + 8 + n != size:
            raise ValueError('Trailing data in checkpoint')
    return w


class ByteBPE:
    """NeoX byte-level BPE for ASCII, including added multi-space tokens."""
    pieces = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+", re.ASCII)

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        model = data['model']
        if model['type'] != 'BPE' or data['pre_tokenizer']['type'] != 'ByteLevel':
            raise ValueError('Expected ByteLevel BPE')
        self.vocab = model['vocab']
        self.rank = {tuple(x.split(' ') if isinstance(x,str) else x): j
                     for j, x in enumerate(model['merges'])}
        self.added = {r['content']:r['id'] for r in data['added_tokens']}
        self.split = re.compile('('+'|'.join(re.escape(x) for x in
                                             sorted(self.added, key=len, reverse=True))+')')
        direct = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
        self.byte = {i: chr(i) for i in direct}
        self.byte.update({x:chr(j+256) for j,x in enumerate(sorted(set(range(256))-direct))})
        self.unbyte = {v:k for k,v in self.byte.items()}
        self.raw = {v:bytes(self.unbyte[x] for x in k) for k,v in self.vocab.items()}
        self.raw.update({v:k.encode('utf-8') for k,v in self.added.items()})
        self.cache = {}

    def _encode_piece(self, s):
        if s not in self.cache:
            tokens = [self.byte[i] for i in s.encode('ascii')]
            # Merge a single pair at a time, leftmost first for equal ranks.
            while len(tokens) > 1:
                rank, k = min((self.rank.get(pair, math.inf), i)
                              for i,pair in enumerate(zip(tokens, tokens[1:])))
                if rank == math.inf:
                    break
                tokens[k:k+2] = [tokens[k]+tokens[k+1]]
            self.cache[s] = tuple(self.vocab[t] for t in tokens)
        return self.cache[s]

    def encode(self, text):
        if not text.isascii():
            raise ValueError('Only ASCII prompts supported by this research tokenizer')
        out = []
        for part in self.split.split(text):
            if part in self.added:
                out.append(self.added[part])
            else:
                for s in self.pieces.findall(part):
                    out.extend(self._encode_piece(s))
        return out

    def decode(self, ids):
        return b''.join(self.raw.get(i, b'<unused>') for i in ids).decode('utf-8', 'replace')


class NeoX:
    def __init__(self, path):
        path = Path(path)
        self.cfg = c = json.loads((path/'config.json').read_text(encoding='utf-8'))
        if (c['model_type'] != 'gpt_neox' or c.get('hidden_act','gelu') != 'gelu'
                or not c.get('use_parallel_residual',True) or c.get('rope_scaling')):
            raise ValueError('Unsupported GPT-NeoX configuration')
        self.w = read_state(path/'model.safetensors')
        tok = path/'tokenizer.json'
        self.tok = ByteBPE(tok if tok.is_file() else path.parent/'14m'/'tokenizer.json')
        self.eps = np.float32(c.get('layer_norm_eps', 1.e-5))
        self.layers = c['num_hidden_layers']
        self.heads = c['num_attention_heads']
        self.width = c['hidden_size']
        self.dk = self.width // self.heads
        self.rot = int(self.dk * c.get('rotary_pct', .25))
        if self.rot % 2 or self.width % self.heads:
            raise ValueError('Unsupported head dimensions')
        self.limit = c.get('max_position_embeddings', 2048)
        freq = 1.0 / (c.get('rotary_emb_base', 10000) **
                      (np.arange(0, self.rot, 2, dtype=np.float32) / self.rot))
        phase = np.arange(self.limit, dtype=np.float32)[:,None] * freq[None,:]
        self.cos, self.sin = np.cos(phase), np.sin(phase)
        self.scale = np.float32(1/math.sqrt(self.dk))

    def encode(self, text):
        return self.tok.encode(text)

    def _ln(self, x, name):
        y = x - x.mean(axis=-1, keepdims=True)
        y = y / np.sqrt((y*y).mean(axis=-1, keepdims=True) + self.eps)
        return y * self.w[name+'.weight'] + self.w[name+'.bias']

    def norm(self, x):
        return self._ln(np.asarray(x), 'gpt_neox.final_layer_norm')

    def logits(self, x):
        return self.norm(x) @ self.w['embed_out.weight'].T

    def _affine(self, x, name):
        return x @ self.w[name+'.weight'].T + self.w[name+'.bias']

    def _rotate(self, q, t):
        # NeoX rotates the first and second halves of the rotary prefix.
        c, s = self.cos[:t], self.sin[:t]
        a, b = q[..., :self.rot//2], q[..., self.rot//2:self.rot]
        return np.concatenate((a*c-b*s, a*s+b*c, q[..., self.rot:]), axis=-1)

    def _attention(self, x, key, mask):
        b, t, d = x.shape
        qkv = self._affine(x, key+'query_key_value')
        q, k, v = qkv.reshape(b, t, self.heads, 3, self.dk).transpose(3,0,2,1,4)
        q, k = self._rotate(q,t), self._rotate(k,t)
        att = softmax((q @ k.swapaxes(-1,-2))*self.scale + mask, axis=-1)
        val = (att @ v).transpose(0,2,1,3).reshape(b,t,d)
        return self._affine(val, key+'dense')

    def forward(self, ids, layer=None):
        """Return final residual, selected post-GELU, selected pre-MLP normalized input."""
        ids = np.asarray(ids)
        if ids.ndim != 2 or ids.dtype.kind not in 'iu' or not 0 < ids.shape[1] <= self.limit:
            raise ValueError('ids must be a B x T integer matrix within context length')
        if np.any(ids < 0) or np.any(ids >= self.cfg['vocab_size']):
            raise ValueError('Token ID outside vocabulary')
        if layer is None:
            layer = self.layers - 1
        if not 0 <= layer < self.layers:
            raise IndexError(layer)
        t = ids.shape[1]
        mask = np.triu(np.full((t,t), -np.inf, dtype=np.float32), 1)
        x = self.w['gpt_neox.embed_in.weight'][ids]
        for i in range(self.layers):
            key = f'gpt_neox.layers.{i}.'
            att = self._attention(self._ln(x, key+'input_layernorm'), key+'attention.', mask)
            inp = self._ln(x, key+'post_attention_layernorm')
            z = self._affine(inp, key+'mlp.dense_h_to_4h')
            act = z * ndtr(z)
            if i == layer:
                selected_act, selected_inp = act, inp
            x = self._affine(act, key+'mlp.dense_4h_to_h') + att + x
        return x, selected_act, selected_inp


def _reference(model, ids):
    """Independent float64 check: one position/head at a time, complex RoPE, erf."""
    from scipy.special import erf
    import cmath
    c = model.cfg
    x = model.w['gpt_neox.embed_in.weight'][ids].astype(float)
    d = c['hidden_size']//c['num_attention_heads']
    r = int(d*c.get('rotary_pct', .25))//2
    for j in range(c['num_hidden_layers']):
        base = f'gpt_neox.layers.{j}.'
        w = {k[len(base):]:v.astype(float) for k,v in model.w.items() if k.startswith(base)}
        def ln(row, name):
            v = (row-row.mean()) / math.sqrt(row.var()+c.get('layer_norm_eps',1e-5))
            return w[name+'.weight']*v + w[name+'.bias']
        def affine(row, name):
            return w[name+'.weight'].dot(row)+w[name+'.bias']
        qkv = [affine(ln(row,'input_layernorm'),'attention.query_key_value')
               .reshape(-1,3,d) for row in x]
        for i, matrix in enumerate(qkv):
            for h in range(len(matrix)):
                for qk in matrix[h,:2]:
                    for k in range(r):
                        angle = i / c.get('rotary_emb_base',10000)**(k/r)
                        z = complex(qk[k],qk[k+r])*cmath.exp(1j*angle)
                        qk[k],qk[k+r] = z.real,z.imag
        rows = []
        for i,row in enumerate(x):
            heads = []
            for h in range(c['num_attention_heads']):
                scores = np.array([qkv[i][h,0].dot(z[h,1]) / math.sqrt(d) for z in qkv[:i+1]])
                coef = np.exp(scores - max(scores))
                heads.append(sum(a*z[h,2] for a,z in zip(coef, qkv[:i+1]))/coef.sum())
            att = affine(np.concatenate(heads),'attention.dense')
            z = affine(ln(row,'post_attention_layernorm'),'mlp.dense_h_to_4h')
            proj = affine(0.5*z*(1+erf(z/math.sqrt(2))),'mlp.dense_4h_to_h')
            rows.append(row + att + proj)
        x = np.array(rows)
    y = x[-1]
    y = (y-y.mean())/math.sqrt(y.var()+c.get('layer_norm_eps',1e-5))
    y = y*model.w['gpt_neox.final_layer_norm.weight']+model.w['gpt_neox.final_layer_norm.bias']
    return np.einsum('ij,j->i',model.w['embed_out.weight'], y, dtype=np.float64)


def smoke(path):
    model = NeoX(path)
    for s in ["Hello, world!", " I'm afraid.\nRoom  17\t", "  ", "<|endoftext|>",
              "Paris is the capital of France.", "1 + 2 = 3", "The quick brown fox"]:
        assert model.tok.decode(model.encode(s)) == s
    assert model.encode(' the') == [model.tok.vocab[chr(288)+'the']]
    assert model.encode('<|endoftext|>') == [0]
    assert model.encode('  ') == [50276]
    for s in ['The capital of France is', 'The United States of', 'One, two, three,']:
        ids = model.encode(s)
        res, a, u = model.forward([ids])
        assert res.dtype == a.dtype == u.dtype == np.float32
        assert res.shape == u.shape == (1,len(ids),model.width)
        assert a.shape == (1,len(ids),model.cfg['intermediate_size'])
        logits = model.logits(res[0,-1])
        assert np.isfinite(logits).all()
        top = np.argsort(-logits)[:5]
        print(s, ids, [(ascii(model.tok.decode([i])), round(float(logits[i]),4)) for i in top])
        padded = model.forward([ids+[1,1],ids+[27,9]], layer=0)[0][:,:len(ids)]
        e = np.max(abs(padded-res))
        print('max causal prefix error', e)
        np.testing.assert_allclose(padded, np.repeat(res,2,axis=0), atol=3e-4, rtol=2e-5)
    reference = _reference(model, ids)
    print('max logit error vs float64 check', np.max(abs(logits-reference)))
    np.testing.assert_allclose(logits, reference, atol=1e-3, rtol=1.e-4)
    print('PASS', path)


if __name__ == '__main__':
    for p in sys.argv[1:] or [Path(__file__).resolve().parents[1]/'models'/'14m']:
        smoke(p)
