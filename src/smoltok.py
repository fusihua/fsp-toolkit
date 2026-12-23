from pathlib import Path
import sys,os,re,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'support'))
from neox import ByteBPE
class SmolTokenizer(ByteBPE):
    """Unnormalized ASCII byte-BPE. Digits split before the byte-level regex."""
    def __init__(self,path=None):
        modelroot=Path(os.environ.get('MODEL_ROOT',ROOT.parent/'models'))
        data=json.loads(Path(path or modelroot/'smollm2-135m/tokenizer.json').read_bytes())
        assert data['normalizer'] is None and data['pre_tokenizer']['pretokenizers'][0]['individual_digits']
        model=data['model']
        self.vocab=model['vocab']
        self.rank={tuple(x.split(' ') if isinstance(x,str) else x):j for j,x in enumerate(model['merges'])}
        self.added={r['content']:r['id'] for r in data['added_tokens']}
        self.split=re.compile('('+'|'.join(re.escape(x) for x in sorted(self.added,key=len,reverse=True))+')')
        direct=set(range(33,127))|set(range(161,173))|set(range(174,256))
        self.byte={i:chr(i) for i in direct}
        self.byte.update({x:chr(j+256) for j,x in enumerate(sorted(set(range(256))-direct))})
        self.unbyte={v:k for k,v in self.byte.items()}
        self.raw={v:bytes(self.unbyte[x] for x in k) for k,v in self.vocab.items()}
        self.raw.update({v:k.encode('utf8') for k,v in self.added.items()})
        self.cache={}
    def encode(self,text):
        if not text.isascii():raise ValueError('Frozen prompts must be ASCII')
        out=[]
        for part in self.split.split(text):
            if part in self.added:out.append(self.added[part])
            else:
                for segment in re.split('([0-9])',part):
                    for s in self.pieces.findall(segment):out.extend(self._encode_piece(s))
        return out
