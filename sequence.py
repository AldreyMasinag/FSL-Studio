"""Portable GRU inference using numeric arrays only. CPU training uses experiment.py."""
import math
import numpy as np
from recognizer import encode

class Sequence:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as a:
            self.w=dict(a)
        self.labels=self.w['labels']
        self.threshold=float(self.w['threshold']);self.margin=float(self.w['margin'])
    def predict(self,x):
        w=self.w
        x=x@w['input.0.weight'].T+w['input.0.bias']
        x=(x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
        x=x*w['input.1.weight']+w['input.1.bias']
        x=x*.5*(1+np.fromiter(map(math.erf,(x/np.sqrt(2.)).flat),dtype='f').reshape(x.shape))
        def branch(suffix,rows):
            inp=rows@w['seq.weight_ih_l0'+suffix].T+w['seq.bias_ih_l0'+suffix]
            mat=w['seq.weight_hh_l0'+suffix].T;bias=w['seq.bias_hh_l0'+suffix]
            h=np.zeros(mat.shape[0],'f');hidden=[];n=len(h)
            for a in inp:
                b=h@mat+bias
                gates=1/(1+np.exp(-a[:2*n]-b[:2*n]))
                candidate=np.tanh(a[2*n:]+gates[:n]*b[2*n:])
                h=candidate+gates[n:]*(h-candidate)
                hidden.append(h)
            return np.stack(hidden)
        states=np.concatenate((branch('',x),branch('_reverse',x[::-1])[::-1]),1)
        logits=np.r_[states.mean(0),states.max(0)]@w['out.1.weight'].T+w['out.1.bias']
        p=np.exp(logits-logits.max())
        return p/p.sum()
    def classify(self,frames):
        x=encode(frames,True)
        if x is None:return dict(accepted=False,reason='Keep your hands visible for longer.',choices=[])
        scores=self.predict(x)
        valid=np.where(self.labels>=0)[0]
        top=valid[scores[valid].argsort()[::-1][:3]]
        best=scores[top[0]]
        ok=bool(best>=self.threshold and best-max(scores[-1],scores[top[1]])>=self.margin)
        return dict(accepted=ok,reason='' if ok else 'No clear match. Try again or label this example.',
            choices=[dict(id=int(self.labels[i]),score=round(float(scores[i]),3)) for i in top])

