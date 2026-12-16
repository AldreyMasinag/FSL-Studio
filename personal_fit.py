import numpy as np
from recognizer import Model,encode
from variations import personal_features

def build_personal(base,paths,root):
    if not paths:
        base.examples=0;base.variations=0;base.personal_ids=set()
        return base
    x=list(base.x);y=list(base.y)
    with np.load(root/'research'/'camera_train.npz',allow_pickle=False) as data:
        for k in data.files:
            v=encode(data[k])
            if v is not None:x.append(v);y.append(int(k.split('_')[0]))
    count=0;examples=0;ids=set()
    for p in paths:
        a=np.load(p,allow_pickle=False)
        label=int(p.stem.split('_')[1])
        f=personal_features(a,int(p.stem.split('_')[2])%2**32)
        if not f:continue
        if p.with_suffix('.npz').exists():
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as data:
                for key in data.files:
                    v=encode(data[key])
                    if v is not None:f.append(v)
        examples+=1;count+=len(f)-1;ids.add(label)
        x.extend(f);y.extend([label]*len(f))
    candidate=Model(np.stack(x),np.array(y),base.labels)
    candidate.personal_ids=ids;candidate.examples=examples;candidate.variations=count
    return candidate
