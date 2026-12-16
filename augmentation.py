"""Deterministic transformations for a single 16:9 hand track. No sign reversal."""
import numpy as np
from recognizer import encode

def transform(a,seed):
    rng=np.random.default_rng(seed)
    a=np.asarray(a,dtype='f').copy()
    # Small camera roll and change in framing, fixed throughout one example.
    theta=rng.uniform(-.125,.125)
    cs,sn=np.cos(theta),np.sin(theta)
    zoom=rng.uniform(.84,1.14)
    shift=rng.uniform([-.066,-.06],[.066,.06])
    mask=np.any(a,axis=(2,3))
    xy=(a[...,:2]-.5)*[1,9/16]
    xy=zoom*(xy@np.array([[cs,sn],[-sn,cs]]))
    a[...,:2]=xy/[1,9/16]+.5+shift
    a[...,2]*=zoom
    a+=rng.normal(0,.00095,a.shape).astype('f')
    a[~mask]=0
    # Nonlinear, monotonic time warping mimics variable speed. Preserve gaps.
    u=np.linspace(0,1,len(a))
    warped=u+rng.uniform(-.085,.085)*np.sin(np.pi*u)
    return a[np.rint(warped*(len(a)-1)).astype(int)]

def occlude(a,seed):
    """Perturb two or three distal joints for one short interval."""
    rng=np.random.default_rng(seed)
    a=a.copy()
    valid=np.argwhere(a[:,:,0,:].any(-1))
    if not len(valid):return a
    t,h=valid[rng.integers(len(valid))]
    start=max(0,t-2)
    segment=a[start:start+rng.integers(3,8),h]
    tips=rng.choice([4,8,12,16,20],2,replace=False)
    joints=[*tips,tips[0]-1][:rng.integers(2,4)]
    if rng.random()<.55:
        segment[:,joints]=0
    else:
        scale=np.linalg.norm(segment[:,9]-segment[:,0],axis=-1)
        segment[:,joints]+=scale[:,None,None]*rng.normal(0,.22,(1,len(joints),3))
    return a

def features(a,seed,extra=1):
    original=encode(a)
    if original is None:return []
    result=[original]
    for j in range(extra):
        b=transform(a,seed+1000003*j)
        v=encode(occlude(b,seed+31) if j else b)
        if v is not None:result.append(v)
    return result

