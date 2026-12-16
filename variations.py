"""Clip-consistent camera changes. Only derived landmarks are persisted."""
import numpy as np
import cv2
from lighting import Lighting
from recognizer import encode
from tracker import Tracker
from augmentation import transform,occlude

MODES=('dim','bright','far','crop')
def alter(image,mode,rng,trial=False):
    if mode=='dim':
        x=cv2.convertScaleAbs(image,alpha=.31 if trial else .38,beta=3)
        noise=rng.normal(0,3,x.shape[:2]).astype('int16')
        return np.clip(x.astype('int16')+noise[:,:,None],0,255).astype('uint8')
    if mode=='bright':
        return cv2.convertScaleAbs(image,alpha=1.35 if trial else 1.23,beta=14)
    h,w=image.shape[:2]
    zoom=(.70 if trial else .76) if mode=='far' else (1.20 if trial else 1.15)
    m=cv2.getRotationMatrix2D((w/2,h/2),0,zoom)
    m[:,2]+=np.array([w*(.045 if trial else -.04),h*.015])
    return cv2.warpAffine(image,m,(w,h),borderMode=cv2.BORDER_REPLICATE)
def extract(frames,tracker,mode,seed,trial=False):
    light=Lighting();rng=np.random.default_rng(seed)
    tracker.read(np.zeros_like(frames[0]))
    out=[]
    for frame in frames:
        x=alter(frame,mode,rng,trial)
        x,_,_=light.process(x,'auto',None)
        out.append(tracker.read(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)))
    return np.stack(out)
def from_memory(frames,seed):
    tracker=Tracker()
    try:
        rows={}
        for j,mode in enumerate(MODES):
            a=extract(frames,tracker,mode,seed+j)
            if encode(a) is not None:rows[mode]=a
        return rows
    finally:tracker.close()

def personal_features(a,seed):
    out=[]
    for row in (a,transform(a,seed),occlude(transform(a,seed+1000003),seed+31)):
        v=encode(row)
        if v is not None:out.append(v)
    for zoom,dx,dy in [(.70,-.065,.03),(.82,.08,-.04),(1.12,-.04,.025),(1.22,.03,-.02)]:
        b=a.copy();valid=b.any((2,3))
        b[...,:2]=(b[...,:2]-.5)*zoom+[.5+dx,.5+dy]
        b[...,2]*=zoom
        b[~valid]=0
        # Drop a hand if most of its palm is outside the camera.
        inside=((b[:,:,[0,5,9,13,17],:2]>=0)&(b[:,:,[0,5,9,13,17],:2]<=1)).all(-1)
        b[inside.sum(-1)<3]=0
        v=encode(b)
        if v is not None:out.append(v)
    return out
