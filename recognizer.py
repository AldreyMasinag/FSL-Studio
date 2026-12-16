"""Landmark-only, time-normalized kernel classifier. No deserialization of executable model objects."""
import numpy as np
from pathlib import Path

def encode(frames,sequence=False):
    a=np.array(frames,dtype='f').copy()
    if a.ndim!=4 or a.shape[1:]!=(2,21,3) or not np.isfinite(a).all():return None
    # Coordinates are normalized by frame width and height. Use a 16:9 crop throughout.
    mask=a[:,:,0].any(-1)
    a[~mask]=0
    # Repair explicitly missing joints in wrist space only on short, bounded
    # intervals. Never fill an absent hand or bridge a large wrist jump.
    missing=mask[:,:,None]&~a.any(-1)
    for h,j in np.argwhere(missing.any(0)):
        ids=np.flatnonzero(missing[:,h,j])
        for run in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
            l,r=run[0]-1,run[-1]+1
            if l>=0 and r<len(a) and len(run)<=7 and mask[l:r+1,h].all() and np.max(np.linalg.norm(np.diff(a[l:r+1,h,0,:2],axis=0),axis=-1))<.12:
                w=((run-l)/(r-l))[:,None]
                a[run,h,j]=a[run,h,0]+(1-w)*(a[l,h,j]-a[l,h,0])+w*(a[r,h,j]-a[r,h,0])
            else:
                a[run,h,j]=a[run,h,j-1]
    a[:,:,:,1]*=9/16
    visible=mask.any(1)
    idx=np.where(visible)[0]
    if len(idx)<3:return None
    # Drop the quiet edges, keeping the upper part of the movement if hands start at rest.
    top=np.where(mask,a[:,:,:,1].mean(-1),1).min(-1)
    active=idx[top[idx]<min(.47,top[idx].min()+.22)]
    if len(active)>=3:idx=active
    a=a[idx];mask=mask[idx]
    two=mask.all(1)
    flip=np.median(a[~two,0,0,0])>.5 if (~two).sum()>=3 else False
    if flip:a[:,:,:,0]=np.where(mask[:,:,None],1-a[:,:,:,0],0)
    swap=two & (a[:,0,0,0]>a[:,1,0,0])
    a[swap]=a[swap,::-1]
    rel=a-a[:,:,:1]
    scale=np.maximum(np.linalg.norm(rel[:,:,[5,9,13,17],:2],axis=-1).mean(-1),.013)
    norm=rel/scale[:,:,None,None]
    # Auxiliary in-plane alignment preserves orientation in the main branch.
    axis=norm[:,:,9,:2]
    length=np.linalg.norm(axis,axis=-1,keepdims=True)
    ux,uy=np.moveaxis(axis/np.maximum(length,.001),-1,0)
    x,y=np.moveaxis(norm[:,:,[4,8,12,16,20],:2],-1,0)
    aligned=np.stack((-uy[...,None]*x+ux[...,None]*y,-ux[...,None]*x-uy[...,None]*y),-1)
    aligned[length[...,0]<.38]=0
    # Compare hand shape, wrist trajectory and relative separation of the hands.
    norm[:,:,:,2]*=.32
    fingers=norm[:,:,[4,8,12,16,20]]-norm[:,:,[2,5,9,13,17]]
    # Fingertip gaps in palm units, with an explicit thumb proximity feature.
    tips=norm[:,:,[4,8,12,16,20],:2]
    gap=np.linalg.norm(tips[:,:,1:]-tips[:,:,:1],axis=-1)
    contact=np.exp(-2.8*gap**2)*mask[...,None]
    spread=np.linalg.norm(np.diff(tips[:,:,1:],axis=2),axis=-1)
    detail=np.concatenate((gap*.6,contact*2,spread),axis=-1).reshape(len(idx),-1)
    pos=a[:,:,:,:2].mean(2)
    base=np.median(pos[:,0],axis=0)
    unit=max(.025,np.median(scale[:,0]))
    motion=np.clip((pos-base)/unit,-4,4)*mask[:,:,None]
    absolute=(pos-[.5,.29])*mask[:,:,None]
    values=np.concatenate([detail,aligned.reshape(len(idx),-1)*.65,norm.reshape(len(idx),-1),fingers.reshape(len(idx),-1)*1.9,
        motion.reshape(len(idx),-1)*1.05,absolute.reshape(len(idx),-1)*14,two[:,None]*3],axis=1)
    times=np.linspace(idx[0],idx[-1],16)
    seq=np.stack([np.interp(times,idx,col) for col in values.T]).T
    if sequence:return seq.astype('f')
    out=np.concatenate([seq.reshape(8,2,-1).mean(1).ravel()*.5,seq.mean(0)*2,seq.std(0),np.mean(two,keepdims=True)*6])
    return out.astype('f')

def dist(a,b):
    return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*(a@b.T),0)

class Model:
    def __init__(self,x,y,labels):
        self.x=x.astype('f');self.y=y.astype(int);self.labels=np.array(labels)
        d=dist(self.x,self.x)
        self.gamma=2.6/max(1,float(np.median(d)))
        k=np.exp(-self.gamma*d)
        self.w=np.linalg.solve(k+np.eye(len(x),dtype='f')*.12,(y[:,None]==self.labels).astype('f'))
    def predict(self,features):
        d=dist(features,self.x)
        k=np.exp(-self.gamma*d)
        score=k@self.w
        # The rejection slot has no examples when all source labels are enabled.
        nearest=np.stack([np.max(k[:,self.y==i],axis=1,initial=0.) for i in self.labels],axis=1)
        return .75*score+.25*nearest
    def save(self,p):
        np.savez_compressed(p,x=self.x,y=self.y,labels=self.labels,w=self.w,gamma=self.gamma)
    @classmethod
    def load(cls,p):
        o=cls.__new__(cls)
        with np.load(p,allow_pickle=False) as f:
            for k in f.files:setattr(o,k,f[k])
        return o

def rank(model,frames):
    x=encode(frames)
    if x is None:return dict(accepted=False,reason='Keep your hands visible for longer.',choices=[])
    scores=model.predict(x[None])[0]
    valid=np.where(model.labels>=0)[0]
    top=valid[scores[valid].argsort()[::-1][:3]]
    reject=float(scores[model.labels<0].max(initial=0))
    best=float(scores[top[0]])
    margin=best-max(reject,float(scores[top[1]]))
    ok=best>=.35 and margin>=.10
    return dict(accepted=ok,reason='' if ok else 'No clear match. Try again or label this example.',
        choices=[dict(id=int(model.labels[i]),score=round(float(scores[i]),3)) for i in top])

