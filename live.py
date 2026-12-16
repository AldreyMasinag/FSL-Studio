"""Preview and recording use the same detector and 16:9 coordinate system."""
import time
import cv2
import numpy as np
from tracker import Tracker
from lighting import Lighting

class Live:
    def __init__(self):
        self.main=Tracker()
        self.rescue=Tracker(crop=True)
        self.clear()
    def clear(self):
        self.roi=None
        self.misses=0
        self.tick=0
        self.light=Lighting()
        self.pair=None
        self.pair_tick=-100
        self.solo=0
    def close(self):
        self.main.close()
        self.rescue.close()
    @staticmethod
    def distinct(first,second):
        # Compare palms in frame-width units. Close wrists can still belong
        # to two different hands, especially in the stop gesture.
        palms=np.stack([first,second])[:,[0,5,9,13,17],:2]*[1,9/16]
        scale=np.linalg.norm(palms[:,1:]-palms[:,:1],axis=2).mean(1)
        if scale.min()<.009 or scale.max()>4*scale.min():return False
        dist=np.linalg.norm(palms[0]-palms[1],axis=1)
        # A blurred hand may produce two nearly parallel copies at different scales.
        axes=palms[:,2]-palms[:,0]
        parallel=np.dot(*axes)>.91*np.prod(np.linalg.norm(axes,axis=1))
        if parallel and dist[0]<.62*scale.mean():return False
        center=np.linalg.norm(palms[0].mean(0)-palms[1].mean(0))
        return center>max(.012,.48*scale.mean()) and dist.mean()>.62*scale.mean()

    def search(self,rgb,cx,cy,scale):
        h,w=rgb.shape[:2]
        left=int(np.clip(cx-scale/2,0,1-scale)*w)
        top=int(np.clip(cy-scale/2,0,1-scale)*h)
        cw,ch=int(w*scale),int(h*scale)
        crop=rgb[top:top+ch,left:left+cw]
        crop=cv2.resize(crop,(640,360))
        if self.boost_crop:
            y=cv2.cvtColor(crop,cv2.COLOR_RGB2YCrCb)
            y[:,:,0]=self.light.clahe.apply(y[:,:,0])
            crop=cv2.cvtColor(y,cv2.COLOR_YCrCb2RGB)
        b=self.rescue.read(crop)
        used=np.any(b,axis=(1,2))
        b[used]*=[cw/w,ch/h,cw/w]
        b[used]+=[left/w,top/h,0]
        return b[used]

    def read(self,bgr,mode='auto'):
        h,w=bgr.shape[:2]
        self.tick+=1
        bgr,dark,enhanced=self.light.process(bgr,mode,self.roi if self.misses<4 else None)
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        a=self.main.read(rgb)
        self.boost_crop=mode=='auto' and not enhanced and self.light.level<145 and (self.solo>=1 or self.misses>=1)
        recovered=False
        if not a[0].any() and a[1].any():a=a[::-1].copy()
        if a[1].any() and not self.distinct(*a):
            if np.linalg.norm(a[1,9,:2]-a[1,0,:2])>np.linalg.norm(a[0,9,:2]-a[0,0,:2]):
                a[0]=a[1]
            a[1]=0
        recent=self.tick-self.pair_tick<=12
        self.solo=self.solo+1 if a[0].any() and not a[1].any() else 0
        if not a.any():
            self.misses+=1
            region=self.roi if self.roi and self.misses<=4 else (
                (.5,.5,.68),(.31,.52,.62),(.69,.52,.62))[self.tick%3]
            for hand in self.search(rgb,*region):
                if not a[0].any():a[0]=hand;recovered=True
                elif self.distinct(a[0],hand):a[1]=hand;break
        elif not a[1].any() and (recent or self.solo<=4 or self.solo%2==0):
            palm=a[0,[0,5,9,13,17],:2].mean(0)
            # Alternate a focused retry with a wider scan. The second hand
            # may have never been visible or may have moved past the first.
            if recent and self.tick%3:
                centers=self.pair[:,[0,5,9,13,17],:2].mean(1)
                old=self.pair[np.linalg.norm((centers-palm)*[1,9/16],axis=1).argmax(),:,:2]
                cx,cy=old.mean(0)
                region=(cx,cy,float(np.clip(np.ptp(old,axis=0).max()*2.35,.43,.76)))
            elif self.tick%3==0:
                region=(palm[0],palm[1],.62)
            else:
                region=(.67 if palm[0]<.5 else .33,
                        .52 if self.tick%3==1 else palm[1],.66)
            for hand in self.search(rgb,*region):
                if self.distinct(a[0],hand):
                    a[1]=hand;recovered=True;break
        if a[1].any():
            self.pair=a.copy();self.pair_tick=self.tick
        hands=a[np.any(a,axis=(1,2))]
        n=len(hands)
        if n:
            self.misses=0
            pts=hands[:,:,:2].reshape(-1,2)
            center=(pts.min(0)+pts.max(0))/2
            self.roi=(*center,float(np.clip(1.95*np.ptp(pts,axis=0).max(),.42,.94)))
            edge=pts.min()<.025 or pts.max()>.975
            small=np.max(np.ptp(hands[:,:,:2],axis=1))<.14
        if not n:hint='Add light in front of you' if dark else 'Raise an open hand near the center'
        elif n==1 and recent:hint='1 hand · Keep both wrists in view'
        elif edge:hint='Move your hands away from the edge'
        elif small:hint='Move closer or use zoom'
        elif dark:hint='Dim room · add light if fingers blur'
        else:hint='2 hands in view' if n==2 else '1 hand in view'
        return a,dict(points=a[:,:,:2].tolist(),hands=n,dim=dark,enhanced=enhanced,level=int(self.light.level),recovered=recovered,hint=hint)

