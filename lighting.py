"""Exposure estimates from the signer area. The original preview stays unmodified."""
import cv2
import numpy as np

class Lighting:
    def __init__(self):
        self.clahe=cv2.createCLAHE(2.,(8,6))
        self.level=None
        self.active=False
    def enhance(self,bgr,white):
        # Light spatial filtering only. Temporal averaging smears fast fingers.
        bgr=cv2.GaussianBlur(bgr,(3,3),.55)
        img=cv2.convertScaleAbs(bgr,alpha=min(4.,max(1.,185/max(1.,white))))
        y=cv2.cvtColor(img,cv2.COLOR_BGR2YCrCb)
        y[:,:,0]=self.clahe.apply(y[:,:,0])
        return cv2.cvtColor(y,cv2.COLOR_YCrCb2BGR)
    def process(self,bgr,mode,roi):
        if mode not in ('auto','normal','low'):raise ValueError('Unknown lighting mode')
        g=cv2.cvtColor(cv2.resize(bgr,(96,54),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        area=g[6:49,21:75]
        if roi:
            x,y,size=roi
            x,y=int(x*96),int(y*54)
            local=g[max(0,y-9):y+10,max(0,x-16):x+17]
            if local.size>50:area=local
        white=float(np.percentile(area,98))
        self.level=white if self.level is None else .75*self.level+.25*white
        self.active=self.level<(130 if self.active else 110)
        use=mode=='low' or (mode=='auto' and self.active)
        if use:
            bgr=self.enhance(bgr,self.level)
        else:
            # Preserve the previous normal-light pipeline.
            gray=cv2.cvtColor(cv2.resize(bgr,(96,54)),cv2.COLOR_BGR2GRAY)
            mean=float(gray.mean())
            if mean<72:
                gamma=max(.53,mean/90)
                bgr=cv2.LUT(bgr,np.rint(255*(np.arange(256)/255.)**gamma).astype('uint8'))
        return bgr,self.active,use

