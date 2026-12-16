"""Session boundaries for isolated signs. The two hand poses are UI controls."""
import time
import numpy as np
from inference import recognize as rank

def control(a):
    if not all(np.any(hand) for hand in a):return ''
    p=a[:,:,:2]*[16/9,1]
    wrists=p[:,0];finger=p[:,[8,12,16,20]]
    roots=p[:,[5,9,13,17]]
    scale=np.maximum(.025,np.linalg.norm(roots-wrists[:,None],axis=2).mean(1))
    direction=(finger.mean(1)-wrists)/scale[:,None]
    ext=(np.linalg.norm(finger-wrists[:,None],axis=2)>
         np.linalg.norm(p[:,[6,10,14,18]]-wrists[:,None],axis=2)*1.12)
    gap=np.linalg.norm(wrists[0]-wrists[1])/scale.mean()
    dx=direction[:,0]
    # Two diagonal hands meeting at the wrists approximate the X. Forearms are not tracked.
    if (gap<2.65 and dx.min()<-.55 and dx.max()>.55 and
        max(direction[:,1])<-.45 and min(ext.sum(1))>=3):return 'stop'
    thumb=np.linalg.norm(p[:,4]-p[:,5],axis=1)/scale
    if (ext.all() and (thumb>.57).all() and gap>1.65 and
        max(direction[:,1])<-1.15 and max(abs(dx))<1.15):return 'start'
    return ''

class Session:
    pause=.72
    limit=3.
    def __init__(self):
        self.words=[];self.phase='standby';self.message='ready'
        self.hold='';self.since=0;self.progress=0;self.releasing=False
        self.reset_segment()
    def reset_segment(self):
        self.pending_stop=[]
        self.frames=[];self.first=None;self.last=None;self.locked=False
    def status(self):
        return dict(phase=self.phase,message=self.message,words=self.words.copy(),
            holding=self.hold,progress=self.progress,segment=bool(self.frames))
    def command(self,action,model):
        # A touch can coincide with the same gesture in a pending frame.
        if (action=='start' and self.phase=='active') or (action=='stop' and self.phase!='active'):
            return self.status()
        if action=='reset':
            self.__init__()
        elif action=='clear':
            prev=self.phase
            self.__init__()
            if prev=='active':self.phase='active'
            self.message='cleared'
        elif action=='start' and self.phase=='standby':
            self.__init__();self.phase='active';self.message='started'
        elif action=='stop' and self.phase=='active':
            self.finish(model);self.reset_segment()
            self.phase='playback' if self.words else 'standby'
            self.message='playing' if self.words else 'empty'
        elif action=='done' and self.phase=='playback':
            self.__init__();self.message='done'
        else:raise ValueError('Session changed. Try the control again.')
        self.hold='';self.progress=0
        return self.status()
    def finish(self,model):
        if not self.frames:return
        if len(self.frames)<4 or self.last-self.first<.12:
            self.message='incomplete'
        elif all(control(a)=='start' for a in self.frames):
            self.message='incomplete'
        else:
            r=rank(model,np.stack(self.frames))
            if not r['accepted']:self.message='invalid' if r['choices'] else 'incomplete'
            else:
                label=r['choices'][0]['id']
                if self.words and self.words[-1]==label:self.message='duplicate'
                else:self.words.append(label);self.message='word'
        self.reset_segment()
    def feed(self,a,model,now=None):
        if self.phase=='playback':return self.status()
        now=time.monotonic() if now is None else now
        pose=control(a)
        hands=a[np.any(a,axis=(1,2))]
        visible=len(hands)>0 and np.min(hands[:,:,1].mean(1))<.86
        if self.releasing and pose!='stop':
            self.hold='';self.progress=0
            if not pose and not visible:self.releasing=False;self.message='started'
            return self.status()
        if pose==('start' if self.phase=='standby' else 'stop'):
            if self.hold and now-self.previous>.35:self.hold='';self.pending_stop=[]
            if pose=='stop' and not self.locked:self.pending_stop.append((now,a.copy()))
            self.previous=now
            if pose!=self.hold:self.hold=pose;self.since=now
            self.progress=min(1,(now-self.since)/.65)
            if self.progress>=1 and pose==('start' if self.phase=='standby' else 'stop'):
                self.command(pose,model)
                if pose=='start':self.message='lower';self.releasing=True
            return self.status()
        self.hold='';self.progress=0
        if self.phase!='active':return self.status()
        # A fleeting X is part of the word until confirmed as a held control.
        if self.pending_stop:
            for timestamp,frame in self.pending_stop:
                if self.first is None:self.first=timestamp
                self.frames.append(frame);self.last=timestamp
            self.pending_stop=[]
        if not visible:
            if self.last is not None and now-self.last>=self.pause:
                self.finish(model);self.reset_segment()
            return self.status()
        if self.locked:
            self.last=now;return self.status()
        if self.first is None:self.first=now
        self.frames.append(a.copy());self.last=now
        if now-self.first>=self.limit or len(self.frames)>=80:
            self.finish(model);self.locked=True;self.last=now
        return self.status()

