from pathlib import Path
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks.python import vision as v

class Tracker:
    def __init__(self, crop=False):
        self.crop=crop
        self.engine=v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(__file__).with_name('hand.task'))),
            running_mode=v.RunningMode.IMAGE if crop else v.RunningMode.VIDEO,
            num_hands=2,min_hand_detection_confidence=.32 if crop else .4,
            min_tracking_confidence=.4,min_hand_presence_confidence=.4))
        self.tick=0
    def read(self,rgb):
        self.tick=max(self.tick+1,time.monotonic_ns()//1000000)
        image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
        result=self.engine.detect(image) if self.crop else self.engine.detect_for_video(image,self.tick)
        a=np.zeros((2,21,3),np.float32)
        for i,h in enumerate(result.hand_landmarks):
            a[i]=[[p.x,p.y,p.z] for p in h]
        return a
    def close(self):
        self.engine.close()

