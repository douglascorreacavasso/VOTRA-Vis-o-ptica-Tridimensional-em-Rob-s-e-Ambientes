"""Two local camera devices: software pairing for stationary scenes only."""
import time
import math
import cv2
import numpy as np


class DualCapture:
    """Grab-return timing is a proxy, never hardware exposure synchronization."""
    def __init__(self,left,right,max_skew_ms=30.,factory=None,clock=None):
        if type(left)!=int or type(right)!=int or min(left,right)<0 or left==right:
            raise ValueError("Two distinct nonnegative local camera indices required")
        if not math.isfinite(max_skew_ms) or max_skew_ms<=0:
            raise ValueError("Positive finite pairing tolerance required")
        self.clock=clock or time.monotonic
        self.max_skew_ms=max_skew_ms
        self.caps=[];self.rejected=0;self.accepted=0
        factory=factory or cv2.VideoCapture
        try:
            for source in (left,right):
                cap=factory(source);self.caps.append(cap)
                if not cap.isOpened():raise OSError("Cannot open one of the two cameras")
        except Exception:
            self.release();raise

    def read(self):
        """Return (status, frame, diagnostics). Never reuse a previous frame."""
        if len(self.caps)!=2:raise RuntimeError("Capture closed")
        times=[]
        for cap in self.caps:
            if not cap.grab():return "end",None,None
            times.append(self.clock())
        skew=abs(times[1]-times[0])*1000
        meta=dict(pairing="software_grab_return_proxy",grab_return_gap_ms=skew,
                  hardware_sync=False,static_scene_required=True)
        if not math.isfinite(skew) or skew>self.max_skew_ms:
            self.rejected+=1;return "rejected",None,meta
        images=[]
        for cap in self.caps:
            ok,frame=cap.retrieve()
            if not ok or frame is None:return "end",None,None
            images.append(frame)
        a,b=images
        if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or b.dtype!=np.uint8:
            raise ValueError("Both cameras must return matching BGR uint8 resolutions")
        self.accepted+=1
        meta.update(accepted_pairs=self.accepted,rejected_pairs=self.rejected)
        return "ok",np.concatenate([a,b],axis=1),meta

    def release(self):
        for cap in self.caps:cap.release()
        self.caps=[]
