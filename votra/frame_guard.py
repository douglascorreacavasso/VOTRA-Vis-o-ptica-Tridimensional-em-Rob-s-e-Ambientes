"""Opt-in frame quality and scene-change guard; not proof of synchronization."""
import numpy as np
import cv2

def _gray(frame):
    a=np.asarray(frame)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<3 or a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("BGR uint8 frame, 3x3 through 8K pixel budget required")
    return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)

def quality(frame):
    g=_gray(frame)
    return {"mean_luma":float(g.mean()),"dark_fraction":float((g<=10).mean()),
            "bright_fraction":float((g>=245).mean()),
            "contrast_std":float(g.std()),"laplacian_variance":float(cv2.Laplacian(g,cv2.CV_64F).var())}

class StaticPairGuard:
    """Conservative temporal guard for an already calibrated, declared static pair.
    Compares successive frames from each camera independently; cannot certify static
    objects, hardware exposure synchronization or metric accuracy.
    """
    def __init__(self, *, pixel_delta=20, max_changed_fraction=.02):
        if type(pixel_delta) is not int or not 1<=pixel_delta<=255 or isinstance(max_changed_fraction,bool) or not isinstance(max_changed_fraction,(int,float)) or not 0<=max_changed_fraction<=1:
            raise ValueError("Invalid motion thresholds")
        self.pixel_delta=pixel_delta
        self.limit=max_changed_fraction
        self._previous=None

    def reset(self):
        self._previous=None

    def update(self,left,right):
        a,b=_gray(left),_gray(right)
        if a.shape!=b.shape:
            raise ValueError("Matching camera resolutions required")
        current=(a,b)
        if self._previous is None:
            fractions=None; status="baseline_only"
        else:
            if any(x.shape!=y.shape for x,y in zip(self._previous,current)):
                raise ValueError("Reset guard after resolution change")
            fractions=[float((cv2.absdiff(x,y)>=self.pixel_delta).mean()) for x,y in zip(self._previous,current)]
            status="change_detected" if max(fractions)>self.limit else "no_change_above_threshold"
        self._previous=current
        return {"schema":"votra.static-pair-guard.v1","status":status,
                "changed_fraction_by_camera":fractions,
                "candidate_for_static_processing":status=="no_change_above_threshold",
                "hardware_sync_verified":False,"metric_accuracy_verified":False,
                "robot_control_authorized":False,"left_quality":quality(left),"right_quality":quality(right)}
