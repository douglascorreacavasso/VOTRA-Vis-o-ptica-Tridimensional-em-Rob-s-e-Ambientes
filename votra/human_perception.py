"""MediaPipe Holistic + Gesture Recognizer, opt-in local inference, no identity recognition."""
import math
from pathlib import Path
import numpy as np

FINGERS={"thumb":[1,2,3,4],"index":[5,6,7,8],"middle":[9,10,11,12],"ring":[13,14,15,16],"little":[17,18,19,20]}

def _model(path):
    p=Path(path)
    if not p.is_file() or p.suffix.lower()!=".task": raise ValueError("Explicit local .task model required")
    return str(p.resolve())

def _points(items,count):
    items=list(items)
    if not items:return []
    if len(items)!=count:raise ValueError("Unexpected landmark count")
    out=[]
    for p in items:
        xyz=[float(p.x),float(p.y),float(p.z)]
        if not all(math.isfinite(v) for v in xyz):raise ValueError("Invalid landmark")
        q={"xyz":xyz}
        for k in ("visibility","presence"):
            v=getattr(p,k,None)
            if v is not None:
                v=float(v)
                if math.isfinite(v):q[k]=v
        out.append(q)
    return out

def _categories(items):
    out=[]
    for c in items:
        score=float(c.score)
        if not math.isfinite(score) or not 0<=score<=1:raise ValueError("Invalid classifier score")
        out.append({"label":str(c.category_name),"raw_score":score})
    return out

class MediaPipeHuman:
    """Single-subject holistic body/face/hands plus independent multi-hand gesture task.
    VIDEO uses upstream temporal tracking. The two tasks are not cross-identified.
    """
    def __init__(self, holistic_model, gesture_model, *, video=True,max_hands=2):
        h,g=_model(holistic_model),_model(gesture_model)
        if type(video) is not bool or type(max_hands) is not int or not 1<=max_hands<=4:raise ValueError("Invalid configuration")
        import mediapipe as mp
        v=mp.tasks.vision
        mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE
        self.mp=mp;self.video=video;self._last=None;self._closed=False
        self.holistic=v.HolisticLandmarker.create_from_options(v.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=h),running_mode=mode))
        try:
            self.gesture=v.GestureRecognizer.create_from_options(v.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=g),running_mode=mode,num_hands=max_hands))
        except Exception:
            self.holistic.close();raise

    def observe(self,rgb,timestamp_ms=None):
        if self._closed:raise RuntimeError("Observer closed")
        a=np.asarray(rgb)
        if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>1920*1080:
            raise ValueError("RGB uint8 frame up to 1080p required")
        if self.video:
            if type(timestamp_ms) is not int or timestamp_ms<0 or (self._last is not None and timestamp_ms<=self._last):
                raise ValueError("Increasing integer millisecond timestamps required")
            self._last=timestamp_ms
        elif timestamp_ms is not None:raise ValueError("Image mode takes no timestamp")
        image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(a))
        if self.video:
            h=self.holistic.detect_for_video(image,timestamp_ms)
            g=self.gesture.recognize_for_video(image,timestamp_ms)
        else:
            h=self.holistic.detect(image);g=self.gesture.recognize(image)
        return normalize(h,g,timestamp_ms,[a.shape[1],a.shape[0]])

    def close(self):
        if not self._closed:
            self._closed=True
            try:self.gesture.close()
            finally:self.holistic.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def normalize(h,g,timestamp_ms,size_px):
    pose=_points(h.pose_landmarks,33)
    face=_points(h.face_landmarks,478)
    hands={}
    for side in ("left","right"):
        p=_points(getattr(h,side+"_hand_landmarks"),21)
        hands[side]={"image_landmarks":p,"model_world_landmarks":_points(getattr(h,side+"_hand_world_landmarks"),21),
                     "finger_indices":FINGERS if p else {}}
    n=len(g.hand_landmarks)
    if any(len(v)!=n for v in (g.hand_world_landmarks,g.handedness,g.gestures)):
        raise ValueError("Inconsistent gesture result")
    gestures=[{"image_landmarks":_points(g.hand_landmarks[i],21),
               "model_world_landmarks":_points(g.hand_world_landmarks[i],21),
               "handedness_candidates":_categories(g.handedness[i]),
               "gesture_candidates":_categories(g.gestures[i]),"finger_indices":FINGERS} for i in range(n)]
    return {"schema":"votra.human-perception.v1","timestamp_ms":timestamp_ms,"size_px":list(size_px),
            "pose_landmarks":pose,"pose_model_world_landmarks":_points(h.pose_world_landmarks,33),
            "face_landmarks":face,"holistic_hands":hands,"independent_gesture_hands":gestures,
            "coordinate_note":"image x/y normalized; z and model world coordinates not calibrated camera XYZ",
            "cross_task_identity_verified":False,"metric_accuracy_verified":False,"robot_control_authorized":False}
