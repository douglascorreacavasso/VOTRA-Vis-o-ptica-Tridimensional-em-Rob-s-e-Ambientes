"""Optional low-light preview using OpenCV denoising and bounded luminance enhancement."""
import math
import cv2
import numpy as np
from .optics import optical_quality

def enhance(rgb, *, target_luma=90., max_gain=3., denoise_strength=3., clahe_clip=2.):
    a=np.asarray(rgb)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<32 or a.shape[0]*a.shape[1]>1920*1080:
        raise ValueError("RGB uint8 frame within 1080p required")
    if not all(math.isfinite(v) for v in (target_luma,max_gain,denoise_strength,clahe_clip)) or not 40<=target_luma<=140 or not 1<=max_gain<=4 or not 0<=denoise_strength<=8 or not 1<=clahe_clip<=3:
        raise ValueError("Invalid enhancement settings")
    original=optical_quality(a)
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    median=float(np.median(gray))
    if median<3 or float(np.percentile(gray,95))<8:
        return {"schema":"votra.low-light.v1","status":"insufficient_signal","preview":a.copy(),"gain":1.,
                "original_quality":original,"preview_quality":original,"metric_depth_authorized":False,
                "information_recovered_verified":False,"robot_control_authorized":False}
    if median>=target_luma:
        return {"schema":"votra.low-light.v1","status":"no_enhancement_needed","preview":a.copy(),"gain":1.,
                "original_quality":original,"preview_quality":original,"metric_depth_authorized":False,
                "information_recovered_verified":False,"robot_control_authorized":False}
    # Non-local means from OpenCV; explicitly RGB <-> BGR.
    bgr=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
    if denoise_strength>0:
        bgr=cv2.fastNlMeansDenoisingColored(bgr,None,denoise_strength,denoise_strength,7,21)
    lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
    L,A,B=cv2.split(lab)
    gain=min(max_gain,target_luma/max(median,1.))
    # Monotonic lift in L channel, bounded local contrast.
    lifted=np.clip(L.astype(np.float32)*gain,0,255).astype(np.uint8)
    adjusted=cv2.createCLAHE(clipLimit=clahe_clip,tileGridSize=(8,8)).apply(lifted)
    L=cv2.addWeighted(lifted,.75,adjusted,.25,0)
    out=cv2.cvtColor(cv2.merge((L,A,B)),cv2.COLOR_LAB2RGB)
    return {"schema":"votra.low-light.v1","status":"enhanced_preview_candidate","preview":out,"gain":float(gain),
            "original_quality":original,"preview_quality":optical_quality(out),"metric_depth_authorized":False,
            "information_recovered_verified":False,"robot_control_authorized":False}
