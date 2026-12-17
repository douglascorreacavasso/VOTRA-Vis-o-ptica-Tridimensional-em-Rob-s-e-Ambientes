"""Conservative appearance segmentation with explicit unknown pixels."""
import math
import numpy as np
import cv2
from .segmentation import segment_box, contours_for_mask

def segment(rgb,box,*,min_iou=.65,segmenter=None):
    a=np.asarray(rgb)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or a.shape[0]*a.shape[1]>1920*1080:
        raise ValueError("RGB uint8 up to 1080p required")
    if len(box)!=4 or any(type(v) is not int for v in box): raise ValueError("Integer xywh box required")
    x,y,w,h=box; H,W=a.shape[:2]
    if min(w,h)<12 or x<0 or y<0 or x+w>W or y+h>H or w*h>1_000_000:
        raise ValueError("Invalid or excessive box")
    if not math.isfinite(min_iou) or not .5<=min_iou<=1: raise ValueError("Invalid agreement threshold")
    read=segmenter or segment_box
    # Compare original appearance with luminance-normalized appearance.
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
    normalized=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    masks=[]; evidence=[]
    for name,frame in (("original",a),("normalized",normalized)):
        try:
            m,status=read(frame,box)
            if m is not None:
                m=np.asarray(m)
                if m.dtype!=bool or m.shape!=(h,w) or not m.any() or m.all():
                    raise ValueError("Invalid segmentation mask")
                masks.append(m.copy())
            evidence.append({"pass":name,"status":str(status),"has_mask":m is not None})
        except (ValueError,RuntimeError,cv2.error) as exc:
            evidence.append({"pass":name,"status":"error","detail":str(exc)[:200],"has_mask":False})
    labels=np.full((h,w),127,np.uint8)
    agreement=None; contours=[]
    status="insufficient_evidence"
    if len(masks)==2:
        intersection=masks[0]&masks[1];union=masks[0]|masks[1]
        agreement=float(intersection.sum()/union.sum())
        if agreement>=min_iou:
            labels[intersection]=255
            labels[~union]=0
            contours=contours_for_mask(intersection,x,y)
            status="appearance_agreement_candidate"
        else: status="appearance_conflict"
    return {"schema":"votra.segmentation-consensus.v1","box_xywh":list(box),"labels":labels,
            "agreement_iou":agreement,"status":status,"evidence":evidence,
            "foreground_fraction":float((labels==255).mean()),"unknown_fraction":float((labels==127).mean()),
            "contours_px":contours,"semantic_mask_verified":False,"robot_control_authorized":False}
