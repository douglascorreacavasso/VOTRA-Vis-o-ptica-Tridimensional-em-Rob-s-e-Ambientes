"""Optional detector ensemble with explicit label agreement, conflict and provenance."""
import math
import numpy as np
from .engine import detect_multiscale
from .visao3d import rgb_check

def _iou(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)

def compare(rgb, detectors, *, threshold=.65, tiled=False, grid=2, min_iou=.55):
    """Detector IDs identify caller-configured backends, not proof of independent training."""
    rgb_check(rgb)
    if not isinstance(detectors,dict) or not 2<=len(detectors)<=4 or any(not isinstance(k,str) or not k.strip() for k in detectors):
        raise ValueError("Two to four named detectors required")
    if len({id(d) for d in detectors.values()})!=len(detectors):
        raise ValueError("Do not count the same detector twice")
    if not math.isfinite(min_iou) or not .5<=min_iou<=1 or not math.isfinite(threshold) or not 0<threshold<=1:
        raise ValueError("Invalid thresholds")
    if rgb.shape[0]*rgb.shape[1]>1920*1080:
        raise ValueError("Frame exceeds 1080p pixel budget")
    observations={};errors={}
    for name,det in detectors.items():
        try:
            rows=detect_multiscale(det,rgb,tiled=tiled,threshold=threshold,grid=grid)
            clean=[]
            for r in rows:
                label=r["label"]
                if not isinstance(label,str) or not label.strip(): raise ValueError("Invalid label")
                clean.append({"label":label,"xyxy":[float(v) for v in r["xyxy"]],
                              "raw_score":float(r["score"]),"scan_source":r["scan_source"]})
            observations[name]=clean
        except Exception as exc:
            errors[name]={"type":type(exc).__name__,"message":str(exc)[:300]}
    groups=[]
    for name,rows in observations.items():
        for r in rows:
            matches=[g for g in groups if all(o["detector"]!=name and _iou(o["xyxy"],r["xyxy"])>=min_iou for o in g)]
            item=dict(r,detector=name)
            if len(matches)==1: matches[0].append(item)
            else: groups.append([item])
    output=[]
    for g in groups:
        labels=sorted({o["label"] for o in g})
        status="label_conflict" if len(labels)>1 else ("agreement_candidate" if len(g)>=2 else "single_detector")
        output.append({"xyxy":g[0]["xyxy"],"label":labels[0] if status=="agreement_candidate" else None,
                       "alternatives":labels,"status":status,"observations":g,"requires_review":True})
    return {"schema":"votra.detection-consensus.v1","status":"complete" if not errors else ("partial" if observations else "failed"),
            "completed_detectors":list(observations),"errors":errors,"regions":output,
            "accuracy_verified":False,"robot_control_authorized":False}
