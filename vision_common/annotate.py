"""Opt-in appearance classification of region crops, not material composition."""
import json
from pathlib import Path
import cv2
import numpy as np
from .material import predict

def load(path):
    p=Path(path)
    if not p.is_file() or p.stat().st_size>4*1024*1024:raise ValueError("Invalid material model file")
    model=json.loads(p.read_text(encoding="utf-8"))
    predict(np.zeros((16,16,3),np.uint8),model)
    return model

def annotate(rgb,rows,model,threshold=.8,labels=None):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError("Expected RGB")
    predict(np.zeros((16,16,3),np.uint8),model,threshold)
    h,w=rgb.shape[:2]
    if labels is not None and labels.shape!=(h,w):raise ValueError("Invalid region labels")
    for i,row in enumerate(rows):
        if "bbox_px" in row:x,y,bw,bh=map(int,row["bbox_px"])
        else:
            x,y,X,Y=map(int,row["box_xyxy_exclusive"]);bw,bh=X-x,Y-y
        x0,y0=max(0,x),max(0,y);x1,y1=min(w,x+bw),min(h,y+bh)
        info=dict(material_candidate="unknown",score=None,composition_verified=False,basis="bbox_appearance_not_composition")
        if i>=100:info["reason"]="region_budget"
        elif min(x1-x0,y1-y0)<12:info["reason"]="crop_too_small"
        elif labels is not None and float((labels[y0:y1,x0:x1]==row["id"]).mean())<.6:info["reason"]="region_support_below_60_percent"
        else:
            info.update(predict(cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2BGR),model,threshold))
        row["material_appearance"]=info
    return rows
