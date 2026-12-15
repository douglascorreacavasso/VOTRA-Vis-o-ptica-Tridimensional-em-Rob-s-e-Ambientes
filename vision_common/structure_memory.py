"""Persist observed 2-D structure descriptors; verify similarity across zoom/light changes.
Not a 3-D model, identity proof or automatic learning from guesses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .structure import read,validate,analyze

def describe(rgb):
    validate(rgb)
    h,w=rgb.shape[:2];scale=min(1.,1600/max(h,w))
    im=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    gray=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(gray)
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.015)
    kp,ds=sift.detectAndCompute(gray,None)
    if ds is None:return np.empty((0,2)),np.empty((0,128),np.float32)
    return np.array([k.pt for k in kp],float)/scale,ds

def record(rgb):
    p,d=describe(rgb)
    r,_,_=analyze(rgb)
    structure=dict(lines=[q["endpoints_px"] for q in r["lines"][:500]],
                   curves=[q["contour_px"] for q in r["curves"][:200]],
                   detail_points_px=r["detail_points_px"][:2000])
    return dict(structure=structure,schema="vision-structure-memory-v1",shape_px=[rgb.shape[1],rgb.shape[0]],pixel_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),
        keypoints_px=p.tolist(),descriptors=d.tolist(),source="observed_pixels",identity_verified=False)

def compare(model,rgb):
    if model.get("schema")!="vision-structure-memory-v1":raise ValueError("Incompatible memory")
    p=np.asarray(model["keypoints_px"],float).reshape(-1,2);d=np.asarray(model["descriptors"],np.float32).reshape(-1,128)
    if len(p)!=len(d) or len(p)>1800 or not np.isfinite(p).all() or not np.isfinite(d).all():raise ValueError("Invalid memory")
    q,e=describe(rgb)
    out=dict(status="unknown",identity_verified=False,geometry_3d_verified=False)
    if min(len(d),len(e))<12:return dict(out,reason="insufficient_features")
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def match(a,b):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(a,b,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance}
    forward,back=match(d,e),match(e,d);pairs=[(i,j) for i,j in forward.items() if back.get(j)==i]
    if len(pairs)<15:return dict(out,reason="insufficient_mutual_matches",matches=len(pairs))
    a,b=np.array([p[i] for i,j in pairs]),np.array([q[j] for i,j in pairs])
    hold=np.arange(len(a))%4==0
    M,inliers=cv2.estimateAffinePartial2D(a[~hold],b[~hold],method=cv2.RANSAC,ransacReprojThreshold=3)
    if M is None:return dict(out,reason="fit_failed")
    err=np.linalg.norm(a[hold]@M[:,:2].T+M[:,2]-b[hold],axis=1)
    support=float((err<=4).mean());train=float(inliers.mean())
    zoom=float(np.linalg.norm(M[:,0]))
    hull=cv2.contourArea(cv2.convexHull(a.astype(np.float32)))
    coverage=hull/max(1,np.prod(model["shape_px"]))
    out.update(matches=len(pairs),heldout_support=support,training_support=train,reference_hull_fraction=float(coverage),scale_candidate=zoom)
    if support>=.8 and train>=.7 and coverage>=.06 and .25<=zoom<=4:
        out.update(status="registered_2d_structure_candidate",reference_to_current=M.tolist(),heldout_median_error_px=float(np.median(err)))
        # Transferred prior observations are hypotheses at the new zoom, not newly observed edges.
        stored=model.get("structure",{})
        def transform(rows,limit):
            if not isinstance(rows,list) or len(rows)>limit:raise ValueError("Invalid stored structure")
            result=[]
            for row in rows:
                pts=np.asarray(row,float).reshape(-1,2)
                if len(pts)>512 or not np.isfinite(pts).all():raise ValueError("Invalid stored points")
                result.append((pts@M[:,:2].T+M[:,2]).tolist())
            return result
        details=np.asarray(stored.get("detail_points_px",[]),float).reshape(-1,2)
        if len(details)>2000 or not np.isfinite(details).all():raise ValueError("Invalid stored details")
        out["transferred_prior"]={"lines_px":transform(stored.get("lines",[]),500),"curves_px":transform(stored.get("curves",[]),200),
                                  "detail_points_px":(details@M[:,:2].T+M[:,2]).tolist(),"verified_against_current_geometry":False}
    else:out["reason"]="registration_support_failed"
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("remember");a.add_argument("image");a.add_argument("--out",required=True);a.add_argument("--consent",action="store_true")
    a=s.add_parser("compare");a.add_argument("image");a.add_argument("--memory",required=True);a.add_argument("--out",required=True)
    a=p.parse_args()
    if Path(a.out).exists():p.error("Output exists")
    if a.mode=="remember":
        if not a.consent:p.error("Authorize saving local visual descriptors")
        r=record(read(a.image))
    else:
        path=Path(a.memory)
        if path.stat().st_size>16*1024*1024:p.error("Memory too large")
        r=compare(json.loads(path.read_text(encoding="utf-8")),read(a.image))
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,allow_nan=False)
if __name__=="__main__":main()
