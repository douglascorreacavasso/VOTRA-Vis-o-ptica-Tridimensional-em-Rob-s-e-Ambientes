"""Conditional fusion of two declared co-registered metric observations.

Covariance intersection avoids assuming independent sources. Supplied covariance,
clock, reference frame, identity and calibration are not independently verified.
"""
import math
import numpy as np
from scipy.linalg import solve

def _read(obs):
    if obs.get("metric_calibrated") is not True:
        raise ValueError("Declared calibrated metric observation required")
    for k in ("sensor_id","clock_domain","coordinate_frame","target_candidate"):
        if not isinstance(obs.get(k),str) or not obs[k].strip() or len(obs[k])>128:
            raise ValueError("Explicit source and reference identifiers required")
    t=obs["timestamp_s"];u=obs["timestamp_uncertainty_s"]
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (t,u)) or not 0<=u<=1:
        raise ValueError("Invalid timing evidence")
    p=np.asarray(obs["position_m"],float);c=np.asarray(obs["covariance_m2"],float)
    if p.shape!=(3,) or not np.isfinite(p).all() or np.max(np.abs(p))>1000:
        raise ValueError("Finite 3D position required")
    if c.shape!=(3,3) or not np.isfinite(c).all() or not np.allclose(c,c.T,atol=1e-10):
        raise ValueError("Symmetric 3x3 covariance required")
    eigen=np.linalg.eigvalsh(c)
    if eigen[0]<1e-10 or eigen[-1]>100 or eigen[-1]/eigen[0]>1e8:
        raise ValueError("Positive definite well-conditioned covariance required")
    return p,c,float(t),float(u)

def fuse(a,b,*,max_skew_s=.025,max_disagreement=4.,grid=101):
    if not all(math.isfinite(v) for v in (max_skew_s,max_disagreement)) or not 0<max_skew_s<=1 or not 1<=max_disagreement<=10 or type(grid) is not int or not 3<=grid<=201:
        raise ValueError("Invalid fusion limits")
    p,P,t,u=_read(a);q,Q,s,v=_read(b)
    if a["sensor_id"]==b["sensor_id"]:raise ValueError("Distinct source identifiers required")
    if any(a[k]!=b[k] for k in ("clock_domain","coordinate_frame","target_candidate")):
        raise ValueError("Common declared clock, coordinates and candidate target required")
    skew=abs(t-s)+u+v
    out={"schema":"votra.sensor-fusion.v1","source_ids":[a["sensor_id"],b["sensor_id"]],
         "coordinate_frame":a["coordinate_frame"],"clock_domain":a["clock_domain"],
         "target_candidate":a["target_candidate"],"conditional_skew_s":skew,
         "position_m":None,"covariance_m2":None,"weight_first":None,"disagreement_proxy":None,
         "calibration_verified":False,"synchronization_verified":False,
         "identity_verified":False,"metric_accuracy_verified":False,"robot_control_authorized":False}
    if skew>max_skew_s:return {**out,"status":"timing_incompatible"}
    # 2(P+Q) is a conservative covariance bound for a difference with unknown correlation.
    d=p-q
    disagreement=float(np.sqrt(max(0.,d@solve(2*(P+Q),d,assume_a="pos"))))
    out["disagreement_proxy"]=disagreement
    if disagreement>max_disagreement:return {**out,"status":"spatial_disagreement"}
    I=np.eye(3);A=solve(P,I,assume_a="pos");B=solve(Q,I,assume_a="pos")
    best=None
    for w in np.linspace(0.,1.,grid):
        C=solve(w*A+(1-w)*B,I,assume_a="pos")
        score=float(np.trace(C))
        key=(score,abs(float(w)-.5))
        if best is None or key<best[0]:best=(key,float(w),C)
    _,w,C=best
    x=C@(w*(A@p)+(1-w)*(B@q))
    return {**out,"status":"conditional_fusion_candidate","position_m":x.tolist(),
            "covariance_m2":C.tolist(),"weight_first":w}
