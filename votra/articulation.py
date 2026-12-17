"""Observe joint-angle candidates from declared point correspondences, without actuation."""
import math
import numpy as np

BODY={"left_elbow":(11,13,15),"right_elbow":(12,14,16),"left_knee":(23,25,27),"right_knee":(24,26,28),
      "left_shoulder":(23,11,13),"right_shoulder":(24,12,14),"left_hip":(11,23,25),"right_hip":(12,24,26)}
HAND={name+suffix:tuple(range(start,start+3)) for name,start in (("thumb",1),("index",5),("middle",9),("ring",13),("little",17)) for suffix in ("_proximal",)}
HAND.update({name+"_distal":tuple(range(start+1,start+4)) for name,start in (("thumb",1),("index",5),("middle",9),("ring",13),("little",17))})

def measure(points,joints):
    """points are coordinates in one consistent Cartesian frame; angles are unsigned."""
    a=np.asarray(points,float)
    if a.ndim!=2 or a.shape[1] not in (2,3) or not 3<=len(a)<=256 or not np.isfinite(a).all():
        raise ValueError("Finite 2D/3D landmark array required")
    if not isinstance(joints,dict) or not 1<=len(joints)<=100:raise ValueError("Joint definitions required")
    result={}
    for name,indices in joints.items():
        if not isinstance(name,str) or not name or len(indices)!=3 or len(set(indices))!=3 or any(type(i) is not int or not 0<=i<len(a) for i in indices):
            raise ValueError("Invalid joint definition")
        p,q,r=a[list(indices)];u=p-q;v=r-q
        d=float(np.linalg.norm(u)*np.linalg.norm(v))
        result[name]=float(np.degrees(np.arccos(np.clip(float(u@v)/d,-1,1)))) if d>1e-10 else None
    return result

def human_angles(report,*,min_visibility=.6):
    if report.get("schema")!="votra.human-perception.v1" or not math.isfinite(min_visibility) or not 0<=min_visibility<=1:
        raise ValueError("Human perception report required")
    out={}
    def collect(name,rows,definitions):
        if not rows:return
        vals=measure([p["xyz"] for p in rows],definitions)
        for joint,indices in definitions.items():
            scores=[rows[i].get("visibility") for i in indices]
            if any(s is not None and (not math.isfinite(s) or s<min_visibility) for s in scores):vals[joint]=None
        out[name]=vals
    collect("body",report["pose_model_world_landmarks"],BODY)
    for side in ("left","right"):
        collect(side+"_hand",report["holistic_hands"][side]["model_world_landmarks"],HAND)
    return {"schema":"votra.articulation.v1","timestamp_ms":report["timestamp_ms"],
            "angles_deg":out,"coordinate_basis":"mediapipe_model_world_not_calibrated",
            "physical_angle_verified":False,"identity_verified":False,"robot_control_authorized":False}

def summarize(samples, *, min_change_deg=15.,max_gap_s=.25,max_samples=300):
    """Summarize observed angle changes of one declared joint, resetting across gaps."""
    if not math.isfinite(min_change_deg) or not 1<=min_change_deg<=180 or not math.isfinite(max_gap_s) or not 0<max_gap_s<=10 or type(max_samples) is not int or not 2<=max_samples<=10000:
        raise ValueError("Invalid motion settings")
    runs=[];current=[];previous=None
    for i,(t,a) in enumerate(samples):
        if i>=max_samples:raise ValueError("Sample budget exceeded")
        if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or (previous is not None and t<=previous):
            raise ValueError("Increasing timestamps required")
        if a is not None and (isinstance(a,bool) or not isinstance(a,(int,float)) or not math.isfinite(a) or not 0<=a<=180):
            raise ValueError("Invalid unsigned angle")
        if a is None or (previous is not None and t-previous>max_gap_s):
            if current:runs.append(current)
            current=[]
        if a is not None:current.append((float(t),float(a)))
        previous=t
    if current:runs.append(current)
    segments=[]
    for run in runs:
        angles=[a for _,a in run];span=max(angles)-min(angles)
        segments.append({"interval_s":[run[0][0],run[-1][0]],"samples":len(run),"range_deg":[min(angles),max(angles)],
                         "net_change_deg":angles[-1]-angles[0],
                         "status":"articulation_change_candidate" if len(run)>=3 and span>=min_change_deg else "insufficient_or_small_change"})
    return {"schema":"votra.articulation-motion.v1","segments":segments,
            "operation_semantics_verified":False,"physical_angle_verified":False,"robot_control_authorized":False}
