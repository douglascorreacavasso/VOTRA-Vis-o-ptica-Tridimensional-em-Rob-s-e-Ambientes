"""Offline translation-only pose graph candidate. Original map remains untouched."""
import argparse
import json
from pathlib import Path
import numpy as np


def rigid(value):
    p=np.asarray(value,float)
    if p.shape!=(4,4) or not np.isfinite(p).all() or not np.allclose(p[3],[0,0,0,1]) or not np.allclose(p[:3,:3].T@p[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(p[:3,:3]),1,atol=1e-6):
        raise ValueError("Invalid rigid transform")
    return p


def optimize(report,loop_weight=8.,max_shift=.5,max_edge_change=.08):
    if not np.isfinite([loop_weight,max_shift,max_edge_change]).all() or not 1<=loop_weight<=20 or not 0<max_shift<=2 or not 0<max_edge_change<=.2:
        raise ValueError("Invalid optimization limits")
    trajectory=report["trajectory"]
    if not isinstance(trajectory,list) or not 3<=len(trajectory)<=300:raise ValueError("Require 3–300 poses")
    ids=[r["frame"] for r in trajectory]
    if any(type(i) is not int or i<0 for i in ids) or any(b!=a+1 for a,b in zip(ids,ids[1:])):
        raise ValueError("Only uninterrupted consecutive trajectories")
    poses=np.stack([rigid(r["world_from_camera"]) for r in trajectory])
    original=poses[:,:3,3].copy()
    n=len(ids);idx={f:i for i,f in enumerate(ids)}
    result=dict(status="rejected",reason="no_eligible_loop",map_corrected=False,rotation_corrected=False,
                source_frames=ids,trajectory=None,method="anchored_translation_least_squares")
    loops=[];pairs=set()
    for row in report.get("revisit_diagnostics",[]):
        a,b=row.get("reference_frame"),row.get("frame")
        if row.get("status")!="revisit_candidate" or a not in idx or b not in idx or b-a<2 or (a,b) in pairs:continue
        support=row.get("depth_check_support",0)
        if not isinstance(support,(float,int)) or not np.isfinite(support) or not .7<=support<=1:continue
        alt=rigid(row["alternative_world_from_camera"])
        i,j=idx[a],idx[b]
        angle=float(np.degrees(np.arccos(np.clip((np.trace(poses[j,:3,:3].T@alt[:3,:3])-1)/2,-1,1))))
        if angle>5.:continue
        pairs.add((a,b))
        # Alternative pose = original reference pose composed with measured relative pose.
        # Rotations remain fixed, so the world displacement is the observation.
        loops.append((i,j,alt[:3,3]-original[i]))
    if not loops:return result
    if len(loops)>100:raise ValueError("Too many loop constraints")
    edges=[(i,i+1,original[i+1]-original[i]) for i in range(n-1)]
    def residual(x,items):
        return np.array([np.linalg.norm(x[j]-x[i]-d) for i,j,d in items])
    def solve():
        A=[];B=[]
        for weight,items in [(1.,edges),(loop_weight,loops)]:
            scale=np.sqrt(weight)
            for i,j,d in items:
                row=np.zeros(n);row[i]=-scale;row[j]=scale
                A.append(row[1:]);B.append(scale*d-row[0]*original[0])
        x=np.linalg.lstsq(np.asarray(A),np.asarray(B),rcond=None)[0]
        return np.vstack((original[0],x))
    corrected=solve()
    before=residual(original,loops);after=residual(corrected,loops)
    shift=np.linalg.norm(corrected-original,axis=1)
    edge_change=residual(corrected,edges)
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    result.update(loop_constraints=len(loops),loop_rms_before_m=rms(before),loop_rms_after_m=rms(after),
                  max_pose_shift_m=float(shift.max()),max_odometry_edge_change_m=float(edge_change.max()),
                  max_loop_residual_after_m=float(after.max()))
    # Reject corrections that redistribute error too far or worsen any loop substantially.
    if (not np.isfinite(corrected).all() or shift.max()>max_shift or edge_change.max()>max_edge_change
        or rms(before)<1e-6 or rms(after)>.75*rms(before) or np.any(after>before+.02)
        or after.max()>.12):
        result["reason"]="correction_limits_or_loop_consistency_failed";return result
    poses[:,:3,3]=corrected
    result.update(status="translation_correction_candidate",reason=None,
                  trajectory=[dict(frame=f,world_from_camera=p.tolist()) for f,p in zip(ids,poses)],
                  physical_accuracy="not_established",requires_refusion=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("map_report");p.add_argument("--out",required=True)
    a=p.parse_args()
    if Path(a.out).exists():p.error("Output exists")
    result=optimize(json.loads(Path(a.map_report).read_text(encoding="utf-8")))
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="trajectory"},indent=2))

if __name__=="__main__":main()
