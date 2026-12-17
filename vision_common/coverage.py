"""Angular acquisition coverage around a declared metric target, not surface completeness."""
import argparse
import json
from pathlib import Path
import numpy as np

def assess(poses,target,up=(0,-1,0),bins=36,look_angle=30.):
    t=np.asarray(target,float);u=np.asarray(up,float)
    if t.shape!=(3,) or u.shape!=(3,) or not np.isfinite(np.r_[t,u]).all() or np.linalg.norm(u)<1e-8:
        raise ValueError("Invalid target/up axis")
    if not isinstance(bins,int) or not 4<=bins<=360 or not 0<look_angle<90 or not 1<=len(poses)<=10000:raise ValueError("Invalid coverage settings")
    u=u/np.linalg.norm(u);basis=np.eye(3)[np.argmin(abs(u))]
    e=basis-u*np.dot(basis,u);e/=np.linalg.norm(e);f=np.cross(u,e)
    counts=np.zeros(bins,int);rows=[];skipped=0;angles=[]
    for v in poses:
        p=np.asarray(v,float)
        if p.shape!=(4,4) or not np.isfinite(p).all() or not np.allclose(p[3],[0,0,0,1]) or not np.allclose(p[:3,:3].T@p[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(p[:3,:3]),1,atol=1e-6):raise ValueError("Invalid camera pose")
        d=p[:3,3]-t;r=np.linalg.norm(d)
        if r<1e-6:skipped+=1;continue
        d/=r;look=float(np.degrees(np.arccos(np.clip(np.dot(p[:3,2],-d),-1,1))))
        horizontal=np.hypot(np.dot(d,e),np.dot(d,f))
        if look>look_angle or horizontal<.1:skipped+=1;continue
        angle=float(np.degrees(np.arctan2(np.dot(d,f),np.dot(d,e)))%360)
        # Near-boundary roundoff must not turn a 360° equivalent into a new sector.
        angle=round(angle,9)%360
        k=min(bins-1,int(angle*bins/360));counts[k]+=1;angles.append(angle)
        rows.append(dict(azimuth_deg=angle,elevation_deg=float(np.degrees(np.arcsin(np.clip(np.dot(d,u),-1,1)))),range_m=float(r),look_error_deg=look))
    ordered=np.sort(angles)
    gap=float(np.max(np.diff(np.r_[ordered,ordered[0]+360]))) if len(ordered) else 360.
    return dict(units="m",target_xyz_m=t.tolist(),up_axis=u.tolist(),sectors=bins,
                occupied_sectors=int((counts>0).sum()),angular_sector_fraction=float((counts>0).mean()),
                largest_azimuth_gap_deg=gap,missing_sector_indices=np.flatnonzero(counts==0).tolist(),
                counts=counts.tolist(),accepted_views=len(rows),excluded_views=skipped,
                views=rows,surface_completeness="not_established",occlusions="not_evaluated")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--target",type=float,nargs=3,required=True)
    p.add_argument("--up",type=float,nargs=3,default=[0,-1,0]);p.add_argument("--bins",type=int,default=36);p.add_argument("--out",required=True)
    a=p.parse_args();m=json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    rows=m.get("views",m.get("trajectory"));r=assess([x["world_from_camera"] for x in rows],a.target,a.up,a.bins)
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
