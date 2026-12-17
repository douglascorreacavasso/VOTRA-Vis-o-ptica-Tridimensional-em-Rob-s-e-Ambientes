"""Independent relocalization candidates from two agreeing retained keyframes.
No map mutation or automatic restart of mapping.
"""
import numpy as np
from .relative_pose import RelativePose
from .visao3d import rgb_check

def distance(a,b):
    delta=np.linalg.inv(a)@b
    return float(np.linalg.norm(delta[:3,3])),float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))

def locate(rgb,depth,camera,frame,keys,translation_tol=.12,rotation_tol=5.):
    rgb_check(rgb)
    if type(frame) is not int or frame<0 or not np.isfinite([translation_tol,rotation_tol]).all() or not 0<translation_tol<=.5 or not 0<rotation_tol<=15:
        raise ValueError("Invalid relocalization criteria")
    z=np.asarray(depth)
    result=dict(status="unknown",reason="insufficient_metric_support",reference_frames=[],
                world_from_camera=None,map_resumed=False,map_corrected=False)
    if camera is None or z.shape!=rgb.shape[:2] or (np.isfinite(z)&(z>0)).mean()<.15:return result
    if rgb.shape[0]*rgb.shape[1]>1920*1080 or len(keys)>30:
        result["reason"]="keyframe_budget";return result
    verified=[];seen=set()
    for ident,ref,ref_z,cam,world in reversed(keys):
        if ident>=frame or ident in seen or ref.shape!=rgb.shape or cam!=camera:continue
        seen.add(ident)
        world=np.asarray(world,float)
        if world.shape!=(4,4) or not np.isfinite(world).all() or not np.allclose(world[3],[0,0,0,1]) or not np.allclose(world[:3,:3].T@world[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(world[:3,:3]),1,atol=1e-6):
            continue
        check=RelativePose();check.update(ref,ref_z,cam,0)
        r=check.update(rgb,z,camera,1)
        if r["status"]!="candidate_relative_pose":continue
        verified.append((ident,world@np.asarray(r["reference_from_current"]),r["depth_check_support"]))
    result["reference_frames"]=[v[0] for v in verified]
    if len(verified)<2:
        result["reason"]="fewer_than_two_verified_references";return result
    # Require all verified references to agree; reject ambiguous repeated places.
    max_t=max_r=0.
    for i,a in enumerate(verified):
        for b in verified[i+1:]:
            t,r=distance(a[1],b[1]);max_t=max(max_t,t);max_r=max(max_r,r)
    result.update(max_translation_disagreement_m=max_t,max_rotation_disagreement_deg=max_r)
    if max_t>translation_tol or max_r>rotation_tol:
        result["reason"]="inconsistent_reference_poses";return result
    best=max(verified,key=lambda k:k[2])
    result.update(status="relocalization_candidate",reason=None,selected_reference=best[0],world_from_camera=best[1].tolist(),
                  basis="agreement_of_retained_metric_keyframes")
    return result
