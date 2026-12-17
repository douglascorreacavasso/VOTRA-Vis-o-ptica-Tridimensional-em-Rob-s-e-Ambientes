"""Bounded loop/revisit diagnostic, independent of map correction."""
import numpy as np
from .relative_pose import RelativePose
from .visao3d import rgb_check


class RevisitCheck:
    def __init__(self,interval=10,min_gap=30,max_keys=12):
        if any(type(n) is not int or n<1 for n in (interval,min_gap,max_keys)) or max_keys>30:
            raise ValueError("Invalid keyframe limits")
        self.interval,self.min_gap,self.max_keys=interval,min_gap,max_keys
        self.keys=[];self.last=None

    def update(self,rgb,depth,camera,frame,world_from_camera):
        rgb_check(rgb)
        if type(frame) is not int or frame<0 or (self.last is not None and frame<=self.last):
            raise ValueError("Frame order must increase")
        self.last=frame
        result=dict(status="not_checked",reference_frame=None,translation_residual_m=None,
                    rotation_residual_deg=None,map_corrected=False)
        z=np.asarray(depth)
        world=np.asarray(world_from_camera,float)
        if camera is None or z.shape!=rgb.shape[:2] or world.shape!=(4,4) or not np.isfinite(world).all():
            result["status"]="unknown";return result
        if not np.allclose(world[3],[0,0,0,1]) or not np.allclose(world[:3,:3].T@world[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(world[:3,:3]),1,atol=1e-6):
            raise ValueError("Invalid world transform")
        if frame%self.interval:return result
        if (np.isfinite(z)&(z>0)).mean()<.15:
            result["status"]="unknown";return result
        # Downscale for bounded retained memory; scale intrinsics consistently.
        # Do not resample metric depth: use a fixed pixel budget instead.
        if rgb.shape[0]*rgb.shape[1]>1920*1080:
            result["status"]="resolution_exceeds_keyframe_budget";return result
        eligible=[k for k in self.keys if frame-k[0]>=self.min_gap and k[1].shape==rgb.shape and k[3]==camera]
        eligible.sort(key=lambda k:np.linalg.norm(k[4][:3,3]-world[:3,3]))
        result["status"]="no_verified_revisit"
        for k in eligible[:3]:
            ref_id,ref,ref_z,cam,base=k
            # RelativePose validates the two views; dummy local indices do not claim temporal adjacency.
            check=RelativePose();check.update(ref,ref_z,cam,0)
            r=check.update(rgb,z,camera,1)
            if r["status"]!="candidate_relative_pose":continue
            alternative=base@np.asarray(r["reference_from_current"])
            delta=np.linalg.inv(world)@alternative
            distance=float(np.linalg.norm(delta[:3,3]))
            angle=float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))
            result.update(status="revisit_candidate",reference_frame=ref_id,
                          translation_residual_m=distance,rotation_residual_deg=angle,
                          depth_check_support=r["depth_check_support"],
                          alternative_world_from_camera=alternative.tolist())
            break
        self.keys.append((frame,rgb.copy(),z.astype(np.float32,copy=True),camera,world.copy()))
        if len(self.keys)>self.max_keys:
            self.keys.pop(0)
        return result
