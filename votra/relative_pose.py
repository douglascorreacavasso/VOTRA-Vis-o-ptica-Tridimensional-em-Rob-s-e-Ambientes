"""Conservative adjacent-frame metric pose. No global map or automatic static-scene claim."""
import numpy as np
from .pose3d import estimate_pose
from .visao3d import rgb_check


class RelativePose:
    def __init__(self):
        self.previous=None

    def update(self,rgb,depth,camera,frame_id):
        rgb_check(rgb)
        if type(frame_id) is not int or frame_id<0:
            raise ValueError("Frame index must be nonnegative")
        z=np.asarray(depth)
        if camera is None or z.shape!=rgb.shape[:2]:
            self.previous=None
            return dict(status="unknown",reason="metric_depth_and_calibration_required",
                        reference_frame=None,current_frame=frame_id,reference_from_current=None)
        z=z.astype(np.float32,copy=True)
        z[~np.isfinite(z)|(z<=0)]=np.nan
        previous=self.previous
        self.previous=(rgb.copy(),z,camera,frame_id)
        row=dict(status="unknown",reference_frame=None,current_frame=frame_id,reference_from_current=None,
                 reason="no_comparable_previous_frame",basis="adjacent_rectified_static_scene_declared")
        if previous is None:return row
        ref,ref_z,ref_cam,ref_id=previous
        if frame_id!=ref_id+1 or ref.shape!=rgb.shape or ref_cam!=camera:return row
        row["reference_frame"]=ref_id
        if np.isfinite(ref_z).mean()<.15 or np.isfinite(z).mean()<.15:
            row["reason"]="insufficient_metric_coverage";return row
        result=estimate_pose(ref,ref_z,rgb,ref_cam,camera)
        row.update({k:v for k,v in result.items() if k!="reference_from_current"})
        if not result["accepted"]:return row
        matrix=np.asarray(result["reference_from_current"],float)
        if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3],[0,0,0,1])
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3,:3]),1,atol=1e-5)):
            row.update(accepted=False,reason="invalid_rigid_transform");return row
        # Independent current-depth consistency on a bounded grid of reference samples.
        h,w=z.shape
        stride=max(2,int(np.sqrt(h*w/10000)))
        yy,xx=np.mgrid[0:h:stride,0:w:stride]
        zz=ref_z[yy,xx];ok=np.isfinite(zz)
        xx,yy,zz=xx[ok],yy[ok],zz[ok]
        pts=np.column_stack(((xx-ref_cam.cx)*zz/ref_cam.fx,(yy-ref_cam.cy)*zz/ref_cam.fy,zz))
        current=(pts-matrix[:3,3])@matrix[:3,:3]
        front=current[:,2]>0
        current=current[front]
        if not len(current):
            row.update(accepted=False,reason="no_forward_projection");return row
        u=np.rint(current[:,0]*camera.fx/current[:,2]+camera.cx)
        v=np.rint(current[:,1]*camera.fy/current[:,2]+camera.cy)
        inside=(u>=0)&(u<w)&(v>=0)&(v<h)&np.isfinite(u)&np.isfinite(v)
        u,v,current=u[inside].astype(int),v[inside].astype(int),current[inside]
        observed=z[v,u];known=np.isfinite(observed)
        count=int(known.sum())
        supported=np.abs(observed[known]-current[known,2])<=np.maximum(.08,.05*current[known,2])
        ratio=float(supported.mean()) if count else None
        row.update(depth_check_samples=count,depth_check_support=ratio)
        if count<50 or ratio<.7:
            row.update(accepted=False,reason="current_depth_inconsistent");return row
        row.update(status="candidate_relative_pose",reference_from_current=matrix.tolist(),reason=None)
        return row
