"""Bounded local cloud registration using Open3D ICP, not global SLAM."""
import math
import numpy as np

def _rigid(value):
    t=np.asarray(value,float)
    if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3]@t[:3,:3].T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-5):
        raise ValueError("Rigid 4x4 initial source-to-target transform required")
    return t

def align(source_xyz,target_xyz,initial_source_to_target,*,voxel_m=.025,max_distance_m=.1,min_fitness=.75,max_rmse_m=.035):
    if not all(math.isfinite(v) for v in (voxel_m,max_distance_m,min_fitness,max_rmse_m)) or not .005<=voxel_m<=.2 or not voxel_m<=max_distance_m<=.5 or not .5<=min_fitness<=1 or not 0<max_rmse_m<=max_distance_m:
        raise ValueError("Invalid registration thresholds")
    seed=_rigid(initial_source_to_target)
    import open3d as o
    def cloud(v):
        a=np.asarray(v,float)
        if a.ndim!=2 or a.shape[1]!=3 or not 30<=len(a)<=500000 or not np.isfinite(a).all() or np.max(np.abs(a))>1000:
            raise ValueError("Bounded finite metric XYZ cloud required")
        c=o.geometry.PointCloud(o.utility.Vector3dVector(a)).voxel_down_sample(voxel_m)
        if len(c.points)<30:raise ValueError("Insufficient voxel support")
        return c
    a,b=cloud(source_xyz),cloud(target_xyz)
    reg=o.pipelines.registration
    r=reg.registration_icp(a,b,max_distance_m,seed,reg.TransformationEstimationPointToPoint(False),
                           reg.ICPConvergenceCriteria(max_iteration=60))
    t=_rigid(r.transformation)
    forward=reg.evaluate_registration(a,b,max_distance_m,t)
    backward=reg.evaluate_registration(b,a,max_distance_m,np.linalg.inv(t))
    accepted=bool(min(forward.fitness,backward.fitness)>=min_fitness and max(forward.inlier_rmse,backward.inlier_rmse)<=max_rmse_m)
    return {"schema":"votra.open3d-registration.v1","status":"alignment_candidate" if accepted else "insufficient_alignment",
            "source_to_target":t.tolist() if accepted else None,
            "forward_fitness":float(forward.fitness),"reverse_fitness":float(backward.fitness),
            "forward_rmse_m":float(forward.inlier_rmse),"reverse_rmse_m":float(backward.inlier_rmse),
            "source_voxels":len(a.points),"target_voxels":len(b.points),
            "metric_accuracy_verified":False,"global_pose_verified":False,"robot_control_authorized":False}
