"""Observed surface and cluster candidates from a metric cloud, not navigation safety."""
import math
import numpy as np

def inspect(points, *, voxel_m=.03, plane_distance_m=.025, cluster_radius_m=.12, min_cluster_points=12, up_axis=(0.,0.,1.)):
    a=np.asarray(points,float);up=np.asarray(up_axis,float)
    if a.ndim!=2 or a.shape[1]!=3 or not 50<=len(a)<=300000 or not np.isfinite(a).all() or np.max(np.abs(a))>1000:
        raise ValueError("Bounded finite XYZ cloud required")
    if up.shape!=(3,) or not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up),1,atol=1e-5):
        raise ValueError("Declared unit up axis required")
    if not all(math.isfinite(v) for v in (voxel_m,plane_distance_m,cluster_radius_m)) or not .01<=voxel_m<=.15 or not .005<=plane_distance_m<=.1 or not voxel_m<=cluster_radius_m<=.5 or type(min_cluster_points) is not int or not 5<=min_cluster_points<=1000:
        raise ValueError("Invalid segmentation parameters")
    import open3d as o3d
    c=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a)).voxel_down_sample(voxel_m)
    if len(c.points)<50:raise ValueError("Insufficient voxel support")
    if len(c.points)>50000:raise ValueError("Voxel budget exceeded")
    # Prevent dense DBSCAN neighborhoods from consuming excessive memory.
    if cluster_radius_m/voxel_m>8:raise ValueError("Excessive cluster neighborhood")
    plane,inliers=c.segment_plane(distance_threshold=plane_distance_m,ransac_n=3,num_iterations=400)
    normal=np.asarray(plane[:3],float)
    vertical_alignment=abs(float(normal@up))/max(float(np.linalg.norm(normal)),1e-12)
    support=len(inliers)/len(c.points)
    accepted=bool(support>=.2 and vertical_alignment>=.9)
    remainder=c.select_by_index(inliers,invert=True) if accepted else c
    xyz=np.asarray(remainder.points)
    labels=np.asarray(remainder.cluster_dbscan(eps=cluster_radius_m,min_points=min_cluster_points,print_progress=False)) if len(xyz) else np.empty(0,int)
    candidates=[]
    for i in sorted(set(labels.tolist())-{-1}):
        group=xyz[labels==i]
        candidates.append({"cluster_id":int(i),"points":len(group),"min_xyz_m":group.min(axis=0).tolist(),
                           "max_xyz_m":group.max(axis=0).tolist(),"center_xyz_m":group.mean(axis=0).tolist()})
    return {"schema":"votra.open3d-obstacle-candidates.v1","voxel_points":len(c.points),
            "horizontal_surface_candidate":list(map(float,plane)) if accepted else None,
            "plane_support_fraction":support,"plane_alignment_with_up":vertical_alignment,
            "clusters":candidates,"unclustered_points":int((labels==-1).sum()),
            "floor_verified":False,"free_space_verified":False,"metric_accuracy_verified":False,"robot_control_authorized":False}
