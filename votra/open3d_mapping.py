"""Reuse Open3D RGB-D TSDF for mapping with externally supplied metric calibration and poses."""
import math
from pathlib import Path
import numpy as np

class RGBDMap:
    def __init__(self, *, voxel_m=.04, depth_max_m=5.,max_frames=120):
        if not all(math.isfinite(v) for v in (voxel_m,depth_max_m)) or not .02<=voxel_m<=.2 or not .2<=depth_max_m<=10 or type(max_frames) is not int or not 1<=max_frames<=500:
            raise ValueError("Invalid mapping budget")
        import open3d as o3d
        self.o3d=o3d;self.max_frames=max_frames;self.depth_max=depth_max_m;self.count=0;self.voxel=voxel_m
        self.volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel_m,sdf_trunc=4*voxel_m,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    def integrate(self,rgb,depth_m,*,intrinsics,world_to_camera,calibrated_metric,pose_source):
        if calibrated_metric is not True or not isinstance(pose_source,str) or not pose_source.strip():
            raise ValueError("Declared calibrated metric depth and pose source required")
        if self.count>=self.max_frames:raise ValueError("Frame budget exceeded")
        a=np.asarray(rgb);d=np.asarray(depth_m)
        if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>1280*720:
            raise ValueError("RGB uint8 up to 720p required")
        h,w=a.shape[:2]
        if d.shape!=(h,w) or d.dtype.kind!="f":raise ValueError("Matching floating point depth map required")
        k=np.asarray(intrinsics,float);t=np.asarray(world_to_camera,float)
        if k.shape!=(4,) or not np.isfinite(k).all() or min(k[:2])<=0 or not (0<=k[2]<w and 0<=k[3]<h):
            raise ValueError("Intrinsics fx fy cx cy required")
        if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3]@t[:3,:3].T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-5):
            raise ValueError("Rigid world-to-camera transform required")
        valid=np.isfinite(d)&(d>0)&(d<=self.depth_max)
        if valid.sum()<16:raise ValueError("Insufficient metric depth support")
        clean=np.where(valid,d,0).astype(np.float32)
        o=self.o3d
        image=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(np.ascontiguousarray(a)),o.geometry.Image(np.ascontiguousarray(clean)),depth_scale=1.,depth_trunc=self.depth_max,convert_rgb_to_intensity=False)
        camera=o.camera.PinholeCameraIntrinsic(w,h,*map(float,k))
        self.volume.integrate(image,camera,t)
        self.count+=1
        return {"schema":"votra.open3d-map.v1","integrated_frames":self.count,"valid_depth_fraction":float(valid.mean()),
                "pose_source":pose_source,"pose_verified":False,"metric_accuracy_verified":False,"robot_control_authorized":False}
    def export(self,directory):
        out=Path(directory);out.mkdir(parents=True,exist_ok=False)
        o=self.o3d;cloud=self.volume.extract_point_cloud();mesh=self.volume.extract_triangle_mesh()
        if len(cloud.points)==0 or len(mesh.triangles)==0:raise RuntimeError("Insufficient observations for map")
        mesh.compute_vertex_normals()
        if not o.io.write_point_cloud(str(out/"map.ply"),cloud) or not o.io.write_triangle_mesh(str(out/"mesh.ply"),mesh):raise OSError("Open3D export failed")
        return {"cloud_points":len(cloud.points),"mesh_vertices":len(mesh.vertices),"mesh_triangles":len(mesh.triangles),
                "metric_accuracy_verified":False,"complete_coverage_verified":False}
