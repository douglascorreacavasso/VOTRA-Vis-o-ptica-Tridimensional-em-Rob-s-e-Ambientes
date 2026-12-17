"""OTA V5: bounded fusion of static metric observations with supplied camera poses."""
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    def __post_init__(self):
        if not np.isfinite([self.fx,self.fy,self.cx,self.cy]).all() or min(self.fx,self.fy)<=0:
            raise ValueError("Invalid intrinsics")

def rgb_check(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<16:
        raise ValueError("Expected RGB uint8")

def project_depth(depth,camera):
    z=np.asarray(depth,dtype=np.float32)
    z=np.where(np.isfinite(z)&(z>0),z,np.nan)
    y,x=np.indices(z.shape,dtype=np.float32)
    return np.stack(((x-camera.cx)*z/camera.fx,(y-camera.cy)*z/camera.fy,z),axis=-1)



class SceneFusion:
    def __init__(self, voxel_m=.025, max_voxels=250000, max_frames=10000):
        if not np.isfinite(voxel_m) or voxel_m <= 0 or not isinstance(max_voxels,int) or max_voxels<1 or not isinstance(max_frames,int) or max_frames<1:
            raise ValueError('Invalid fusion limits')
        self.voxel_m=voxel_m; self.max_voxels=max_voxels; self.max_frames=max_frames
        self._keys=np.empty((0,3),np.int64); self._sums=np.empty((0,6),float)
        self._hits=np.empty(0,np.int64); self._frames=set()

    def add(self, rgb, depth, camera, world_from_camera, frame_id, *, stride=2, static_mask=None):
        """Metric Z in meters, pose maps camera XYZ to common world XYZ (meters).
        Supply static_mask when moving objects are present. No pose estimation.
        """
        rgb_check(rgb)
        if not isinstance(frame_id,str) or not frame_id or frame_id in self._frames:
            raise ValueError('Frame ID must be unique and nonempty')
        if len(self._frames)>=self.max_frames: raise OverflowError('Frame limit')
        if not isinstance(stride,int) or stride<1: raise ValueError('Invalid stride')
        pose=np.asarray(world_from_camera,dtype=float)
        if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1],atol=1e-8):
            raise ValueError('Invalid homogeneous pose')
        rot=pose[:3,:3]
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rot),1,atol=1e-6):
            raise ValueError('Pose must be a proper rigid transform')
        depth=np.asarray(depth,dtype=np.float32)
        if depth.shape!=rgb.shape[:2]: raise ValueError('Depth shape mismatch')
        if static_mask is not None:
            static_mask=np.asarray(static_mask)
            if static_mask.shape!=depth.shape or static_mask.dtype!=bool: raise ValueError('Expected boolean static mask')
            depth=np.where(static_mask,depth,np.nan)
        xyz=project_depth(depth,camera)[::stride,::stride].reshape(-1,3)
        colors=rgb[::stride,::stride].reshape(-1,3)
        valid=np.isfinite(xyz).all(axis=1)
        pts=xyz[valid].astype(float)@rot.T+pose[:3,3]; colors=colors[valid]
        scaled=pts/self.voxel_m
        if not np.isfinite(scaled).all() or np.any(np.abs(scaled)>1e12): raise ValueError('Coordinates out of range')
        keys,inv,count=np.unique(np.floor(scaled).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
        values=np.column_stack((pts,colors)); sums=np.zeros((len(keys),6),float)
        np.add.at(sums,inv,values)
        sums/=count[:,None]  # each frame contributes at most one mean per voxel
        merged,index=np.unique(np.concatenate((self._keys,keys)),axis=0,return_inverse=True)
        if len(merged)>self.max_voxels: raise OverflowError('Voxel limit; use larger voxels or reset map')
        new_sums=np.zeros((len(merged),6),float); hits=np.zeros(len(merged),np.int64)
        np.add.at(new_sums,index,np.concatenate((self._sums,sums)))
        np.add.at(hits,index,np.concatenate((self._hits,np.ones(len(keys),np.int64))))
        self._keys,self._sums,self._hits=merged,new_sums,hits
        self._frames.add(frame_id)
        return {'sampled_valid':int(valid.sum()),'frame_voxels':len(keys),'map_voxels':len(merged),'frames':len(self._frames)}

    def points(self,min_frames=1):
        if not isinstance(min_frames,int) or min_frames<1: raise ValueError('Invalid support threshold')
        keep=self._hits>=min_frames; hits=self._hits[keep].copy()
        mean=self._sums[keep]/hits[:,None]
        return mean[:,:3],np.rint(mean[:,3:]).clip(0,255).astype(np.uint8),hits

    def export_ply(self,path,min_frames=1):
        pts,rgb,hits=self.points(min_frames)
        with open(path,'w',encoding='ascii') as f:
            f.write(f'ply\nformat ascii 1.0\ncomment Vision common world coordinates meters\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty int observations\nend_header\n')
            np.savetxt(f,np.column_stack((pts,rgb,hits)),fmt='%.6f %.6f %.6f %d %d %d %d')
        return len(pts)
