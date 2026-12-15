"""OTA V8: persistent, bounded metric scene memory; no automatic place recognition."""
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .fusao3d import SceneFusion


class SpatialMemory(SceneFusion):
    def __init__(self, map_id, voxel_m=.025, max_voxels=250000, max_frames=10000):
        if not isinstance(map_id,str) or not map_id.strip() or len(map_id)>128:
            raise ValueError('Invalid map ID')
        if not 1<=max_voxels<=1000000 or not 1<=max_frames<=100000:
            raise ValueError('Memory capacity exceeds checkpoint limits')
        super().__init__(voxel_m,max_voxels,max_frames)
        self.map_id=map_id

    def add(self,rgb,depth,camera,world_from_camera,frame_id,**kwargs):
        if not isinstance(frame_id,str) or len(frame_id)>128:
            raise ValueError('Invalid frame ID')
        return super().add(rgb,depth,camera,world_from_camera,frame_id,**kwargs)

    def nearby(self,center_m,radius_m,min_frames=1):
        """Query observed voxels by distance, not free space or object identity."""
        center=np.asarray(center_m,dtype=float)
        if center.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(radius_m) or radius_m<=0:
            raise ValueError('Invalid spatial query')
        xyz,rgb,hits=self.points(min_frames)
        distance=np.linalg.norm(xyz-center,axis=1); keep=np.flatnonzero(distance<=radius_m)
        keep=keep[np.argsort(distance[keep],kind='stable')]
        return xyz[keep],rgb[keep],hits[keep],distance[keep]

    def save(self,path):
        """Write a complete checkpoint atomically; a single writer is required."""
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        temp=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                temp=f.name
                np.savez_compressed(f,version=np.array(1),map_id=np.array(self.map_id),
                    voxel_m=np.array(self.voxel_m),limits=np.array([self.max_voxels,self.max_frames],np.int64),
                    keys=self._keys,sums=self._sums,hits=self._hits,frames=np.array(sorted(self._frames),dtype='U128'))
                f.flush(); os.fsync(f.fileno())
            os.replace(temp,path)
        finally:
            if temp is not None and os.path.exists(temp): os.unlink(temp)

    @classmethod
    def load(cls,path,*,expected_map_id):
        """Restore trusted local checkpoints only; reject corrupt or mismatched state."""
        fields={'version','map_id','voxel_m','limits','keys','sums','hits','frames'}
        with zipfile.ZipFile(path) as archive:
            members=archive.infolist()
            if len(members)!=len(fields) or {m.filename for m in members}!={x+'.npy' for x in fields} or sum(m.file_size for m in members)>150_000_000:
                raise ValueError('Invalid checkpoint archive')
        with np.load(path,allow_pickle=False) as d:
            if d['version'].shape!=() or d['version'].item()!=1 or d['map_id'].shape!=() or d['map_id'].item()!=expected_map_id:
                raise ValueError('Checkpoint version or map ID mismatch')
            limits=d['limits']
            if limits.shape!=(2,) or limits.dtype!=np.int64 or d['voxel_m'].shape!=():
                raise ValueError('Invalid checkpoint limits')
            m=cls(expected_map_id,float(d['voxel_m']),*map(int,limits))
            keys,sums,hits,frames=(d[x] for x in ('keys','sums','hits','frames'))
        n=len(keys) if keys.ndim==2 else -1
        if not 0<=n<=m.max_voxels or keys.shape!=(n,3) or keys.dtype!=np.int64 or sums.shape!=(n,6) or sums.dtype!=np.float64 or hits.shape!=(n,) or hits.dtype!=np.int64:
            raise ValueError('Invalid voxel arrays')
        if frames.ndim!=1 or frames.dtype.kind!='U' or len(frames)>m.max_frames:
            raise ValueError('Invalid frame array')
        ids=set(frames.tolist())
        if len(ids)!=len(frames) or any(not x or len(x)>128 for x in ids):
            raise ValueError('Invalid frame IDs')
        if np.any(hits<1) or np.any(hits>len(ids)) or not np.isfinite(sums).all() or np.any(keys<-10**12) or np.any(keys>10**12) or len(np.unique(keys,axis=0))!=n:
            raise ValueError('Invalid voxel state')
        mean=sums/hits[:,None]
        if np.any(mean[:,3:]<0) or np.any(mean[:,3:]>255+1e-8) or np.any(np.abs(mean[:,:3]/m.voxel_m-keys-.5)>.500001):
            raise ValueError('Voxel values inconsistent with keys')
        m._keys,m._sums,m._hits,m._frames=keys,sums,hits,ids
        return m
