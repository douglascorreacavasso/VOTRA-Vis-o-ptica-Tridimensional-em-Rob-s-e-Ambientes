"""Bounded local map from accepted consecutive relative poses. No relocalization."""
import json
from pathlib import Path
import tempfile
import shutil
import numpy as np
from .memoria3d import SpatialMemory
from .visao3d import rgb_check


class LocalMap:
    def __init__(self,map_id="votra-local",voxel_m=.05,max_voxels=250000,max_frames=300,stride=4):
        if type(stride) is not int or stride<1:raise ValueError("Invalid stride")
        self.memory=SpatialMemory(map_id,voxel_m,max_voxels,max_frames)
        self.stride=stride
        self.last=None
        self.world=None
        self.camera=None
        self.shape=None
        self.stopped=None
        self.trajectory=[]
        self.revisit_reports=[]
        self.relocalization_reports=[]

    def update(self,rgb,depth,camera,frame_id,relative):
        if self.stopped:return self.summary()
        rgb_check(rgb)
        if type(frame_id) is not int or frame_id<0:raise ValueError("Invalid frame ID")
        z=np.asarray(depth)
        if camera is None or z.shape!=rgb.shape[:2]:
            self.stopped="metric_depth_required";return self.summary()
        valid=np.isfinite(z)&(z>0)
        if valid.mean()<.15 or not valid[::self.stride,::self.stride].any():
            self.stopped="insufficient_depth";return self.summary()
        if self.last is None:
            world=np.eye(4)
        else:
            if camera!=self.camera or rgb.shape!=self.shape:
                self.stopped='calibration_or_resolution_changed';return self.summary()
            if (frame_id!=self.last+1 or relative.get("reference_frame")!=self.last or
                relative.get("current_frame")!=frame_id or relative.get("accepted") is not True or
                relative.get("status")!="candidate_relative_pose"):
                self.stopped="pose_chain_interrupted";return self.summary()
            delta=np.asarray(relative["reference_from_current"],float)
            if (delta.shape!=(4,4) or not np.isfinite(delta).all() or not np.allclose(delta[3],[0,0,0,1])
                or not np.allclose(delta[:3,:3].T@delta[:3,:3],np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(delta[:3,:3]),1,atol=1e-6)):
                self.stopped="invalid_pose";return self.summary()
            world=self.world@delta
        try:
            self.memory.add(rgb,z,camera,world,str(frame_id),stride=self.stride,static_mask=valid)
        except OverflowError:
            self.stopped="capacity_reached";return self.summary()
        self.world,self.last=world,frame_id
        self.camera,self.shape=camera,rgb.shape
        self.trajectory.append(dict(frame=frame_id,world_from_camera=world.tolist()))
        return self.summary()

    def summary(self):
        return dict(status="stopped" if self.stopped else ("mapping" if self.trajectory else "empty"),
                    reason=self.stopped,frames=len(self.trajectory),last_frame=self.last,
                    world_from_camera=self.world.tolist() if self.world is not None else None,
                    basis="declared_static_scene_consecutive_pose_chain",
                    drift="unmeasured",loop_closure=False)

    def export(self,out):
        """Save a new checkpoint bundle; previous data cannot be overwritten."""
        if not self.trajectory:raise ValueError("No accepted map observations")
        out=Path(out).resolve()
        if out.exists():raise FileExistsError(out)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=Path(tempfile.mkdtemp(prefix=".votra-map-",dir=out.parent))
        try:
            self.memory.save(tmp/"mapa.npz")
            n=self.memory.export_ply(tmp/"observados.ply")
            shared=self.memory.export_ply(tmp/"multivista.ply",2)
            report=dict(self.summary(),map_id=self.memory.map_id,voxel_m=self.memory.voxel_m,
                        observed_voxels=n,multiple_view_voxels=shared,trajectory=self.trajectory,
                        resume_live_mapping=False,revisit_diagnostics=self.revisit_reports,relocalization_diagnostics=self.relocalization_reports)
            (tmp/"mapa.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            if out.exists():raise FileExistsError(out)
            tmp.rename(out)
            return report
        finally:
            if tmp.exists():shutil.rmtree(tmp)
