import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from vision_common.orbit import run
from vision_common.coverage import assess

def fixture(root,angles):
    yy,xx=np.mgrid[:64,:64];fx=fy=55.;cx=cy=31.5
    rays=np.stack(((xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)),axis=-1)
    views=[]
    for i,angle in enumerate(angles):
        a=np.radians(angle);d=np.array([np.cos(a),0,np.sin(a)])
        zaxis=-d;yaxis=np.array([0,1.,0]);xaxis=np.cross(yaxis,zaxis)
        rot=np.column_stack((xaxis,yaxis,zaxis));origin=2.5*d
        pose=np.eye(4);pose[:3,:3]=rot;pose[:3,3]=origin
        direction=rays@rot.T
        # Exact front intersection of optical ray and sphere of radius 0.7 m.
        A=(direction*direction).sum(axis=2);B=2*(direction*origin).sum(axis=2);C=origin@origin-.7**2
        disc=B*B-4*A*C
        depth=np.full(A.shape,np.nan,np.float32);ok=disc>=0
        depth[ok]=((-B[ok]-np.sqrt(disc[ok]))/(2*A[ok])).astype(np.float32)
        rgb=np.full((64,64,3),[90,140,210],np.uint8)
        img=root/f"{i}.png";dep=root/f"{i}.npy"
        Image.fromarray(rgb).save(img);np.save(dep,depth)
        views.append(dict(id=str(i),rgb=img.name,depth=dep.name,intrinsics=[fx,fy,cx,cy],world_from_camera=pose.tolist()))
    spec=dict(units="m",depth_kind="optical_z_m",static_scene_declared=True,target_xyz_m=[0,0,0],views=views)
    m=root/"views.json";m.write_text(json.dumps(spec))
    return m,spec

class OrbitTests(unittest.TestCase):
    def test_real_analytic_36_view_fusion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m,spec=fixture(root,range(5,360,10))
            r=run(m,root/"orbit",.05,1)
            self.assertEqual(r["coverage"]["occupied_sectors"],36)
            self.assertGreater(r["observed_voxels"],200)
            self.assertGreater(r["multiple_view_voxels"],100)
            with np.load(root/"orbit"/"observacoes.npz",allow_pickle=False) as f:
                err=np.abs(np.linalg.norm(f["xyz_m"],axis=1)-.7)
                self.assertLess(float(err.max()),.025)
            self.assertFalse(r["full_surface_reconstruction_verified"])
            partial=assess([v["world_from_camera"] for v in spec["views"][:18]],[0,0,0])
            self.assertEqual(partial["occupied_sectors"],18)
    def test_relative_depth_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m,spec=fixture(root,[5,15]);spec["depth_kind"]="relative"
            m.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):run(m,root/"bad")
            self.assertFalse((root/"bad").exists())

if __name__=="__main__":unittest.main()
