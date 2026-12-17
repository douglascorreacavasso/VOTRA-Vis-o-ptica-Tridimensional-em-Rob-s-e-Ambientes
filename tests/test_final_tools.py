import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from vision_common.final_tools import multiview,bridge,depth_check,learn
from vision_common.surface_reconstruction import run
from vision_common import experience
class FinalTests(unittest.TestCase):
    def test_bridge_and_depth(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);Image.new("RGB",(40,32),(100,80,60)).save(p/"a.png");np.save(p/"z.npy",np.full((32,40),2.,np.float32))
            run(p/"a.png",p/"surface",depth=p/"z.npy",intrinsics=[40,40,20,16],stride=4)
            bridge(p/"surface",p/"game")
            a=json.loads((p/"game/reference.json").read_text());self.assertFalse(a["collision_enabled"]);self.assertGreater(len(a["faces"]),0)
            self.assertEqual(depth_check(p/"check")["valid_points"],38398)
            with (p/"surface/geometry.npz").open("ab") as f:f.write(b"tamper")
            with self.assertRaises(ValueError):bridge(p/"surface",p/"bad")
            self.assertFalse((p/"bad").exists())
    def test_multiview(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);views=[]
            for i in range(2):
                Image.new("RGB",(40,32),(100+i,80,60)).save(p/f"{i}.png")
                np.save(p/f"{i}.npy",np.full((32,40),2.,np.float32))
                pose=np.eye(4);pose[0,3]=i*.1;pose[2,3]=-2
                views.append(dict(id=str(i),rgb=f"{i}.png",depth=f"{i}.npy",intrinsics=[40,40,20,16],world_from_camera=pose.tolist()))
            m=dict(units="m",depth_kind="optical_z_m",static_scene_declared=True,target_xyz_m=[0,0,0],views=views)
            (p/"views.json").write_text(json.dumps(m))
            r=multiview(p/"views.json",p/"out")
            self.assertEqual(len(r["views"]),2);self.assertFalse(r["solid_verified"]);self.assertTrue((p/"out/view-01/surface.obj").is_file())
            with self.assertRaises(FileExistsError):multiview(p/"views.json",p/"out")
    def test_learning(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=[]
            for group in ["train","hold"]:
                for i,label in enumerate(["paper","wood","metal","plastic"]):
                    x=np.zeros(537);x[i]=1
                    rows.append(dict(pixel_sha256=("%064x"%(len(rows)+1)),material=label,group=group,verified=True,projects=["OTA"],features=x.tolist()))
            experience.save(p/"bundle.json",dict(schema=experience.SCHEMA,feature_version=1,records=rows))
            r=learn(p/"bundle.json",p/"model",["hold"],epochs=10)
            self.assertFalse(r["deployment_approved"]);self.assertFalse(r["minimum_review_gate"]);self.assertEqual(r["validation"]["validation_examples"],4)

    def test_atomic_json_transient_lock(self):
        from unittest.mock import patch
        from vision_common.media_mining import write_json
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"progress.json";p.write_text("{}")
            replace=Path.replace;calls=[]
            def temporary_lock(self,target):
                calls.append(target)
                if len(calls)==1:raise PermissionError("temporary lock")
                return replace(self,target)
            with patch.object(Path,"replace",temporary_lock):
                write_json(p,{"percent":100})
            self.assertEqual(json.loads(p.read_text())["percent"],100)
            self.assertEqual(len(calls),2)
