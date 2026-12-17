import tempfile
import unittest
from pathlib import Path
import numpy as np
from votra.cena3d import Camera
from votra.local_map import LocalMap
from votra.memoria3d import SpatialMemory

class LocalMapTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((32,32,3),100,np.uint8)
        self.z=np.full((32,32),2.,np.float32)
        self.cam=Camera(100,100,16,16)
    def relative(self,frame,dx=.1):
        p=np.eye(4);p[0,3]=dx
        return dict(reference_frame=frame-1,current_frame=frame,accepted=True,
                    status="candidate_relative_pose",reference_from_current=p.tolist())
    def test_chain_and_checkpoint(self):
        m=LocalMap(voxel_m=.08,stride=1)
        self.assertEqual(m.update(self.rgb,self.z,self.cam,0,{})["frames"],1)
        for i in range(1,4):m.update(self.rgb,self.z,self.cam,i,self.relative(i))
        self.assertAlmostEqual(m.world[0,3],.3)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"map";r=m.export(out)
            self.assertEqual(r["frames"],4)
            self.assertGreater(r["multiple_view_voxels"],0)
            restored=SpatialMemory.load(out/"mapa.npz",expected_map_id="votra-local")
            for a,b in zip(restored.points(),m.memory.points()):np.testing.assert_array_equal(a,b)
            with self.assertRaises(FileExistsError):m.export(out)
    def test_gap_never_reanchors_or_adds(self):
        m=LocalMap();m.update(self.rgb,self.z,self.cam,0,{})
        r=m.update(self.rgb,self.z,self.cam,1,dict(accepted=False))
        self.assertEqual(r["reason"],"pose_chain_interrupted")
        self.assertEqual(m.update(self.rgb,self.z,self.cam,2,self.relative(2))["frames"],1)
    def test_actual_pose_chain(self):
        import cv2
        from votra.relative_pose import RelativePose
        cam=Camera(220,220,160,120)
        a=cv2.GaussianBlur(np.random.default_rng(17).integers(0,256,(240,320,3),dtype=np.uint8),(3,3),0)
        z=np.full((240,320),2.,np.float32)
        p=RelativePose();m=LocalMap(voxel_m=.08)
        for i in range(3):
            b=cv2.warpAffine(a,np.float32([[1,0,8*i],[0,1,0]]),(320,240))
            r=p.update(b,z,cam,i)
            self.assertEqual(m.update(b,z,cam,i,r)["frames"],i+1,r)
        self.assertAlmostEqual(m.world[0,3],-16*2/220,delta=.075)
        self.assertGreater(len(m.memory.points(2)[0]),0)
        # A blank frame is not assigned a new origin.
        b=np.zeros_like(a);r=p.update(b,z,cam,3)
        self.assertEqual(m.update(b,z,cam,3,r)["reason"],"pose_chain_interrupted")
    def test_changed_calibration(self):
        m=LocalMap();m.update(self.rgb,self.z,self.cam,0,{})
        self.assertEqual(m.update(self.rgb,self.z,Camera(110,100,16,16),1,self.relative(1))["reason"],"calibration_or_resolution_changed")
    def test_invalid_pose_and_capacity(self):
        m=LocalMap();m.update(self.rgb,self.z,self.cam,0,{})
        r=self.relative(1);r["reference_from_current"][0][0]=-1
        self.assertEqual(m.update(self.rgb,self.z,self.cam,1,r)["reason"],"invalid_pose")
        m=LocalMap(max_frames=1);m.update(self.rgb,self.z,self.cam,0,{})
        self.assertEqual(m.update(self.rgb,self.z,self.cam,1,self.relative(1))["reason"],"capacity_reached")
        self.assertEqual(m.summary()["frames"],1)

if __name__=="__main__":unittest.main()
