import unittest
from unittest.mock import patch
import numpy as np
from votra.segmentation import segment_box
from votra.engine import describe_objects,Engine
from votra.cena3d import Camera
from votra.memory import ObservationMemory


class Tests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((64,64,3),np.uint8)
        self.det=[dict(label="object",score=.9,xyxy=[16,16,48,48])]
        self.cam=Camera(100,100,32,32)
    def test_small_mask_rejected(self):
        self.assertIsNone(segment_box(self.rgb,(2,2,5,5))[0])
    def test_full_box_rejected(self):
        self.assertIsNone(segment_box(self.rgb,(0,0,64,64))[0])
    def test_mask_uses_visible_surface_not_background(self):
        mask=np.zeros((32,32),bool);mask[:, :12]=True
        z=np.full((64,64),5.);z[16:48,16:28]=2.
        with patch("votra.engine.segment_box",return_value=(mask,"appearance_candidate")):
            r=describe_objects(self.rgb,self.det,depth=z,camera=self.cam,segment=True)["regions"][0]
        self.assertEqual(r["distance_m"],2.)
        self.assertGreater(r["range_m"],2.)
        self.assertIsNotNone(r["visible_extent_xyz_m"])
        self.assertEqual(r["depth_coverage"],1.)
        self.assertTrue(r["silhouette_px"])
    def test_fallback_explicit(self):
        with patch("votra.engine.segment_box",return_value=(None,"weak_mask_support")):
            r=describe_objects(self.rgb,self.det,depth=np.full((64,64),2.),camera=self.cam,segment=True)["regions"][0]
        self.assertEqual(r["geometry_basis"],"central_box_patch_not_object_mask")
        self.assertEqual(r["segmentation_status"],"weak_mask_support")
        self.assertIsNone(r["visible_extent_xyz_m"])
    def test_relative_no_metric(self):
        with patch("votra.engine.segment_box",return_value=(np.ones((32,32),bool),"appearance_candidate")):
            r=describe_objects(self.rgb,self.det,relative=np.arange(4096).reshape(64,64),segment=True)["regions"][0]
        self.assertIsNone(r["range_m"])
        self.assertIsNone(r["visible_extent_xyz_m"])
    def test_memory_not_observed_then_reappears(self):
        m=ObservationMemory()
        scene=dict(regions=[dict(label="chair",bbox_px=[1,2,3,4])],tracks=[dict(track_id=1)])
        empty=dict(regions=[],tracks=[])
        self.assertEqual(m.update(scene,1)["events"][0]["event"],"first_observation")
        a=m.update(empty,2)
        self.assertEqual(a["events"][0]["event"],"not_observed")
        self.assertIsNone(a["missing"][0]["current_position"])
        self.assertEqual(m.update(scene,3)["events"][0]["event"],"track_observed_again")
    def test_memory_expires(self):
        m=ObservationMemory(max_missing_frames=1)
        scene=dict(regions=[dict(label="chair",bbox_px=[1,2,3,4])],tracks=[dict(track_id=1)])
        empty=dict(regions=[],tracks=[])
        m.update(scene,1);m.update(empty,2)
        self.assertEqual(m.update(empty,3)["missing"],[])
    def test_engine_integration(self):
        class Detector:
            def predict(self,rgb,threshold=.65):return [dict(label="chair",score=.9,xyxy=[8,8,24,24])]
        e=Engine(Detector())
        scene,_=e.process(self.rgb,1)
        self.assertEqual(scene["observation_memory"]["events"][0]["event"],"first_observation")

if __name__=="__main__":unittest.main()
