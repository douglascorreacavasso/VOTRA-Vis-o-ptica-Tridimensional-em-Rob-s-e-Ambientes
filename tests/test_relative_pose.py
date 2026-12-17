import unittest
from unittest.mock import patch
import cv2
import numpy as np
from votra.cena3d import Camera
from votra.relative_pose import RelativePose

class PoseTests(unittest.TestCase):
    def setUp(self):
        self.camera=Camera(220,220,160,120)
        self.rgb=np.random.default_rng(17).integers(0,256,(240,320,3),dtype=np.uint8)
        self.rgb=cv2.GaussianBlur(self.rgb,(3,3),0)
        self.z=np.full((240,320),2.,np.float32)
    def test_real_orb_pnp_on_rendered_translation(self):
        p=RelativePose()
        self.assertEqual(p.update(self.rgb,self.z,self.camera,0)["status"],"unknown")
        b=cv2.warpAffine(self.rgb,np.float32([[1,0,8],[0,1,0]]),(320,240))
        r=p.update(b,self.z,self.camera,1)
        self.assertEqual(r["status"],"candidate_relative_pose",r)
        np.testing.assert_allclose(np.array(r["reference_from_current"])[:3,3],[-8*2/220,0,0],atol=.045)
        self.assertGreaterEqual(r["depth_check_support"],.7)
    def test_reject_depth_disagreement_and_gap(self):
        p=RelativePose();p.update(self.rgb,self.z,self.camera,0)
        with patch("votra.relative_pose.estimate_pose",return_value=dict(accepted=True,reference_from_current=np.eye(4))):
            r=p.update(self.rgb,self.z*2,self.camera,1)
            self.assertEqual(r["reason"],"current_depth_inconsistent")
            self.assertIsNone(r["reference_from_current"])
        self.assertEqual(p.update(self.rgb,self.z,self.camera,3)["reason"],"no_comparable_previous_frame")
        self.assertEqual(p.update(self.rgb,None,self.camera,4)["reason"],"metric_depth_and_calibration_required")
    def test_unknown_texture_and_coverage(self):
        p=RelativePose();a=np.zeros_like(self.rgb)
        p.update(a,self.z,self.camera,0)
        self.assertEqual(p.update(a,self.z,self.camera,1)["reason"],"insufficient_texture")
        z=np.full_like(self.z,np.nan)
        self.assertEqual(p.update(a,z,self.camera,2)["reason"],"insufficient_metric_coverage")

if __name__=="__main__":unittest.main()
