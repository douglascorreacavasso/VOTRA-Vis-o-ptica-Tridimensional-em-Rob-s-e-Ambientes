import unittest
import cv2
import numpy as np
from votra.cena3d import Camera
from votra.relocalization import locate

class RelocalizationTests(unittest.TestCase):
    def setUp(self):
        self.a=cv2.GaussianBlur(np.random.default_rng(17).integers(0,256,(240,320,3),dtype=np.uint8),(3,3),0)
        self.b=cv2.warpAffine(self.a,np.float32([[1,0,8],[0,1,0]]),(320,240))
        self.z=np.full((240,320),2.,np.float32);self.cam=Camera(220,220,160,120)
        p=np.eye(4);p[0,3]=-8*2/220
        self.keys=[(0,self.a,self.z,self.cam,np.eye(4)),(10,self.b,self.z,self.cam,p)]
    def test_two_agreeing_actual_references(self):
        r=locate(self.a,self.z,self.cam,30,self.keys)
        self.assertEqual(r["status"],"relocalization_candidate",r)
        self.assertEqual(set(r["reference_frames"]),{0,10})
        self.assertLess(np.linalg.norm(np.asarray(r["world_from_camera"])[:3,3]),.05)
        self.assertFalse(r["map_resumed"])
    def test_conflicting_references_and_missing_texture(self):
        bad=np.eye(4);bad[0,3]=1.
        keys=[self.keys[0],(10,self.b,self.z,self.cam,bad)]
        r=locate(self.a,self.z,self.cam,30,keys)
        self.assertEqual(r["reason"],"inconsistent_reference_poses",r)
        self.assertIsNone(r["world_from_camera"])
        self.assertEqual(locate(np.zeros_like(self.a),self.z,self.cam,30,self.keys)["reason"],"fewer_than_two_verified_references")
        self.assertEqual(locate(self.a,self.z,self.cam,30,self.keys[:1])["reason"],"fewer_than_two_verified_references")

if __name__=="__main__":unittest.main()
