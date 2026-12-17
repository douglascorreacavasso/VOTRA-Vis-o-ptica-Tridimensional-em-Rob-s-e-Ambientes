import unittest
import cv2
import numpy as np
from votra.cena3d import Camera
from votra.revisit import RevisitCheck

class RevisitTests(unittest.TestCase):
    def setUp(self):
        self.a=cv2.GaussianBlur(np.random.default_rng(17).integers(0,256,(240,320,3),dtype=np.uint8),(3,3),0)
        self.z=np.full((240,320),2.,np.float32);self.cam=Camera(220,220,160,120)
    def test_real_revisit_and_residual(self):
        c=RevisitCheck(interval=1,min_gap=2)
        w=np.eye(4)
        self.assertEqual(c.update(self.a,self.z,self.cam,0,w)["status"],"no_verified_revisit")
        b=cv2.warpAffine(self.a,np.float32([[1,0,8],[0,1,0]]),(320,240))
        c.update(b,self.z,self.cam,1,w)
        w[0,3]=.12
        r=c.update(self.a,self.z,self.cam,2,w)
        self.assertEqual(r["status"],"revisit_candidate",r)
        self.assertEqual(r["reference_frame"],0)
        self.assertAlmostEqual(r["translation_residual_m"],.12,delta=.04)
        self.assertFalse(r["map_corrected"])
    def test_blank_rejected_and_capacity(self):
        c=RevisitCheck(interval=1,min_gap=1,max_keys=2);w=np.eye(4)
        c.update(self.a,self.z,self.cam,0,w)
        b=np.zeros_like(self.a)
        self.assertEqual(c.update(b,self.z,self.cam,1,w)["status"],"no_verified_revisit")
        c.update(b,self.z,self.cam,2,w)
        self.assertEqual(len(c.keys),2)
        with self.assertRaises(ValueError):c.update(b,self.z,self.cam,2,w)

if __name__=="__main__":unittest.main()
