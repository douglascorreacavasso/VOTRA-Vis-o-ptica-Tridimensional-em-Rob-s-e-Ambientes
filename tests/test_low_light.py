import unittest
import cv2
import numpy as np
from votra.low_light import enhance
class LowLightTests(unittest.TestCase):
    def test_dark_preview_and_original_preserved(self):
        for seed in range(8):
            a=np.random.default_rng(seed).integers(12,38,(64,80,3),dtype=np.uint8)
            copy=a.copy()
            r=enhance(a)
            self.assertEqual(r["status"],"enhanced_preview_candidate")
            self.assertEqual(r["preview"].shape,a.shape)
            self.assertEqual(r["preview"].dtype,np.uint8)
            self.assertGreater(cv2.cvtColor(r["preview"],cv2.COLOR_RGB2GRAY).mean(),cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).mean())
            self.assertLessEqual(r["gain"],3)
            self.assertTrue(np.array_equal(a,copy))
            self.assertFalse(r["metric_depth_authorized"])
    def test_black_and_normal(self):
        for value,status in ((0,"insufficient_signal"),(130,"no_enhancement_needed")):
            a=np.full((32,32,3),value,np.uint8)
            r=enhance(a)
            self.assertEqual(r["status"],status)
            self.assertTrue(np.array_equal(a,r["preview"]))
    def test_invalid(self):
        with self.assertRaises(ValueError):enhance(np.zeros((8,8,3),np.uint8))
        with self.assertRaises(ValueError):enhance(np.zeros((32,32,3),np.uint8),max_gain=100)
