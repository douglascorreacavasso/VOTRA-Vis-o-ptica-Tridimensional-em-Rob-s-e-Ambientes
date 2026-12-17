import unittest
import numpy as np
from votra.frame_guard import StaticPairGuard, quality

class FrameGuardTest(unittest.TestCase):
    def test_motion_each_camera(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            a=rng.integers(0,100,(40,60,3),dtype=np.uint8)
            b=a.copy(); g=StaticPairGuard()
            self.assertFalse(g.update(a,b)["candidate_for_static_processing"])
            self.assertTrue(g.update(a,b)["candidate_for_static_processing"])
            b[:10,:10]=255
            r=g.update(a,b)
            self.assertEqual(r["status"],"change_detected")
            self.assertFalse(r["candidate_for_static_processing"])
            self.assertFalse(r["hardware_sync_verified"])
            self.assertFalse(r["robot_control_authorized"])
    def test_quality(self):
        r=quality(np.zeros((8,8,3),np.uint8))
        self.assertEqual(r["dark_fraction"],1)
        self.assertEqual(r["laplacian_variance"],0)
    def test_resolution_and_reset(self):
        a=np.zeros((8,8,3),np.uint8); b=np.zeros((9,8,3),np.uint8)
        g=StaticPairGuard();g.update(a,a)
        with self.assertRaises(ValueError): g.update(a,b)
        with self.assertRaises(ValueError): g.update(b,b)
        g.reset();self.assertEqual(g.update(b,b)["status"],"baseline_only")
    def test_invalid(self):
        with self.assertRaises(ValueError): quality(np.zeros((8,8,3)))
        with self.assertRaises(ValueError): StaticPairGuard(max_changed_fraction=float("nan"))
