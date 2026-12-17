import unittest
import numpy as np
import cv2
from votra.motion_check import estimate, MotionCheck

class MotionTests(unittest.TestCase):
    def test_100_translations(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                rng=np.random.default_rng(seed)
                a=rng.integers(0,256,(144,192,3),dtype=np.uint8)
                a=cv2.GaussianBlur(a,(3,3),0)
                dx,dy=map(int,rng.integers(3,9,2))
                b=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(192,144))
                r=estimate(a,b)
                self.assertEqual(r["status"],"dominant_motion")
                np.testing.assert_allclose(np.array(r["affine"])[:,2],[dx,dy],atol=.8)
                self.assertEqual(estimate(a,a)["status"],"low_image_motion")
    def test_invalidate_metric_history(self):
        from votra.rastreio3d import SpatialTracker
        t=SpatialTracker(fixed_camera=True)
        def scene(z):
            return dict(source="camera",mode="metric_calibrated",regions=[
                dict(bbox_px=[10,10,20,20],center_xyz_m=[0,0,z],label="object")])
        a=t.update(scene(2.),1.)[0]
        b=t.update(scene(2.1),1.5)[0]
        self.assertIsNotNone(b["speed_m_s"])
        t.invalidate_metric_history()
        c=t.update(scene(2.2),2.)[0]
        self.assertEqual(a["track_id"],c["track_id"])
        self.assertIsNone(c["speed_m_s"])
        self.assertIsNotNone(t.update(scene(2.3),2.5)[0]["speed_m_s"])
    def test_unknown_and_reset(self):
        a=np.zeros((64,64,3),np.uint8)
        self.assertEqual(estimate(a,a)["status"],"unknown")
        c=MotionCheck()
        self.assertEqual(c.update(a)["status"],"unknown")
        self.assertEqual(c.update(a[:32])["status"],"unknown")
        with self.assertRaises(ValueError):estimate(a,a[:32])

if __name__=="__main__": unittest.main()
