import unittest
import numpy as np
from votra.trajectory_evidence import estimate
def sample(t,x,y,z=None,identity=1):
    return {"timestamp":t,"track_id":identity,"center_px":[x,y],"center_xyz_m":z,
            "depth_status":"candidate_metric_surface" if z is not None else "unknown"}
class TrajectoryTest(unittest.TestCase):
    def test_velocity_and_direction(self):
        for seed in range(100):
            rng=np.random.default_rng(seed);vx,vy=rng.uniform(-3,3,2)
            rows=[sample(i,20+vx*i,20+vy*i) for i in range(5)]
            r=estimate(rows)
            np.testing.assert_allclose(r["pixel_estimate"]["velocity"],[vx,vy],atol=1e-10)
            self.assertEqual(r["pixel_estimate"]["velocity_unit"],"px/frame")
            self.assertIsNone(r["metric_estimate"])
    def test_metric_conditional(self):
        rows=[sample(i*.2,10+i,20,[i*.1,0,2.]) for i in range(5)]
        r=estimate(rows,time_basis="declared_exposure_seconds",fixed_camera=True,calibrated_metric=True)
        np.testing.assert_allclose(r["metric_estimate"]["velocity"],[.5,0,0],atol=1e-10)
        self.assertFalse(r["physical_velocity_verified"])
        self.assertIsNone(estimate(rows,time_basis="declared_exposure_seconds")["metric_estimate"])
        self.assertIsNone(estimate(rows,fixed_camera=True,calibrated_metric=True)["metric_estimate"])
    def test_gap_and_stationary(self):
        rows=[sample(i,10,10) for i in (0,1,2,5,6)]
        self.assertIsNone(estimate(rows)["pixel_estimate"])
        r=estimate([sample(i,10,10) for i in range(3)])
        self.assertIsNone(r["pixel_estimate"]["direction_unit"])
        self.assertEqual(r["pixel_estimate"]["speed"],0)
    def test_validation(self):
        with self.assertRaises(ValueError):estimate([sample(0,1,2),sample(0,1,2)])
        with self.assertRaises(ValueError):estimate([sample(0,1,2),sample(1,1,2,identity=2)])
        self.assertIsNone(estimate([])["pixel_estimate"])
