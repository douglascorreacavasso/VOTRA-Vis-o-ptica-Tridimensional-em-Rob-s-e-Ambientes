import unittest
import numpy as np
from votra.sensor_fusion import fuse

def obs(sensor,p,c,t=1.,u=.001):
    return {"sensor_id":sensor,"clock_domain":"declared_clock","coordinate_frame":"declared_world",
            "target_candidate":"object-1","metric_calibrated":True,"position_m":p,
            "covariance_m2":c,"timestamp_s":t,"timestamp_uncertainty_s":u}
class FusionTest(unittest.TestCase):
    def test_equal_covariance_no_false_precision(self):
        for seed in range(30):
            p=np.random.default_rng(seed).uniform(1,2,3)
            P=np.eye(3)*.01
            r=fuse(obs("A",p,P),obs("B",p+.01,P))
            self.assertEqual(r["status"],"conditional_fusion_candidate")
            np.testing.assert_allclose(r["covariance_m2"],P,atol=1e-10)
            self.assertTrue(np.all(np.asarray(r["position_m"])>=p-1e-10))
            self.assertTrue(np.all(np.asarray(r["position_m"])<=p+.01+1e-10))
            self.assertFalse(r["robot_control_authorized"])
    def test_complementary_uncertainty(self):
        a=obs("A",[0,0,2],np.diag([.01,1.,.05]))
        b=obs("B",[0,0,2],np.diag([1.,.01,.05]))
        r=fuse(a,b)
        self.assertGreater(r["weight_first"],.1)
        self.assertLess(r["weight_first"],.9)
        self.assertLess(np.trace(r["covariance_m2"]),1.06)
    def test_disagreement_and_time(self):
        P=np.eye(3)*.01
        a=obs("A",[0,0,2],P)
        self.assertEqual(fuse(a,obs("B",[3,0,2],P))["status"],"spatial_disagreement")
        r=fuse(a,obs("B",[0,0,2],P,t=1.1))
        self.assertEqual(r["status"],"timing_incompatible")
        self.assertIsNone(r["position_m"])
    def test_invalid(self):
        P=np.eye(3)*.01;a=obs("A",[0,0,2],P)
        with self.assertRaises(ValueError):fuse(a,a)
        with self.assertRaises(ValueError):fuse(a,obs("B",[0,0,2],np.zeros((3,3))))
        with self.assertRaises(ValueError):fuse(a,{**obs("B",[0,0,2],P),"coordinate_frame":"other"})
