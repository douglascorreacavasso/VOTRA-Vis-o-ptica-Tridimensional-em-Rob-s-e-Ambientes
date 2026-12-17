import unittest
import numpy as np
try:
    import open3d
except ImportError:
    open3d=None
from votra.open3d_registration import align

@unittest.skipIf(open3d is None,"Optional Open3D")
class RegistrationTest(unittest.TestCase):
    def test_real_icp(self):
        rng=np.random.default_rng(9)
        a=rng.uniform(0,1,(1200,3))*[1,.7,.4]
        shift=np.array([.04,-.03,.025]);b=a+shift
        seed=np.eye(4);seed[:3,3]=shift+[.008,0,0]
        r=align(a,b,seed,voxel_m=.01,max_distance_m=.06,max_rmse_m=.025)
        self.assertEqual(r["status"],"alignment_candidate")
        np.testing.assert_allclose(np.array(r["source_to_target"])[:3,3],shift,atol=.005)
        self.assertFalse(r["global_pose_verified"])
    def test_reject_disjoint(self):
        a=np.random.default_rng(4).uniform(0,1,(300,3))
        r=align(a,a+4,np.eye(4))
        self.assertEqual(r["status"],"insufficient_alignment")
        self.assertIsNone(r["source_to_target"])
    def test_invalid_seed(self):
        a=np.zeros((100,3))
        with self.assertRaises(ValueError):align(a,a,np.eye(4)*2)
