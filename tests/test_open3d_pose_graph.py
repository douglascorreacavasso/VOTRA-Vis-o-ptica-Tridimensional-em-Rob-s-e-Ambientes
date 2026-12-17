import unittest
import numpy as np
try:
    import open3d
except ImportError:
    open3d=None
from votra.open3d_pose_graph import optimize
def pose(x):
    p=np.eye(4);p[0,3]=x;return p
def edge(i,j,x,uncertain=False):
    return {"source":i,"target":j,"source_to_target":pose(x),"information":np.eye(6)*100,"uncertain":uncertain}
@unittest.skipIf(open3d is None,"Optional Open3D")
class PoseGraphTest(unittest.TestCase):
    def test_native_refinement(self):
        initial=[pose(0),pose(1.1),pose(2.2),pose(3.3)]
        edges=[edge(0,1,-1),edge(1,2,-1),edge(2,3,-1),edge(0,3,-3,True)]
        r=optimize(initial,edges)
        self.assertLess(sum(x["translation_residual_m"] for x in r["residuals_after"]),.01)
        np.testing.assert_allclose(np.asarray(r["camera_to_world_candidates"])[:,0,3],[0,1,2,3],atol=.01)
        self.assertFalse(r["global_pose_verified"])
        self.assertEqual(r["loop_constraints_supplied"],1)
    def test_missing_chain(self):
        with self.assertRaises(ValueError):optimize([pose(0),pose(1),pose(2)],[edge(0,1,-1)])
    def test_invalid_information(self):
        e=edge(0,1,-1);e["information"]=np.zeros((6,6))
        with self.assertRaises(ValueError):optimize([pose(0),pose(1)],[e])
