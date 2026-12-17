import unittest
import numpy as np
try:
    import open3d
except ImportError:
    open3d=None
from votra.open3d_obstacles import inspect

@unittest.skipIf(open3d is None,"Optional Open3D")
class ObstacleTest(unittest.TestCase):
    def test_actual_plane_and_clusters(self):
        x,y=np.meshgrid(np.linspace(-1,1,35),np.linspace(-1,1,35))
        floor=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        r=np.random.default_rng(2)
        a=r.uniform([-.7,-.2,.25],[-.4,.1,.5],(350,3))
        b=r.uniform([.4,.3,.3],[.7,.6,.6],(350,3))
        report=inspect(np.vstack([floor,a,b]))
        self.assertIsNotNone(report["horizontal_surface_candidate"])
        self.assertEqual(len(report["clusters"]),2)
        self.assertFalse(report["free_space_verified"])
        self.assertFalse(report["robot_control_authorized"])
    def test_reject_invalid_axis(self):
        with self.assertRaises(ValueError):inspect(np.zeros((100,3)),up_axis=(0,0,2))
