import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import open3d
except ImportError:
    open3d=None
from votra.open3d_mapping import RGBDMap
@unittest.skipIf(open3d is None,"Optional Open3D dependency")
class MappingTest(unittest.TestCase):
    def test_actual_tsdf_and_export(self):
        m=RGBDMap(voxel_m=.04,depth_max_m=3)
        a=np.full((48,64,3),100,np.uint8);d=np.ones((48,64),np.float32)
        for tx in (0.,.05,-.05):
            t=np.eye(4);t[0,3]=tx
            r=m.integrate(a,d,intrinsics=[60,60,31.5,23.5],world_to_camera=t,calibrated_metric=True,pose_source="synthetic ground truth")
        self.assertEqual(r["integrated_frames"],3)
        self.assertFalse(r["metric_accuracy_verified"])
        with tempfile.TemporaryDirectory() as p:
            out=Path(p)/"map"
            stats=m.export(out)
            self.assertGreater(stats["cloud_points"],0)
            self.assertGreater(stats["mesh_triangles"],0)
            self.assertTrue((out/"map.ply").is_file())
    def test_reject_unscaled(self):
        m=RGBDMap()
        with self.assertRaises(ValueError):m.integrate(None,None,intrinsics=None,world_to_camera=None,calibrated_metric=False,pose_source="relative")
