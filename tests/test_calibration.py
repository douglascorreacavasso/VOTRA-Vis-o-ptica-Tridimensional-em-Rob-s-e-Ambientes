import unittest
import numpy as np
from unittest.mock import patch
from votra.calibration import StereoProfile
from votra.rastreio3d import SpatialTracker


def profile():
    K=[[100.,0,48.],[0,100.,32.],[0,0,1.]]
    P=np.column_stack((K,[0.,0.,0.]))
    Q=P.copy();Q[0,3]=-10.
    return dict(schema="votra.stereo.v1",size=[96,64],K1=K,K2=K,D1=[0.]*5,D2=[0.]*5,
                R1=np.eye(3).tolist(),R2=np.eye(3).tolist(),P1=P.tolist(),P2=Q.tolist())


class CalibrationTests(unittest.TestCase):
    def test_geometry(self):
        p=StereoProfile(profile())
        self.assertAlmostEqual(p.baseline_m,.1)
        self.assertEqual(p.offset_px,0)
        self.assertEqual(p.camera.fx,100)
    def test_reject_resolution(self):
        p=StereoProfile(profile())
        a=np.zeros((32,48,3),np.uint8)
        with self.assertRaises(ValueError):p.rectify(a,a)
    def test_reject_reversed(self):
        data=profile();data["P2"][0][3]=10
        with self.assertRaises(ValueError):StereoProfile(data)
    def test_reject_vertical(self):
        data=profile();data["P2"][1][3]=10
        with self.assertRaises(ValueError):StereoProfile(data)
    def test_depth_and_invalid_border(self):
        p=StereoProfile(profile());a=np.zeros((64,96,3),np.uint8)
        with patch("votra.ocrota_quality.consistent_disparity",return_value=np.full((64,96),5.,np.float32)):
            _,z=p.depth(a,a,16)
        self.assertAlmostEqual(float(z[32,48]),2.)
        self.assertTrue(np.isnan(z[32,0]))
    def test_class_change_not_same_id(self):
        t=SpatialTracker()
        def scene(label):return dict(source="camera",mode="unknown",regions=[dict(label=label,bbox_px=[2,2,20,20])])
        a=t.update(scene("chair"),1.)
        b=t.update(scene("person"),1.1)
        self.assertNotEqual(a[0]["track_id"],b[0]["track_id"])


if __name__=="__main__":unittest.main()
