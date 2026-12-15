import unittest
import numpy as np
from votra.optics import tile_windows,optical_quality,stereo_sensitivity
from votra.engine import detect_multiscale,Engine

class Tests(unittest.TestCase):
    def test_tile_coverage(self):
        for grid in (2,3,4):
            coverage=np.zeros((301,503),bool)
            windows=tile_windows(301,503,grid)
            self.assertEqual(len(windows),grid*grid)
            for x,y,X,Y in windows:coverage[y:Y,x:X]=True
            self.assertTrue(coverage.all())
    def test_dark(self):
        q=optical_quality(np.zeros((128,128,3),np.uint8))
        self.assertIn("predominantly_dark",q["warnings"])
        self.assertIn("low_detail_or_blur",q["warnings"])
    def test_sensitivity(self):
        self.assertAlmostEqual(stereo_sensitivity(10,500,.1)/stereo_sensitivity(5,500,.1),4)
    def test_budget(self):
        class D:
            def __init__(self):self.calls=0
            def predict(self,rgb,threshold=.65):self.calls+=1;return []
        d=D();detect_multiscale(d,np.zeros((200,300,3),np.uint8),True,grid=4)
        self.assertEqual(d.calls,17)
    def test_boundary_duplicate(self):
        class D:
            def __init__(self):self.calls=0
            def predict(self,rgb,threshold=.65):
                self.calls+=1
                box={1:[45,50,85,80],3:[0,50,25,80]}.get(self.calls)
                return [dict(label="chair",score=.9,xyxy=box)] if box else []
        r=detect_multiscale(D(),np.zeros((180,180,3),np.uint8),True)
        self.assertEqual(len(r),1)
        self.assertEqual(r[0]["scan_source"],"full_frame")
    def test_engine_quality(self):
        class D:
            def predict(self,rgb,threshold=.65):return []
        s,_=Engine(D()).process(np.zeros((32,32,3),np.uint8),1)
        self.assertIn("optical_quality",s)
        self.assertGreaterEqual(s["processing_ms"]["engine_total"],0)
    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            detect_multiscale(None,np.zeros((32,32,3),np.uint8),threshold=float("nan"))
