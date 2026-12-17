import unittest
import numpy as np
from votra.segmentation_consensus import segment

class SegmentationConsensusTest(unittest.TestCase):
    def test_agreement_unknown_and_coordinates(self):
        rgb=np.zeros((80,100,3),np.uint8)
        for seed in range(100):
            x=int(np.random.default_rng(seed).integers(4,10))
            a=np.zeros((40,40),bool);a[8:30,x:x+20]=True
            b=np.zeros_like(a);b[8:30,x+1:x+21]=True
            masks=iter([a,b])
            r=segment(rgb,(10,12,40,40),segmenter=lambda *args:(next(masks),"candidate"))
            self.assertEqual(r["status"],"appearance_agreement_candidate")
            np.testing.assert_array_equal(r["labels"]==255,a&b)
            np.testing.assert_array_equal(r["labels"]==127,a^b)
            self.assertFalse(r["semantic_mask_verified"])
            self.assertTrue(all(p[0]>=10 and p[1]>=12 for c in r["contours_px"] for p in c))
    def test_conflict_and_missing(self):
        rgb=np.zeros((40,40,3),np.uint8)
        a=np.zeros((30,30),bool);a[:10,:10]=True
        b=np.zeros_like(a);b[20:,20:]=True
        masks=iter([a,b])
        r=segment(rgb,(0,0,30,30),segmenter=lambda *args:(next(masks),"candidate"))
        self.assertEqual(r["status"],"appearance_conflict")
        self.assertTrue((r["labels"]==127).all())
        r=segment(rgb,(0,0,30,30),segmenter=lambda *args:(None,"missing"))
        self.assertEqual(r["status"],"insufficient_evidence")
    def test_actual_grabcut(self):
        rgb=np.full((100,100,3),30,np.uint8);rgb[35:65,35:65]=220
        r=segment(rgb,(20,20,60,60))
        self.assertEqual(r["status"],"appearance_agreement_candidate",r["evidence"])
        self.assertGreater(r["foreground_fraction"],.15)
        self.assertFalse(r["robot_control_authorized"])
    def test_invalid(self):
        with self.assertRaises(ValueError): segment(np.zeros((20,20,3),np.uint8),(0,0,30,30))
