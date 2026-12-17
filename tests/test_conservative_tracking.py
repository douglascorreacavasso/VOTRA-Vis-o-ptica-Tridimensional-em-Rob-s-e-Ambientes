import unittest
import numpy as np
from votra.conservative_tracking import ConservativeTracker
def scene(*items):
    return {"source":"camera","regions":[{"bbox_px":[x,y,20,20],"label":label} for x,y,label in items]}
class ConservativeTrackingTest(unittest.TestCase):
    def test_motion_and_order(self):
        for seed in range(100):
            x=int(np.random.default_rng(seed).integers(0,20))
            s=ConservativeTracker(gate_px=25)
            a=s.update(scene((x,10,"cup"),(100,10,"cup")),0)["tracks"]
            b=s.update(scene((95,10,"cup"),(x+5,10,"cup")),.5)["tracks"]
            c=s.update(scene((x+10,10,"cup"),(90,10,"cup")),1)["tracks"]
            self.assertEqual([r["track_id"] for r in b],[a[1]["track_id"],a[0]["track_id"]])
            self.assertEqual([r["track_id"] for r in c],[a[0]["track_id"],a[1]["track_id"]])
            self.assertEqual(c[0]["velocity_px_per_time_unit"],[10.,0.])
    def test_ambiguity(self):
        s=ConservativeTracker()
        s.update(scene((0,10,"cup"),(40,10,"cup")),0)
        r=s.update(scene((20,10,"cup")),.2)
        self.assertEqual(r["tracks"][0]["status"],"ambiguous_new")
        self.assertEqual(r["not_observed_ids"],[1,2])
    def test_gap_and_label(self):
        s=ConservativeTracker()
        s.update(scene((10,10,"cup")),0)
        self.assertEqual(s.update(scene(),.2)["tracks"],[])
        self.assertEqual(s.update(scene((10,10,"cup")),.4)["tracks"][0]["track_id"],1)
        self.assertNotEqual(s.update(scene((10,10,"bottle")),.6)["tracks"][0]["track_id"],1)
        r=s.update(scene((10,10,"cup")),2)
        self.assertEqual(r["tracks"][0]["observations"],1)
        self.assertFalse(r["robot_control_authorized"])
    def test_invalid(self):
        s=ConservativeTracker(max_regions=1)
        with self.assertRaises(ValueError):s.update(scene((0,0,"cup"),(20,0,"cup")),0)
        s.update(scene(),0)
        with self.assertRaises(ValueError):s.update(scene(),0)
