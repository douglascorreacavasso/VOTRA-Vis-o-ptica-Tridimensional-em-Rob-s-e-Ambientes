import unittest
import numpy as np
from votra.detection_consensus import compare

class Fake:
    def __init__(self,label,box=(10,10,30,30)): self.label=label;self.box=box
    def predict(self,rgb,threshold): return [{"label":self.label,"xyxy":list(self.box),"score":.9}]
class Broken:
    def predict(self,*args): raise RuntimeError("missing")

class ConsensusTest(unittest.TestCase):
    def test_agree_and_conflict(self):
        rgb=np.zeros((80,100,3),np.uint8)
        for seed in range(100):
            x=int(np.random.default_rng(seed).integers(5,35))
            a=Fake("cup",(x,10,x+20,30))
            for label in ("cup","bottle"):
                r=compare(rgb,{"a":a,"b":Fake(label,(x+1,10,x+21,30))})
                self.assertEqual(len(r["regions"]),1)
                self.assertEqual(r["regions"][0]["status"],"agreement_candidate" if label=="cup" else "label_conflict")
                self.assertEqual(r["regions"][0]["label"],"cup" if label=="cup" else None)
                self.assertFalse(r["robot_control_authorized"])
    def test_failures_and_separation(self):
        rgb=np.zeros((80,100,3),np.uint8)
        r=compare(rgb,{"a":Fake("cup"),"b":Broken()})
        self.assertEqual(r["status"],"partial")
        self.assertEqual(r["regions"][0]["status"],"single_detector")
        r=compare(rgb,{"a":Fake("cup"),"b":Fake("cup",(60,40,80,60))})
        self.assertEqual(len(r["regions"]),2)
        self.assertTrue(all(x["label"] is None for x in r["regions"]))
    def test_invalid(self):
        rgb=np.zeros((80,100,3),np.uint8);a=Fake("cup")
        with self.assertRaises(ValueError): compare(rgb,{"a":a,"b":a})
        with self.assertRaises(ValueError): compare(rgb,{"a":a,"b":Fake("cup")},threshold=float("nan"))
