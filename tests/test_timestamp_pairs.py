import unittest
import numpy as np
from votra.timestamp_pairs import TimestampPairs

class PairTest(unittest.TestCase):
    def test_jitter_no_reuse(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            s=TimestampPairs(clock_domain="test",max_skew_ms=10,timestamp_uncertainty_ms=1)
            a=np.zeros((8,8,3),np.uint8)
            for i in range(10):
                t=i*.04
                self.assertEqual(s.push("left",a,t,clock_domain="test"),[])
                r=s.push("right",a,t+float(rng.uniform(-.005,.005)),clock_domain="test")
                self.assertEqual(len(r),1);self.assertEqual(r[0]["pair_id"],i+1)
                self.assertLessEqual(r[0]["conditional_skew_bound_ms"],10)
                self.assertFalse(r[0]["hardware_sync_verified"])
            self.assertEqual(s.diagnostics()["pairs"],10)
    def test_drop_and_bound(self):
        s=TimestampPairs(clock_domain="x",max_skew_ms=10,timestamp_uncertainty_ms=2,max_buffer=2)
        a=np.zeros((8,8,3),np.uint8)
        for t in (0,.02,.04): s.push("left",a,t,clock_domain="x")
        self.assertEqual(s.diagnostics()["dropped"]["left"],1)
        self.assertEqual(s.push("right",a,.047,clock_domain="x"),[])
        self.assertEqual(s.diagnostics()["dropped"]["left"],3)
        r=s.push("left",a,.048,clock_domain="x")
        self.assertEqual(len(r),1)
    def test_copy_and_validation(self):
        s=TimestampPairs(clock_domain="x");a=np.zeros((8,8,3),np.uint8)
        s.push("left",a,0,clock_domain="x");a[:]=255
        with self.assertRaises(ValueError): s.push("right",a,0,clock_domain="other")
        with self.assertRaises(ValueError): s.push("left",a,0,clock_domain="x")
        with self.assertRaises(ValueError): s.push("right",a[:4],0,clock_domain="x")
        r=s.push("right",a,0,clock_domain="x")[0]
        self.assertEqual(int(r["left"].sum()),0)
        self.assertFalse(r["robot_control_authorized"])
    def test_invalid_budget(self):
        with self.assertRaises(ValueError): TimestampPairs(clock_domain="x",max_skew_ms=10,timestamp_uncertainty_ms=5)
