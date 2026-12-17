import unittest
from votra.perception_sdk import self_test
class StressTest(unittest.TestCase):
    def test_loopback_100(self):
        r=self_test(100)
        self.assertEqual(r["requests"],100)
        self.assertGreater(r["requests_per_s"],0)
        self.assertFalse(r["gpu_benchmark"])
    def test_invalid_sample_count(self):
        with self.assertRaises(ValueError):self_test(1001)
