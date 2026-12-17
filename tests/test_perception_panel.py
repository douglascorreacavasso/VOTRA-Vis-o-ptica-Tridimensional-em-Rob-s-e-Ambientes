import unittest
from urllib.error import HTTPError,URLError
from vision_common.perception_panel import LocalService
class LocalServiceTest(unittest.TestCase):
    def test_start_stop_reopen(self):
        s=LocalService("VOTRA")
        port=s.start(0);token=s.token
        try:
            self.assertTrue(s.running)
            self.assertGreaterEqual(len(s.capabilities()["operations"]),3)
            with self.assertRaises(RuntimeError):s.start(0)
            with self.assertRaises(HTTPError):s.sdk.call(port,"z"*40,"capabilities",{})
        finally:s.stop()
        self.assertFalse(s.running);self.assertIsNone(s.token)
        with self.assertRaises(RuntimeError):s.capabilities()
        s.start(0)
        try:self.assertNotEqual(s.token,token)
        finally:s.stop()
    def test_invalid_project(self):
        with self.assertRaises(ValueError):LocalService("OTHER")
