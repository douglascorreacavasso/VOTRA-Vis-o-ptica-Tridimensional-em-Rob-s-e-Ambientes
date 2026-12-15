from pathlib import Path
from unittest.mock import patch
import numpy as np
from votra.__main__ import save
from votra.cena3d import Camera
from tempfile import TemporaryDirectory
import unittest
from votra.export_bundle import export_directory, verify_bundle


class BundleTests(unittest.TestCase):
    def populate(self, staging):
        for name in ("antes.png", "depois.png", "cena.json"):
            (staging / name).write_bytes(b"test fixture")

    def test_success_and_tamper(self):
        with TemporaryDirectory() as root:
            with export_directory(root) as (staging, final):
                self.populate(staging)
                self.assertFalse(final.exists())
            self.assertTrue(verify_bundle(final))
            (final / "cena.json").write_bytes(b"modified")
            self.assertFalse(verify_bundle(final))

    def test_failure_never_publishes_partial_bundle(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):
                with export_directory(root) as (staging, final):
                    (staging / "antes.png").write_bytes(b"partial")
                    raise RuntimeError("simulated write failure")
            self.assertFalse(final.exists())
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_missing_or_empty_file(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                with export_directory(root) as (staging, final):
                    (staging / "antes.png").write_bytes(b"test")
            with self.assertRaises(ValueError):
                with export_directory(root) as (staging, final):
                    self.populate(staging)
                    (staging / "depois.png").write_bytes(b"")
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_extra_file_and_distinct_exports(self):
        with TemporaryDirectory() as root:
            with export_directory(root) as (staging, first):
                self.populate(staging)
            with export_directory(root) as (staging, second):
                self.populate(staging)
            self.assertNotEqual(first, second)
            self.assertTrue(verify_bundle(first))
            (second / "extra.txt").write_text("unexpected")
            self.assertFalse(verify_bundle(second))

    def test_actual_metric_export(self):
        with TemporaryDirectory() as root:
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            z = np.full((16, 16), 2., dtype=np.float32)
            save(root, rgb, rgb, {"mode": "metric_calibrated"}, z, Camera(100, 100, 8, 8))
            folder, = Path(root).iterdir()
            self.assertTrue(verify_bundle(folder))
            self.assertTrue((folder / "cena.ply").is_file())
            self.assertTrue((folder / "z_m.npy").is_file())
            self.assertFalse((folder / "relative.npy").exists())

    def test_actual_export_image_write_failure(self):
        with TemporaryDirectory() as root:
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            with patch("votra.__main__.cv2.imwrite", return_value=False):
                with self.assertRaises(OSError):
                    save(root, rgb, rgb, {"mode": "unknown"}, None, None)
            self.assertEqual(list(Path(root).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
