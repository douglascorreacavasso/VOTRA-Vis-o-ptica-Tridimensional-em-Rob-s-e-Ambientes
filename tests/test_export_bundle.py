from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
