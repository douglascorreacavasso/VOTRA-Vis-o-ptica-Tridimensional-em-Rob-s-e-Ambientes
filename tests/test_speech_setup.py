import tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
from vision_common.speech_setup import cache_dir,model_path
class SetupTests(unittest.TestCase):
    def test_shared_cache(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.dict(os.environ,{"VISION_WHISPER_CACHE":d}):
                self.assertEqual(cache_dir(),Path(d).resolve())
    def test_incomplete_local_model_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"Modelo incompleto"):
                model_path(d)
    def test_invalid_model_alias(self):
        with self.assertRaises(ValueError):model_path("unsupported-model")
if __name__=="__main__":unittest.main()
