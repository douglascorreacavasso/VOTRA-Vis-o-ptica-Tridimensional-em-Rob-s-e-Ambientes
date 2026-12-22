import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
import unittest
import numpy as np
from votra.depth_q4 import RelativeDepthQ4, _verify
from votra.engine import Engine
from votra.cena3d import Camera

class EmptyDetector:
    def predict(self,rgb,threshold=.65): return []

class DepthQ4Test(unittest.TestCase):
    def test_hash_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"q4"
            p.write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                _verify(p,(3,"0"*64))
            with self.assertRaisesRegex(ValueError,"tamanho"):
                _verify(p,(4,"0"*64))

    @unittest.skipUnless(os.getenv("VOTRA_Q4_MODELS") and os.getenv("VOTRA_Q4_PHOTOS"),
                         "forneça pesos locais e diretório das fotos de teste")
    def test_real_model_with_photo_through_engine(self):
        from PIL import Image
        backend=RelativeDepthQ4(os.environ["VOTRA_Q4_MODELS"])
        engine=Engine(EmptyDetector(),mono=backend)
        rows=[]
        for i, name in enumerate(("ref_01.jpg","ref_04.jpg","ref_42.jpg"),1):
            with Image.open(Path(os.environ["VOTRA_Q4_PHOTOS"])/name) as img:
                rgb=np.asarray(img.convert("RGB"))
            t=perf_counter()
            scene,pred=engine.process(rgb,float(i),camera=None)
            self.assertEqual(pred.shape,rgb.shape[:2])
            self.assertEqual(pred.dtype,np.float32)
            self.assertTrue(np.isfinite(pred).all())
            p10,p90=np.percentile(pred,[10,90])
            self.assertGreater(float(p90-p10),.05)
            self.assertEqual(scene["mode"],"relative_mono")
            self.assertFalse(scene["graph"]["metric"])
            rows.append(dict(fixture=name,shape=list(pred.shape),
                             p10_p90=[float(p10),float(p90)],seconds=round(perf_counter()-t,3)))
        with Image.open(Path(os.environ["VOTRA_Q4_PHOTOS"])/"ref_01.jpg") as img:
            rgb=np.asarray(img.convert("RGB"))
        depth=np.ones(rgb.shape[:2],dtype=np.float32)
        scene,returned=engine.process(rgb,4.,depth=depth,camera=Camera(600,600,512,512))
        self.assertEqual(scene["mode"],"metric_calibrated")
        self.assertIs(returned,depth) # Q4 must not replace a supplied metric map
        print("Q4_ENGINE_PROOF",json.dumps(rows))
