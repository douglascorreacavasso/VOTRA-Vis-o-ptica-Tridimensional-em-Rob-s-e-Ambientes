import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from docx import Document
from vision_common.media_mining import digest,write_json,ocr
from vision_common.media_recovery import visual_checkpoint
from vision_common.subtitles import export
from vision_common.transcript_review import template,apply
class ReviewTests(unittest.TestCase):
    def test_subtitles(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);s=dict(status="review_required",segments=[dict(start_s=3599.999,end_s=3600.001,text=" Redis < teste & dados")])
            self.assertEqual(export(root,s),["legendas-parcial.srt","legendas-parcial.vtt"])
            self.assertIn("00:59:59,999 --> 01:00:00,001",(root/"legendas-parcial.srt").read_text())
            self.assertIn("Redis &lt; teste &amp; dados",(root/"legendas-parcial.vtt").read_text())
    def test_review_preserves_original(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"aula.mp4";source.write_bytes(b"test fixture")
            prior=root/"prior";prior.mkdir()
            Image.new("RGB",(320,180),"white").save(prior/"frame-000000.png")
            events=[dict(time_s=0.,kind="initial_frame",frame="frame-000000.png",annotated=None,ocr=dict(text="OCR",status="ok"),extracted_regions=[])]
            sha=digest(source);visual_checkpoint(prior,sha,events)
            speech=dict(status="review_required",segments=[dict(start_s=0.2,end_s=1.9,text=" Rédiz")],words=[dict(start_s=.2,end_s=1.9,text=" Rédiz")],review_intervals=[dict(start_s=2.,end_s=3.,flags=["audible_block_without_text"])])
            write_json(prior/"speech-checkpoint.json",dict(schema="vision-speech-checkpoint-v1",source_sha256=sha,speech=speech))
            p=root/"edit.json";data=template(prior,p);data["rows"][0]["corrected_text"]="Redis";write_json(p,data)
            out=root/"new";r=apply(source,prior,p,out,"OTA")
            self.assertEqual(r["speech"]["status"],"review_required")
            self.assertEqual(r["speech"]["words"],[])
            self.assertEqual(r["speech"]["review_intervals"],speech["review_intervals"])
            self.assertEqual(json.loads((prior/"speech-checkpoint.json").read_text())["speech"],speech)
            self.assertIn("Redis"," ".join(x.text for x in Document(out/"aula-parcial.docx").paragraphs))
            self.assertIn("Redis",(out/"legendas-parcial.srt").read_text())
            self.assertTrue((out/"speech-original.json").exists())
            data["rows"][0]["end_s"]=4.;write_json(p,data)
            with self.assertRaises(ValueError):apply(source,prior,p,root/"invalid")
            self.assertFalse((root/"invalid").exists())
    def test_dark_ocr_uses_same_coordinates(self):
        image=np.zeros((80,160,3),np.uint8)
        original=dict(status="ok",words=[],text="")
        alternative=dict(status="ok",words=[dict(text="Redis",ocr_confidence_0_100=90,bbox_px=[2,3,20,10])],text="Redis")
        with patch("vision_common.media_mining._ocr_once",side_effect=[original,alternative]) as reader:
            r=ocr(image)
            self.assertEqual(r["text"],"Redis");self.assertEqual(r["words"][0]["bbox_px"],[2,3,20,10])
            self.assertEqual(reader.call_args_list[1].args[0].shape,image.shape)
            self.assertFalse(r["selection_verified"])
if __name__=="__main__":unittest.main()
