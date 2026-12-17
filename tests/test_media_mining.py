import json
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from docx import Document
from vision_common.media_mining import run,discover,timeline,video_frames,extract_audio
def reader(frame,lang):return dict(status="ok",words=[],text="TEXTO OCR")
def speech(path,folder):
    words=[dict(start_s=.1,end_s=.7,text=" Primeira"),dict(start_s=.8,end_s=1.4,text=" explicação."),
           dict(start_s=3.1,end_s=3.8,text=" Depois"),dict(start_s=3.9,end_s=4.5,text=" exemplo.")]
    return dict(status="ok",words=words,segments=[dict(start_s=.1,end_s=4.5,text="Primeira explicação. Depois exemplo.")])
class MediaTests(unittest.TestCase):
    def test_mixed_real_video_and_photo(self):
        import av
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/"inputs";src.mkdir()
            a=np.full((160,240,3),255,np.uint8);Image.fromarray(a).save(src/"foto.png")
            v=src/"aula.mp4"
            with av.open(str(v),"w") as c:
                stream=c.add_stream("mpeg4",rate=10);stream.width=240;stream.height=160;stream.pix_fmt="yuv420p"
                for i in range(60):
                    frame=a.copy()
                    if i>=10:cv2.rectangle(frame,(35,35),(185,125),(20,20,20),3);cv2.line(frame,(40,115),(165,50),(30,30,30),3)
                    if i>=35:cv2.circle(frame,(195,35),6,(0,0,0),-1)
                    f=av.VideoFrame.from_ndarray(frame,format="bgr24")
                    for packet in stream.encode(f):c.mux(packet)
                for packet in stream.encode():c.mux(packet)
            self.assertEqual(len(list(discover([src,v]))),2)
            r=run([src,v],root/"out",speech=speech,ocr_reader=reader,interval=.2,stable_s=.6)
            self.assertEqual(r["status"],"completed",r)
            self.assertEqual(r["consolidated"]["status"],"completed")
            book=Document(root/"out"/"caderno.docx")
            self.assertGreaterEqual(len(book.inline_shapes),3)
            all_text=" ".join(p.text for p in book.paragraphs)
            self.assertIn("Caderno de aulas",all_text);self.assertIn("Primeira",all_text);self.assertIn("foto",all_text)
            p=json.loads((root/"out"/"progress.json").read_text())
            self.assertEqual((p["stage"],p["percent"],p["finished"]),("finished",100.,2))
            self.assertTrue((root/"out"/p["preview"]).is_file())
            self.assertEqual(p["ocr"],"TEXTO OCR")
            self.assertNotIn("transcript",p)
            folder=root/"out"/"000001"
            j=json.loads((folder/"dados.json").read_text())
            self.assertGreaterEqual(len(j["events"]),3)
            self.assertTrue(any(e["annotated"] for e in j["events"]))
            stable=[e for e in j["events"] if "confirmed_at_s" in e]
            self.assertTrue(stable)
            self.assertTrue(all(e["confirmed_at_s"]>=e["time_s"]+.59 for e in stable))
            self.assertEqual([e["time_s"] for e in j["events"]],sorted(e["time_s"] for e in j["events"]))
            self.assertTrue(any(e["extracted_regions"] for e in j["events"]))
            self.assertEqual(" ".join(x["text"] for x in j["timeline"] if x["kind"]=="speech"),"Primeira explicação. Depois exemplo.")
            doc=Document(folder/"aula.docx")
            self.assertGreaterEqual(len(doc.inline_shapes),3)
            self.assertTrue((root/"out"/"000002"/"original.png").exists())
            self.assertIsNone(extract_audio(v,root/"none.wav"))
            def broken(*args):raise RuntimeError("modelo ausente")
            partial=run([v],root/"partial",speech=broken,ocr_reader=reader,interval=.2,stable_s=.6)
            self.assertEqual(partial["status"],"completed_with_issues")
            pf=root/"partial"/"000001"
            self.assertFalse((pf/"aula.docx").exists())
            self.assertTrue((pf/"aula-parcial.docx").exists())
            self.assertIn("DOCUMENTO PARCIAL"," ".join(p.text for p in Document(pf/"aula-parcial.docx").paragraphs))
            self.assertIn("modelo ausente",(pf/"transcricao-indisponivel.txt").read_text())
            from vision_common.media_recovery import recover
            before=(pf/"aula-parcial.docx").read_bytes()
            recovered=root/"recovered"
            r=recover(v,pf,recovered,speech,"OTA")
            self.assertTrue(r["recovery"]["visual_assets_reused"])
            self.assertEqual(r["events"],json.loads((pf/"dados.json").read_text())["events"])
            self.assertTrue((recovered/"aula.docx").is_file())
            self.assertEqual((pf/"aula-parcial.docx").read_bytes(),before)
            self.assertIn("Primeira", " ".join(p.text for p in Document(recovered/"aula.docx").paragraphs))
            self.assertIn("OTA",Document(recovered/"aula.docx").sections[0].header.paragraphs[0].text)
            with self.assertRaises(RuntimeError):recover(v,pf,root/"retry_failed",lambda *a:{"status":"failed"},"OTA")
            self.assertFalse((root/"retry_failed").exists())
            # A completed speech checkpoint can rebuild the document without any ASR call.
            from unittest.mock import Mock,patch
            no_asr=Mock(side_effect=AssertionError("ASR must not run"))
            r2=recover(v,recovered,root/"reuse_both",no_asr,"OTA",reuse_speech=True)
            self.assertTrue(r2["recovery"]["speech_checkpoint_reused"]);no_asr.assert_not_called()
            # Interrupted visual scan: restart only the visual stage, never rerun speech.
            import shutil
            checkpoint=root/"speech_only";checkpoint.mkdir()
            shutil.copyfile(recovered/"speech-checkpoint.json",checkpoint/"speech-checkpoint.json")
            with patch("vision_common.media_recovery.mine_video",side_effect=lambda source,out:__import__("vision_common.media_mining",fromlist=["mine_video"]).mine_video(source,out,.2,.6,30.,ocr_reader=reader)):
                resumed=recover(v,checkpoint,root/"resume_visual",no_asr,"OTA",reuse_speech=True,rescan_visual=True)
            self.assertFalse(resumed["recovery"]["visual_assets_reused"])
            self.assertTrue(resumed["recovery"]["speech_checkpoint_reused"]);no_asr.assert_not_called()
            self.assertTrue((root/"resume_visual"/"aula.docx").is_file())
            (pf/r["events"][0]["frame"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"Altered visual evidence"):
                recover(v,pf,root/"tampered",speech)
            self.assertFalse((root/"tampered").exists())
    def test_layout_candidates_and_document(self):
        from vision_common.visual_layout import analyze_region
        from vision_common.media_mining import capture_event
        frame=np.full((300,420,3),255,np.uint8)
        for x in (30,150,270,390):cv2.line(frame,(x,30),(x,270),(0,0,0),3)
        for y in (30,110,190,270):cv2.line(frame,(30,y),(390,y),(0,0,0),3)
        words=[dict(text="42",bbox_px=[45,45,18,15]),dict(text="TOTAL",bbox_px=[170,120,50,16])]
        o=dict(status="ok",words=words,text="42 TOTAL")
        a=analyze_region(frame,[27,27,367,247],o)
        self.assertEqual(a["kind"],"ruled_table_candidate",a)
        self.assertEqual((a["rows"],a["columns"]),(3,3))
        self.assertEqual(a["cells"][0][0]["text"],"42")
        self.assertEqual(a["cells"][1][1]["text"],"TOTAL")
        self.assertFalse(a["values_verified"])
        self.assertEqual(analyze_region(np.full_like(frame,255),[0,0,420,300],o)["kind"],"unknown")
        chart=np.full((300,420,3),255,np.uint8)
        cv2.line(chart,(40,30),(40,260),(0,0,0),2);cv2.line(chart,(40,260),(400,260),(0,0,0),2)
        for x,y in [(90,160),(180,90),(270,50)]:cv2.rectangle(chart,(x,y),(x+35,259),(0,0,0),-1)
        b=analyze_region(chart,[0,0,420,300],dict(status="ok",words=[]))
        self.assertEqual(b["kind"],"bar_chart_candidate",b)
        self.assertEqual(len(b["bars_px"]),3);self.assertNotIn("values",b)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"grid.png";Image.fromarray(frame).save(source)
            report=run([source],root/"out",ocr_reader=lambda *_:o)
            self.assertEqual(report["status"],"completed",report)
            item=root/"out"/"000001";data=json.loads((item/"dados.json").read_text())
            layouts=[r["layout"] for r in data["events"][0]["extracted_regions"]]
            self.assertTrue(any(r["kind"]=="ruled_table_candidate" for r in layouts),layouts)
            doc=Document(item/"aula.docx")
            self.assertTrue(any(c.text=="42" for t in doc.tables for row in t.rows for c in row.cells))
    def test_real_audio_extraction(self):
        import av
        from fractions import Fraction
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"audio.wav"
            with av.open(str(p),"w") as c:
                s=c.add_stream("pcm_s16le",rate=16000);s.layout="mono"
                f=av.AudioFrame.from_ndarray(np.zeros((1,16000),np.int16),format="s16",layout="mono")
                f.sample_rate=16000;f.pts=0;f.time_base=Fraction(1,16000)
                for packet in s.encode(f):c.mux(packet)
                for packet in s.encode():c.mux(packet)
            r=extract_audio(p,root/"decoded.wav")
            self.assertEqual(r["samples"],16000)
    def test_timestamp_insertion(self):
        rows=timeline(speech(None,None),[dict(time_s=1.5),dict(time_s=4.)])
        self.assertEqual([x["kind"] for x in rows],["speech","visual","speech","visual","speech"])
    def test_failure_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"bad.jpg").write_bytes(b"invalid")
            Image.new("RGB",(48,48)).save(root/"good.png")
            r=run([root],root/"out",ocr_reader=reader)
            self.assertEqual([x["status"] for x in r["files"]],["failed","completed"])
            self.assertEqual(r["consolidated"]["status"],"partial")
            self.assertIn("SEM DOCUMENTO COMPLETO"," ".join(p.text for p in Document(root/"out"/"caderno-parcial.docx").paragraphs))
if __name__=="__main__":unittest.main()
