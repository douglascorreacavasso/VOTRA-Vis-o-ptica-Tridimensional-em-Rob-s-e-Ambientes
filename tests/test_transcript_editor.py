import tempfile,unittest,json,wave
from pathlib import Path
import numpy as np
from PIL import Image
from docx import Document
from vision_common.media_mining import digest,write_json,timeline
from vision_common.media_recovery import visual_checkpoint
from vision_common.visual_dedup import duplicates
from vision_common.study_document import build_document
from vision_common.transcript_editor import Editor,export_audio_segment

def fixture(root):
    source=root/"audio.wav"
    with wave.open(str(source),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(np.arange(64000,dtype="<i2").tobytes())
    prior=root/"prior";prior.mkdir()
    for i in range(3):Image.new("RGB",(320,180),"white" if i<2 else "black").save(prior/f"frame-{i:06d}.png")
    events=[dict(time_s=float(i),kind=kind,frame=f"frame-{i:06d}.png",annotated=None,ocr=dict(text="OCR",status="ok"),extracted_regions=[]) for i,kind in enumerate(["initial_frame","periodic_snapshot","final_frame"])]
    sha=digest(source);visual_checkpoint(prior,sha,events)
    speech=dict(status="ok",segments=[dict(start_s=.2,end_s=1.0,text=" Rédiz"),dict(start_s=1.2,end_s=2.0,text=" fila")],words=[],review_intervals=[dict(start_s=0.,end_s=1.1,flags=["low_model_confidence"])])
    write_json(prior/"speech-checkpoint.json",dict(schema="vision-speech-checkpoint-v1",source_sha256=sha,speech=speech))
    return source,prior,events,speech

class EditorTests(unittest.TestCase):
    def test_exact_duplicate_document(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,prior,events,speech=fixture(root)
            self.assertEqual(duplicates(prior,events),{"frame-000001.png":"frame-000000.png"})
            report=dict(speech=speech,events=events,timeline=timeline(speech,events))
            build_document(prior,source,report,"OTA")
            doc=Document(prior/"aula.docx");self.assertEqual(len(doc.inline_shapes),2)
            self.assertIn("Captura idêntica à figura 1"," ".join(p.text for p in doc.paragraphs))
            self.assertTrue((prior/"frame-000001.png").exists())
            events[1]["kind"]="localized_visual_change";self.assertEqual(duplicates(prior,events),{})
    def test_conservative_similarity(self):
        from vision_common.visual_dedup import duplicate_details
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);base=np.full((96,96,3),100,dtype=np.uint8)
            frames=[base,base+1,base+2,base+3,base+3,base+3]
            frames[4]=frames[4].copy();frames[4][12:15,12:15]=120
            events=[]
            for i,frame in enumerate(frames):
                name=f"f{i}.png";Image.fromarray(frame).save(root/name)
                events.append(dict(frame=name,kind="initial_frame" if i==0 else "periodic_snapshot",annotated=None,ocr=dict(text="OCR",status="ok"),extracted_regions=[]))
            details=duplicate_details(root,events)
            self.assertEqual(details["f1.png"],("f0.png","similar"))
            self.assertEqual(details["f2.png"],("f0.png","similar"))
            self.assertNotIn("f3.png",details) # no cumulative drift
            self.assertNotIn("f4.png",details) # local detail
            self.assertNotIn("f5.png",details) # local detail disappears
            events[1]["extracted_regions"]=[{"file":"crop.png"}]
            self.assertNotIn("f1.png",duplicate_details(root,events))
            events[1]["extracted_regions"]=[];events[1]["ocr"]["text"]="Novo"
            self.assertNotIn("f1.png",duplicate_details(root,events))
            self.assertEqual(len(list(root.glob("*.png"))),6)
    def test_audio_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,prior,events,speech=fixture(root);out=root/"segment.wav"
            export_audio_segment(source,digest(source),speech["segments"][0],out)
            with wave.open(str(out),"rb") as f:self.assertEqual(f.getnframes(),12800)
            with self.assertRaises(FileExistsError):export_audio_segment(source,digest(source),speech["segments"][0],out)
    def test_audio_stream_and_glossary(self):
        import threading
        from vision_common.transcript_editor import play_wav,load_glossary,glossary_suggestions
        class Stream:
            def __init__(self,**kw):self.kw=kw;self.data=bytearray();self.events=[]
            def start(self):self.events.append("start")
            def write(self,chunk):self.data.extend(chunk)
            def stop(self):self.events.append("stop")
            def abort(self):self.events.append("abort")
            def close(self):self.events.append("close")
        class Backend:
            def RawOutputStream(self,**kw):self.stream=Stream(**kw);return self.stream
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,prior,events,speech=fixture(root);out=root/"segment.wav"
            export_audio_segment(source,digest(source),speech["segments"][0],out)
            backend=Backend();cancel=threading.Event()
            self.assertTrue(play_wav(out,cancel,backend))
            with wave.open(str(out),"rb") as f:self.assertEqual(bytes(backend.stream.data),f.readframes(f.getnframes()))
            self.assertEqual(backend.stream.events,["start","stop","close"])
            class CancelBackend(Backend):
                def RawOutputStream(self,**kw):
                    stream=super().RawOutputStream(**kw)
                    original=stream.write
                    def write(chunk):original(chunk);cancel.set()
                    stream.write=write;return stream
            backend=CancelBackend()
            self.assertFalse(play_wav(out,cancel,backend));self.assertEqual(backend.stream.events,["start","abort","close"])
            self.assertLess(len(backend.stream.data),25600)
            self.assertIn(("Rédiz","Redis"),glossary_suggestions("Rédiz"))
            self.assertEqual(glossary_suggestions("Redis"),[])
            file=root/"terms.txt";file.write_text("FastAPI\nFastAPI\n# note\n",encoding="utf-8")
            self.assertEqual(load_glossary(file),("FastAPI",))
            file.write_bytes(b"x"*131073)
            with self.assertRaises(ValueError):load_glossary(file)
    def test_gui_audio_controls(self):
        import tkinter as tk,time,threading
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,prior,events,speech=fixture(root);window=tk.Tk()
            started=threading.Event()
            def fake_play(path,cancel):
                started.set();cancel.wait(2);return False
            try:
                editor=Editor(window,"OTA");editor.load(prior,source)
                with patch("vision_common.transcript_editor.play_wav",side_effect=fake_play):
                    editor.play_button.invoke()
                    deadline=time.monotonic()+8
                    while not started.is_set() and time.monotonic()<deadline:window.update();time.sleep(.01)
                    self.assertTrue(started.is_set());editor.stop_audio()
                    while editor.play_thread is not None and time.monotonic()<deadline:window.update();time.sleep(.01)
                    self.assertIsNone(editor.play_thread)
                    self.assertEqual(str(editor.play_button["state"]),"normal")
            finally:window.destroy()
    def test_gui_edit(self):
        import tkinter as tk,os
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,prior,events,speech=fixture(root);window=tk.Tk()
            try:
                editor=Editor(window,os.environ.get("VISION_PROJECT","OTA"));editor.load(prior,source);window.update()
                editor.corrected.delete("1.0","end");editor.corrected.insert("1.0","Redis")
                editor.flagged.set(True);editor.refresh();window.update();self.assertEqual(len(editor.visible),1)
                r=editor.generate_to(root/"reviewed");self.assertEqual(r["speech"]["segments"][0]["text"],"Redis")
                self.assertEqual(json.loads((prior/"speech-checkpoint.json").read_text())["speech"],speech)
                self.assertTrue((root/"reviewed"/"legendas.srt").exists())
                from PIL import ImageGrab
                dest=Path(os.environ.get("VISION_EDITOR_SCREENSHOT","evidencias-interface/editor-revisao.png"));dest.parent.mkdir(parents=True,exist_ok=True)
                window.update();ImageGrab.grab().save(dest)
            finally:window.destroy()
if __name__=="__main__":unittest.main()
