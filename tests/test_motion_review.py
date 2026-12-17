import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from vision_common.motion_review import Cursor,landmarks,run
class MotionTests(unittest.TestCase):
    def test_cursor_and_ambiguity(self):
        rng=np.random.default_rng(12);patch=rng.integers(0,256,(16,16,3),dtype=np.uint8)
        frame=np.full((160,200,3),90,np.uint8);frame[40:56,50:66]=patch
        c=Cursor(patch,(3,5));r=c.detect(frame)
        self.assertEqual(r["xy_px"],[53,45]);self.assertFalse(r["click_verified"])
        frame[90:106,120:136]=patch;self.assertEqual(c.detect(frame)["status"],"ambiguous")
        self.assertEqual(c.detect(np.full_like(frame,90))["status"],"not_detected")
        with self.assertRaises(ValueError):Cursor(np.zeros_like(patch))
    def test_landmark_contract(self):
        p=SimpleNamespace(x=.1,y=.2,z=-.1,visibility=.9)
        self.assertEqual(len(landmarks([p]*21,21)),21)
        self.assertEqual(len(landmarks([p]*33,33)),33)
        with self.assertRaises(ValueError):landmarks([p]*20,21)
    def test_photo_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rng=np.random.default_rng(2);patch=rng.integers(0,256,(16,16,3),dtype=np.uint8)
            frame=np.full((100,130,3),180,np.uint8);frame[20:36,30:46]=patch
            source=root/"photo.png";template=root/"cursor.png"
            cv2.imwrite(str(source),frame);cv2.imwrite(str(template),patch)
            before=source.read_bytes();out=root/"out";r=run(source,out,template=template)
            self.assertEqual(r["cursor_candidates"],1);self.assertTrue((out/"preview.png").exists())
            self.assertEqual(json.loads((out/"movimento.jsonl").read_text())["cursor"]["xy_px"],[30,20])
            self.assertEqual(source.read_bytes(),before)
            with self.assertRaises(FileExistsError):run(source,out,template=template)
    def test_video_motion(self):
        import av
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);patch=np.random.default_rng(7).integers(0,256,(20,20,3),dtype=np.uint8)
            source=root/"video.mkv";template=root/"cursor.png";cv2.imwrite(str(template),patch)
            with av.open(str(source),"w") as c:
                s=c.add_stream("ffv1",rate=10);s.width=160;s.height=120;s.pix_fmt="bgr0"
                for x in (20,30,40,50):
                    f=np.full((120,160,3),100,np.uint8);f[30:50,x:x+20]=patch
                    for p in s.encode(av.VideoFrame.from_ndarray(f,format="bgr24")):c.mux(p)
                for p in s.encode():c.mux(p)
            out=root/"out";r=run(source,out,template=template,interval=.1)
            rows=[json.loads(x) for x in (out/"movimento.jsonl").read_text().splitlines()]
            self.assertEqual(r["cursor_candidates"],4)
            self.assertEqual(rows[1]["cursor"]["delta_px"],[10,0])
            self.assertAlmostEqual(rows[1]["cursor"]["speed_px_s"],100.)
if __name__=="__main__":unittest.main()
