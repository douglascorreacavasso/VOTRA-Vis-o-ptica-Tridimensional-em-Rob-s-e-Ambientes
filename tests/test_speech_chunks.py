import json,tempfile,unittest,wave
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import Mock
import numpy as np
from vision_common.speech_chunks import transcribe_blocks,assess
class BlockTests(unittest.TestCase):
    def test_resume_and_offset(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);wav=root/"audio.wav";n=65*16000
            with wave.open(str(wav),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(np.full(n,500,dtype="<i2").tobytes())
            def recognize(samples,**kw):
                words=[N(start=2.,end=3.,word=" teste",probability=.9)]
                return iter([N(start=2.,end=3.,text=" teste",words=words,avg_logprob=-.2,no_speech_prob=.1)]),N(language="pt",language_probability=.99)
            engine=N(transcribe=Mock(side_effect=recognize));info=dict(samples=n)
            r=transcribe_blocks(wav,root,engine,info,model="fake",device="cpu")
            self.assertEqual(len(r["blocks"]),3);self.assertEqual(r["status"],"ok")
            self.assertEqual([w["start_s"] for w in r["words"]],[2.,30.5,60.5])
            self.assertEqual(engine.transcribe.call_count,3)
            engine.transcribe.reset_mock()
            r2=transcribe_blocks(wav,root,engine,info,model="fake",device="cpu")
            self.assertEqual(r,r2);engine.transcribe.assert_not_called()
            with self.assertRaises(ValueError):transcribe_blocks(wav,root,engine,info,model="different",device="cpu")
            (root/"speech-blocks"/"block-000001.json").unlink()
            r3=transcribe_blocks(wav,root,engine,info,model="fake",device="cpu")
            self.assertEqual(r,r3);self.assertEqual(engine.transcribe.call_count,1)
            p=root/"speech-blocks"/"block-000001.json";envelope=json.loads(p.read_text());envelope["block"]["rms_pcm"]=0;p.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):transcribe_blocks(wav,root,engine,info,model="fake",device="cpu")
    def test_missing_speech_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);wav=root/"audio.wav";n=35*16000
            with wave.open(str(wav),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(np.full(n,500,dtype="<i2").tobytes())
            engine=N(transcribe=Mock(return_value=([],N(language="pt",language_probability=.9))))
            r=transcribe_blocks(wav,root,engine,dict(samples=n),model="fake",device="cpu")
            self.assertEqual(r["status"],"no_speech_detected");self.assertEqual(len(r["review_intervals"]),2);self.assertEqual(engine.transcribe.call_count,4)
    def test_hotwords_and_checkpoint(self):
        from vision_common.media_mining import validate_hotwords
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);wav=root/"audio.wav";n=11*16000
            with wave.open(str(wav),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(np.zeros(n,dtype="<i2").tobytes())
            engine=N(transcribe=Mock(return_value=([],N(language="pt",language_probability=.9))))
            r=transcribe_blocks(wav,root,engine,dict(samples=n),model="fake",device="cpu",hotwords="Redis Docker")
            self.assertEqual(engine.transcribe.call_args.kwargs["hotwords"],"Redis Docker")
            self.assertEqual(r["hotwords"],"Redis Docker")
            with self.assertRaises(ValueError):transcribe_blocks(wav,root,engine,dict(samples=n),model="fake",device="cpu",hotwords="other")
            with self.assertRaises(ValueError):validate_hotwords("x"*201)
    def test_repetition_flag(self):
        self.assertIn("repeated_phrases",assess([dict(text="um dois tres "*15,avg_logprob=-.2)],500)["flags"])
if __name__=="__main__":unittest.main()
