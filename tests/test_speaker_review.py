import tempfile,unittest
from pathlib import Path
from vision_common.speaker_review import align,parse_rttm,export_review
from vision_common.media_mining import digest,write_json
class SpeakerReviewTests(unittest.TestCase):
    def test_mixed_overlap_and_gaps(self):
        rows=[dict(start_s=a,end_s=b,text=str(i)) for i,(a,b) in enumerate([(0,2),(2,4),(4,6),(6,8),(8,9)])]
        turns=[(0,2,"A"),(2,4,"B"),(4,5,"A"),(5,6,"B"),(6,8,"A"),(6,8,"B")]
        result=align(rows,turns)
        self.assertEqual([r["speaker"] for r in result],["LOCUTOR_01","LOCUTOR_02","INDEFINIDO","INDEFINIDO","INDEFINIDO"])
        self.assertEqual([r["text"] for r in result],[r["text"] for r in rows])
        self.assertEqual(align([rows[0]],[(0,1,"A"),(0,1,"A")])[0]["speaker"],"INDEFINIDO")
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"source.wav";source.write_bytes(b"fixture")
            prior=root/"prior";prior.mkdir();p=prior/"speech-checkpoint.json"
            write_json(p,dict(schema="vision-speech-checkpoint-v1",source_sha256=digest(source),speech=dict(status="ok",segments=[dict(start_s=0,end_s=2,text="Olá"),dict(start_s=2,end_s=4,text="Resposta")])))
            original=p.read_bytes();rttm=root/"turns.rttm"
            rttm.write_text("SPEAKER file 1 0 2 <NA> <NA> A <NA> <NA>\nSPEAKER file 1 2 2 <NA> <NA> B <NA> <NA>\n")
            out=root/"new";report=export_review(source,prior,out,rttm=rttm)
            self.assertFalse(report["identity_verified"]);self.assertEqual(p.read_bytes(),original)
            self.assertIn("[LOCUTOR_02] Resposta",(out/"legendas.srt").read_text())
            self.assertTrue((out/"interlocutores.docx").exists())
            with self.assertRaises(FileExistsError):export_review(source,prior,out,rttm=rttm)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):export_review(source,prior,root/"bad",rttm=rttm)
            rttm.write_text("SPEAKER file 1 nan 2 <NA> <NA> A <NA> <NA>\n")
            with self.assertRaises(ValueError):parse_rttm(rttm)
