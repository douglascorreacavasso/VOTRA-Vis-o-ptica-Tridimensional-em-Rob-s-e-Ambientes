"""Actual local Portuguese ASR, OCR, video decode and illustrated DOCX benchmark."""
import argparse
import json
from pathlib import Path
import subprocess
import wave
from fractions import Fraction
import av
import cv2
import numpy as np
from PIL import Image
from docx import Document
from vision_common.media_mining import Speech,run

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);p.add_argument("--model",default="base");a=p.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    media=root/"media";media.mkdir()
    wav=root/"fala.wav"
    subprocess.run(["espeak-ng","-v","pt-br","-s","135","-w",str(wav),"Esta é uma aula de matemática. Observe o gráfico. Agora vamos analisar o resultado."],check=True)
    with wave.open(str(wav),"rb") as f:
        rate=f.getframerate();samples=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").copy()
    # Use real synthetic speech in a video with slide transitions, and a separate photograph.
    duration=len(samples)/rate;path=media/"videoaula.mp4"
    with av.open(str(path),"w") as c:
        vs=c.add_stream("mpeg4",rate=10);vs.width=640;vs.height=360;vs.pix_fmt="yuv420p"
        aus=c.add_stream("aac",rate=rate);aus.layout="mono"
        for i in range(int(duration*10)+1):
            im=np.full((360,640,3),255,np.uint8)
            cv2.putText(im,"AULA DE MATEMATICA",(25,55),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2,cv2.LINE_AA)
            if i>=20:
                cv2.rectangle(im,(80,90),(540,295),(30,30,30),3)
                cv2.line(im,(110,270),(500,120),(20,20,20),5)
            if i>=40:cv2.circle(im,(420,150),14,(0,0,200),-1)
            vf=av.VideoFrame.from_ndarray(im,format="bgr24");vf.pts=i;vf.time_base=Fraction(1,10)
            for packet in vs.encode(vf):c.mux(packet)
        for packet in vs.encode():c.mux(packet)
        for i in range(0,len(samples),1024):
            af=av.AudioFrame.from_ndarray(samples[i:i+1024][None,:],format="s16",layout="mono")
            af.sample_rate=rate;af.pts=i;af.time_base=Fraction(1,rate)
            for packet in aus.encode(af):c.mux(packet)
        for packet in aus.encode():c.mux(packet)
    Image.fromarray(np.full((180,260,3),160,np.uint8)).save(media/"foto.png")
    report=run([media],root/"resultado",speech=Speech(a.model,"pt",False,"cpu"),ocr_language="por+eng")
    item=next(x for x in report["files"] if x["source"].endswith("videoaula.mp4"))
    folder=root/"resultado"/item["folder"];data=json.loads((folder/"dados.json").read_text(encoding="utf-8"))
    text=" ".join(s["text"] for s in data["speech"]["segments"]).lower()
    print("ASR:",text,flush=True)
    print("ASR diagnostics:",json.dumps({k:v for k,v in data["speech"].items() if k not in ("words","segments")},ensure_ascii=False),flush=True)
    assert data["speech"]["status"]=="ok",data["speech"]
    assert len(data["speech"]["words"])>=4,text
    assert any(x in text for x in ("aula","matemática","matematica","gráfico","grafico","resultado")),text
    assert any("MATEMATICA" in e["ocr"]["text"].upper() or "MATEMÁTICA" in e["ocr"]["text"].upper() for e in data["events"])
    assert any(e["annotated"] for e in data["events"])
    doc=Document(folder/"aula.docx");assert len(doc.inline_shapes)>=2
    assert any(" |  FALA" in p.text for p in doc.paragraphs)
    assert (folder/"transcricao.txt").read_text(encoding="utf-8").strip()
    import os,re,unicodedata
    expected="Esta é uma aula de matemática. Observe o gráfico. Agora vamos analisar o resultado."
    normalize=lambda s:re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold())
    a1,b1=normalize(expected),normalize(text)
    prev=list(range(len(b1)+1))
    for i,u in enumerate(a1,1):
        curr=[i]
        for j,v in enumerate(b1,1):curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(u!=v)))
        prev=curr
    wer=prev[-1]/len(a1)
    quality=dict(reference=expected,recognized=text,word_error_rate=wer,synthetic_speech=True,accuracy_approved=False,project=os.environ.get("VISION_PROJECT","Vision"))
    (root/"qualidade_asr.json").write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding="utf-8")
    if os.environ.get("VISION_PROJECT"):
        assert os.environ["VISION_PROJECT"] in doc.sections[0].header.paragraphs[0].text
    print("ASR WER:",wer,flush=True)
    print(json.dumps(dict(asr_text=text,words=len(data["speech"]["words"]),events=len(data["events"]),status=report["status"]),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
