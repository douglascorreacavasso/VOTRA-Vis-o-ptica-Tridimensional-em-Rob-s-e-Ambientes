"""Local batch mining of photographs and lectures, with time-aligned illustrated transcription."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import cv2
import numpy as np
from PIL import Image, ImageOps

PHOTOS={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}
VIDEOS={".mp4",".mkv",".mov",".avi",".webm",".m4v",".mpeg",".mpg",".wmv",".ts"}
EXTENSIONS=PHOTOS|VIDEOS

def discover(inputs):
    seen=set()
    for value in inputs:
        p=Path(value).expanduser()
        if not p.exists():raise FileNotFoundError(p)
        candidates=sorted(p.rglob("*"),key=lambda x:str(x).casefold()) if p.is_dir() else [p]
        for f in candidates:
            if not f.is_file() or f.suffix.lower() not in EXTENSIONS:continue
            f=f.resolve()
            if f not in seen:
                seen.add(f);yield f

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def write_json(path,data):
    p=Path(path);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    # Windows readers/antivirus can hold an open handle briefly during atomic replacement.
    import time
    for attempt in range(10):
        try:
            tmp.replace(p);break
        except PermissionError:
            if attempt==9:raise
            time.sleep(.025*(attempt+1))

def save_img(path,bgr):
    Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).save(path)

def visual_facts(bgr):
    h,w=bgr.shape[:2]
    small=cv2.resize(bgr,(min(w,960),max(1,round(h*min(w,960)/w))),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(gray,50,150)
    return dict(width_px=w,height_px=h,mean_brightness=float(gray.mean()),edge_fraction=float((edge>0).mean()),
                laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var()),
                metric_scope="visual_statistics_not_semantic_confidence")

def _ocr_once(bgr,language="por+eng"):
    if not shutil.which("tesseract"):
        return dict(status="unavailable",reason="Tesseract not installed",words=[],text="")
    ok,buf=cv2.imencode(".png",bgr)
    if not ok:raise ValueError("Cannot encode OCR image")
    try:
        p=subprocess.run(["tesseract","stdin","stdout","-l",language,"tsv"],input=buf.tobytes(),
                         capture_output=True,timeout=90)
        if p.returncode:
            return dict(status="failed",reason=p.stderr.decode("utf-8","replace")[-600:],words=[],text="")
        import csv,io
        words=[]
        for row in csv.DictReader(io.StringIO(p.stdout.decode("utf-8","replace")),delimiter="\t"):
            if not (row.get("text") or "").strip():continue
            try:
                score=float(row["conf"])
                if not math.isfinite(score) or score<0:continue
                words.append(dict(text=row["text"].strip(),ocr_confidence_0_100=score,
                    bbox_px=[int(row[k]) for k in ("left","top","width","height")]))
            except (ValueError,KeyError):continue
        return dict(status="ok",words=words,text=" ".join(w["text"] for w in words))
    except subprocess.TimeoutExpired:
        return dict(status="failed",reason="OCR timeout",words=[],text="")

def ocr(bgr,language="por+eng"):
    """Try contrast normalization on dark/low-contrast screens, keeping original coordinates."""
    original=_ocr_once(bgr,language)
    if original["status"]!="ok":return original
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    if float(np.median(gray))>=100 and float(gray.std())>=35:return original
    adjusted=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    if float(np.median(adjusted))<100:adjusted=255-adjusted
    other=_ocr_once(cv2.cvtColor(adjusted,cv2.COLOR_GRAY2BGR),language)
    def score(r):
        return sum(len(w["text"])*max(0.,w["ocr_confidence_0_100"]-40) for w in r["words"])
    use=other["status"]=="ok" and score(other)>1.15*score(original)
    selected=dict(other if use else original)
    selected["preprocessing"]="clahe_dark_invert" if use else "original"
    selected["alternatives"]=[dict(method="original",status=original["status"],text=original["text"],score=score(original)),dict(method="contrast_candidate",status=other["status"],text=other["text"],score=score(other))]
    selected["selection_verified"]=False
    return selected

def diagram_candidates(bgr):
    """Propose large bordered visual regions, not verified infographics."""
    h,w=bgr.shape[:2];scale=min(1,960/max(h,w))
    a=cv2.resize(bgr,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    edges=cv2.morphologyEx(cv2.Canny(g,50,150),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    cs,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in cs:
        x,y,W,H=cv2.boundingRect(c);fraction=W*H/(g.shape[0]*g.shape[1])
        if .025<=fraction<=.94 and min(W,H)>=28:
            X,Y=min(w,math.ceil((x+W)/scale)),min(h,math.ceil((y+H)/scale))
            x,y=int(x/scale),int(y/scale)
            boxes.append(dict(bbox_px=[x,y,X-x,Y-y],area_fraction=fraction,
                              kind="visual_region_candidate",semantic_label_verified=False))
    return sorted(boxes,key=lambda a:-a["area_fraction"])[:8]

def difference(a,b):
    if a.shape!=b.shape:return 1.,None
    h,w=a.shape[:2];scale=min(1,960/max(h,w))
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    x=cv2.resize(a,size,interpolation=cv2.INTER_AREA);y=cv2.resize(b,size,interpolation=cv2.INTER_AREA)
    d=np.abs(x.astype(np.int16)-y.astype(np.int16)).max(axis=2)
    mask=(d>=24).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    boxes=[v for v in stats[1:] if v[4]>=max(3,mask.size*.000015)]
    if not boxes:return float(mask.mean()),None
    x0=min(int(v[0]) for v in boxes);y0=min(int(v[1]) for v in boxes)
    x1=max(int(v[0]+v[2]) for v in boxes);y1=max(int(v[1]+v[3]) for v in boxes)
    X,Y=int(x0/scale),int(y0/scale)
    return float(mask.mean()),[X,Y,min(w,math.ceil(x1/scale))-X,min(h,math.ceil(y1/scale))-Y]

def marked(frame,box):
    im=frame.copy()
    if box is not None:
        x,y,w,h=box;H,W=im.shape[:2];center=(min(W-1,x+w//2),min(H-1,y+h//2))
        start=(min(W-1,max(0,center[0]+(-80 if center[0]>W/2 else 80))),
               min(H-1,max(0,center[1]+(-65 if center[1]>H/2 else 65))))
        thickness=max(2,round(min(H,W)/270))
        cv2.rectangle(im,(x,y),(min(W-1,x+w-1),min(H-1,y+h-1)),(0,180,255),thickness)
        cv2.arrowedLine(im,start,center,(0,0,255),thickness+1,tipLength=.28)
    return im

def video_frames(path,interval):
    import av
    with av.open(str(path)) as container:
        if not container.streams.video:raise ValueError("No video stream")
        stream=container.streams.video[0]
        origin=float(container.start_time/av.time_base) if container.start_time is not None else 0.
        last=None;next_time=-float("inf");tail=None
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:raise ValueError("Frame without presentation timestamp")
            t=float(frame.pts*frame.time_base)-origin
            if t<-.05 or (last is not None and t<last-1e-6):raise ValueError("Unsupported video timestamp sequence")
            t=max(0.,t);last=t
            if frame.width*frame.height>7680*4320:raise ValueError("Frame exceeds 8K budget")
            tail=frame
            if t+1e-6>=next_time:
                yield t,frame.to_ndarray(format="bgr24");next_time=t+interval;tail=None
        if tail is not None:yield last,tail.to_ndarray(format="bgr24")

def extract_audio(path,wav):
    """Decode first audio stream into 16 kHz mono PCM, preserving PTS gaps."""
    import av
    with av.open(str(path)) as c:
        if not c.streams.audio:return None
        stream=c.streams.audio[0]
        origin=float(c.start_time/av.time_base) if c.start_time is not None else 0.
        res=av.AudioResampler(format="s16",layout="mono",rate=16000)
        pos=0;gaps=0;energy=0.;peak=0
        with wave.open(str(wav),"wb") as out:
            out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000)
            def push(frame):
                nonlocal pos,gaps,energy,peak
                if frame.pts is None or frame.time_base is None:raise ValueError("Audio frame missing PTS")
                start=round((float(frame.pts*frame.time_base)-origin)*16000)
                data=np.asarray(frame.to_ndarray(),dtype="<i2").reshape(-1)
                gap=start-pos
                if gap>0:
                    if gap>16000*600:raise ValueError("Audio timestamp gap exceeds 10 minutes")
                    gaps+=gap
                    while gap:
                        n=min(gap,16000);out.writeframesraw(b"\0\0"*n);pos+=n;gap-=n
                if start<pos:data=data[min(len(data),pos-start):]
                if len(data):
                    a=data.astype(np.float64);energy+=float(a@a);peak=max(peak,int(np.abs(a).max()))
                out.writeframesraw(data.tobytes());pos+=len(data)
            for f in c.decode(stream):
                for a in res.resample(f):push(a)
            for a in res.resample(None):push(a)
        return dict(samples=pos,sample_rate=16000,inserted_silence_samples=gaps,timeline="container_presentation_time",
                    rms_pcm=math.sqrt(energy/max(1,pos)),peak_pcm=peak)

def validate_hotwords(value):
    if value is None:return None
    if not isinstance(value,str) or len(value)>200 or not value.isprintable():raise ValueError("Hotwords: até 200 caracteres imprimíveis")
    return value.strip() or None

class Speech:
    def __init__(self,model="medium",language="pt",download=False,device="cpu",block_seconds=30,hotwords=None):
        self.model_name=model;self.language=language;self.download=download;self.device=device;self.model=None;self.on_segment=None;self.block_seconds=block_seconds;self.hotwords=validate_hotwords(hotwords)
    def prepare(self):
        if self.model is None:
            from .speech_setup import load_model,model_path
            path=model_path(self.model_name,self.download)
            self.model_fingerprint=digest(path/"model.bin")
            self.model=load_model(str(path),self.device,False)
        return self.model
    def __call__(self,path,folder):
        with tempfile.TemporaryDirectory() as d:
            wav=Path(d)/"audio.wav"
            info=extract_audio(path,wav)
            if info is None:return dict(status="no_audio",segments=[],words=[])
            if not info["samples"]:return dict(status="no_audio_samples",segments=[],words=[])
            self.prepare()
            if self.block_seconds and info["samples"]>self.block_seconds*16000:
                from .speech_chunks import transcribe_blocks
                return transcribe_blocks(wav,folder,self.model,info,model=self.model_name,device=self.device,language=self.language,seconds=self.block_seconds,callback=self.on_segment,model_fingerprint=self.model_fingerprint,hotwords=self.hotwords)
            attempts=[]
            for vad in (True,False):
                # Retry only when the first pass returned no speech despite audible signal.
                if not vad and (segments or info["rms_pcm"]<80):break
                segs,meta=self.model.transcribe(str(wav),language=None if self.language=="auto" else self.language,
                        word_timestamps=True,vad_filter=vad,beam_size=5,task="transcribe",condition_on_previous_text=False,**({"hotwords":self.hotwords} if self.hotwords else {}))
                segments=[];words=[];all_word_times=True
                for s in segs:
                    if not s.text.strip():continue
                    row=dict(start_s=float(s.start),end_s=float(s.end),text=s.text,
                             avg_logprob=float(s.avg_logprob),no_speech_probability=float(s.no_speech_prob))
                    segments.append(row)
                    if self.on_segment:self.on_segment(row)
                    if not s.words:all_word_times=False
                    for w in s.words or []:
                        if w.start is not None and w.end is not None:
                            words.append(dict(start_s=float(w.start),end_s=float(w.end),text=w.word,
                                              model_word_probability=float(w.probability)))
                        else:all_word_times=False
                attempts.append(dict(vad_filter=vad,segments=len(segments)))
                if segments:break
            # Word timestamps are optional. Fall back to entire segments if any text or timing is lost.
            norm=lambda text:"".join(text.split())
            if norm("".join(w["text"] for w in words))!=norm("".join(s["text"] for s in segments)):
                all_word_times=False
            if any(not math.isfinite(w["start_s"]) or not math.isfinite(w["end_s"]) or w["start_s"]<0 or w["end_s"]<w["start_s"] for w in words):
                all_word_times=False
            if any(b["end_s"]<a["end_s"] for a,b in zip(words,words[1:])):all_word_times=False
            if any(not math.isfinite(s["start_s"]) or not math.isfinite(s["end_s"]) or s["start_s"]<0 or s["end_s"]<s["start_s"] for s in segments):
                raise ValueError("Invalid speech segment timestamps")
            status="ok" if segments else "no_speech_detected"
            probs=[w["model_word_probability"] for w in words]
            quality=dict(word_count=len(probs),mean_word_probability=float(np.mean(probs)) if probs else None,
                         low_probability_words=sum(p<.6 for p in probs),threshold=.6,
                         score_kind="uncalibrated_model_probability",human_review_required=True,
                         accuracy_verified=False,audio_duration_s=info["samples"]/16000,
                         last_recognized_end_s=segments[-1]["end_s"] if segments else None)
            return dict(status=status,language=meta.language,language_probability=float(meta.language_probability),
                        model=self.model_name,device=self.device,audio=info,segments=segments,words=words if all_word_times else [],
                        transcription_attempts=attempts,hotwords=self.hotwords,quality=quality,alignment_granularity="word" if all_word_times else "segment")

def capture_event(folder,t,frame,box,kind,delta,language,ocr_reader,idx=0):
    stem=f"frame-{idx:06d}"
    path=folder/(stem+".png");save_img(path,frame)
    annotation=None
    if box is not None:
        annotation=folder/(stem+"-arrow.jpg")
        Image.fromarray(cv2.cvtColor(marked(frame,box),cv2.COLOR_BGR2RGB)).save(annotation,quality=93)
    from .visual_layout import analyze_region
    recognized=ocr_reader(frame,language)
    crops=[]
    for i,row in enumerate(diagram_candidates(frame)):
        x,y,w,h=row["bbox_px"];p=folder/(stem+f"-region-{i:02d}.jpg")
        Image.fromarray(cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2RGB)).save(p,quality=94)
        crops.append(dict(row,file=p.name,layout=analyze_region(frame,row["bbox_px"],recognized)))
    return dict(time_s=round(t,6),kind=kind,frame=path.name,annotated=annotation.name if annotation else None,
                changed_bbox_px=box,changed_fraction=delta,action_verified=False,
                visual=visual_facts(frame),ocr=recognized,extracted_regions=crops)

def mine_video(path,folder,interval=.25,stable_s=.8,periodic_s=30.,language="por+eng",ocr_reader=ocr,frame_reader=video_frames,on_event=None):
    events=[];anchor=prev=None;last_t=None;last_capture=0.;pending=False;stable_since=None
    def record(t,frame,box,kind,delta,confirmed=None):
        e=capture_event(folder,t,frame,box,kind,delta,language,ocr_reader,len(events))
        if confirmed is not None:e["confirmed_at_s"]=round(confirmed,6)
        events.append(e)
        if on_event:on_event(e)
    stable_frame=None
    for t,frame in frame_reader(path,interval):
        if anchor is None:
            record(t,frame,None,"initial_frame",0.)
            anchor=prev=frame;last_t=t;last_capture=t;continue
        if t<last_t:raise ValueError("Non-monotonic sample timestamps")
        change,box=difference(anchor,frame);motion,motion_box=difference(prev,frame)
        if change>=.00012 and box is not None:pending=True
        if pending:
            if motion<.00012 or motion_box is None:
                if stable_since is None:stable_since=last_t;stable_frame=prev
            else:stable_since=None;stable_frame=None
            if stable_since is not None and t-stable_since>=stable_s and box is not None and change>=.00012:
                kind="stable_visual_change" if change>=.008 else "localized_visual_change"
                stable_change,stable_box=difference(anchor,stable_frame)
                if stable_box is not None:
                    record(stable_since,stable_frame,stable_box,kind,stable_change,confirmed=t)
                else:record(t,frame,box,kind,change,confirmed=t)
                anchor=frame;last_capture=t;pending=False;stable_since=None
            elif stable_since is not None and t-stable_since>=stable_s and box is None:
                pending=False;stable_since=None
        # Preserve brief local changes while a screen demonstration remains dynamic.
        # A changed region does not establish a click or its cause.
        if pending and motion_box is not None and .00012<=motion<.008 and t-last_capture>=1.5:
            record(t,frame,motion_box,"transient_local_change",motion)
            last_capture=t
        if t-last_capture>=periodic_s:
            record(t,frame,box,"periodic_snapshot",change)
            anchor=frame;last_capture=t;pending=False;stable_since=None
        prev=frame;last_t=t
    if prev is None:raise ValueError("No decoded video frames")
    if last_t>last_capture+1e-6:
        change,box=difference(anchor,prev)
        record(last_t,prev,box,"final_frame",change)
    return sorted(events,key=lambda e:e["time_s"])

def timeline(speech,events):
    """Word-end alignment, retaining every recognised word and original time."""
    words=speech.get("words") or []
    # Segment fallback preserves recognised text where word timestamps are unavailable.
    units=words if words else speech.get("segments",[])
    rows=[];buffer=[];start=None;end=None;i=0
    def flush():
        nonlocal buffer,start,end
        if buffer:rows.append(dict(kind="speech",start_s=start,end_s=end,text="".join(buffer).strip()))
        buffer=[];start=end=None
    for event in sorted(events,key=lambda e:e["time_s"]):
        t=event["time_s"]
        while i<len(units) and units[i]["end_s"]<=t:
            u=units[i]
            if start is None:start=u["start_s"]
            end=u["end_s"];buffer.append(u["text"] if words else u["text"]+" ");i+=1
        flush();rows.append(dict(kind="visual",time_s=t,event=event))
    while i<len(units):
        u=units[i]
        if start is None:start=u["start_s"]
        end=u["end_s"];buffer.append(u["text"] if words else u["text"]+" ");i+=1
    flush()
    return rows

def stamp(t):
    ms=round(t*1000);h,rem=divmod(ms,3600000);m,rem=divmod(rem,60000);s,ms=divmod(rem,1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def documents(folder,source,report,partial=False,project=None):
    from .study_document import build_document
    import os
    build_document(folder,source,report,project or os.environ.get("VISION_PROJECT","Vision"),filename="aula-parcial.docx" if partial else "aula.docx")
    note="Transcrição automática e evidências visuais. Setas indicam pixels alterados, não cliques ou intenção comprovados."
    lines=["# "+source.name,"",note,"","Estado da transcrição: "+report["speech"]["status"],""]
    for row in report["timeline"]:
        if row["kind"]=="speech":
            lines.extend([f"[{stamp(row['start_s'])} – {stamp(row['end_s'])}] "+row["text"],""])
        else:
            e=row["event"];lines.extend([f"## [{stamp(e['time_s'])}] {e['kind']}","",f"![Evidência visual]({e['annotated'] or e['frame']})",""])
            if e["ocr"]["text"]:lines.extend(["OCR: "+e["ocr"]["text"],""])
            for region in e["extracted_regions"]:
                lines.extend([f"![Recorte visual candidato]({region['file']})",""])
                layout=region.get("layout",{})
                if layout.get("kind") not in (None,"unknown"):lines.extend(["Estrutura candidata: "+layout["kind"]+" (revisão necessária).",""])
    (folder/"aula.md").write_text("\n".join(lines),encoding="utf-8")
    speech=report["speech"]
    from .subtitles import export
    export(folder,speech)
    if partial and not speech.get("segments"):
        (folder/"transcricao-indisponivel.txt").write_text("Transcrição não gerada: "+speech["status"]+"\n"+speech.get("error",""),encoding="utf-8")
        return
    (folder/"transcricao.txt").write_text("\n".join(f"[{stamp(s['start_s'])} – {stamp(s['end_s'])}] {s['text'].strip()}" for s in speech.get("segments",[]))+"\n",encoding="utf-8")

def run(inputs,out,*,speech=None,interval=.25,stable_s=.8,periodic_s=30.,ocr_language="por+eng",ocr_reader=ocr,frame_reader=video_frames,progress=print):
    if not all(math.isfinite(v) for v in (interval,stable_s,periodic_s)) or not .05<=interval<=5 or not interval<=stable_s<=10 or not stable_s<=periodic_s<=300:
        raise ValueError("Invalid sampling/stability settings")
    if not isinstance(ocr_language,str) or not ocr_language or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+" for c in ocr_language):
        raise ValueError("Invalid OCR language")
    out=Path(out).resolve()
    if out.exists():raise FileExistsError("Choose a new output folder")
    paths=list(discover(inputs))
    if not paths:raise ValueError("No supported photos or videos found")
    out.mkdir(parents=True,exist_ok=False)
    batch=dict(schema="vision-media-mining-v1",status="running",files=[],total=len(paths),
               settings=dict(sample_interval_s=interval,stable_s=stable_s,periodic_s=periodic_s,
                   ocr_language=ocr_language,word_alignment="visual inserted after words ending at or before frame PTS"))
    write_json(out/"manifest.json",batch)
    latest={}
    def update(stage,index=0,**details):
        if stage=="reading":latest.clear()
        if "preview" in details:
            latest.update(preview=details["preview"],ocr=details.get("ocr",""),preview_time_s=details.get("time_s",0))
        if "transcript" in details:
            latest.update(transcript=details["transcript"],speech_time_s=details.get("time_s",0))
        merged=dict(latest);merged.update(details)
        done=sum(x["status"] not in ("running",) for x in batch["files"])
        write_json(out/"progress.json",dict(stage=stage,index=index,total=len(paths),finished=done,
            percent=round(100*done/len(paths),2),**merged))
    update("preparing")
    for i,path in enumerate(paths,1):
        folder=out/f"{i:06d}";folder.mkdir()
        item=dict(source=str(path),folder=folder.name,status="running")
        batch["files"].append(item);write_json(out/"manifest.json",batch)
        progress(f"[{i}/{len(paths)}] {path.name}",flush=True)
        update("reading",i,source=path.name)
        def on_event(e):
            update("visual",i,source=path.name,time_s=e["time_s"],preview=folder.name+"/"+(e["annotated"] or e["frame"]),ocr=e["ocr"]["text"][:4000])
        def on_segment(s):
            update("speech",i,source=path.name,time_s=s["end_s"],transcript=s["text"][:4000])
        try:
            item["sha256"]=digest(path);item["size_bytes"]=path.stat().st_size
            if path.suffix.lower() in PHOTOS:
                with Image.open(path) as im:
                    if im.width*im.height>7680*4320:raise ValueError("Photo exceeds 8K budget")
                    frame=cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")),cv2.COLOR_RGB2BGR)
                original=folder/("original"+path.suffix.lower());shutil.copy2(path,original)
                events=[capture_event(folder,0.,frame,None,"photo",0.,ocr_language,ocr_reader)]
                audio=dict(status="not_applicable_photo",segments=[],words=[])
                on_event(events[0])
            else:
                if speech is None:audio=dict(status="visual_only",segments=[],words=[])
                else:
                    update("speech",i,source=path.name)
                    try:
                        if isinstance(speech,Speech):speech.on_segment=on_segment
                        audio=speech(path,folder)
                    except Exception as exc:audio=dict(status="failed",error=str(exc),segments=[],words=[])
                if audio["status"]=="ok" and not any(s.get("text","").strip() for s in audio.get("segments",[])):
                    audio=dict(status="no_speech_detected",segments=[],words=[],error="No non-empty transcript")
                write_json(folder/"speech-checkpoint.json",dict(schema="vision-speech-checkpoint-v1",source_sha256=item["sha256"],speech=audio))
                events=mine_video(path,folder,interval,stable_s,periodic_s,ocr_language,ocr_reader,frame_reader,on_event)
                if digest(path)!=item["sha256"]:raise ValueError("Source changed during mining")
                from .media_recovery import visual_checkpoint
                visual_checkpoint(folder,item["sha256"],events)
            report=dict(schema="vision-media-item-v1",source=str(path),source_sha256=item["sha256"],
                        speech=audio,events=events,timeline=timeline(audio,events),
                        complete_semantic_mining_verified=False)
            if audio.get("segments"):
                on_segment(audio["segments"][-1])
            update("document",i,source=path.name)
            speech_missing=path.suffix.lower() in VIDEOS and audio["status"]!="ok"
            report["speech_required_but_missing"]=speech_missing and speech is not None
            write_json(folder/"dados.json",report);documents(folder,path,report,partial=speech_missing)
            item.update(status="partial" if speech_missing or any(e["ocr"]["status"]!="ok" for e in events) else "completed",
                        speech_status=audio["status"],visual_events=len(events),document="aula-parcial.docx" if speech_missing else "aula.docx")
        except Exception as exc:
            item.update(status="failed",error=str(exc))
        write_json(out/"manifest.json",batch)
        update("item_finished",i,source=path.name,item_status=item["status"])
    batch["status"]="completed" if all(x["status"]=="completed" for x in batch["files"]) else "completed_with_issues"
    if len(batch["files"])>1:
        try:
            from .batch_document import build_batch
            import os
            batch["consolidated"]=build_batch(out,batch,os.environ.get("VISION_PROJECT","Vision"))
        except Exception as exc:
            batch["consolidated"]=dict(status="failed",error=str(exc),source_documents_preserved=True)
            batch["status"]="completed_with_issues"
    write_json(out/"manifest.json",batch)
    update("finished",len(paths),batch_status=batch["status"])
    progress("Resultado: "+str(out),flush=True)
    return batch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="*",help="Files and/or folders (recursive)")
    p.add_argument("--input-list",help="UTF-8 JSON array of selected paths")
    p.add_argument("--out",required=True);p.add_argument("--model",default="medium")
    p.add_argument("--project",choices=["OTA","OCROTA","VOTRA","Vision"],help="Identidade do documento")
    p.add_argument("--language",default="pt");p.add_argument("--ocr-language",default="por+eng")
    p.add_argument("--interval",type=float,default=.25);p.add_argument("--stable",type=float,default=.8)
    p.add_argument("--periodic",type=float,default=30.);p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--block-seconds",type=int,choices=[0,15,30,60,120],default=30,help="0: single pass; otherwise resume long audio by blocks")
    p.add_argument("--hotwords",help="Vocabulário opcional para ASR; até 200 caracteres, sem garantia de acerto")
    p.add_argument("--visual-only",action="store_true");p.add_argument("--download-model",action="store_true");p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Authorize local processing of selected media")
    inputs=list(a.inputs)
    if a.input_list:
        extra=json.loads(Path(a.input_list).read_text(encoding="utf-8"))
        if not isinstance(extra,list) or any(not isinstance(x,str) for x in extra):p.error("Invalid input list")
        inputs+=extra
    if not inputs:p.error("Select files or folders")
    if a.project:
        import os
        os.environ["VISION_PROJECT"]=a.project
    r=run(inputs,a.out,speech=None if a.visual_only else Speech(a.model,a.language,a.download_model,a.device,block_seconds=a.block_seconds,hotwords=a.hotwords),
          interval=a.interval,stable_s=a.stable,periodic_s=a.periodic,ocr_language=a.ocr_language)
    if r["status"]!="completed":raise SystemExit(2)
if __name__=="__main__":main()
