"""Resumable, time-aligned ASR for long local lectures. No media leaves the machine."""
import argparse,hashlib,json,math,os,re,wave
from pathlib import Path
import numpy as np

RATE=16000
def assess(rows,rms):
    text=" ".join(s["text"] for s in rows)
    words=re.findall(r"\w+",text.casefold())
    grams=[tuple(words[i:i+3]) for i in range(max(0,len(words)-2))]
    repeat=1-len(set(grams))/len(grams) if grams else 0.
    confidence=float(np.mean([s["avg_logprob"] for s in rows])) if rows else None
    flags=[]
    if rms>=80 and not words:flags.append("audible_block_without_text")
    if len(grams)>=8 and repeat>.35:flags.append("repeated_phrases")
    if confidence is not None and confidence<-.9:flags.append("low_model_confidence")
    return dict(flags=flags,words=len(words),repetition=repeat,mean_logprob=confidence)

def infer(engine,samples,left,right,offset,language,vad,beam,hotwords=None):
    segs,meta=engine.transcribe(samples,language=language,word_timestamps=True,vad_filter=vad,beam_size=beam,
                               task="transcribe",condition_on_previous_text=False,**({"hotwords":hotwords} if hotwords else {}))
    rows=[];words=[];fallback=False
    for s in segs:
        a,b=float(s.start),float(s.end)
        if not math.isfinite(a) or not math.isfinite(b) or b<a or not s.text.strip():continue
        raw=[];valid=True
        for w in s.words or []:
            if w.start is None or w.end is None or w.probability is None:valid=False;break
            x,y,p=float(w.start),float(w.end),float(w.probability)
            if not all(math.isfinite(v) for v in (x,y,p)) or y<x:valid=False;break
            raw.append(dict(start_s=x,end_s=y,text=w.word,model_word_probability=p))
        norm=lambda t:"".join(t.split())
        if not raw or norm("".join(w["text"] for w in raw))!=norm(s.text):valid=False
        if valid:
            selected=[w for w in raw if left<=(w["start_s"]+w["end_s"])/2<right]
            if not selected:continue
            for w in selected:
                w["start_s"]=round(max(left,w["start_s"])+offset,3)
                w["end_s"]=round(min(right,w["end_s"])+offset,3)
            rows.append(dict(start_s=selected[0]["start_s"],end_s=selected[-1]["end_s"],
                             text="".join(w["text"] for w in selected),avg_logprob=float(s.avg_logprob),no_speech_probability=float(s.no_speech_prob)))
            words.extend(selected)
        elif left<=(a+b)/2<right:
            fallback=True
            rows.append(dict(start_s=round(max(left,a)+offset,3),end_s=round(min(right,b)+offset,3),
                             text=s.text,avg_logprob=float(s.avg_logprob),no_speech_probability=float(s.no_speech_prob)))
    rows.sort(key=lambda s:s["start_s"]);words.sort(key=lambda w:w["start_s"])
    return dict(segments=rows,words=[] if fallback else words,language=meta.language,
                language_probability=float(meta.language_probability),segment_fallback=fallback,vad_filter=vad,beam_size=beam)

def transcribe_blocks(wav,folder,engine,info,*,model,device,language="pt",seconds=30,callback=None,model_fingerprint=None,hotwords=None):
    from .media_mining import digest,write_json,validate_hotwords
    if not 10<=seconds<=120:raise ValueError("Block length must be 10–120 seconds")
    folder=Path(folder);root=folder/"speech-blocks";root.mkdir(exist_ok=True)
    if root.is_symlink():raise ValueError("Unsafe checkpoint directory")
    identity=dict(schema="vision-speech-blocks-v1",audio_sha256=digest(wav),model=str(model),device=device,
                  language=language,seconds=seconds,overlap_s=1.5,samples=info["samples"],model_fingerprint=model_fingerprint)
    hotwords=validate_hotwords(hotwords)
    if hotwords:identity["hotwords"]=hotwords
    manifest=root/"manifest.json"
    if manifest.exists():
        if manifest.is_symlink() or manifest.stat().st_size>65536:raise ValueError("Unsafe checkpoint manifest")
        if json.loads(manifest.read_text(encoding="utf-8"))!=identity:raise ValueError("Speech checkpoint configuration or audio mismatch")
    else:write_json(manifest,identity)
    blocks=[];segments=[];words=[];review=[];all_words=True
    with wave.open(str(wav),"rb") as f:
        if f.getframerate()!=RATE or f.getnchannels()!=1 or f.getsampwidth()!=2 or f.getnframes()!=info["samples"]:
            raise ValueError("Unexpected audio format")
        n=f.getnframes()
        for i,start in enumerate(range(0,n,seconds*RATE)):
            end=min(n,start+seconds*RATE);lo=max(0,start-int(1.5*RATE));hi=min(n,end+int(1.5*RATE))
            file=root/f"block-{i:06d}.json";bounds=[start,end]
            if file.exists():
                if file.is_symlink() or file.stat().st_size>16*1024*1024:raise ValueError("Unsafe block checkpoint")
                envelope=json.loads(file.read_text(encoding="utf-8"));block=envelope["block"]
                if hashlib.sha256(json.dumps(block,sort_keys=True,ensure_ascii=False).encode()).hexdigest()!=envelope["sha256"]:raise ValueError("Block checksum mismatch")
                if block["bounds_samples"]!=bounds:raise ValueError("Block bounds mismatch")
            else:
                f.setpos(lo);pcm=np.frombuffer(f.readframes(hi-lo),dtype="<i2").astype(np.float32)
                core=pcm[start-lo:end-lo];rms=float(np.sqrt(np.mean(core**2)))
                args=(engine,pcm/32768.,(start-lo)/RATE,(end-lo)/RATE,lo/RATE,None if language=="auto" else language)
                first=infer(*args,True,5,hotwords);a=assess(first["segments"],rms);attempts=[dict(first,assessment=a)]
                if a["flags"]:
                    second=infer(*args,False,5,hotwords);b=assess(second["segments"],rms);attempts.append(dict(second,assessment=b))
                # Heuristic, not a verified correction. Retain both hypotheses for review.
                def rank(x):
                    q=x["assessment"];return (rms>=80 and not q["words"],len(q["flags"]),q["repetition"],-(q["mean_logprob"] if q["mean_logprob"] is not None else -100))
                best=min(range(len(attempts)),key=lambda k:rank(attempts[k]))
                block=dict(bounds_samples=bounds,rms_pcm=rms,attempts=attempts,selected=best)
                write_json(file,dict(block=block,sha256=hashlib.sha256(json.dumps(block,sort_keys=True,ensure_ascii=False).encode()).hexdigest()))
            pick=block["attempts"][block["selected"]];q=pick["assessment"]
            if q["flags"]:review.append(dict(start_s=start/RATE,end_s=end/RATE,flags=q["flags"]))
            segments.extend(pick["segments"]);words.extend(pick["words"]);all_words &= not pick["segment_fallback"]
            blocks.append(dict(start_s=start/RATE,end_s=end/RATE,attempts=len(block["attempts"]),selected=block["selected"],flags=q["flags"]))
            if callback:
                for s in pick["segments"]:callback(s)
    probs=[w["model_word_probability"] for w in words]
    norm=lambda t:"".join(t.split())
    all_words &= norm("".join(w["text"] for w in words))==norm("".join(s["text"] for s in segments))
    all_words &= all(a["end_s"]<=b["end_s"] for a,b in zip(words,words[1:]))
    status="no_speech_detected" if not segments else "review_required" if any("audible_block_without_text" in x["flags"] for x in review) else "ok"
    return dict(status=status,language=language,model=str(model),device=device,hotwords=hotwords,audio=info,segments=segments,words=words if all_words else [],
                alignment_granularity="word" if all_words else "segment",blocks=blocks,review_intervals=review,
                quality=dict(word_count=len(probs),low_probability_words=sum(p<.6 for p in probs),
                             mean_word_probability=float(np.mean(probs)) if probs else None,threshold=.6,
                             human_review_required=True,accuracy_verified=False,audio_duration_s=info["samples"]/RATE,
                             processed_blocks=len(blocks),flagged_blocks=len(review),score_kind="uncalibrated_model_probability"))

def main():
    from .media_mining import Speech,digest,write_json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("--out",required=True)
    p.add_argument("--model",default="medium");p.add_argument("--language",default="pt");p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--hotwords",help="Vocabulário opcional para ASR; até 200 caracteres")
    p.add_argument("--block-seconds",type=int,default=30);p.add_argument("--download-model",action="store_true");p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Authorize local processing")
    folder=Path(a.out);folder.mkdir(parents=True,exist_ok=True)
    sha=digest(a.source);s=Speech(a.model,a.language,a.download_model,a.device,block_seconds=a.block_seconds,hotwords=a.hotwords)
    r=s(Path(a.source),folder)
    if digest(a.source)!=sha:raise ValueError("Source changed")
    write_json(folder/"speech-checkpoint.json",dict(schema="vision-speech-checkpoint-v1",source_sha256=sha,speech=r))
    print(json.dumps(dict(status=r["status"],blocks=len(r.get("blocks",[]))),ensure_ascii=False))
    if r["status"]!="ok":raise SystemExit(2)
if __name__=="__main__":main()
