"""Local diarization alignment; anonymous speakers, not identity recognition."""
import argparse,copy,hashlib,json,math,os,re,tempfile,shutil
from pathlib import Path
from .media_mining import digest,extract_audio,write_json,stamp
from .transcript_review import read_json

def parse_rttm(path):
    path=Path(path)
    if path.stat().st_size>16*1024*1024:raise ValueError("RTTM excede limite de 16 MiB")
    turns=[];recordings=set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):continue
        f=line.split()
        if len(f)!=10 or f[0]!="SPEAKER":raise ValueError("RTTM inválido")
        a,d=float(f[3]),float(f[4])
        if not math.isfinite(a) or not math.isfinite(d) or not math.isfinite(a+d) or a<0 or d<=0:raise ValueError("Tempo RTTM inválido")
        if not re.fullmatch(r"[\w.-]{1,100}",f[7]):raise ValueError("Rótulo RTTM inválido")
        recordings.add(f[1]);turns.append((a,a+d,f[7]))
    if len(recordings)!=1 or not turns:raise ValueError("RTTM deve conter uma única gravação não vazia")
    return sorted(turns)

def union_length(intervals):
    total=0.;end=-1.
    for a,b in sorted(intervals):
        total+=max(0.,b-max(a,end));end=max(end,b)
    return total

def align(rows,turns):
    """Keep exact ASR rows; ambiguous or mixed intervals are not forced."""
    ordered=sorted(turns);labels={}
    for a,b,name in ordered:
        if not all(math.isfinite(x) for x in (a,b)) or a<0 or b<=a:raise ValueError("Turno inválido")
        if name not in labels:labels[name]=f"LOCUTOR_{len(labels)+1:02d}"
    results=[];active=[];i=0;previous=-1.
    for row in rows:
        a,b=row["start_s"],row["end_s"]
        if not all(math.isfinite(x) for x in (a,b)) or a<previous or a<0 or b<a:raise ValueError("Segmentos não cronológicos ou inválidos")
        previous=a
        while i<len(ordered) and ordered[i][0]<b:
            active.append(ordered[i]);i+=1
        active=[t for t in active if t[1]>a]
        intervals={}
        for lo,hi,name in active:
            if lo<b and hi>a:intervals.setdefault(name,[]).append((max(a,lo),min(b,hi)))
        span=b-a
        scores=sorted(((union_length(v)/span if span else 0.,labels[k]) for k,v in intervals.items()),reverse=True)
        winner=scores[0][1] if scores and scores[0][0]>=.75 and (len(scores)==1 or scores[1][0]<=.15) else None
        results.append(dict(row,speaker=winner or "INDEFINIDO",speaker_review_required=winner is None,
                            speaker_overlap_fraction={name:round(v,4) for v,name in scores}))
    return results

def local_turns(source,model):
    """Optional pyannote 4.x environment; model must already be available locally."""
    if getattr(__import__("sys"),"frozen",False):
        raise RuntimeError("Modelo externo: use o ambiente Python opcional para gerar RTTM e importe no programa instalado.")
    model=Path(model).resolve()
    if not model.is_dir():raise ValueError("Informe a pasta local do modelo")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["PYANNOTE_METRICS_ENABLED"]="0"
    from pyannote.audio import Pipeline
    import torch,wave,numpy as np
    with tempfile.TemporaryDirectory() as d:
        wav=Path(d)/"input.wav"
        if not extract_audio(source,wav):raise ValueError("Mídia sem áudio")
        with wave.open(str(wav),"rb") as f:
            if f.getnframes()>16000*3600:raise ValueError("Limite do motor opcional: 60 minutos por arquivo")
            data=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
        pipeline=Pipeline.from_pretrained(str(model))
        output=pipeline({"waveform":torch.from_numpy(data).unsqueeze(0),"sample_rate":16000})
        return sorted((float(t.start),float(t.end),str(s)) for t,_,s in output.speaker_diarization.itertracks(yield_label=True))

def export_review(source,prior,out,*,rttm=None,model=None):
    source=Path(source);prior=Path(prior);out=Path(out)
    if out.exists():raise FileExistsError(out)
    if (rttm is None)==(model is None):raise ValueError("Escolha RTTM ou modelo local")
    p=prior/"speech-checkpoint.json";checkpoint_hash=digest(p);c=read_json(p);sha=digest(source)
    if c["schema"]!="vision-speech-checkpoint-v1" or c["source_sha256"]!=sha:raise ValueError("Origem não corresponde à transcrição")
    speech=c["speech"];rows=speech.get("segments",[])
    if not rows:raise ValueError("Transcrição ausente")
    rttm_hash=digest(rttm) if rttm else None
    turns=parse_rttm(rttm) if rttm else local_turns(source,model)
    labeled=align(rows,turns)
    report=dict(schema="vision-speaker-review-v1",source_sha256=sha,checkpoint_sha256=checkpoint_hash,
                method="imported_rttm_unverified" if rttm else "local_pyannote",rttm_sha256=rttm_hash,
                identity_verified=False,accuracy_verified=False,original_speech_status=speech["status"],
                turns=[dict(start_s=a,end_s=b,label=s) for a,b,s in turns],segments=labeled)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=".speakers-",dir=out.parent))
    try:
        from docx import Document
        from .subtitles import export
        doc=Document();doc.add_heading("Transcrição por interlocutor — revisão",0)
        doc.add_paragraph("Rótulos anônimos estimados. Não identificam pessoas. Trechos mistos ou incertos: INDEFINIDO. RTTM importado deve corresponder à mesma mídia e base de tempo. Original preservado.")
        for row in labeled:
            doc.add_paragraph(f"{stamp(row['start_s'])} – {stamp(row['end_s'])} | {row['speaker']}")
            doc.add_paragraph(row["text"])
        doc.save(tmp/"interlocutores.docx")
        write_json(tmp/"interlocutores.json",report)
        s=copy.deepcopy(speech);s["segments"]=[dict(r,text=f"[{r['speaker']}] "+r["text"]) for r in labeled]
        export(tmp,s)
        if digest(source)!=sha or digest(p)!=checkpoint_hash or (rttm and digest(rttm)!=rttm_hash):raise ValueError("Entrada alterada")
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);return report
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("--prior",required=True);p.add_argument("--out",required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--rttm");g.add_argument("--local-model")
    p.add_argument("--consent",action="store_true");a=p.parse_args()
    if not a.consent:p.error("Autorize processamento local")
    result=export_review(a.source,a.prior,a.out,rttm=a.rttm,model=a.local_model)
    print(json.dumps(dict(segments=len(result["segments"]),uncertain=sum(r["speaker_review_required"] for r in result["segments"])),ensure_ascii=False))
if __name__=="__main__":main()
