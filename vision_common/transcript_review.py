"""Local, explicit transcript review. Corrections preserve the original and time ranges."""
import argparse,copy,json,math,os,shutil,tempfile
from pathlib import Path
from .media_mining import digest,write_json,timeline,documents
from .media_recovery import load_visual,asset

def read_json(path):
    p=Path(path)
    if p.is_symlink() or p.stat().st_size>128*1024*1024:raise ValueError("Unsafe review input")
    return json.loads(p.read_text(encoding="utf-8"))

def template(prior,out):
    prior=Path(prior);out=Path(out)
    if out.exists():raise FileExistsError(out)
    p=prior/"speech-checkpoint.json";c=read_json(p)
    if c["schema"]!="vision-speech-checkpoint-v1":raise ValueError("Invalid checkpoint")
    s=c["speech"];rows=s.get("segments",[])
    if not rows:raise ValueError("No recognized speech to review")
    data=dict(schema="vision-transcript-review-v1",source_sha256=c["source_sha256"],checkpoint_sha256=digest(p),
              instructions="Edit only corrected_text. Empty means retain original. Review intervals remain unresolved until new evidence; do not invent speech.",
              review_intervals=s.get("review_intervals",[]),
              rows=[dict(index=i,start_s=r["start_s"],end_s=r["end_s"],original_text=r["text"],corrected_text=None) for i,r in enumerate(rows)])
    write_json(out,data);return data

def apply(source,prior,edits,out,project="Vision"):
    source=Path(source).resolve();prior=Path(prior).resolve();out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    sha=digest(source);p=prior/"speech-checkpoint.json";c=read_json(p);edit=read_json(edits)
    if c["schema"]!="vision-speech-checkpoint-v1" or edit["schema"]!="vision-transcript-review-v1" or c["source_sha256"]!=sha or edit["source_sha256"]!=sha or edit["checkpoint_sha256"]!=digest(p):
        raise ValueError("Review source/checkpoint mismatch")
    original=c["speech"];s=copy.deepcopy(original);rows=s.get("segments",[])
    if len(rows)!=len(edit["rows"]) or not rows:raise ValueError("Review row inventory mismatch")
    changes=[]
    for i,(row,e) in enumerate(zip(rows,edit["rows"])):
        if e["index"]!=i or any(e[k]!=row[k] for k in ("start_s","end_s")) or e["original_text"]!=row["text"]:
            raise ValueError("Review changed original text or timestamps")
        a,b=row["start_s"],row["end_s"]
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in (a,b)) or a<0 or b<a:raise ValueError("Invalid timestamps")
        v=e.get("corrected_text")
        if v is None or v=="":continue
        if not isinstance(v,str) or not v.strip() or len(v)>20000:raise ValueError("Invalid correction")
        if v!=row["text"]:
            changes.append(dict(index=i,start_s=a,end_s=b,original_text=row["text"],corrected_text=v))
            row["text"]=v
    if changes:
        s["words"]=[];s["alignment_granularity"]="segment"
        s["quality"]=dict(human_review_required=True,accuracy_verified=False,word_count=0,low_probability_words=0,
                          score_kind="not_applicable_after_text_edits")
    s["manual_review"]=dict(changed_segments=len(changes),all_audio_verified=False,unresolved_intervals_preserved=True)
    visual=load_visual(prior,sha)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=".review-",dir=out.parent))
    try:
        for name,h in visual["assets"].items():
            shutil.copyfile(asset(prior,name),tmp/name)
            if digest(tmp/name)!=h:raise ValueError("Altered visual asset")
        if digest(source)!=sha:raise ValueError("Source changed")
        report=dict(schema="vision-media-item-v1",source=str(source),source_sha256=sha,speech=s,events=visual["events"],
                    timeline=timeline(s,visual["events"]),speech_required_but_missing=s["status"]!="ok",complete_semantic_mining_verified=False)
        write_json(tmp/"dados.json",report);write_json(tmp/"visual-checkpoint.json",visual)
        write_json(tmp/"speech-original.json",c);write_json(tmp/"speech-checkpoint.json",dict(c,speech=s))
        write_json(tmp/"revisao.json",dict(source_sha256=sha,original_checkpoint_sha256=edit["checkpoint_sha256"],changes=changes,all_audio_verified=False))
        documents(tmp,source,report,partial=s["status"]!="ok",project=project)
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);return report
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="action",required=True)
    t=sp.add_parser("template");t.add_argument("--prior",required=True);t.add_argument("--out",required=True)
    a=sp.add_parser("apply");a.add_argument("source");a.add_argument("--prior",required=True);a.add_argument("--edits",required=True);a.add_argument("--out",required=True)
    a.add_argument("--project",choices=["OTA","OCROTA","VOTRA","Vision"],default=os.environ.get("VISION_PROJECT","Vision"));a.add_argument("--consent",action="store_true")
    z=p.parse_args()
    if z.action=="template":template(z.prior,z.out)
    else:
        if not z.consent:p.error("Authorize local processing")
        apply(z.source,z.prior,z.edits,z.out,z.project)
    print("Resultado: "+z.out,flush=True)
if __name__=="__main__":main()
