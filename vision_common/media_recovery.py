"""Recover a lecture from a verified completed visual checkpoint, without decoding video again."""
import argparse,json,os,re,shutil,tempfile
from pathlib import Path
from .media_mining import digest,write_json,timeline,documents,Speech,VIDEOS

def visual_checkpoint(folder,source_hash,events):
    folder=Path(folder);files={}
    for e in events:
        for name in [e["frame"],e.get("annotated"),*(r["file"] for r in e.get("extracted_regions",[]))]:
            if name is None:continue
            p=asset(folder,name);files[name]=digest(p)
    write_json(folder/"visual-checkpoint.json",dict(schema="vision-visual-checkpoint-v1",source_sha256=source_hash,events=events,assets=files))
def asset(folder,name):
    if not isinstance(name,str) or not re.fullmatch(r"frame-\d{6}(?:-arrow|-region-\d{2})?\.(?:png|jpg)",name):
        raise ValueError("Invalid checkpoint asset name")
    p=folder/name
    if p.is_symlink() or not p.is_file():raise ValueError("Missing or unsafe asset: "+name)
    return p
def load_visual(folder,source_hash):
    folder=Path(folder);p=folder/"visual-checkpoint.json"
    if p.is_symlink() or p.stat().st_size>128*1024*1024:raise ValueError("Unsafe checkpoint")
    c=json.loads(p.read_text(encoding="utf-8"))
    if c["schema"]!="vision-visual-checkpoint-v1" or c["source_sha256"]!=source_hash:raise ValueError("Checkpoint is for a different source")
    if not isinstance(c["events"],list) or not c["events"]:raise ValueError("No visual evidence")
    names=set()
    for e in c["events"]:
        for n in [e["frame"],e.get("annotated"),*(r["file"] for r in e.get("extracted_regions",[]))]:
            if n is not None:names.add(n)
    if names!=set(c["assets"]):raise ValueError("Checkpoint asset inventory mismatch")
    for name,expected in c["assets"].items():
        if digest(asset(folder,name))!=expected:raise ValueError("Altered visual evidence: "+name)
    return c
def recover(source,prior,out,speech,project="Vision"):
    source=Path(source).resolve();prior=Path(prior).resolve();out=Path(out).resolve()
    if source.suffix.lower() not in VIDEOS or not source.is_file():raise ValueError("Original video required")
    if out.exists():raise FileExistsError(out)
    sha=digest(source);c=load_visual(prior,sha)
    # Stage in a private sibling, publish only after document generation succeeds.
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".vision-recovery-",dir=out.parent))
    try:
        for name,expected in c["assets"].items():
            shutil.copyfile(asset(prior,name),tmp/name)
            if digest(tmp/name)!=expected:raise ValueError("Asset changed during copy")
        speech_result=speech(source,tmp)
        if speech_result.get("status")!="ok" or not any(s.get("text","").strip() for s in speech_result.get("segments",[])):
            raise RuntimeError("Transcription unavailable: "+str(speech_result.get("status"))+" "+speech_result.get("error",""))
        if digest(source)!=sha:raise ValueError("Source changed during recovery")
        report=dict(schema="vision-media-item-v1",source=str(source),source_sha256=sha,speech=speech_result,
                    events=c["events"],timeline=timeline(speech_result,c["events"]),speech_required_but_missing=False,
                    complete_semantic_mining_verified=False,recovery=dict(visual_assets_reused=True,source_sha256_verified=True,prior=str(prior)))
        write_json(tmp/"dados.json",report);write_json(tmp/"visual-checkpoint.json",c)
        documents(tmp,source,report,project=project)
        write_json(tmp/"recovery.json",dict(status="completed",document="aula.docx",speech_status="ok",visual_assets=len(c["assets"]),human_review_required=True))
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
        return report
    finally:
        if tmp.exists():shutil.rmtree(tmp)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("--prior",required=True);p.add_argument("--out",required=True)
    p.add_argument("--model",default="medium");p.add_argument("--language",default="pt");p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--project",choices=["OTA","OCROTA","VOTRA","Vision"],default=os.environ.get("VISION_PROJECT","Vision"))
    p.add_argument("--download-model",action="store_true");p.add_argument("--consent",action="store_true");a=p.parse_args()
    if not a.consent:p.error("Authorize local processing")
    r=recover(a.source,a.prior,a.out,Speech(a.model,a.language,a.download_model,a.device),a.project)
    print(json.dumps(dict(status="completed",speech_status=r["speech"]["status"],out=a.out),ensure_ascii=False))
if __name__=="__main__":main()
