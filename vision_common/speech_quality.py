"""Small, public Brazilian Portuguese speech quality benchmark. No private media."""
import argparse,hashlib,json,re,tarfile,tempfile,time,unicodedata,urllib.request,wave
from pathlib import Path
from .media_mining import Speech,write_json,extract_audio
SOURCE="https://huggingface.co/datasets/google/fleurs"
LICENSE="https://creativecommons.org/licenses/by/4.0/"
DATA="https://huggingface.co/datasets/google/fleurs/resolve/main/data/pt_br/"

def tokens(text):
    return re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold())
def errors(reference,hypothesis):
    a,b=tokens(reference),tokens(hypothesis)
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1],len(a)
def download(url,limit):
    if not url.startswith("https://"):raise ValueError("HTTPS required")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"VisionSuite-ASR-Benchmark/1.0"}),timeout=90) as r:
        data=r.read(limit+1)
    if len(data)>limit:raise ValueError("Download budget exceeded")
    return data
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True);p.add_argument("--models",nargs="+",default=["base","medium"])
    p.add_argument("--samples",type=int,default=8);p.add_argument("--max-wer",type=float,default=.25)
    p.add_argument("--dataset-dir",help="Local FLEURS pt_br directory containing test.tsv and audio/test.tar.gz");p.add_argument("--download-model",action="store_true");a=p.parse_args()
    if not 2<=a.samples<=32 or not 0<a.max_wer<=1:p.error("Invalid benchmark settings")
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    report=dict(dataset=SOURCE,credit="Google Research and FLEURS contributors",license=LICENSE,config="pt_br",split="test",sample_count=a.samples,
                threshold=a.max_wer,scope="small ordered sample, not representative of all speech; no lecture-specific validation",models=[],quality_approved=False)
    write_json(root/"qualidade.json",report)
    try:
        # Use upstream current data or an explicitly selected local copy; record content hashes.
        meta={};local=Path(a.dataset_dir) if a.dataset_dir else None
        metadata=(local/"test.tsv").read_bytes() if local else download(DATA+"test.tsv",4*1024*1024)
        if len(metadata)>4*1024*1024:raise ValueError("Metadata budget exceeded")
        report["metadata_sha256"]=hashlib.sha256(metadata).hexdigest()
        report["dataset_source"]="local" if local else DATA
        for line in metadata.decode("utf-8").splitlines():
            fields=line.split("\t")
            if len(fields)==7:meta[fields[1]]=(fields[0],fields[2])
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);samples=[];seen=set()
            request=urllib.request.Request(DATA+"audio/test.tar.gz",headers={"User-Agent":"VisionSuite-ASR-Benchmark/1.0"})
            with ((local/"audio"/"test.tar.gz").open("rb") if local else urllib.request.urlopen(request,timeout=120)) as stream,tarfile.open(fileobj=stream,mode="r|gz") as archive:
                for member in archive:
                    name=Path(member.name).name
                    if not member.isfile() or name not in meta or name in seen or member.size>16*1024*1024:continue
                    idx,ref=meta[name]
                    if len(tokens(ref))<2:continue
                    with archive.extractfile(member) as f:blob=f.read(16*1024*1024+1)
                    if len(blob)!=member.size:raise ValueError("Incomplete speech clip")
                    file=folder/f"{len(samples)}.wav";file.write_bytes(blob)
                    samples.append((idx,ref,file,hashlib.sha256(blob).hexdigest()));seen.add(name)
                    if len(samples)>=a.samples:break
            if len(samples)!=a.samples:raise ValueError("Incomplete public speech sample")
            # Join the actual recorded voices, with known pauses and an exact reference.
            long_audio=folder/"long-pt.wav";long_ref=" ".join(ref for _,ref,_,_ in samples)
            with wave.open(str(long_audio),"wb") as dst:
                dst.setparams((1,2,16000,0,"NONE","not compressed"))
                for i,(_,ref,file,_) in enumerate(samples):
                    decoded=folder/f"decoded-{i}.wav";extract_audio(file,decoded)
                    with wave.open(str(decoded),"rb") as src:dst.writeframes(src.readframes(src.getnframes()))
                    dst.writeframes(b"\0\0"*8000)
            for model in a.models:
                speech=Speech(model,"pt",a.download_model,"cpu");speech.prepare()
                result=dict(model=model,rows=[],errors=0,reference_words=0,all_nonempty=True)
                for idx,ref,file,sha in samples:
                    t=time.perf_counter();r=speech(file,folder);elapsed=time.perf_counter()-t
                    hyp=" ".join(s["text"].strip() for s in r.get("segments",[]))
                    e,n=errors(ref,hyp)
                    result["errors"]+=e;result["reference_words"]+=n
                    result["all_nonempty"] &= bool(hyp.strip()) and r["status"]=="ok"
                    result["rows"].append(dict(row_index=idx,audio_sha256=sha,reference=ref,recognized=hyp,errors=e,reference_words=n,
                        wer=e/n,elapsed_s=elapsed,audio_duration_s=r.get("audio",{}).get("samples",0)/16000))
                result["wer"]=result["errors"]/result["reference_words"]
                result["provisional_threshold_met"]=result["all_nonempty"] and result["wer"]<=a.max_wer
                report["models"].append(result);write_json(root/"qualidade.json",report)
                print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False),flush=True)
                del speech
            best=min(report["models"],key=lambda x:x["wer"])["model"]
            long_folder=folder/"long-checkpoint";long_folder.mkdir()
            speech=Speech(best,"pt",False,"cpu",block_seconds=30)
            r=speech(long_audio,long_folder)
            hyp=" ".join(s["text"].strip() for s in r.get("segments",[]))
            e,n=errors(long_ref,hyp)
            assert len(r.get("blocks",[]))>=2,"Long benchmark did not cross a block boundary"
            # Reopen completed checkpoints without any additional neural inference.
            from unittest.mock import patch
            with patch.object(type(speech.model),"transcribe",side_effect=AssertionError("Resume unexpectedly inferred audio")):
                resumed=speech(long_audio,long_folder)
            assert r==resumed,"Resume changed recognized output"
            report["long_audio"]=dict(model=best,reference=long_ref,recognized=hyp,wer=e/n,
                blocks=len(r["blocks"]),review_intervals=r["review_intervals"],status=r["status"],
                resume_identical=True,audio_duration_s=r["audio"]["samples"]/16000,
                provisional_threshold_met=r["status"]=="ok" and e/n<=a.max_wer)
            print("LONG ASR:",json.dumps({k:v for k,v in report["long_audio"].items() if k not in ("reference","recognized")},ensure_ascii=False),flush=True)
            report["best_model"]=min(report["models"],key=lambda x:x["wer"])["model"]
            report["quality_approved"]=any(x["provisional_threshold_met"] for x in report["models"]) and report["long_audio"]["provisional_threshold_met"]
            report["quality_scope"]="only this small public sample, no claim of accuracy for real videoaulas"
    except Exception as exc:
        report["error"]=str(exc);write_json(root/"qualidade.json",report);raise
    write_json(root/"qualidade.json",report)
    if not report["quality_approved"]:raise SystemExit(2)
if __name__=="__main__":main()
