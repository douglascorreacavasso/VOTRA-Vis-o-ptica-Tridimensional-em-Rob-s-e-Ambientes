"""Small, public Brazilian Portuguese speech quality benchmark. No private media."""
import argparse,hashlib,json,re,tempfile,time,unicodedata,urllib.request
from pathlib import Path
from .media_mining import Speech,write_json
SOURCE="https://huggingface.co/datasets/google/fleurs"
LICENSE="https://creativecommons.org/licenses/by/4.0/"
ENDPOINT="https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config=pt_br&split=test&offset=0&length="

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
    p.add_argument("--download-model",action="store_true");a=p.parse_args()
    if not 2<=a.samples<=32 or not 0<a.max_wer<=1:p.error("Invalid benchmark settings")
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    report=dict(dataset=SOURCE,credit="Google Research and FLEURS contributors",license=LICENSE,config="pt_br",split="test",sample_count=a.samples,
                threshold=a.max_wer,scope="small ordered sample, not representative of all speech; no lecture-specific validation",models=[],quality_approved=False)
    write_json(root/"qualidade.json",report)
    try:
        rows=json.loads(download(ENDPOINT+str(a.samples),4*1024*1024))["rows"]
        if len(rows)!=a.samples:raise ValueError("Incomplete public speech sample")
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);samples=[]
            for i,entry in enumerate(rows):
                row=entry["row"];ref=row.get("raw_transcription") or row["transcription"]
                if len(tokens(ref))<2:raise ValueError("Empty reference")
                audio=row["audio"];src=audio[0]["src"];blob=download(src,16*1024*1024)
                file=folder/f"{i}.wav";file.write_bytes(blob)
                samples.append((entry["row_idx"],ref,file,hashlib.sha256(blob).hexdigest()))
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
            report["best_model"]=min(report["models"],key=lambda x:x["wer"])["model"]
            report["quality_approved"]=any(x["provisional_threshold_met"] for x in report["models"])
            report["quality_scope"]="only this small public sample, no claim of accuracy for real videoaulas"
    except Exception as exc:
        report["error"]=str(exc);write_json(root/"qualidade.json",report);raise
    write_json(root/"qualidade.json",report)
    if not report["quality_approved"]:raise SystemExit(2)
if __name__=="__main__":main()
