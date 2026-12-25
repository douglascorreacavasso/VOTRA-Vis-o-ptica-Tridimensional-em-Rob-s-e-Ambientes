import json,sys,time,statistics,hashlib,subprocess
from pathlib import Path
from roi_candidate import *
BASE=Path(__file__).resolve().parent
profile=BASE/"profiles"/"qar1"
if profile.exists():raise ValueError("preserve prior evidence")
s=Store(profile);rows=[];baseline=[];repeat=[]
for split,seeds in [("train",range(100,112)),("holdout",range(200,212))]:
    for seed in seeds:
        rgb,gt,roi=fixture(seed,split);t=time.perf_counter_ns();direct=facts(native(rgb,roi),gt);dt=(time.perf_counter_ns()-t)/1e6
        v=s.audit(seed,split);rows.append({"direct":direct,"receipt":v});baseline.append(dt)
mem=s.file.read_bytes();assert len(s.read()["nodes"])==12
for seed in range(200,212):
    v=s.audit(seed,"holdout");repeat.append(v)
# restart in separate process: same native result and no new computation
r=json.loads(subprocess.check_output([sys.executable,str(BASE/"roi_candidate.py"),"--fixture","200","--split","holdout","--profile","qar1"],text=True))
# same profile reopen then exact cache
other=Store(profile).audit(200,"holdout")
checks={"native_exact_24":all(x["direct"]==x["receipt"]["native"] for x in rows),"oracle_iou_90":all(x["receipt"]["approved"] for x in rows),"no_metric_or_neural":all(not x["receipt"]["neural"] and not x["receipt"]["metric"] and x["receipt"]["native"]["no_metric"] for x in rows),"four_factories":all(x["receipt"]["pre"]["rule"]=="permitido" and x["receipt"]["pre"]["formula"]["acerto"]==1 and x["receipt"]["final"]["recipe"]["conforme"] for x in rows),"holdout_separate":len(s.read()["nodes"])==len(s.read()["relations"])==12,"exact_reuse_12":all(x["reused"] and not x["new_native"] for x in repeat),"reopen":other["reused"] and not other["new_native"] and r["reused"] and not r["new_native"],"unchanged_memory":mem==s.file.read_bytes(),"weighted_xyz":len(s.retrieve([.2,.3,.1]))==3}
before=s.file.read_bytes()
try:s.audit(99,"train");checks["unknown_fixture_refused"]=False
except ValueError:checks["unknown_fixture_refused"]=before==s.file.read_bytes()
try:s.retrieve([float("nan"),0,0]);checks["nonfinite_refused"]=False
except ValueError:checks["nonfinite_refused"]=before==s.file.read_bytes()
def p50(a):return statistics.median(a)
proof={"source":REF,"status":"PARTIAL_ROI_ONLY_NOT_NEURAL","checks":checks,"n":len(rows),"n_replay":len(repeat),"iou_min":min(x["direct"]["iou"] for x in rows),"native_ms_p50":p50(baseline),"new_audit_ms_p50":p50([x["receipt"]["time_ms"] for x in rows]),"reuse_ms_p50":p50([x["time_ms"] for x in repeat]),"graph":{k:len(v) for k,v in s.read().items()},"weights_downloaded":False,"neural_inference":False,"camera":False,"fixture_only":True}
(BASE/"proof.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding="utf8")
(BASE/"receipts.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
print(json.dumps(proof,indent=2))
raise SystemExit(not all(checks.values()))
