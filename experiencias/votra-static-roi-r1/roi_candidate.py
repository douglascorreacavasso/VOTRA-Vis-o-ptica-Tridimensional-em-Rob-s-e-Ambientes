"""VOTRA R1: auditória de ROI (somente formas geométricas sintéticas, sem câmera, sem IA/pesos)."""
from pathlib import Path
import argparse, hashlib, json, math, sqlite3, sys, time
import cv2, numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from votra.visao3d import analyze
REF="6225bd77de1868ef4d37521bb28451c9cd971de1"
PIN="18fbd39ecd97fb684c78e3feb5fbd5a5120da4033e0907d592718a4f16771578"
NATIVE="d11ef5f48809f786858db5e317e92ba3dec92a1b"
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
def digest(x):return sha(canon(x))
def verify():
    raw=(BASE/"factory-pins.json").read_bytes()
    if sha(raw)!=PIN:raise ValueError("manifesto divergente")
    m=json.loads(raw)
    for s in m["sources"]:
        b=(BASE/s["name"]).read_bytes()
        if sha(b)!=s["sha256"] or blob(b)!=s["blob"]:raise ValueError("fábrica divergente")
    if blob((ROOT/"votra/visao3d.py").read_bytes())!=NATIVE:raise ValueError("fonte nativa divergente")
    return m["factory_revision"]
REV=verify()
for k in ["receita","formula","regras","meta"]:sys.path.insert(0,str(BASE/"factories"/k))
from receitas_v32 import grafo_receita
from receitas_v31 import conformidade
from engine import compile_expr,metrics
from mre import MotorRegras,Regra,Observacao
import evolucao as meta
STEPS=["identificar","qualificar","analisar_roi","comparar_oraculo","revisar","exportar"]
def gate(action,facts):
    r=Regra("votra-"+action,(tuple((k,True) for k in sorted(facts)),),"permitir:"+action,1,"validado")
    m=MotorRegras();m.autorizar(r)
    return m.decidir([r],[Observacao(k,v,"roi-static-synthetic") for k,v in facts.items()],action)
def fixture(seed,split):
    if type(seed) is not int or split not in ("train","holdout") or not((100<=seed<112 and split=="train") or(200<=seed<212 and split=="holdout")):raise ValueError("fixture fora do contrato")
    rng=np.random.default_rng(seed);h,w=96,128
    rgb=np.full((h,w,3),(35,45,70),np.uint8)
    rgb=np.clip(rgb.astype(np.int16)+rng.integers(-3,4,size=rgb.shape),0,255).astype(np.uint8)
    x,y=30+seed%7,24+seed%5; ww,hh=25+seed%9,22+seed%11
    gt=np.zeros((h,w),np.uint8); 
    if seed%2:cv2.ellipse(gt,(x+ww//2,y+hh//2),(ww//2,hh//2),0,0,360,1,-1)
    else:gt[y:y+hh,x:x+ww]=1
    rgb[gt.astype(bool)]=(225,186,70)
    roi=(x-5,y-5,ww+11,hh+11)
    return rgb,gt.astype(bool),roi
def native(rgb,roi):
    cv2.setRNGSeed(17);return analyze(rgb,roi=roi)
def facts(res,gt):
    fg=res["foreground"]; union=np.logical_or(fg,gt).sum();iou=float(np.logical_and(fg,gt).sum()/union)
    no_metric=res["mode"]=="roi_only" and all(r["distance_m"] is None and r["width_approx_m"] is None for r in res["regions"]) and res["known_fraction"]==0
    return {"iou":iou,"region_count":len(res["regions"]),"no_metric":bool(no_metric),"area_px":int(fg.sum()),"mask_digest":sha(fg.astype(np.uint8).tobytes()),"regions":res["regions"]}
def pre(roi):
    plan=meta.choose_recipe(limited=True)
    assert meta.validate(plan["escolhida"]["passos"])[0]
    r=gate("admit",{"isolated":True,"source":True,"synthetic":True,"pins":True})
    if r!="permitido":raise ValueError("regra")
    fn=compile_expr("w*h",["w","h"]); w,h=roi[2:];mm=metrics(fn([[w,h]]),[w*h],1e-12,1e-12)
    assert mm["acerto"]==1 and mm["invalidos"]==0
    graph=grafo_receita({"nos":STEPS,"arestas":[[a,b] for a,b in zip(STEPS,STEPS[1:])]})
    return {"plan":plan,"rule":r,"formula":mm,"graph":graph}
class Store:
    def __init__(self,p):
        p=Path(p).resolve()
        if (BASE/"profiles").resolve() not in p.parents:raise ValueError("perfil privado candidato")
        p.mkdir(parents=True,exist_ok=True);self.p=p;self.file=p/"memory.json"
        if not self.file.exists():self.write({"records":[],"nodes":[],"relations":[]})
    def read(self):
        v=json.loads(self.file.read_text(encoding="utf8"))
        if v["digest"]!=digest(v["data"]):raise ValueError("digest divergente")
        return v["data"]
    def write(self,data):
        temp=self.file.with_suffix(".tmp");temp.write_bytes(canon({"digest":digest(data),"data":data}));temp.replace(self.file)
    def audit(self,seed,split):
        revision=verify();rgb,gt,roi=fixture(seed,split);t=time.perf_counter_ns();trace=["identificar"]
        key=digest([REF,NATIVE,revision,sha(Path(__file__).read_bytes()),cv2.__version__,np.__version__,seed,split,sha(rgb.tobytes()),roi])
        s=self.read()
        for v in s["records"]:
            if v["key"]==key:
                if v["digest"]!=digest(v["proof"]) or not v["proof"]["approved"]:raise ValueError("prova inválida")
                return {**v["proof"],"reused":True,"new_native":False,"time_ms":(time.perf_counter_ns()-t)/1e6}
        pr=pre(roi);trace.append("qualificar")
        out=native(rgb,roi);trace.append("analisar_roi");f=facts(out,gt);trace.append("comparar_oraculo")
        trace.append("revisar")
        # Export is the terminal planned evidence serialization; only verified results are committed.
        cf=conformidade({"variantes":[STEPS[:-1]],"observado":trace})
        decision=gate("audit",{"factory_recipe":cf["conforme"],"no_metric":f["no_metric"],"oracle":f["iou"]>=.90,"region":f["region_count"]==1})
        approved=decision=="permitido"
        proof={"key":key,"revision":revision,"split":split,"seed":seed,"approved":approved,"native":f,"pre":pr,"final":{"recipe":cf,"rule":decision,"trace":trace,"export_after_gate":approved},"pulse":{"pixels":f["area_px"],"iou":f["iou"],"region_count":f["region_count"],"novel":True},"neural":False,"metric":False}
        pd=digest(proof)
        # No held-out or negative evidence becomes a learning node.
        if approved:
            with sqlite3.connect(self.p/"factory.sqlite") as db:
                meta.setup(db);meta.assertion(db,pd,"synthetic_roi_verified",True,0,None,"native-VOTRA")
            s["records"].append({"key":key,"digest":pd,"proof":proof})
            if split=="train":
                total=rgb.shape[0]*rgb.shape[1]
                node={"key":key,"weight":f["iou"],"xyz":[roi[2]/rgb.shape[1],roi[3]/rgb.shape[0],f["area_px"]/total],"source":"synthetic_roi","proof":pd}
                s["nodes"].append(node);s["relations"].append({"from":"synthetic-roi","to":key,"type":"verified-static-mask","proof":pd})
            self.write(s)
        return {**proof,"reused":False,"new_native":True,"time_ms":(time.perf_counter_ns()-t)/1e6}
    def retrieve(self,xyz):
        if len(xyz)!=3 or not all(math.isfinite(x) and 0<=x<=1 for x in xyz):raise ValueError("descritor")
        return sorted([{**n,"score":math.dist(xyz,n["xyz"])/(.1+n["weight"])} for n in self.read()["nodes"]],key=lambda n:(n["score"],n["key"]))[:3]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--fixture",type=int,required=True);p.add_argument("--split",choices=["train","holdout"],required=True);p.add_argument("--profile",default="preview");a=p.parse_args()
    if not a.profile.isalnum():raise ValueError("perfil")
    print(json.dumps(Store(BASE/"profiles"/a.profile).audit(a.fixture,a.split),ensure_ascii=False))
if __name__=="__main__":main()
