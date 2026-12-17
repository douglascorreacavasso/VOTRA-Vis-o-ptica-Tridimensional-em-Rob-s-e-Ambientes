"""Opt-in versioned neural review classifier, not autonomous action."""
import hashlib,json,sqlite3
from pathlib import Path
import numpy as np

def canonical(v):return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def vector(v):
    a=np.asarray(v,dtype=np.float32)
    if a.shape!=(DIM,) or not np.isfinite(a).all() or np.any(np.abs(a)>1.000001):raise ValueError("Invalid feature vector")
    return a
def rows(data):
    if not isinstance(data,list) or not 8<=len(data)<=20000:raise ValueError("Reviewed dataset required")
    ids=set();groups=set();xs=[];ys=[];hashes=set();cg={0:set(),1:set()}
    for r in data:
        i,g,y=r["id"],r["group"],r["label"]
        if not all(isinstance(v,str) and 1<=len(v)<=128 for v in (i,g)) or i in ids or type(y) is not int or y not in (0,1) or r.get("reviewed") is not True:raise ValueError("Invalid reviewed example")
        x=vector(r["features"]);ids.add(i);groups.add(g);cg[y].add(g);xs.append(x);ys.append(y);hashes.add(digest([i,g,y,x.tolist()]))
    if min(ys.count(0),ys.count(1))<4 or min(map(len,cg.values()))<2:raise ValueError("Insufficient class/group support")
    return np.stack(xs),np.array(ys,dtype=np.int64),ids,groups,hashes
def model(torch):return torch.nn.Sequential(torch.nn.Linear(DIM,16),torch.nn.ReLU(),torch.nn.Linear(16,2))
def restore(torch,m,w):
    expected=m.state_dict()
    if set(w)!=set(expected):raise ValueError("Wrong weight keys")
    state={}
    for k,t in expected.items():
        a=np.asarray(w[k],dtype=np.float32)
        if a.shape!=tuple(t.shape) or not np.isfinite(a).all():raise ValueError("Invalid weights")
        state[k]=torch.tensor(a)
    m.load_state_dict(state)
def evaluate(torch,m,x,y):
    with torch.no_grad():p=m(torch.tensor(x)).argmax(1).numpy()
    scores=[float((p[y==i]==i).mean()) for i in (0,1)]
    return {"recall_by_class":scores,"balanced_accuracy":float(np.mean(scores)),"examples":len(y)}
class ReviewLearner:
    def __init__(self,path):
        self.db=sqlite3.connect(Path(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS review_models (version INTEGER PRIMARY KEY,payload TEXT NOT NULL,digest TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS review_active (slot INTEGER PRIMARY KEY CHECK(slot=1),version INTEGER)")
        self.db.execute("INSERT OR IGNORE INTO review_active VALUES (1,NULL)")
        self.db.commit()
    def _read(self,row):
        if row is None:return None
        n,raw,h=row;d=json.loads(raw)
        if digest(d)!=h or d.get("feature_kind")!=FEATURE_KIND or d.get("schema")!="perception.review-model.v1":raise ValueError("Invalid revision")
        return n,d
    def active(self):
        return self._read(self.db.execute("SELECT m.version,m.payload,m.digest FROM review_active a JOIN review_models m ON a.version=m.version WHERE a.slot=1").fetchone())
    def train(self,training,holdout,*,epochs=160):
        if type(epochs) is not int or not 20<=epochs<=400:raise ValueError("Invalid epoch budget")
        x,y,ids,groups,hs=rows(training);h,z,hi,hg,hh=rows(holdout)
        if ids&hi or groups&hg:raise ValueError("Disjoint train and holdout required")
        split=digest(sorted(hh));prior=self.active()
        if prior:
            old=prior[1]
            if old["holdout_sha256"]!=split or not set(old["training_digests"])<hs:raise ValueError("Fixed holdout and unchanged replay plus new samples required")
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42);m=model(torch)
            if prior:restore(torch,m,prior[1]["weights"])
            before=evaluate(torch,m,h,z) if prior else None
            opt=torch.optim.SGD(m.parameters(),lr=.12)
            xt=torch.tensor(x);yt=torch.tensor(y)
            lossfn=torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(2*np.bincount(y,minlength=2)),dtype=torch.float32))
            for _ in range(epochs):
                opt.zero_grad();loss=lossfn(m(xt),yt)
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
                loss.backward();opt.step()
            after=evaluate(torch,m,h,z)
            w={k:t.detach().cpu().tolist() for k,t in m.state_dict().items()}
        promoted=min(after["recall_by_class"])>=.8
        if before:promoted=promoted and all(a>=b for a,b in zip(after["recall_by_class"],before["recall_by_class"])) and after["balanced_accuracy"]>before["balanced_accuracy"]
        version=prior[0] if prior else None
        if promoted:
            data={"schema":"perception.review-model.v1","feature_kind":FEATURE_KIND,"weights":w,"training_digests":sorted(hs),"holdout_sha256":split,"metrics":after}
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                current=self.active()
                if (current[0] if current else None)!=version:raise RuntimeError("Revision changed")
                version=self.db.execute("SELECT COALESCE(MAX(version),0)+1 FROM review_models").fetchone()[0]
                self.db.execute("INSERT INTO review_models VALUES (?,?,?)",(version,canonical(data),digest(data)))
                self.db.execute("UPDATE review_active SET version=? WHERE slot=1",(version,))
        return {"schema":"perception.review-training.v1","feature_kind":FEATURE_KIND,"before":before,"after":after,"promoted":bool(promoted),"active_version":version,"warm_started":prior is not None,"neural_training_performed":True,"real_world_accuracy_verified":False,"execution_authorized":False}
    def predict(self,v):
        row=self.active()
        if row is None:return {"status":"no_approved_model","execution_authorized":False}
        import torch
        m=model(torch);restore(torch,m,row[1]["weights"])
        with torch.no_grad():p=torch.softmax(m(torch.tensor(vector(v)[None,:])),dim=1)[0].tolist()
        return {"status":"review_candidate","version":row[0],"scores":p,"label_candidate":int(np.argmax(p)),"calibrated_probability_verified":False,"execution_authorized":False}
    def rollback(self,version):
        if type(version) is not int or version<1:raise ValueError("Invalid version")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self._read(self.db.execute("SELECT version,payload,digest FROM review_models WHERE version=?",(version,)).fetchone()):raise ValueError("Unknown version")
            self.db.execute("UPDATE review_active SET version=? WHERE slot=1",(version,))
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

FEATURE_KIND="votra.articulation-review.v1"
DIM=5
def features(segment):
    a,b=segment["range_deg"];t,u=segment["interval_s"];n=segment["samples"];d=segment["net_change_deg"]
    if not all(np.isfinite(v) for v in (a,b,t,u,n,d)) or not 0<=a<=b<=180 or not t<=u or type(n) is not int or n<1 or not -(b-a)<=d<=b-a:raise ValueError("Invalid articulation")
    return [a/180.,b/180.,d/180.,min((u-t)/10.,1.),min(n/100.,1.)]
