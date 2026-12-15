"""Supervised appearance candidates for materials; no physical composition inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np

MATERIALS=("paper","wood","metal","plastic")
FEATURE_VERSION=1

def features(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<12:
        raise ValueError("Expected uint8 BGR crop >=12 px")
    h,w=image.shape[:2]
    g=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(16,16),interpolation=cv2.INTER_AREA)/255.
    edge=cv2.Canny(np.uint8(g*255),40,120)/255.
    hist=np.concatenate([np.histogram(image[:,:,i],bins=8,range=(0,256))[0]/(h*w) for i in range(3)])
    return np.r_[g.ravel(),edge.ravel(),np.clip(np.log(w/h),-3,3)/3,hist].astype(np.float64)

def read_examples(path):
    path=Path(path).resolve()
    rows=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows,list) or not 8<=len(rows)<=1000:raise ValueError("Require 8–1000 explicitly labelled crops")
    x=[];y=[];groups=[];hashes=set();pixel_hashes=set()
    for row in rows:
        if row.get("verified") is not True or row.get("material") not in MATERIALS or not isinstance(row.get("group"),str) or not row["group"].strip():
            raise ValueError("Manual verified material and source group required")
        p=(path.parent/row["image"]).resolve()
        if not p.is_file() or p.stat().st_size>16*1024*1024:raise ValueError("Missing crop or too large")
        raw=p.read_bytes();digest=sha256(raw).hexdigest()
        if digest in hashes:raise ValueError("Duplicate image bytes")
        hashes.add(digest)
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError("Cannot decode crop")
        decoded=sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
        if decoded in pixel_hashes:raise ValueError("Duplicate decoded pixels")
        pixel_hashes.add(decoded)
        x.append(features(image));y.append(MATERIALS.index(row["material"]));groups.append(row["group"])
    return np.array(x),np.array(y),np.array(groups),sorted(hashes)

def _softmax(z):
    z=z-z.max(axis=1,keepdims=True);e=np.exp(z)
    return e/e.sum(axis=1,keepdims=True)

def fit(x,y,groups,validation_groups,epochs=250,seed=17):
    x=np.asarray(x,float);y=np.asarray(y);groups=np.asarray(groups)
    if x.ndim!=2 or x.shape[1]!=537 or not np.isfinite(x).all() or y.shape!=(len(x),) or y.dtype.kind not in "iu" or groups.shape!=(len(x),) or not set(y.tolist())<=set(range(4)):
        raise ValueError("Invalid examples")
    if not 1<=epochs<=1000:raise ValueError("Invalid epoch count")
    requested=set(validation_groups)
    if not requested or not requested<=set(groups.tolist()):raise ValueError("Unknown validation group")
    hold=np.isin(groups,list(requested));train=~hold
    if not train.any() or not hold.any() or set(y[train])!=set(range(4)) or set(y[hold])!=set(range(4)):
        raise ValueError("Disjoint source groups with every material in train and validation required")
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.035,(537,32));b=np.zeros(32);v=rng.normal(0,.07,(32,4));c=np.zeros(4)
    X=x[train];target=np.eye(4)[y[train]]
    for _ in range(epochs):
        H=np.tanh(X@w+b);P=_softmax(H@v+c)
        d=(P-target)/len(X);dh=(d@v.T)*(1-H*H)
        w-=.08*(X.T@dh+.0001*w);b-=.08*dh.sum(axis=0)
        v-=.08*(H.T@d+.0001*v);c-=.08*d.sum(axis=0)
    pred=_softmax(np.tanh(x[hold]@w+b)@v+c).argmax(axis=1)
    cm=np.zeros((4,4),int);np.add.at(cm,(y[hold],pred),1)
    accuracy=float((pred==y[hold]).mean())
    model=dict(feature_version=FEATURE_VERSION,materials=list(MATERIALS),w=w.tolist(),b=b.tolist(),v=v.tolist(),c=c.tolist(),
               report=dict(train_examples=int(train.sum()),validation_examples=int(hold.sum()),
                           validation_groups=sorted(set(groups[hold].tolist())),accuracy=accuracy,
                           confusion_matrix=cm.tolist(),epochs=epochs,seed=seed,
                           deployment_approved=False))
    return model

def predict(image,model,threshold=.8):
    if model.get("feature_version")!=FEATURE_VERSION or model.get("materials")!=list(MATERIALS) or not .5<=threshold<=1:
        raise ValueError("Incompatible model or threshold")
    w,b,v,c=(np.asarray(model[k],float) for k in ("w","b","v","c"))
    if [a.shape for a in (w,b,v,c)]!=[(537,32),(32,),(32,4),(4,)] or not all(np.isfinite(a).all() for a in (w,b,v,c)):
        raise ValueError("Invalid weights")
    p=_softmax(np.tanh(features(image)[None]@w+b)@v+c)[0];i=int(p.argmax())
    return dict(material_candidate=MATERIALS[i] if p[i]>=threshold else "unknown",
                score=float(p[i]),score_kind="uncalibrated_softmax",composition_verified=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    t=sub.add_parser("train");t.add_argument("examples");t.add_argument("--validation-group",action="append",required=True);t.add_argument("--out",required=True);t.add_argument("--epochs",type=int,default=250)
    t.add_argument("--consent",action="store_true")
    q=sub.add_parser("predict");q.add_argument("image");q.add_argument("--model",required=True);q.add_argument("--threshold",type=float,default=.8)
    a=p.parse_args()
    if a.mode=="train":
        if not a.consent:p.error("Authorize training on manually verified local crops")
        if Path(a.out).exists():p.error("Output exists")
        x,y,g,hashes=read_examples(a.examples);model=fit(x,y,g,a.validation_group,a.epochs)
        model["source_hashes"]=hashes
        with Path(a.out).open("x",encoding="utf-8") as f:json.dump(model,f,allow_nan=False)
        print(json.dumps(model["report"],indent=2))
    else:
        print(json.dumps(predict(cv2.imread(a.image),json.loads(Path(a.model).read_text()),a.threshold),indent=2))

if __name__=="__main__":main()
