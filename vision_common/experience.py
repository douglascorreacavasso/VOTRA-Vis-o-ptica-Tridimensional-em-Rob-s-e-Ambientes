"""Portable, explicitly authorised labelled feature exchange (no original images)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import cv2
import numpy as np
from .material import features,fit,MATERIALS,FEATURE_VERSION

SCHEMA="vision-material-experience-v1"
PROJECTS=("OTA","OCROTA","VOTRA")
def read(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>32*1024*1024:raise ValueError("Invalid or oversized JSON")
    return json.loads(path.read_text(encoding="utf-8"))

def save(path,data):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))

def export(manifest,project):
    if project not in PROJECTS:raise ValueError("Invalid project")
    manifest=Path(manifest).resolve();rows=read(manifest)
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError("Require 1–1000 labelled examples")
    records=[]
    for row in rows:
        if row.get("verified") is not True or row.get("material") not in MATERIALS:raise ValueError("Human verified labels required")
        group=row.get("group")
        if not isinstance(group,str) or not group.strip() or len(group)>128:raise ValueError("Stable source group required")
        p=(manifest.parent/row["image"]).resolve()
        if not p.is_file() or p.stat().st_size>16*1024*1024:raise ValueError("Missing/oversized crop")
        raw=p.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape[0]*im.shape[1]>7680*4320:raise ValueError("Invalid crop")
        pixel=sha256(str(im.shape).encode()+im.tobytes()).hexdigest()
        records.append(dict(pixel_sha256=pixel,material=row["material"],group=group,verified=True,
                            projects=[project],features=features(im).tolist()))
    return merge([dict(schema=SCHEMA,feature_version=FEATURE_VERSION,records=records)])

def merge(bundles):
    if not 1<=len(bundles)<=30:raise ValueError("1–30 bundles required")
    records={}
    for b in bundles:
        if b.get("schema")!=SCHEMA or b.get("feature_version")!=FEATURE_VERSION or not isinstance(b.get("records"),list) or len(b["records"])>1000:
            raise ValueError("Incompatible bundle")
        for r in b["records"]:
            key=r.get("pixel_sha256");g=r.get("group");p=r.get("projects")
            if (not isinstance(key,str) or not re.fullmatch(r"[0-9a-f]{64}",key) or r.get("verified") is not True
                or r.get("material") not in MATERIALS or not isinstance(g,str) or not g.strip() or len(g)>128
                or not isinstance(p,list) or not p or any(x not in PROJECTS for x in p)):
                raise ValueError("Invalid labelled record")
            x=np.asarray(r["features"],float)
            if x.shape!=(537,) or not np.isfinite(x).all() or (np.abs(x)>1.000001).any():raise ValueError("Invalid feature vector")
            clean=dict(pixel_sha256=key,material=r["material"],group=g,verified=True,projects=sorted(set(p)),features=x.tolist())
            if key in records:
                old=records[key]
                if old["material"]!=clean["material"] or old["group"]!=g or old["features"]!=clean["features"]:
                    raise ValueError("Conflicting duplicate; human review required")
                old["projects"]=sorted(set(old["projects"]+clean["projects"]))
            else:records[key]=clean
            if len(records)>1000:raise ValueError("Merged dataset exceeds 1000 examples")
    return dict(schema=SCHEMA,feature_version=FEATURE_VERSION,records=[records[k] for k in sorted(records)])

def train(bundle,validation_groups,epochs=250):
    b=merge([bundle]);r=b["records"]
    if len(r)<8:raise ValueError("At least 8 records required")
    m=fit(np.array([v["features"] for v in r]),np.array([MATERIALS.index(v["material"]) for v in r]),
          np.array([v["group"] for v in r]),validation_groups,epochs)
    m["source_hashes"]=[v["pixel_sha256"] for v in r]
    m["experience_projects"]=sorted({p for v in r for p in v["projects"]})
    m["label_provenance"]="human_declared_not_independently_authenticated"
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("export");a.add_argument("manifest");a.add_argument("--project",choices=PROJECTS,required=True)
    a=s.add_parser("merge");a.add_argument("bundles",nargs="+")
    a=s.add_parser("train");a.add_argument("bundle");a.add_argument("--validation-group",action="append",required=True);a.add_argument("--epochs",type=int,default=250)
    for a in s.choices.values():
        a.add_argument("--out",required=True);a.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Authorize local exchange/training of verified feature data")
    if Path(a.out).exists():p.error("Output exists")
    r=export(a.manifest,a.project) if a.mode=="export" else merge([read(p) for p in a.bundles]) if a.mode=="merge" else train(read(a.bundle),a.validation_group,a.epochs)
    save(a.out,r)
    print(json.dumps(r.get("report",dict(records=len(r.get("records",[])))),indent=2))

if __name__=="__main__":main()
