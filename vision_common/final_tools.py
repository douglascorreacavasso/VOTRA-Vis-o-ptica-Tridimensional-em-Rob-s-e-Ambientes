"""Conservative multiview surface, portable review assets and measured depth tools."""
import argparse,json,math,shutil,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from .fusion import Camera,SceneFusion
from .coverage import assess
from .surface_reconstruction import mesh,write_obj
from .media_mining import digest,write_json
from . import experience,material

def atomic(out,worker):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".vision-",dir=out.parent))
    try:
        result=worker(tmp)
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
        return result
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def multiview(manifest,out,*,stride=4,voxel=.05):
    manifest=Path(manifest).resolve()
    spec=json.loads(manifest.read_text(encoding="utf-8"))
    if spec.get("units")!="m" or spec.get("depth_kind")!="optical_z_m" or spec.get("static_scene_declared") is not True:
        raise ValueError("Calibrated static optical Z required")
    views=spec["views"]
    if not 2<=len(views)<=36:raise ValueError("2–36 views required")
    cov=assess([v["world_from_camera"] for v in views],spec["target_xyz_m"],spec.get("up_axis",[0,-1,0]))
    def work(tmp):
        fusion=SceneFusion(voxel,250000,36);records=[];seen=set();total=0;files={str(manifest):digest(manifest)}
        for i,v in enumerate(views):
            rgbpath=(manifest.parent/v["rgb"]).resolve();depthpath=(manifest.parent/v["depth"]).resolve()
            for p in (rgbpath,depthpath):files[str(p)]=digest(p)
            key=(files[str(rgbpath)],files[str(depthpath)])
            if key in seen:raise ValueError("Duplicate RGB-D observation")
            seen.add(key)
            with Image.open(rgbpath) as im:
                if im.width*im.height>4096*2160:raise ValueError("Image exceeds surface budget")
                rgb=np.array(im.convert("RGB"))
            if depthpath.stat().st_size>4096*2160*8+4096:raise ValueError("Depth exceeds budget")
            z=np.load(depthpath,allow_pickle=False,mmap_mode="r")
            if z.shape!=rgb.shape[:2] or z.dtype.kind!="f":raise ValueError("Aligned floating depth required")
            mask=np.isfinite(z)&(z>0)&(z<=10000)
            if v.get("mask"):
                p=(manifest.parent/v["mask"]).resolve();files[str(p)]=digest(p)
                with Image.open(p) as im:
                    if im.size!=rgb.shape[1::-1]:raise ValueError("Mask shape")
                    mask &= np.array(im.convert("L"))==255
            pose=np.asarray(v["world_from_camera"],float)
            stats=fusion.add(rgb,z,Camera(*v["intrinsics"]),pose,v["id"],stride=stride,static_mask=mask)
            g=mesh(z,v["intrinsics"],stride=stride,mask=mask)
            total+=len(g["vertices"])
            if total>2000000:raise ValueError("Combined vertex limit")
            g["vertices"]=g["vertices"]@pose[:3,:3].T+pose[:3,3]
            g["normals"]=g["normals"]@pose[:3,:3].T
            folder=tmp/f"view-{i:02d}";folder.mkdir()
            Image.fromarray(rgb).save(folder/"observed.png");write_obj(folder,g)
            records.append(dict(id=v["id"],folder=folder.name,vertices=len(g["vertices"]),faces=len(g["faces"]),stats=stats))
        fusion.export_ply(tmp/"observados.ply");fusion.export_ply(tmp/"multivista.ply",2)
        xyz,rgb,hits=fusion.points();np.savez_compressed(tmp/"observacoes.npz",xyz_m=xyz,rgb=rgb,view_support=hits)
        if any(digest(p)!=h for p,h in files.items()):raise ValueError("Input changed")
        report=dict(schema="vision-multiview-surface-v1",units="m",coverage=cov,views=records,
                    inputs=files,observed_voxels=len(xyz),multiple_view_voxels=int((hits>=2).sum()),
                    mesh_policy="independent_observed_patches_not_welded",hidden_geometry="unknown",
                    registration_accuracy_verified=False,solid_verified=False)
        report["asset_sha256"]={str(p.relative_to(tmp)).replace("\\","/"):digest(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        write_json(tmp/"manifest.json",report);return report
    return atomic(out,work)

def bridge(source,out):
    """Export a bounded, non-solid reference mesh for game editors."""
    source=Path(source);m=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema")!="vision-observed-surface-v1" or m.get("geometry_status")!="observed_depth_mesh_candidate":raise ValueError("Observed geometry package required")
    p=source/"geometry.npz";h=digest(p)
    if m["asset_sha256"].get("geometry.npz")!=h or p.stat().st_size>64*1024*1024:raise ValueError("Geometry hash/budget")
    with np.load(p,allow_pickle=False) as g:
        v=g["vertices"];f=g["faces"];uv=g["uv"];n=g["normals"]
    if not (v.ndim==2 and v.shape[1]==3 and 3<=len(v)<=4096 and f.ndim==2 and f.shape[1]==3 and 1<=len(f)<=8192 and f.dtype.kind in "iu" and f.min()>=0 and f.max()<len(v) and uv.shape==(len(v),2) and n.shape==v.shape and np.isfinite(v).all() and np.isfinite(uv).all() and np.isfinite(n).all()):
        raise ValueError("Invalid or oversized reference; reconstruct using larger stride")
    if np.any(abs(v)>1e6) or np.any((uv<0)|(uv>1)) or not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-4):raise ValueError("Invalid coordinates")
    if digest(p)!=h:raise ValueError("Geometry changed")
    data=dict(schema="vision-game-reference-v1",units="m",coordinate_system="camera_x_right_y_down_z_forward",
              source_sha256=h,vertices=v.tolist(),faces=f.tolist(),uv=uv.tolist(),normals=n.tolist(),
              collision_enabled=False,solid_verified=False,hidden_geometry="unknown")
    def work(tmp):
        write_json(tmp/"reference.json",data)
        texture=source/"observed.png";expected=m["asset_sha256"].get("observed.png")
        if digest(texture)!=expected:raise ValueError("Texture hash mismatch")
        shutil.copyfile(texture,tmp/"observed.png")
        if digest(tmp/"observed.png")!=expected:raise ValueError("Texture changed")
        result=dict(schema="vision-game-reference-package-v1",assets={x.name:digest(x) for x in tmp.iterdir()},targets=["PLAYER","Studio Games"],review_only=True)
        write_json(tmp/"manifest.json",result);return result
    return atomic(out,work)

def project(z,intrinsics,backend="cpu"):
    """Optical Z to XYZ on selected device; no implicit fallback."""
    z=np.asarray(z,np.float32)
    if z.ndim!=2 or not 1<=z.size<=7680*4320:raise ValueError("Depth shape/budget")
    c=Camera(*intrinsics)
    if backend=="cpu":
        y,x=np.indices(z.shape,dtype=np.float32);valid=np.isfinite(z)&(z>0)
        pts=np.stack(((x-c.cx)*z/c.fx,(y-c.cy)*z/c.fy,z),-1);pts[~valid]=np.nan
        return pts
    if backend!="cuda":raise ValueError("Unknown backend")
    try:import torch
    except ImportError as exc:raise RuntimeError("External PyTorch CUDA required") from exc
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; no CPU fallback")
    d=torch.as_tensor(z,device="cuda");y,x=torch.meshgrid(torch.arange(z.shape[0],device="cuda",dtype=torch.float32),torch.arange(z.shape[1],device="cuda",dtype=torch.float32),indexing="ij")
    p=torch.stack(((x-c.cx)*d/c.fx,(y-c.cy)*d/c.fy,d),-1);p[~(torch.isfinite(d)&(d>0))]=float("nan")
    return p.cpu().numpy()

def depth_check(out,backend="cpu"):
    z=np.full((160,240),2.,np.float32);z[5,9]=np.nan;z[9,5]=0
    intr=[200,200,119.5,79.5];a=project(z,intr,"cpu");b=project(z,intr,backend)
    if not np.array_equal(np.isnan(a),np.isnan(b)) or not np.allclose(a,b,equal_nan=True,atol=1e-5):raise ValueError("Depth parity failed")
    result=dict(backend=backend,valid_points=int(np.isfinite(b).all(axis=2).sum()),max_difference_m=float(np.nanmax(abs(a-b))),physical_calibration_verified=False)
    return atomic(out,lambda tmp:(write_json(tmp/"depth-check.json",result),result)[1])

def learn(bundle,out,groups,epochs=250):
    """Train a new candidate from human-labelled experiences; do not replace active model."""
    bundle=Path(bundle);h=digest(bundle);b=experience.read(bundle)
    model=experience.train(b,groups,epochs)
    report=model["report"];cm=np.asarray(report["confusion_matrix"])
    recall=np.diag(cm)/cm.sum(axis=1)
    result=dict(schema="vision-learning-review-v1",bundle_sha256=h,validation=report,
                recall_by_material=dict(zip(material.MATERIALS,recall.tolist())),
                minimum_review_gate=bool(report["validation_examples"]>=20 and min(recall)>=.8),
                deployment_approved=False)
    if digest(bundle)!=h:raise ValueError("Bundle changed")
    def work(tmp):
        write_json(tmp/"candidate.json",model);write_json(tmp/"learning-report.json",result);return result
    return atomic(out,work)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("multiview");a.add_argument("manifest");a.add_argument("--stride",type=int,default=4);a.add_argument("--voxel",type=float,default=.05)
    a=s.add_parser("bridge");a.add_argument("source")
    a=s.add_parser("learn");a.add_argument("bundle");a.add_argument("--validation-group",action="append",required=True);a.add_argument("--epochs",type=int,default=250)
    a=s.add_parser("depth-check");a.add_argument("--backend",choices=["cpu","cuda"],default="cpu")
    for a in s.choices.values():a.add_argument("--out",required=True);a.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Authorize local processing")
    r=multiview(a.manifest,a.out,stride=a.stride,voxel=a.voxel) if a.mode=="multiview" else bridge(a.source,a.out) if a.mode=="bridge" else learn(a.bundle,a.out,a.validation_group,a.epochs) if a.mode=="learn" else depth_check(a.out,a.backend)
    print(json.dumps(r,ensure_ascii=False))
if __name__=="__main__":main()
