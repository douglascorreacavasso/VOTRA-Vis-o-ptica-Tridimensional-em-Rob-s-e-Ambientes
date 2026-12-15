"""Fuse registered metric RGB-D views around a target and report angular coverage.
Unknown/occluded geometry is not invented. Input poses are supplied, not estimated.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from PIL import Image
from .coverage import assess
from .fusion import Camera,SceneFusion

def run(manifest,out,voxel_m=.05,step=2,max_voxels=250000):
    manifest=Path(manifest).resolve();out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    spec=json.loads(manifest.read_text(encoding="utf-8"))
    if spec.get("units")!="m" or spec.get("depth_kind")!="optical_z_m" or spec.get("static_scene_declared") is not True:
        raise ValueError("Explicit metric optical Z and static scene required")
    views=spec["views"]
    if not isinstance(views,list) or not 2<=len(views)<=100 or not isinstance(step,int) or step<1:
        raise ValueError("2–100 registered views and positive stride required")
    coverage=assess([v["world_from_camera"] for v in views],spec["target_xyz_m"],spec.get("up_axis",[0,-1,0]))
    fusion=SceneFusion(voxel_m,max_voxels,100)
    records=[];sources=set()
    for v in views:
        paths=[(manifest.parent/v[k]).resolve() for k in ("rgb","depth")]
        if tuple(paths) in sources:raise ValueError("Repeated view files")
        sources.add(tuple(paths))
        with Image.open(paths[0]) as im:
            if im.width*im.height>7680*4320:raise ValueError("Image exceeds 8K budget")
            rgb=np.array(im.convert("RGB"))
        if paths[1].stat().st_size>7680*4320*8+4096:raise ValueError("Depth file exceeds budget")
        z=np.load(paths[1],allow_pickle=False)
        if z.shape!=rgb.shape[:2] or z.dtype.kind!="f":raise ValueError("Expected aligned floating metric depth")
        valid=np.isfinite(z)&(z>0)
        if v.get("mask"):
            with Image.open(manifest.parent/v["mask"]) as im:m=np.array(im.convert("L"))
            if m.shape!=z.shape or not np.isin(m,[0,127,255]).all():raise ValueError("Invalid tri-state mask")
            valid&=m!=127
        if not valid[::step,::step].any():raise ValueError("View lacks sampled metric observations")
        stats=fusion.add(rgb,z,Camera(*v["intrinsics"]),v["world_from_camera"],v["id"],stride=step,static_mask=valid)
        records.append(dict(id=v["id"],stats=stats))
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".orbit-",dir=out.parent))
    try:
        n=fusion.export_ply(tmp/"observados.ply")
        shared=fusion.export_ply(tmp/"multivista.ply",2)
        points,colors,hits=fusion.points()
        np.savez_compressed(tmp/"observacoes.npz",xyz_m=points,rgb=colors,view_support=hits)
        report=dict(units="m",depth_kind="optical_z_m",voxel_m=voxel_m,views=records,coverage=coverage,
                    observed_voxels=n,multiple_view_voxels=shared,hidden_surfaces="not_reconstructed",
                    registration_accuracy="not_established",full_surface_reconstruction_verified=False)
        (tmp/"orbita.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
        return report
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--out",required=True)
    p.add_argument("--voxel-m",type=float,default=.05);p.add_argument("--step",type=int,default=2)
    a=p.parse_args();print(json.dumps(run(a.manifest,a.out,a.voxel_m,a.step),indent=2))

if __name__=="__main__":main()
