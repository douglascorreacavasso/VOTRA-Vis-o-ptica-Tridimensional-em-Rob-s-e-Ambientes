"""Deterministic rendering with independent ground truth depth; real photo zoom check.
Produces evidence files for manual comparison; no hidden-surface inference.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .structure import export,depth_surface,photometric
from .structure_memory import record,compare

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    h,w=480,720;fx=fy=530.;cx=360.;cy=240.
    yy,xx=np.mgrid[:h,:w];dx=(xx-cx)/fx;dy=(yy-cy)/fy
    # Optical rays intersect sphere at (0,0,2.6) of radius .52 or the flat backdrop at 3.5 m.
    A=1+dx*dx+dy*dy;B=-5.2;C=2.6**2-.52**2;disc=B*B-4*A*C
    sphere=disc>=0;z=np.full((h,w),3.5,np.float32);z[sphere]=((-B-np.sqrt(disc[sphere]))/(2*A[sphere])).astype(np.float32)
    xyz=np.stack((dx*z,dy*z,z-2.6),axis=-1);norm=xyz/.52
    light=np.array([-.4,-.5,-.76]);light/=np.linalg.norm(light)
    shade=.22+.78*np.clip(norm@light,0,1)
    ref=np.full((h,w,3),[183,177,164],np.uint8)
    ref[sphere]=np.uint8(np.clip(shade[sphere,None]*np.array([74,165,224]),0,255))
    # Details on the plane remain physical texture rather than protrusions.
    for x in range(25,155,13):cv2.line(ref,(x,70),(x,82),(85,91,95),1)
    cv2.rectangle(ref,(40,295),(165,390),(67,100,145),2)
    cv2.ellipse(ref,(590,365),(62,28),23,0,360,(100,64,150),2)
    im=ref.copy();im[:,510:]=np.uint8(im[:,510:]*.42)
    im[20:45,20:45]=0
    Image.fromarray(ref).save(root/"referencia_sem_sombra.png");Image.fromarray(im).save(root/"entrada.png")
    np.save(root/"z_m.npy",z)
    r=export(im,root/"analise",reference=ref,depth=z,intrinsics=[fx,fy,cx,cy],mask=sphere)
    masks,_,_=photometric(im,ref)
    shadow_support=float(masks["lighting_change_candidate"][:,530:].mean())
    plane=depth_surface(z[:160,510:],[fx,fy,cx-510,cy])
    curve=depth_surface(z[int(cy)-36:int(cy)+36,int(cx)-36:int(cx)+36],
                       [fx,fy,36,36])
    assert shadow_support>.85,(shadow_support,r["photometry"])
    assert plane["kind"]=="planar_candidate",plane
    assert curve["kind"]=="curved_surface_candidate",curve
    assert r["curves"] and r["lines"]
    assert not any(q["mesh_boundary_candidate"] and q["edge_class"]=="lighting_boundary_candidate" for q in r["lines"])
    # A real public-domain example photo bundled with scikit-image, transformed by known zoom.
    from skimage import data
    photo=data.astronaut()
    zoom=cv2.resize(photo,None,fx=1.35,fy=1.35,interpolation=cv2.INTER_LINEAR)
    zoom=np.uint8(zoom*.72)
    mem=record(photo);reg=compare(mem,zoom)
    assert reg["status"]=="registered_2d_structure_candidate",reg
    assert abs(reg["scale_candidate"]-1.35)<.06,reg
    Image.fromarray(photo).save(root/"foto_referencia.png");Image.fromarray(zoom).save(root/"foto_zoom.png")
    summary=dict(shadow_support=shadow_support,plane=plane,curved_patch=curve,photo_registration={k:v for k,v in reg.items() if k!="transferred_prior"},
                 lines=len(r["lines"]),curves=len(r["curves"]),native_details=len(r["detail_points_px"]),
                 real_sensor_accuracy_verified=False,game_mesh_reproduction_verified=False)
    (root/"benchmark.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
