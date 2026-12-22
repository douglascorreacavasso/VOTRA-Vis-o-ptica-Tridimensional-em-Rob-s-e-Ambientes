import numpy as np, cv2, json, sys, subprocess, collections
from ota.cena3d import project_depth, Camera
from ota.qualidade3d import assess
from votra.optics import localized_optical_quality
from votra.timebase import FrameClock

dim=256
cam=Camera(250,250,127.5,127.5)
y,x=np.indices((dim,dim))
rays=np.stack(((x-cam.cx)/cam.fx,(y-cam.cy)/cam.fy,np.ones_like(y)),axis=-1)
def frame(polis):
    depth=np.full((dim,dim), np.inf)
    rgb=np.full((dim,dim,3),35,np.uint8)
    labels=np.zeros((dim,dim),np.int32)
    maxres=0.
    for p in polis:
        a=np.asarray(p["pts"])*.01
        if len(a)<3: continue
        # Fixed, calibrated virtual camera looking along ORIGAMI -z.
        a[:,1]*=-1
        a[:,2]=1.8-a[:,2]
        u,s,vh=np.linalg.svd(a-a.mean(axis=0),full_matrices=False)
        if s[1]<1e-8: continue
        n=vh[-1]
        maxres=max(maxres,float(np.max(np.abs((a-a[0])@n))))
        uv=np.column_stack((cam.fx*a[:,0]/a[:,2]+cam.cx,cam.fy*a[:,1]/a[:,2]+cam.cy))
        mask=np.zeros((dim,dim),np.uint8)
        cv2.fillPoly(mask,[np.rint(uv*16).astype(np.int32)],1,shift=4)
        yy,xx=np.nonzero(mask)
        den=rays[yy,xx]@n
        z=np.divide(a[0]@n,den,out=np.full_like(den,np.inf),where=np.abs(den)>1e-9)
        near=(z>0)&(z<depth[yy,xx])
        depth[yy[near],xx[near]]=z[near]
        col=int(p['cor'] or 0x888888)
        rgb[yy[near],xx[near]]=[(col>>16)&255,(col>>8)&255,col&255]
        labels[yy[near],xx[near]]=p['id']
    depth[~np.isfinite(depth)]=np.nan
    xyz=project_depth(depth,cam)
    covered=np.isfinite(xyz).all(axis=-1)
    quality=assess(rgb,depth)
    optics=localized_optical_quality(rgb)
    assert np.array_equal(covered,labels>0)
    return dict(visible_ids=np.unique(labels[covered]).tolist(),valid=int(covered.sum()),trusted=int(quality["usable"].sum()),flags=quality["counts"],optical_warnings=optics["global_quality"]["warnings"],max_input_nonplanarity_m=maxres)

scenarios=dict(espacado=[-60,-35,-10,15,40,65],proximo=[-16,-10,-4,2,8,14],sobreposto=[0,0,0,0,0,0])
all_rows={}
for k,offsets in scenarios.items():
    raw=json.loads(subprocess.check_output(['node',sys.argv[1],sys.argv[2],*map(str,offsets)]))
    opening={}
    clock=FrameClock(file_source=True,fps=30)
    rows=[]
    for i,f in enumerate(raw["frames"]):
        t,src=clock.sample(i,i/30)
        stats=frame(f["polis"])
        data=dict(geometry=stats,collisions=f["collisions"],resolution_errors=f["errors"])
        if i<=90: opening[f['theta']]=data
        else: assert data==opening[f['theta']],f["theta"]
        rows.append(dict(index=i,phase="abertura" if i<=90 else "fechamento",angle=f['theta'],t=t,time_source=src,**data))
    all_rows[k]=dict(models=raw["models"],pieces=raw["mechanisms"],offsets_cm=offsets,rows=rows,
      collision_frames=sum(bool(r['collisions']) for r in rows),resolution_errors=sum(bool(r['resolution_errors']) for r in rows),
      pairs=sorted({tuple(sorted((c['id'],c['outro']))) for r in rows for c in r["collisions"]}))
print(json.dumps(dict(format="origami-popup-rgbd-audit/1",camera="synthetic calibrated; not physical capture",step="2° except 0.6° starting angle",
    source_commits=dict(origami="c6d26d7df8c22c0488c831f4afeea99caf8f5c5a",ota="55d09ce06ac8b84c5ff1eaeee28d326f32bd8bb6",votra="6225bd77de1868ef4d37521bb28451c9cd971de1"),
    collisions="ORIGAMI native, not OTA/VOTRA or continuous CCD",
    learning="labeled evidence only; no model weights updated",scenarios=all_rows),indent=2))
