"""Observed surface reconstruction: calibrated optical depth, texture evidence and OBJ."""
import argparse,math,tempfile,shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .structure import read,validate
from .media_mining import digest,write_json

def appearance(rgb):
    validate(rgb)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    valid=(gray>=.08)&(rgb.max(axis=2)<253)
    support=cv2.erode(valid.astype(np.uint8),np.ones((17,17),np.uint8)).astype(bool)
    low=cv2.GaussianBlur(gray,(0,0),2)
    residual=gray-low
    rms=np.sqrt(np.maximum(cv2.GaussianBlur(residual*residual,(0,0),2),0))
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8
    xx=cv2.GaussianBlur(dx*dx,(0,0),2);yy=cv2.GaussianBlur(dy*dy,(0,0),2);xy=cv2.GaussianBlur(dx*dy,(0,0),2)
    coherence=np.sqrt((xx-yy)**2+4*xy**2)/np.maximum(xx+yy,1e-10)
    orientation=(.5*np.arctan2(2*xy,xx-yy)+np.pi)%np.pi
    orientation_valid=support&(xx+yy>1e-5)&(coherence>.5)
    rms[~support]=0;coherence[~support]=0;orientation[~orientation_valid]=0
    return dict(detail_rms=rms,coherence=coherence,orientation_rad=orientation,
                valid=support,orientation_valid=orientation_valid)

def mesh(depth,intrinsics,*,stride=2,noise_m=.003,mask=None):
    z=np.asarray(depth)
    if z.ndim!=2 or min(z.shape)<16 or z.size>7680*4320 or z.dtype.kind not in "fiu":
        raise ValueError("Expected numeric optical Z array, maximum 8K")
    if not isinstance(stride,int) or not 1<=stride<=16 or not math.isfinite(noise_m) or not 0<noise_m<=.1:raise ValueError("Invalid stride/noise")
    fx,fy,cx,cy=map(float,intrinsics)
    if not all(math.isfinite(v) for v in (fx,fy,cx,cy)) or min(fx,fy)<=0:raise ValueError("Invalid intrinsics")
    H,W=z.shape;ys=np.arange(0,H,stride);xs=np.arange(0,W,stride)
    if len(ys)*len(xs)>1000000:raise ValueError("Increase stride: maximum one million sampled vertices")
    if mask is not None and np.shape(mask)!=z.shape:raise ValueError("Mask shape mismatch")
    good=np.isfinite(z)&(z>0)&(z<=10000)
    if mask is not None:good &= np.asarray(mask,bool)
    # Mark both sides of an optical discontinuity; never bridge holes even with subsampling.
    bad=~good
    for a,b in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
        u,v=z[a].astype(np.float64),z[b].astype(np.float64)
        with np.errstate(invalid="ignore"):
            jump=good[a]&good[b]&(abs(u-v)>np.maximum(6*noise_m,.025*np.minimum(u,v)))
        bad[a]|=jump;bad[b]|=jump
    integ=cv2.integral(bad.astype(np.uint8),sdepth=cv2.CV_32S)
    x0,x1=xs[:-1],xs[1:]+1;y0,y1=ys[:-1],ys[1:]+1
    safe=(integ[np.ix_(y1,x1)]-integ[np.ix_(y0,x1)]-integ[np.ix_(y1,x0)]+integ[np.ix_(y0,x0)])==0
    sy,sx=np.meshgrid(ys,xs,indexing="ij")
    zz=z[sy,sx].astype(np.float64)
    ids=np.arange(sy.size).reshape(sy.shape)
    a=ids[:-1,:-1][safe];b=ids[:-1,1:][safe];c=ids[1:,:-1][safe];d=ids[1:,1:][safe]
    # Winding faces the observing camera in x-right, y-down, z-forward coordinates.
    faces=np.concatenate([np.column_stack((a,c,b)),np.column_stack((b,c,d))]).astype(np.int32)
    used=np.unique(faces)
    if not len(used):raise ValueError("No connected measured surface")
    remap=np.full(sy.size,-1,np.int32);remap[used]=np.arange(len(used));faces=remap[faces]
    x=sx.ravel()[used];y=sy.ravel()[used];v=zz.ravel()[used]
    vertices=np.column_stack(((x-cx)*v/fx,(y-cy)*v/fy,v))
    uv=np.column_stack(((x+.5)/W,1-(y+.5)/H))
    p=vertices[faces];n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    normals=np.zeros_like(vertices)
    for i in range(3):np.add.at(normals,faces[:,i],n)
    norm=np.linalg.norm(normals,axis=1)
    if np.any(norm<=1e-14) or not np.isfinite(norm).all():raise ValueError("Degenerate surface normals")
    normals/=norm[:,None]
    return dict(vertices=vertices,faces=faces,uv=uv,normals=normals,pixels=np.column_stack((x,y)),
                valid_depth_fraction=float(good.mean()),safe_cell_fraction=float(safe.mean()),stride=stride)

def write_obj(folder,result):
    with (folder/"surface.obj").open("w",encoding="ascii") as f:
        f.write("# Observed optical surface; meters; x right y down z forward\nmtllib surface.mtl\n")
        np.savetxt(f,result["vertices"],fmt="v %.9g %.9g %.9g")
        np.savetxt(f,result["uv"],fmt="vt %.9g %.9g")
        np.savetxt(f,result["normals"],fmt="vn %.9g %.9g %.9g")
        f.write("usemtl observed_rgb\n")
        ids=result["faces"]+1
        for a,b,c in ids:f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
    (folder/"surface.mtl").write_text("newmtl observed_rgb\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nillum 1\nmap_Kd observed.png\n",encoding="ascii")

def run(image,out,*,depth=None,intrinsics=None,mask=None,stride=2,noise_m=.003):
    image=Path(image);out=Path(out)
    if out.exists():raise FileExistsError(out)
    if (depth is None)!=(intrinsics is None):raise ValueError("Depth and intrinsics must be provided together")
    paths=[Path(p) for p in (image,depth,mask) if p is not None]
    hashes={str(p):digest(p) for p in paths}
    rgb=read(image);H,W=rgb.shape[:2]
    if H*W>4096*2160:raise ValueError("Surface package limited to 8.85 million pixels; crop larger inputs without rescaling")
    maps=appearance(rgb)
    result=dict(schema="vision-observed-surface-v1",input_sha256=hashes,shape_px=[W,H],
                texture_basis="observed_RGB_with_lighting",material_albedo_verified=False,
                physical_roughness_verified=False,hidden_geometry="unknown",
                detail_valid_fraction=float(maps["valid"].mean()),
                directional_support_fraction=float(maps["orientation_valid"].mean()),
                geometry_status="not_available_without_calibrated_depth")
    geometry=None
    if depth is not None:
        z=np.load(depth,allow_pickle=False,mmap_mode="r")
        if z.shape!=(H,W):raise ValueError("Aligned depth required")
        m=None
        if mask:
            with Image.open(mask) as im:
                if im.size!=(W,H):raise ValueError("Mask size mismatch")
                m=np.array(im.convert("L"))==255
        geometry=mesh(z,intrinsics,stride=stride,noise_m=noise_m,mask=m)
        result.update(geometry_status="observed_depth_mesh_candidate",units="m",intrinsics=list(intrinsics),
                      noise_tolerance_m=noise_m,vertices=len(geometry["vertices"]),faces=len(geometry["faces"]),
                      stride_px=stride,valid_depth_fraction=geometry["valid_depth_fraction"],
                      safe_cell_fraction=geometry["safe_cell_fraction"],metric_accuracy_verified=False)
    elif mask:raise ValueError("Mask requires calibrated depth")
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=".surface-",dir=out.parent))
    try:
        Image.fromarray(rgb).save(tmp/"observed.png")
        np.savez_compressed(tmp/"appearance.npz",**maps)
        for k,v in (("detail",np.clip(maps["detail_rms"]*4,0,1)),("directionality",maps["coherence"]),("valid",maps["valid"])):
            Image.fromarray(np.uint8(np.clip(v,0,1)*255)).save(tmp/(k+".png"))
        if geometry is not None:
            write_obj(tmp,geometry)
            np.savez_compressed(tmp/"geometry.npz",**{k:geometry[k] for k in ("vertices","faces","uv","normals","pixels")})
        if any(digest(p)!=hashes[str(p)] for p in paths):raise ValueError("Source changed")
        result["asset_sha256"]={p.name:digest(p) for p in sorted(tmp.iterdir())}
        write_json(tmp/"manifest.json",result)
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);return result
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("image");p.add_argument("--out",required=True)
    p.add_argument("--depth-npy");p.add_argument("--intrinsics",nargs=4,type=float);p.add_argument("--mask")
    p.add_argument("--stride",type=int,default=2);p.add_argument("--noise-m",type=float,default=.003);p.add_argument("--consent",action="store_true");a=p.parse_args()
    if not a.consent:p.error("Autorize análise local")
    import json
    print(json.dumps(run(a.image,a.out,depth=a.depth_npy,intrinsics=a.intrinsics,mask=a.mask,stride=a.stride,noise_m=a.noise_m),ensure_ascii=False))
if __name__=="__main__":main()
