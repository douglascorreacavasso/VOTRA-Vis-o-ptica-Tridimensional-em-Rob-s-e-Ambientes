"""Separate observed appearance, 2-D contours and independently supported geometry.
No single RGB image proves a shadow, material, metric depth or hidden surface.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps

def validate(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<16 or rgb.shape[0]*rgb.shape[1]>7680*4320:
        raise ValueError("Expected RGB uint8, 16 px minimum, maximum 8K pixel budget")

def read(path):
    with Image.open(path) as im:
        if im.width*im.height>7680*4320:raise ValueError("8K pixel budget")
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))

def photometric(rgb,reference=None):
    validate(rgb)
    # Analysis resolution is explicit. Native details are scanned independently below.
    a=rgb.astype(np.float32)/255
    lum=a@np.array([.2126,.7152,.0722],np.float32)
    low=lum<.08; clipped=(rgb.max(axis=2)>=253)
    # Chromaticity is unreliable near black; never fill missing detail from the enhancement.
    chrom=a/np.maximum(a.sum(axis=2,keepdims=True),.025)
    gray=np.uint8(np.clip(lum*255,0,255))
    local=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    local[low]=gray[low]
    log=np.log(np.maximum(lum,.01))
    grad=lambda x:np.hypot(cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3)/8,cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3)/8)
    lgrad=grad(log);cgrad=np.maximum.reduce([grad(chrom[:,:,i]) for i in range(3)])
    valid=~(cv2.dilate(low.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)|clipped)
    appearance=(lgrad>.045)&valid
    color=(cgrad>.035)&valid
    # A luminance-only edge can also be a gray material boundary or texture.
    luminance_only=appearance&~cv2.dilate(color.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    change=np.zeros_like(low)
    reference_status="not_provided"
    if reference is not None:
        validate(reference)
        if reference.shape!=rgb.shape:raise ValueError("Reference must be aligned, same resolution")
        b=reference.astype(np.float32)/255
        bl=b@np.array([.2126,.7152,.0722],np.float32)
        bc=b/np.maximum(b.sum(axis=2,keepdims=True),.025)
        ratio=lum/np.maximum(bl,.01)
        # Same declared static scene, two lighting conditions; RGB cannot exclude changed gray paint.
        change=(ratio<.80)&(np.max(abs(chrom-bc),axis=2)<.045)&(bl>.12)&~low&~clipped&(reference.max(axis=2)<253)
        reference_status="aligned_static_scene_declared_not_independently_verified"
    lighting_boundary=cv2.morphologyEx(change.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8)).astype(bool)&valid
    masks={"low_signal":low,"luminance_only_edge":luminance_only,"chromatic_edge":color,"lighting_change_candidate":change,"lighting_boundary_candidate":lighting_boundary}
    return masks,local,dict(low_signal_fraction=float(low.mean()),clipped_fraction=float(clipped.mean()),
        luminance_only_edge_fraction=float(luminance_only.mean()),chromatic_edge_fraction=float(color.mean()),
        lighting_change_candidate_fraction=float(change.mean()),reference_status=reference_status,
        shadow_verified=False,enhancement_is_measurement=False)

def contour_shape(points):
    p=np.asarray(points,np.float64).reshape(-1,2)
    if len(p)<12:return dict(kind="unknown",reason="too_few_samples")
    center=p.mean(axis=0);q=p-center;_,s,v=np.linalg.svd(q,full_matrices=False)
    extent=max(float(np.ptp(q@v[0])),1.)
    line=float(np.sqrt(np.mean((q@v[1])**2)))
    if line<=max(.7,.012*extent):
        a,b=float((q@v[0]).min()),float((q@v[0]).max())
        return dict(kind="straight",fit_rms_px=line,endpoints_px=[(center+a*v[0]).tolist(),(center+b*v[0]).tolist()])
    # Fit circle in normalized coordinates; reject short arcs and noncircular contours.
    u=q/extent
    coeff=np.linalg.lstsq(np.column_stack((2*u,np.ones(len(u)))),(u*u).sum(axis=1),rcond=None)[0]
    c=coeff[:2];r2=float(coeff[2]+c@c)
    if r2>0:
        r=np.sqrt(r2);rad=np.linalg.norm(u-c,axis=1)
        err=float(np.sqrt(np.mean((rad-r)**2))*extent)
        angles=np.sort(np.arctan2(u[:,1]-c[1],u[:,0]-c[0])%(2*np.pi))
        arc=float(2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
        if err<=max(.85,.018*extent) and arc>=np.pi/4 and .04<=r<=4:
            return dict(kind="circular_arc_candidate",center_px=(center+c*extent).tolist(),radius_px=float(r*extent),fit_rms_px=err,arc_deg=float(np.degrees(arc)))
    # Elliptical outline candidate (2D only); do not infer a 3D cylinder from an ellipse.
    if len(p)>=20:
        (cx,cy),(a,b),theta=cv2.fitEllipse(p.astype(np.float32))
        if min(a,b)>2 and max(a,b)<8*extent and min(a,b)/max(a,b)>.12:
            t=np.radians(theta);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
            uv=(p-[cx,cy])@R;rad=np.linalg.norm(uv/np.array([a/2,b/2]),axis=1)
            err=float(np.sqrt(np.mean((rad-1)**2))*min(a,b)/2)
            angles=np.sort(np.arctan2(uv[:,1]/(b/2),uv[:,0]/(a/2))%(2*np.pi))
            arc=float(2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
            if err<=max(.85,.018*extent) and arc>=np.pi:
                return dict(kind="elliptical_curve_candidate",center_px=[float(cx),float(cy)],axes_px=[float(a),float(b)],angle_deg=float(theta),fit_rms_px=err)
    # Preserve noncircular polylines; don't coerce corners into curves.
    closed=np.linalg.norm(p[0]-p[-1])<3
    approx=cv2.approxPolyDP(p.astype(np.float32).reshape(-1,1,2),max(.8,.008*extent),closed).reshape(-1,2)
    return dict(kind="piecewise_or_freeform",vertices_px=approx.tolist(),fit_rms_px=None)

def depth_surface(depth,intrinsics,mask=None,noise_m=.003):
    """Fit plane / quadratic local surface to calibrated optical Z, not RGB shading."""
    z=np.asarray(depth)
    if z.ndim!=2 or min(z.shape)<8 or not 0<noise_m<=.1:raise ValueError("Invalid depth")
    fx,fy,cx,cy=map(float,intrinsics)
    if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0:raise ValueError("Invalid intrinsics")
    region=np.ones(z.shape,bool) if mask is None else np.asarray(mask,bool)
    if region.shape!=z.shape:raise ValueError("Mask mismatch")
    good=region&np.isfinite(z)&(z>0)
    coverage=float(good.sum()/max(1,region.sum()))
    out=dict(kind="unknown",coverage=coverage,units="m",basis="calibrated_optical_z",surface_verified=False)
    if good.sum()<80 or coverage<.65:return dict(out,reason="insufficient_depth_support")
    # Reject discontinuities rather than fit through separate surfaces.
    n=bad=0
    for a,b in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
        ok=good[a]&good[b];v=z[a][ok];w=z[b][ok]
        n+=len(v);bad+=int((abs(v-w)>np.maximum(8*noise_m,.04*np.minimum(v,w))).sum())
    if not n or bad/n>.005:return dict(out,reason="depth_discontinuity",discontinuity_fraction=float(bad/max(n,1)))
    y,x=np.nonzero(good);v=z[y,x];step=max(1,len(v)//12000)
    x,y,v=x[::step],y[::step],v[::step]
    pts=np.column_stack(((x-cx)*v/fx,(y-cy)*v/fy,v))
    center=pts.mean(axis=0);q=pts-center
    _,s,basis=np.linalg.svd(q,full_matrices=False)
    if s[1]<1e-8:return dict(out,reason="degenerate_patch")
    local=q@basis.T;uv=local[:,:2];h=local[:,2]
    scale=np.maximum(np.std(uv,axis=0),1e-9);u,w=(uv/scale).T
    A=np.column_stack((np.ones(len(u)),u,w,u*u,u*w,w*w))
    train=np.arange(len(u))%5!=0;test=~train
    coef=np.linalg.lstsq(A[train],h[train],rcond=None)[0]
    plane=np.linalg.lstsq(A[train,:3],h[train],rcond=None)[0]
    rp=float(np.sqrt(np.mean((A[test,:3]@plane-h[test])**2)))
    rq=float(np.sqrt(np.mean((A[test]@coef-h[test])**2)))
    out.update(plane_holdout_rms_m=rp,quadratic_holdout_rms_m=rq,noise_tolerance_m=noise_m,fit_samples=len(u))
    if rp<=noise_m:out["kind"]="planar_candidate"
    elif rq<=noise_m*1.5 and rq<rp*.45:
        H=np.array([[2*coef[3]/scale[0]**2,coef[4]/(scale[0]*scale[1])],[coef[4]/(scale[0]*scale[1]),2*coef[5]/scale[1]**2]])
        out.update(kind="curved_surface_candidate",local_quadratic_hessian_eigenvalues_per_m=np.linalg.eigvalsh(H).tolist(),basis_vectors=basis.tolist(),center_xyz_m=center.tolist())
    else:out["reason"]="surface_fit_inconsistent"
    return out

def analyze(rgb,*,reference=None,depth=None,intrinsics=None,mask=None,noise_m=.003,max_tiles=256):
    validate(rgb)
    H,W=rgb.shape[:2]
    if reference is not None and reference.shape!=rgb.shape:raise ValueError("Aligned reference required")
    if depth is not None and (intrinsics is None or depth.shape!=(H,W)):raise ValueError("Metric depth requires aligned shape and intrinsics")
    if mask is not None and mask.shape!=(H,W):raise ValueError("Mask mismatch")
    # overview at bounded size; native tiles retain micro-details without artificial sharpening.
    scale=min(1.,1280/max(H,W));size=(max(1,round(W*scale)),max(1,round(H*scale)))
    overview=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
    ref=cv2.resize(reference,size,interpolation=cv2.INTER_AREA) if reference is not None else None
    masks,enhanced,photo=photometric(overview,ref)
    shape_rows=[];depth_edge=np.zeros(size[::-1],bool);depth_consistent=np.zeros(size[::-1],bool)
    if depth is not None:
        z=cv2.resize(depth.astype(np.float32),size,interpolation=cv2.INTER_NEAREST)
        zvalid=np.isfinite(z)&(z>0)
        # Use local depth range only where every pixel in the neighborhood is measured.
        # Isolated invalid samples are not treated as discontinuities.
        full=cv2.erode(zvalid.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        safe=np.where(zvalid,z,0).astype(np.float32)
        delta=cv2.dilate(safe,np.ones((5,5),np.uint8))-cv2.erode(safe,np.ones((5,5),np.uint8))
        depth_consistent=full&(delta<=np.maximum(4*noise_m,.012*safe))
        for a,b in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
            u,v=z[a],z[b];ok=np.isfinite(u)&np.isfinite(v)&(u>0)&(v>0)
            with np.errstate(invalid="ignore"):
                diff=ok&(abs(u-v)>np.maximum(6*noise_m,.025*np.minimum(u,v)))
            depth_edge[a]|=diff;depth_edge[b]|=diff
    # Do not promote gray intensity edges to mesh boundaries.
    supported=masks["chromatic_edge"]|depth_edge
    edges=cv2.Canny(enhanced,30,90)>0
    unknown=edges&~cv2.dilate(supported.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    masks.update(depth_edge=depth_edge,depth_locally_consistent=depth_consistent,appearance_edge=edges,ambiguous_edge=unknown)
    depth_band=cv2.dilate(depth_edge.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    def support(ox,oy,color_support):
        ds=float(depth_band[oy,ox].mean());ls=float(masks["lighting_boundary_candidate"][oy,ox].mean());flat=float(depth_consistent[oy,ox].mean())
        kind="depth_discontinuity_candidate" if ds>=.6 else "lighting_boundary_candidate" if ls>=.6 else "appearance_on_locally_consistent_depth" if flat>=.8 else "chromatic_appearance" if color_support>=.6 else "luminance_or_texture_ambiguous"
        return dict(depth_edge_support=ds,lighting_boundary_support=ls,locally_consistent_depth_support=flat,chromatic_support=color_support,edge_class=kind,mesh_boundary_candidate=ds>=.6)
    if mask is not None:
        m=cv2.resize(mask.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
        cs,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for c in sorted(cs,key=lambda c:cv2.arcLength(c,True),reverse=True)[:100]:
            if len(c)<12:continue
            p=c.reshape(-1,2).astype(float)/scale
            row=contour_shape(p);row.update(basis="supplied_visible_mask",contour_px=p[::max(1,len(p)//256)].tolist(),geometry_verified=False)
            shape_rows.append(row)
    # LSD works on grayscale appearance. Label each segment by corroborating edge channels.
    detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines=[];curves=[];detail_points=[];tile_count=0;native_detail_count=0
    for y in range(0,H,448):
        for x in range(0,W,448):
            if tile_count>=max_tiles:break
            tile_count+=1
            tile=rgb[y:min(H,y+512),x:min(W,x+512)]
            if min(tile.shape[:2])<16:continue
            tm,g,_=photometric(tile)
            chrom_support=cv2.dilate(tm["chromatic_edge"].astype(np.uint8),np.ones((5,5),np.uint8))
            valid=(~tm["low_signal"]).astype(np.uint8)*255
            corners=cv2.goodFeaturesToTrack(g,maxCorners=120,qualityLevel=.015,minDistance=4,mask=valid)
            if corners is not None:
                for px,py in corners.reshape(-1,2):
                    detail_points.append([float(px+x),float(py+y)])
            edge=cv2.Canny(g,30,90);edge[tm["low_signal"]]=0
            cs,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            for c in sorted(cs,key=lambda c:cv2.arcLength(c,True),reverse=True)[:120]:
                if len(c)<20:continue
                pts=c.reshape(-1,2).astype(float)
                if max(np.ptp(pts,axis=0))<8:continue
                row=contour_shape(pts+[x,y])
                if row["kind"] not in ("circular_arc_candidate","elliptical_curve_candidate"):continue
                xx,yy=pts.astype(int).T
                ox=np.clip(np.rint((xx+x)*scale).astype(int),0,size[0]-1);oy=np.clip(np.rint((yy+y)*scale).astype(int),0,size[1]-1)
                row.update(contour_px=(pts[::max(1,len(pts)//160)]+[x,y]).tolist(),basis="appearance_contour",
                           **support(ox,oy,float(chrom_support[yy,xx].mean())))
                curves.append(row)
            ls=detector.detect(g)[0]
            if ls is None:continue
            for a,b,c,d in ls.reshape(-1,4):
                length=float(np.hypot(c-a,d-b))
                if length<6:continue
                samples=np.linspace(0,1,max(3,int(length/2)))
                xx=np.clip(np.rint(a+(c-a)*samples).astype(int),0,tile.shape[1]-1)
                yy=np.clip(np.rint(b+(d-b)*samples).astype(int),0,tile.shape[0]-1)
                if tm["low_signal"][yy,xx].mean()>.4:continue
                color_support=float(chrom_support[yy,xx].mean())
                ox=np.clip(np.rint((xx+x)*scale).astype(int),0,size[0]-1);oy=np.clip(np.rint((yy+y)*scale).astype(int),0,size[1]-1)
                evidence=support(ox,oy,color_support)
                native_detail_count+=int(length<24)
                lines.append(dict(kind="straight_appearance_segment",endpoints_px=[[float(a+x),float(b+y)],[float(c+x),float(d+y)]],
                    length_px=length,basis="depth_supported" if evidence["mesh_boundary_candidate"] else "appearance_only",**evidence))
            # Full native scan, bounded output; prioritize longer segments after counting.
            if len(lines)>40000:lines=sorted(lines,key=lambda q:-q["length_px"])[:10000]
        if tile_count>=max_tiles:break
    lines=sorted(lines,key=lambda q:-q["length_px"])[:2000]
    surface=depth_surface(depth,intrinsics,mask,noise_m) if depth is not None else dict(kind="unknown",reason="no_calibrated_depth",surface_verified=False)
    report=dict(schema="vision-structure-v2",shape_px=[W,H],overview_scale=scale,photometry=photo,contours=shape_rows,lines=lines,curves=curves[:2000],detail_points_px=detail_points[:30000],
        native_tiles=tile_count,native_scan_complete=tile_count>=((H+447)//448)*((W+447)//448),micro_segments_detected=native_detail_count,
        surface=surface,mesh_policy="only independent calibrated depth supports metric geometry; RGB contours remain candidates")
    return report,masks,enhanced

def export(rgb,out,**kwargs):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    r,m,e=analyze(rgb,**kwargs)
    out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(rgb).save(out/"original.png");Image.fromarray(e).save(out/"detalhe_visualizacao.png")
    for k,v in m.items():Image.fromarray(v.astype(np.uint8)*255).save(out/(k+".png"))
    overlay=rgb.copy()
    for q in r["lines"]:
        a,b=np.rint(q["endpoints_px"]).astype(int)
        cv2.line(overlay,tuple(a),tuple(b),(40,220,80) if q["mesh_boundary_candidate"] else (255,175,30),1,cv2.LINE_AA)
    for q in r["contours"]+r["curves"]:
        cv2.polylines(overlay,[np.rint(q["contour_px"]).astype(np.int32)],True,(40,180,255),1,cv2.LINE_AA)
    Image.fromarray(overlay).save(out/"estrutura.png")
    (out/"estrutura.json").write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    # Interchange contract for mesh consumers: never treat an appearance-only edge as geometry.
    constraints=dict(schema="vision-mesh-evidence-v1",shape_px=r["shape_px"],geometry_observations=[q for q in r["lines"]+r["curves"] if q["mesh_boundary_candidate"]],
        appearance_observations=[q for q in r["lines"]+r["curves"] if not q["mesh_boundary_candidate"]],
        supplied_contours=r["contours"],surface=r["surface"],hidden_geometry="unknown",automatic_mesh_verified=False)
    (out/"mesh_evidence.json").write_text(json.dumps(constraints,indent=2,allow_nan=False),encoding="utf-8")
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("image");p.add_argument("--out",required=True)
    p.add_argument("--reference",help="Aligned view of same static scene in different lighting")
    p.add_argument("--static-scene",action="store_true");p.add_argument("--depth-npy");p.add_argument("--intrinsics",nargs=4,type=float)
    p.add_argument("--mask",help="Explicit visible mask, white=valid, black/gray=excluded")
    p.add_argument("--noise-m",type=float,default=.003)
    a=p.parse_args()
    if a.reference and not a.static_scene:p.error("Declare aligned static scene")
    if bool(a.depth_npy)!=bool(a.intrinsics):p.error("Depth and calibrated intrinsics required together")
    mask=None
    if a.mask:
        with Image.open(a.mask) as im:mask=np.array(im.convert("L"))==255
    r=export(read(a.image),a.out,reference=read(a.reference) if a.reference else None,
        depth=np.load(a.depth_npy,allow_pickle=False) if a.depth_npy else None,intrinsics=a.intrinsics,mask=mask,noise_m=a.noise_m)
    print(json.dumps({k:v for k,v in r.items() if k not in ("lines","contours","curves","detail_points_px")},indent=2))
if __name__=="__main__":main()
