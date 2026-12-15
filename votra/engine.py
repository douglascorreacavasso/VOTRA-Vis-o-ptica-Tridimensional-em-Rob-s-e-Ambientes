"""Live perception: object instances, independent depth, tracking and relations."""
import numpy as np
import cv2
from .visao3d import rgb_check
from .cena3d import Camera
from .ocrota_quality import consistent_disparity
from .ocrota_depth import metric_depth
from .rastreio3d import SpatialTracker
from .grafo3d import build_graph
from .segmentation import segment_box, contours_for_mask
from .memory import ObservationMemory
from .optics import tile_windows, optical_quality
from time import perf_counter


class Detector:
    """Load once; explicit download, otherwise cached weights only."""
    def __init__(self, download=False, model="facebook/detr-resnet-50"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=not download)
        self.net = AutoModelForObjectDetection.from_pretrained(model, local_files_only=not download).to(self.device).eval()

    def predict(self, rgb, threshold=.65):
        rgb_check(rgb)
        with self.torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
            output = self.net(**inputs)
            result = self.processor.post_process_object_detection(
                output, threshold=threshold, target_sizes=self.torch.tensor([rgb.shape[:2]], device=self.device))[0]
        return [dict(label=str(self.net.config.id2label[int(k)]), score=float(s), xyxy=b.tolist())
                for k,s,b in zip(result["labels"].cpu(), result["scores"].cpu(), result["boxes"].cpu())]


def detect_multiscale(detector,rgb,tiled=False,threshold=.65,grid=2):
    rgb_check(rgb)
    if not np.isfinite(threshold) or not 0<threshold<=1:raise ValueError("Invalid threshold")
    h,w=rgb.shape[:2]
    rows=[dict(r,scan_source="full_frame") for r in detector.predict(rgb,threshold)]
    if tiled:
        for x,y,X,Y in tile_windows(h,w,grid):
            for r in detector.predict(np.ascontiguousarray(rgb[y:Y,x:X]),threshold):
                a,b,c,d=r["xyxy"]
                cut=(x>0 and a<=2) or (y>0 and b<=2) or (X<w and c>=X-x-2) or (Y<h and d>=Y-y-2)
                rows.append(dict(r,xyxy=[a+x,b+y,c+x,d+y],scan_source="tile",tile_boundary_candidate=bool(cut)))
    output=[];clean=[]
    for r in rows:
        a,b,c,d=r["xyxy"]
        if not np.isfinite([a,b,c,d,r["score"]]).all() or not threshold<=r["score"]<=1:continue
        a,b,c,d=max(0,a),max(0,b),min(w,c),min(h,d)
        if c-a<2 or d-b<2:continue
        clean.append(dict(r,xyxy=[a,b,c,d]))
    for r in sorted(clean,key=lambda r:(bool(r.get("tile_boundary_candidate")),-r["score"])):
        a,b,c,d=r["xyxy"]
        def duplicate(q):
            if q["label"]!=r["label"]:return False
            e,f,g,j=q["xyxy"]
            inter=max(0,min(c,g)-max(a,e))*max(0,min(d,j)-max(b,f))
            area=(c-a)*(d-b);other=(g-e)*(j-f)
            return inter/(area+other-inter)>.45 or (r.get("tile_boundary_candidate",False) and inter/area>.8)
        if not any(duplicate(q) for q in output):output.append(r)
        if len(output)>=100:break
    return output


def depth_for_pair(left,right,camera,baseline_m,disparities=96,offset_px=0):
    d=consistent_disparity(left,right,disparities)
    return metric_depth(d,camera.fx,baseline_m,offset_px)


def describe_objects(rgb, detections, *, relative=None, depth=None, camera=None, segment=False, structure=False):
    """Box-center patch is a candidate surface, not a verified instance mask.
    Optical Z, not Euclidean range. Low support and mixed depths abstain."""
    rgb_check(rgb)
    h,w=rgb.shape[:2]
    if relative is not None and depth is not None: raise ValueError("Choose one depth source")
    if depth is not None and camera is None: raise ValueError("Metric mode needs intrinsics")
    for a in (relative,depth):
        if a is not None and a.shape!=(h,w): raise ValueError("Depth shape mismatch")
    lo=hi=None
    if relative is not None:
        valid=relative[np.isfinite(relative)]
        if valid.size: lo,hi=np.percentile(valid,[5,95])
    regions=[]
    for d in detections:
        x0,y0,x1,y1=d["xyxy"]
        x,y=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
        X,Y=min(w,int(np.ceil(x1))),min(h,int(np.ceil(y1)))
        bw,bh=X-x,Y-y
        if min(bw,bh)<2: continue
        a,b=x+bw//4,y+bh//4
        c,e=X-bw//4,Y-bh//4
        row=dict(label=d["label"],score=d["score"],bbox_px=[x,y,bw,bh],
                 distance_m=None,center_xyz_m=None,depth_p10_m=None,depth_p90_m=None,
                 depth_coverage=None,relative_nearness=None,depth_status="unknown",
                 geometry_basis="central_box_patch_not_object_mask",
                 segmentation_status="disabled",silhouette_px=None,visible_extent_xyz_m=None,range_m=None,
                 scan_source=d.get("scan_source","unspecified"),tile_boundary_candidate=bool(d.get("tile_boundary_candidate",False)),
                 object_size_px=[bw,bh],angular_span_deg=None)
        if camera is not None:
            row["angular_span_deg"]=[float(np.degrees(np.arctan((X-camera.cx)/camera.fx)-np.arctan((x-camera.cx)/camera.fx))),
                                     float(np.degrees(np.arctan((Y-camera.cy)/camera.fy)-np.arctan((y-camera.cy)/camera.fy)))]
        mask=None
        if segment:
            candidate,status=segment_box(rgb,(x,y,bw,bh))
            row["segmentation_status"]=status
            if candidate is not None:
                a,b,c,e=x,y,X,Y
                mask=candidate
                row["geometry_basis"]="appearance_mask_candidate"
                row["silhouette_px"]=contours_for_mask(mask,x,y)
        if mask is None:
            mask=np.ones((e-b,c-a),dtype=bool)
        samples=int(mask.sum())
        if relative is not None and hi is not None and hi-lo>1e-6:
            z=relative[b:e,a:c]; v=z[mask & np.isfinite(z)]
            if v.size>=9 and v.size/samples>=.6:
                row.update(relative_nearness=float(np.clip((np.median(v)-lo)/(hi-lo),0,1)),depth_status="relative_only")
        if depth is not None:
            z=depth[b:e,a:c]; good=mask&np.isfinite(z)&(z>0); v=z[good]
            row["depth_coverage"]=float(good.sum()/samples)
            if v.size>=9 and good.sum()/samples>=.6:
                p10,med,p90=map(float,np.percentile(v,[10,50,90]))
                if p90-p10<=max(.08,.15*med):
                    yy,xx=np.nonzero(good)
                    pts=np.column_stack(((xx+a-camera.cx)*v/camera.fx,(yy+b-camera.cy)*v/camera.fy,v))
                    center=np.median(pts,axis=0)
                    row.update(distance_m=med,depth_p10_m=p10,depth_p90_m=p90,
                               center_xyz_m=center.tolist(),range_m=float(np.linalg.norm(center)),
                               depth_status="candidate_metric_surface")
                    if row["geometry_basis"]=="appearance_mask_candidate":
                        limits=np.percentile(pts,[10,90],axis=0)
                        row["visible_extent_xyz_m"]=(limits[1]-limits[0]).tolist()
                else: row["depth_status"]="mixed_depth"
        if structure:
            row["surface_structure"]=dict(kind="unknown",reason="no_calibrated_depth",surface_verified=False)
            if depth is not None:
                from vision_common.structure import depth_surface
                if min(mask.shape)>=8:
                    row["surface_structure"]=depth_surface(depth[b:e,a:c],(camera.fx,camera.fy,camera.cx-a,camera.cy-b),mask)
                    row["surface_structure"]["region_basis"]=row["geometry_basis"]
                else:row["surface_structure"]["reason"]="patch_too_small"
        regions.append(row)
    return dict(source="camera",mode="metric_calibrated" if depth is not None else
                ("relative_mono" if relative is not None else "unknown"),regions=regions)


class Engine:
    def __init__(self, detector, mono=None, tiled=False, fixed_camera=False, segment=False, grid=2, threshold=.65, material_model=None, material_threshold=.8, structure=False):
        self.detector,self.mono,self.tiled=detector,mono,tiled
        self.tracker=SpatialTracker(fixed_camera=fixed_camera)
        self.segment=bool(segment)
        self.grid,self.threshold=grid,threshold
        self.memory=ObservationMemory()
        self.material_model,self.material_threshold=material_model,material_threshold
        self.structure=bool(structure)

    def process(self,rgb,timestamp,*,depth=None,camera=None):
        t0=perf_counter()
        relative=self.mono.predict(rgb) if depth is None and self.mono is not None else None
        t1=perf_counter()
        detections=detect_multiscale(self.detector,rgb,self.tiled,self.threshold,self.grid)
        t2=perf_counter()
        scene=describe_objects(rgb,detections,
                               relative=relative,depth=depth,camera=camera,segment=self.segment,structure=self.structure)
        if self.material_model is not None:
            from vision_common.annotate import annotate
            annotate(rgb,scene["regions"],self.material_model,self.material_threshold)
        if self.structure:
            from vision_common.structure import analyze as analyze_structure
            intr=(camera.fx,camera.fy,camera.cx,camera.cy) if camera is not None else None
            if min(rgb.shape[:2])>=16:
                scene["structure"],_,_=analyze_structure(rgb,depth=depth if intr else None,intrinsics=intr)
        scene["tracks"]=self.tracker.update(scene,timestamp)
        scene["graph"]=build_graph(scene)
        scene["observation_memory"]=self.memory.update(scene,timestamp)
        scene["optical_quality"]=optical_quality(rgb)
        scene["scan_config"]={"tiled":bool(self.tiled),"grid":self.grid if self.tiled else None,"threshold":self.threshold}
        t3=perf_counter()
        scene["processing_ms"]={"mono_inference":(t1-t0)*1000,"detection":(t2-t1)*1000,"analysis":(t3-t2)*1000,"engine_total":(t3-t0)*1000}
        scene["timestamp_monotonic_s"]=float(timestamp)
        return scene,depth if depth is not None else relative


def overlay(rgb,scene):
    out=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    for i,r in enumerate(scene["regions"]):
        x,y,w,h=r["bbox_px"]
        t=scene["tracks"][i]["track_id"]
        z=r["distance_m"]; q=r["relative_nearness"]
        detail=f"Z~{z:.2f}m" if z is not None else (f"rel {q:.2f}" if q is not None else "Z ?")
        color=(80,220,100) if z is not None else (0,200,255)
        cv2.rectangle(out,(x,y),(x+w-1,y+h-1),color,1)
        for contour in r.get("silhouette_px") or []:
            cv2.polylines(out,[np.array(contour,np.int32)],True,(255,220,40),1,cv2.LINE_AA)
        cv2.putText(out,f"#{t} {r['label']} {r['score']:.2f} {detail}",(x,max(14,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return out
