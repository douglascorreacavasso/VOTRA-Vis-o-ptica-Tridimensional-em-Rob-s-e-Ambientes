"""Local visual motion review: template cursor and optional MediaPipe landmarks."""
import argparse,contextlib,json,math,os,shutil,tempfile
from pathlib import Path
import cv2
import numpy as np
from .media_mining import digest,video_frames,write_json,PHOTOS,VIDEOS

class Cursor:
    def __init__(self,template,hotspot=(0,0),threshold=.90,margin=.06):
        self.gray=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY) if template.ndim==3 else template
        h,w=self.gray.shape
        if not (8<=h<=128 and 8<=w<=128 and float(self.gray.std())>5):raise ValueError("Modelo de cursor inválido ou uniforme")
        if not (0<=hotspot[0]<w and 0<=hotspot[1]<h and .7<=threshold<=1 and 0<margin<=.3):raise ValueError("Parâmetros de cursor inválidos")
        self.hotspot=hotspot;self.threshold=threshold;self.margin=margin
    def detect(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        h,w=self.gray.shape
        if h>gray.shape[0] or w>gray.shape[1]:return dict(status="not_detected")
        scores=cv2.matchTemplate(gray,self.gray,cv2.TM_CCOEFF_NORMED)
        _,best,_,(x,y)=cv2.minMaxLoc(scores)
        scores[max(0,y-h+1):y+h,max(0,x-w+1):x+w]=-1
        other=float(scores.max())
        if best<self.threshold:return dict(status="not_detected",score=float(best))
        if best-other<self.margin:return dict(status="ambiguous",score=float(best),second_score=other)
        return dict(status="candidate",xy_px=[x+self.hotspot[0],y+self.hotspot[1]],bbox_px=[x,y,w,h],score=float(best),second_score=other,click_verified=False)

def landmarks(points,count):
    if len(points)!=count:raise ValueError("Unexpected landmark count")
    out=[]
    for i,p in enumerate(points):
        vals=[float(p.x),float(p.y),float(p.z)]
        if not all(math.isfinite(v) for v in vals):raise ValueError("Non-finite landmark")
        row=dict(index=i,x=vals[0],y=vals[1],z_relative=vals[2])
        for key in ("visibility","presence"):
            v=getattr(p,key,None)
            if v is not None and math.isfinite(float(v)):row[key]=float(v)
        out.append(row)
    return out

class MediaPipe:
    def __init__(self,stack,hand=None,pose=None):
        if getattr(__import__("sys"),"frozen",False):
            raise RuntimeError("MediaPipe opcional: execute com Python externo e modelos locais.")
        import mediapipe as mp
        self.mp=mp;v=mp.tasks.vision;mode=v.RunningMode.VIDEO
        self.hand=self.pose=None;self.last=-1
        if hand:self.hand=stack.enter_context(v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(hand)),running_mode=mode,num_hands=2)))
        if pose:self.pose=stack.enter_context(v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(pose)),running_mode=mode,num_poses=2)))
    def detect(self,frame,t):
        ms=round(t*1000)
        if ms<=self.last:raise ValueError("MediaPipe requires strictly increasing timestamp")
        self.last=ms
        image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        out={}
        if self.hand:
            r=self.hand.detect_for_video(image,ms)
            out["hands"]=[dict(landmarks=landmarks(p,21),handedness=([dict(label=c.category_name,score=float(c.score)) for c in r.handedness[i]] if i<len(r.handedness) else [])) for i,p in enumerate(r.hand_landmarks)]
        if self.pose:
            r=self.pose.detect_for_video(image,ms);out["poses"]=[dict(landmarks=landmarks(p,33)) for p in r.pose_landmarks]
        return out

HAND_EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
POSE_EDGES=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32)]

def annotate(frame,row):
    out=frame.copy();h,w=out.shape[:2]
    c=row.get("cursor",{})
    if c.get("status")=="candidate":
        x,y=c["xy_px"];cv2.drawMarker(out,(x,y),(0,255,255),cv2.MARKER_CROSS,18,2)
    for kind,edges,color in (("hands",HAND_EDGES,(0,220,0)),("poses",POSE_EDGES,(255,150,0))):
        for item in row.get(kind,[]):
            pts={}
            for p in item["landmarks"]:
                if 0<=p["x"]<1 and 0<=p["y"]<1 and p.get("visibility",1)>=.5 and p.get("presence",1)>=.5:
                    pts[p["index"]]=(int(p["x"]*w),int(p["y"]*h))
            for a,b in edges:
                if a in pts and b in pts:cv2.line(out,pts[a],pts[b],color,2)
            for xy in pts.values():cv2.circle(out,xy,3,color,-1)
    return out

def run(source,out,*,template=None,hotspot=(0,0),hand=None,pose=None,interval=.1,max_frames=10000):
    source=Path(source);out=Path(out)
    if out.exists():raise FileExistsError(out)
    if not (template or hand or pose):raise ValueError("Selecione ao menos um detector")
    if not .05<=interval<=5 or not 1<=max_frames<=100000:raise ValueError("Limites inválidos")
    files=[Path(p) for p in (source,template,hand,pose) if p is not None]
    if any(not p.is_file() for p in files):raise ValueError("Arquivo de entrada ou modelo inexistente")
    hashes={str(p):digest(p) for p in files}
    cursor=None
    if template:
        img=cv2.imread(str(template))
        if img is None:raise ValueError("Modelo de cursor ilegível")
        cursor=Cursor(img,hotspot)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=".motion-",dir=out.parent))
    count=0;hits=0;hands=0;poses=0;preview=False;truncated=False;last=None
    try:
        with contextlib.ExitStack() as stack:
            backend=MediaPipe(stack,hand,pose) if hand or pose else None
            if source.suffix.lower() in PHOTOS:
                from PIL import Image,ImageOps
                with Image.open(source) as im:
                    if im.width*im.height>7680*4320:raise ValueError("Photo exceeds 8K")
                    frame=cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")),cv2.COLOR_RGB2BGR)
                stream=(item for item in [(0.,frame)])
            elif source.suffix.lower() in VIDEOS:stream=video_frames(source,interval)
            else:raise ValueError("Mídia não suportada")
            with contextlib.closing(stream), (tmp/"movimento.jsonl").open("w",encoding="utf-8") as f:
                for t,frame in stream:
                    if count>=max_frames:truncated=True;break
                    row=dict(time_s=float(t),frame_index=count,width_px=frame.shape[1],height_px=frame.shape[0])
                    if cursor:
                        c=cursor.detect(frame);row["cursor"]=c
                        if c["status"]=="candidate":
                            hits+=1
                            if last is not None and t>last[0]:
                                c["delta_px"]=[c["xy_px"][0]-last[1][0],c["xy_px"][1]-last[1][1]]
                                c["speed_px_s"]=math.hypot(*c["delta_px"])/(t-last[0])
                            last=(t,c["xy_px"])
                        else:last=None
                    if backend:row.update(backend.detect(frame,t))
                    hands+=len(row.get("hands",[]));poses+=len(row.get("poses",[]))
                    if not preview and (row.get("hands") or row.get("poses") or row.get("cursor",{}).get("status")=="candidate"):
                        if not cv2.imwrite(str(tmp/"preview.png"),annotate(frame,row)):raise IOError("Preview write failed")
                        preview=True
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n");count+=1
        if not count:raise ValueError("Nenhum quadro decodificado")
        if any(digest(p)!=hashes[str(p)] for p in files):raise ValueError("Entrada alterada durante processamento")
        result=dict(schema="vision-motion-v1",source_sha256=hashes[str(source)],input_sha256=hashes,frames=count,cursor_candidates=hits,
                    hand_detections=hands,pose_detections=poses,truncated=truncated,preview=preview,interval_s=interval,
                    click_verified=False,metric_depth_verified=False,person_identity_tracked=False,semantic_gesture_verified=False)
        write_json(tmp/"manifest.json",result)
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);return result
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("--out",required=True)
    p.add_argument("--cursor-template");p.add_argument("--hotspot",nargs=2,type=int,default=(0,0))
    p.add_argument("--hand-model");p.add_argument("--pose-model");p.add_argument("--interval",type=float,default=.1)
    p.add_argument("--max-frames",type=int,default=10000);p.add_argument("--consent",action="store_true");a=p.parse_args()
    if not a.consent:p.error("Autorize a análise local")
    print(json.dumps(run(a.source,a.out,template=a.cursor_template,hotspot=a.hotspot,hand=a.hand_model,pose=a.pose_model,interval=a.interval,max_frames=a.max_frames),ensure_ascii=False))
if __name__=="__main__":main()
