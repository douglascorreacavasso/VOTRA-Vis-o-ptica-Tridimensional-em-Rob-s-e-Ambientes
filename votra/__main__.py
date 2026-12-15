"""VOTRA desktop capture: webcam, video or supported camera stream."""
import argparse
import json
import time
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .cena3d import Camera, project_depth
from .visao3d import MonocularDepth
from .engine import Detector, Engine, depth_for_pair, overlay
from .timebase import FrameClock


def save(out,rgb,drawn,scene,depth,camera):
    folder=Path(out)/uuid4().hex
    folder.mkdir(parents=True)
    for name,img in (("antes",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)),("depois",drawn)):
        if not cv2.imwrite(str(folder/(name+".png")),img): raise OSError("Falha ao gravar imagem")
    if depth is not None:
        metric=scene["mode"]=="metric_calibrated"
        np.save(folder/("z_m.npy" if metric else "relative.npy"),depth)
        valid=np.isfinite(depth)&((depth>0) if metric else True)
        score=np.zeros(depth.shape,np.uint8)
        if valid.any():
            lo,hi=np.percentile(depth[valid],[5,95])
            if hi>lo:
                v=np.clip((depth[valid]-lo)/(hi-lo),0,1)
                score[valid]=((1-v if metric else v)*255).astype(np.uint8)
        heat=cv2.applyColorMap(score,cv2.COLORMAP_TURBO);heat[~valid]=0
        if not cv2.imwrite(str(folder/"profundidade.png"),heat): raise OSError("Falha ao gravar profundidade")
        if metric:
            pts=project_depth(depth,camera)[::4,::4].reshape(-1,3)
            colors=rgb[::4,::4].reshape(-1,3)
            ok=np.isfinite(pts).all(axis=1)
            with (folder/"cena.ply").open("w",encoding="ascii") as f:
                f.write(f"ply\nformat ascii 1.0\ncomment camera axes X right Y down Z forward meters\nelement vertex {ok.sum()}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                np.savetxt(f,np.column_stack((pts[ok],colors[ok])),fmt="%.6f %.6f %.6f %d %d %d")
    (folder/"cena.json").write_text(json.dumps(scene,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("Exportado:",folder,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",default="0",help="Indice USB, arquivo, RTSP/HTTP autorizado")
    p.add_argument("--mode",choices=["mono","rgb","stereo-sbs"],default="mono")
    p.add_argument("--intrinsics",nargs=4,type=float,metavar=("FX","FY","CX","CY"))
    p.add_argument("--baseline-m",type=float)
    p.add_argument("--offset-px",type=float,default=0.)
    p.add_argument("--disparities",type=int,default=96)
    p.add_argument("--download-models",action="store_true")
    p.add_argument("--tiles",action="store_true",help="Mais detalhe, maior custo")
    p.add_argument("--fixed-camera",action="store_true")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--max-frames",type=int,default=0)
    p.add_argument("--out",default="resultados")
    p.add_argument("--export-every",type=int,default=0)
    a=p.parse_args()
    if a.max_frames<0 or a.export_every<0: p.error("Contagens nao podem ser negativas")
    if a.mode=="stereo-sbs" and (not a.intrinsics or a.baseline_m is None or not np.isfinite([a.baseline_m,a.offset_px]).all() or a.baseline_m<=0 or a.disparities<16 or a.disparities%16): p.error("Estereo exige stream retificado lado a lado, intrinsics, baseline positivo e disparidades multiplas de 16")
    camera=Camera(*a.intrinsics) if a.intrinsics else None
    try:
        detector=Detector(download=a.download_models)
        mono=MonocularDepth(download=a.download_models) if a.mode=="mono" else None
        if mono is not None and getattr(mono.model.config,"depth_estimation_type",None)!="relative":
            raise ValueError("Modelo monocular deve fornecer profundidade relativa")
    except (ImportError,OSError,ValueError) as exc:
        p.exit(2,f"Modelo indisponivel: {exc}\nUse --download-models uma vez; nenhuma profundidade sera inventada.\n")
    engine=Engine(detector,mono,a.tiles,a.fixed_camera)
    source=int(a.source) if a.source.isdecimal() else a.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release();p.exit(2,"Nao foi possivel abrir a fonte de video.\n")
    clock=FrameClock(file_source=isinstance(source,str) and Path(source).is_file(),
                     fps=cap.get(cv2.CAP_PROP_FPS))
    i=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                if i==0: raise RuntimeError("Fonte sem quadros")
                print("Fim ou interrupcao da fonte; captura encerrada.",flush=True);break
            arrival=time.monotonic()
            tracking_time,time_source=clock.sample(i,arrival)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);depth=None
            if a.mode=="stereo-sbs":
                if rgb.shape[1]%2: raise ValueError("Quadro estereo deve ter largura par")
                left,right=np.split(rgb,2,axis=1)
                rgb=np.ascontiguousarray(left)
                depth=depth_for_pair(rgb,np.ascontiguousarray(right),camera,a.baseline_m,a.disparities,a.offset_px)
            scene,z=engine.process(rgb,tracking_time,depth=depth,camera=camera)
            clock.annotate(scene,tracking_time,time_source,arrival)
            drawn=overlay(rgb,scene);i+=1
            if a.export_every and i%a.export_every==0: save(a.out,rgb,drawn,scene,z,camera)
            if not a.headless:
                cv2.imshow("VOTRA | S: salvar | Q: sair",drawn)
                key=cv2.waitKey(1)&255
                if key in (27,ord("q")): break
                if key==ord("s"): save(a.out,rgb,drawn,scene,z,camera)
            if a.max_frames and i>=a.max_frames: break
    finally:
        cap.release()
        if not a.headless: cv2.destroyAllWindows()


if __name__=="__main__":
    main()
