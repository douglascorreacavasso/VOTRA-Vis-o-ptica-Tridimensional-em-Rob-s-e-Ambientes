"""VOTRA desktop capture: webcam, video or supported camera stream."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .cena3d import Camera, project_depth
from .visao3d import MonocularDepth
from .engine import Detector, Engine, depth_for_pair, overlay
from .timebase import FrameClock
from .export_bundle import export_directory
from .calibration import StereoProfile
from .optics import stereo_sensitivity
from .dual_capture import DualCapture
from .motion_check import MotionCheck
from .relative_pose import RelativePose
from .local_map import LocalMap
from .revisit import RevisitCheck
from .relocalization import locate


def save(out,rgb,drawn,scene,depth,camera):
    with export_directory(out) as (folder, final):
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
    print("Exportado:",final,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",default="0",help="Indice USB, arquivo, RTSP/HTTP autorizado")
    p.add_argument("--mode",choices=["mono","rgb","stereo-sbs"],default="mono")
    p.add_argument("--intrinsics",nargs=4,type=float,metavar=("FX","FY","CX","CY"))
    p.add_argument("--baseline-m",type=float)
    p.add_argument("--stereo-profile",help="Perfil JSON de calibracao; retifica o par automaticamente")
    p.add_argument("--offset-px",type=float,default=0.)
    p.add_argument("--disparities",type=int,default=96)
    p.add_argument("--download-models",action="store_true")
    p.add_argument("--tiles",action="store_true",help="Mais detalhe, maior custo")
    p.add_argument("--tile-grid",type=int,choices=[2,3,4],default=2)
    p.add_argument("--threshold",type=float,default=.65)
    p.add_argument("--right-camera",type=int,help="Segundo indice USB; apenas cena estatica")
    p.add_argument("--static-pair",action="store_true",help="Confirma cena estatica; nao ha sincronismo de hardware")
    p.add_argument("--max-pair-gap-ms",type=float,default=30.)
    p.add_argument("--fixed-camera",action="store_true")
    p.add_argument("--relocalization-check",action="store_true",help="Diagnostico de relocalizacao apos perda de pose; nao retoma mapa")
    p.add_argument("--revisit-check",action="store_true",help="Diagnostico de revisita sem corrigir mapa")
    p.add_argument("--map-out",help="Salvar mapa local novo ao encerrar; exige pose relativa e cena estatica")
    p.add_argument("--relative-pose-static-scene",action="store_true",help="Pose relativa estereo; declara cena estatica e retificada")
    p.add_argument("--motion-check",action="store_true",help="Diagnostico de movimento dominante; nao prova camera fixa")
    p.add_argument("--material-model",help="Modelo local supervisionado de aparencia de materiais")
    p.add_argument("--material-threshold",type=float,default=.8)
    p.add_argument("--structure",action="store_true",help="Analise detalhada de estruturas e superfícies por quadro; maior custo")
    p.add_argument("--segment",action="store_true",help="Tenta separar silhuetas por aparencia; maior custo")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--max-frames",type=int,default=0)
    p.add_argument("--out",default="resultados")
    p.add_argument("--export-every",type=int,default=0)
    a=p.parse_args()
    if a.max_frames<0 or a.export_every<0: p.error("Contagens nao podem ser negativas")
    if not np.isfinite(a.threshold) or not 0<a.threshold<=1:p.error('Limiar deve estar em (0,1]')
    if a.right_camera is not None:
        if a.mode!="stereo-sbs" or not a.source.isdecimal() or not a.stereo_profile or not a.static_pair:
            p.error("Duas cameras USB exigem stereo-sbs, perfil e --static-pair")
        if a.right_camera<0 or int(a.source)==a.right_camera or not np.isfinite(a.max_pair_gap_ms) or a.max_pair_gap_ms<=0:
            p.error("Indices distintos e tolerancia positiva obrigatorios")
    elif a.static_pair:p.error("--static-pair exige --right-camera")
    if a.relative_pose_static_scene and (a.mode!="stereo-sbs" or a.right_camera is not None or a.fixed_camera):
        p.error("Pose relativa exige estereo sincronizado, cena estatica e sem --fixed-camera")
    if a.relocalization_check and not a.revisit_check:p.error('--relocalization-check exige --revisit-check')
    if a.revisit_check and not a.map_out:p.error('--revisit-check exige --map-out')
    if a.map_out and (not a.relative_pose_static_scene or Path(a.map_out).exists()):
        p.error('--map-out exige --relative-pose-static-scene e pasta nova')
    profile=None
    if a.stereo_profile:
        if a.mode!="stereo-sbs" or a.intrinsics or a.baseline_m is not None or a.offset_px!=0:
            p.error("Perfil exclusivo do modo stereo-sbs; nao misture com calibracao manual")
        try: profile=StereoProfile.load(a.stereo_profile)
        except (OSError,ValueError,KeyError,TypeError,cv2.error) as exc: p.error(str(exc))
    if a.mode=="stereo-sbs":
        if a.disparities<16 or a.disparities%16:
            p.error("Disparidades devem ser multiplas de 16")
        if profile is None and (not a.intrinsics or a.baseline_m is None or not np.isfinite([a.baseline_m,a.offset_px]).all() or a.baseline_m<=0):
            p.error("Estereo exige perfil ou stream retificado com calibracao manual")
    camera=profile.camera if profile else (Camera(*a.intrinsics) if a.intrinsics else None)
    try:
        detector=Detector(download=a.download_models)
        mono=MonocularDepth(download=a.download_models) if a.mode=="mono" else None
        if mono is not None and getattr(mono.model.config,"depth_estimation_type",None)!="relative":
            raise ValueError("Modelo monocular deve fornecer profundidade relativa")
    except (ImportError,OSError,ValueError) as exc:
        p.exit(2,f"Modelo indisponivel: {exc}\nUse --download-models uma vez; nenhuma profundidade sera inventada.\n")
    from vision_common.annotate import load
    material_model=load(a.material_model) if a.material_model else None
    engine=Engine(detector,mono,a.tiles,a.fixed_camera and a.right_camera is None,segment=a.segment,grid=a.tile_grid,threshold=a.threshold,material_model=material_model,material_threshold=a.material_threshold,structure=a.structure)
    source=int(a.source) if a.source.isdecimal() else a.source
    dual=a.right_camera is not None
    if dual:
        try:cap=DualCapture(source,a.right_camera,a.max_pair_gap_ms)
        except (OSError,ValueError) as exc:p.exit(2,str(exc)+"\n")
        fps=0.
    else:
        cap=cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release();p.exit(2,"Nao foi possivel abrir a fonte de video.\n")
        fps=cap.get(cv2.CAP_PROP_FPS)
    clock=FrameClock(file_source=not dual and isinstance(source,str) and Path(source).is_file(),fps=fps)
    motion=MotionCheck() if a.motion_check else None
    pose=RelativePose() if a.relative_pose_static_scene else None
    local_map=LocalMap() if a.map_out else None
    revisit=RevisitCheck() if a.revisit_check else None
    i=0;consecutive_rejects=0
    try:
        while True:
            pair_meta=None
            if dual:
                status,frame,pair_meta=cap.read()
                if status=="rejected":
                    consecutive_rejects+=1
                    if consecutive_rejects>=30:raise RuntimeError("30 pares consecutivos rejeitados; revise captura")
                    if not a.headless and cv2.waitKey(1)&255 in (27,ord("q")):break
                    continue
                ok=status=="ok"
                consecutive_rejects=0
            else:
                ok,frame=cap.read()
            if not ok:
                if i==0:raise RuntimeError("Fonte sem quadros")
                print("Fim ou interrupcao da fonte; captura encerrada.",flush=True);break
            arrival=time.monotonic()
            tracking_time,time_source=clock.sample(i,arrival)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);depth=None
            if a.mode=="stereo-sbs":
                if rgb.shape[1]%2: raise ValueError("Quadro estereo deve ter largura par")
                left,right=np.split(rgb,2,axis=1)
                rgb=np.ascontiguousarray(left)
                if profile:
                    rgb,depth=profile.depth(rgb,np.ascontiguousarray(right),a.disparities)
                else:
                    depth=depth_for_pair(rgb,np.ascontiguousarray(right),camera,a.baseline_m,a.disparities,a.offset_px)
            scene,z=engine.process(rgb,tracking_time,depth=depth,camera=camera)
            clock.annotate(scene,tracking_time,time_source,arrival)
            if motion is not None:
                scene['image_motion']=motion.update(rgb)
                if a.fixed_camera and scene['image_motion']['status']!='low_image_motion':
                    engine.tracker.invalidate_metric_history()
                    scene['metric_velocity_gate']='blocked_by_image_motion_diagnostic'
                    for track in scene['tracks']:
                        for key in ('velocity_xyz_m_s','speed_m_s'):track[key]=None
            if pair_meta:
                scene["pair_capture"]=pair_meta
                scene["velocity_time_basis"]="unavailable_static_software_pair"
                for track in scene["tracks"]:
                    for key in ("velocity_px_s","velocity_xyz_m_s","speed_m_s"):track[key]=None
            if a.mode=="stereo-sbs":
                baseline=profile.baseline_m if profile else a.baseline_m
                for region in scene["regions"]:
                    z0=region["distance_m"]
                    region["stereo_sensitivity_m_per_half_px"]=stereo_sensitivity(z0,camera.fx,baseline) if z0 is not None else None
            if profile:
                scene["calibration"]={"method":"chessboard_stereo_profile","size":list(profile.size),
                    "baseline_m":profile.baseline_m,"intrinsics":vars(profile.camera),
                    "rms_px":profile.data.get("rms_px"),"heldout_vertical_p95_px":profile.data.get("heldout_vertical_p95_px")}
            if pose is not None:
                scene['relative_pose']=pose.update(rgb,depth,camera,i)
                if local_map is not None:
                    scene['local_map']=local_map.update(rgb,depth,camera,i,scene['relative_pose'])
                    if revisit is not None and scene['local_map']['status']=='mapping':
                        scene['revisit']=revisit.update(rgb,depth,camera,i,local_map.world)
                        if scene['revisit']['status']=='revisit_candidate':
                            local_map.revisit_reports.append(dict(frame=i,**scene['revisit']))
                    elif a.relocalization_check and scene['local_map']['reason']=='pose_chain_interrupted' and i%10==0 and len(local_map.relocalization_reports)<30:
                        scene['relocalization']=locate(rgb,depth,camera,i,revisit.keys)
                        local_map.relocalization_reports.append(dict(frame=i,**scene['relocalization']))
            drawn=overlay(rgb,scene);i+=1
            if a.export_every and i%a.export_every==0: save(a.out,rgb,drawn,scene,z,camera)
            if not a.headless:
                cv2.imshow("VOTRA | S: salvar | Q: sair",drawn)
                key=cv2.waitKey(1)&255
                if key in (27,ord("q")): break
                if key==ord("s"): save(a.out,rgb,drawn,scene,z,camera)
            if a.max_frames and i>=a.max_frames: break
        if local_map is not None:
            if local_map.trajectory:
                local_map.export(a.map_out)
                print('Mapa local salvo:',a.map_out,flush=True)
            else:
                print('Nenhuma observacao metrica aceita; mapa nao salvo.',flush=True)
    finally:
        cap.release()
        if not a.headless: cv2.destroyAllWindows()


if __name__=="__main__":
    main()
