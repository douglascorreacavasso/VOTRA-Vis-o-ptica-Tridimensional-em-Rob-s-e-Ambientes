"""Reproduz o ensaio de qualidade óptica com contornos sintéticos do ORIGAMI.
Não é fotogrametria, reconhecimento de malha nem calibração de câmera.
Executar na raiz: python -m experiments.origami_optics_20261215
"""
import json, math, cv2, numpy as np
from votra.optics import optical_quality

def run():
    rows=[]
    for n, jump, label in [(5,1,'convex5'),(5,2,'star5'),(7,1,'convex7'),(7,2,'star7')]:
        for angle in range(0,180,15):
            p=np.array([[128+94*math.cos(math.radians(angle)+2*math.pi*i/n),128+94*math.sin(math.radians(angle)+2*math.pi*i/n)] for i in range(n)]).round().astype(np.int32)
            p=p[[(i*jump)%n for i in range(n)]]
            clear=np.full((256,256,3),80,np.uint8);cv2.polylines(clear,[p],True,(220,220,220),4,cv2.LINE_AA)
            low=np.clip(110+(clear.astype(float)-128)*.06,0,255).astype(np.uint8)
            blur=cv2.GaussianBlur(clear,(31,31),7)
            for kind,im in [('clear',clear),('low_contrast',low),('blur',blur)]:
                d=optical_quality(im);rows.append(dict(shape=label,angle=angle,condition=kind,**d))
    summary={}
    for kind in ['clear','low_contrast','blur']:
        a=[r for r in rows if r['condition']==kind]
        summary[kind]={'n':len(a),'low_contrast':sum('low_contrast' in r['warnings'] for r in a),'low_detail_or_blur':sum('low_detail_or_blur' in r['warnings'] for r in a),'laplacian_mean':round(float(np.mean([r['laplacian_variance'] for r in a])),6),'contrast_mean':round(float(np.mean([r['contrast_p05_p95'] for r in a])),6)}
    return {'summary':summary,'rows':rows}

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
