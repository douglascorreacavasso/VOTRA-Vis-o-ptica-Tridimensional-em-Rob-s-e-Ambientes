"""Synthetic contour stress test; no real-photo generalization claim."""
import math, json, cv2, numpy as np
from votra.optics import optical_quality, localized_optical_quality

def run():
    rows=[]
    for thickness in [1,2,4]:
        for n,jump in [(5,1),(5,2),(7,1),(7,2)]:
            for angle in range(0,180,15):
                p=np.array([[128+94*math.cos(math.radians(angle)+2*math.pi*i/n),128+94*math.sin(math.radians(angle)+2*math.pi*i/n)] for i in range(n)]).round().astype(np.int32)
                p=p[[(i*jump)%n for i in range(n)]]
                clear=np.full((256,256,3),80,np.uint8);cv2.polylines(clear,[p],True,(220,220,220),thickness,cv2.LINE_AA)
                low=np.clip(110+(clear.astype(float)-128)*.06,0,255).astype(np.uint8)
                blur=cv2.GaussianBlur(clear,(31,31),7)
                for kind,im in [('clear',clear),('low',low),('blur',blur)]:
                    r=localized_optical_quality(im)
                    assert r['global_quality']==optical_quality(im)
                    g=r['global_quality'];rows.append(dict(thickness=thickness,n=n,jump=jump,angle=angle,kind=kind,global_low='low_contrast' in g['warnings'],local_signal=r['sparse_detail_signal']))
    summary=[]
    for thickness in [1,2,4]:
        for kind in ['clear','low','blur']:
            a=[r for r in rows if r['thickness']==thickness and r['kind']==kind]
            summary.append(dict(thickness=thickness,kind=kind,n=len(a),global_low=sum(r['global_low'] for r in a),local_signal=sum(r['local_signal'] for r in a)))
    rng=np.random.default_rng(123); noise=[]
    for sd in [0,2,10,30]:
        im=np.clip(rng.normal(100,sd,(256,256)),0,255).astype(np.uint8)
        r=localized_optical_quality(np.repeat(im[...,None],3,axis=2));noise.append(dict(sd=sd,signal=r['sparse_detail_signal'],tiles=r['signal_tiles']))
    assert localized_optical_quality(np.zeros((64,64,3),np.uint8))['sparse_detail_signal'] is None
    return dict(summary=summary,noise=noise,global_results_preserved=len(rows),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
