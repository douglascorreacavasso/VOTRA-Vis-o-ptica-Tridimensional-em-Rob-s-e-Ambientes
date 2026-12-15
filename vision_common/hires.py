"""Bounded-tile exact pixel histogram and difference analysis, CPU or explicit CUDA."""
import argparse
import json
from time import perf_counter
from pathlib import Path
import numpy as np

def compare(a,b,backend="cpu",tile=512,threshold=24):
    if (not isinstance(a,np.ndarray) or not isinstance(b,np.ndarray) or a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8
        or a.ndim!=3 or a.shape[2]!=3 or not 1<=a.shape[0]*a.shape[1]<=7680*4320 or type(tile) is not int or not 64<=tile<=2048 or not 1<=threshold<=255):
        raise ValueError("Invalid images or tile configuration")
    if backend not in ("cpu","cuda"):raise ValueError("Choose cpu or cuda")
    torch=None
    if backend=="cuda":
        try:import torch
        except ImportError as exc:raise RuntimeError("CUDA requires PyTorch") from exc
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; no implicit CPU fallback")
    h,w=a.shape[:2];hist=np.zeros(256,np.int64);changed=0;tiles=0;t0=perf_counter()
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            q=a[y:y+tile,x:x+tile];r=b[y:y+tile,x:x+tile]
            if torch is None:
                delta=np.max(np.abs(q.astype(np.int16)-r.astype(np.int16)),axis=2)
                hist+=np.bincount(delta.ravel(),minlength=256);changed+=int((delta>=threshold).sum())
            else:
                q=torch.from_numpy(np.ascontiguousarray(q)).to("cuda",dtype=torch.int16)
                r=torch.from_numpy(np.ascontiguousarray(r)).to("cuda",dtype=torch.int16)
                d=(q-r).abs().amax(dim=2).to(torch.int64)
                hist+=torch.bincount(d.flatten(),minlength=256).cpu().numpy()
                changed+=int((d>=threshold).sum().item())
            tiles+=1
    if torch is not None:torch.cuda.synchronize()
    return dict(backend=backend,device="CPU" if torch is None else torch.cuda.get_device_name(),shape_px=[w,h],tiles=tiles,tile=tile,
                threshold=threshold,changed_pixels=changed,pixels=h*w,changed_fraction=changed/(h*w),
                max_channel_difference_histogram=hist.tolist(),elapsed_s=perf_counter()-t0,
                scope="exact_pixel_difference_only_not_neural_or_stereo_benchmark")

def benchmark(backend="cpu"):
    results=[]
    for w,h in ((3840,2160),(7680,4320)):
        a=np.zeros((h,w,3),np.uint8);b=a.copy()
        b[h-101:h-1,w-101:w-1]=255
        r=compare(a,b,backend);assert r["changed_pixels"]==10000 and sum(r["max_channel_difference_histogram"])==w*h
        assert r["max_channel_difference_histogram"][255]==10000
        results.append(r)
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--backend",choices=["cpu","cuda"],default="cpu");p.add_argument("--out",required=True)
    p.add_argument("--images",nargs=2,help="Optional aligned image pair; otherwise deterministic 4K/8K benchmark")
    a=p.parse_args()
    if Path(a.out).exists():p.error("Output exists")
    if a.images:
        import cv2
        r=[compare(*(cv2.imread(x) for x in a.images),backend=a.backend)]
    else:r=benchmark(a.backend)
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps([{k:v for k,v in row.items() if k!="max_channel_difference_histogram"} for row in r],indent=2))
if __name__=="__main__":main()
