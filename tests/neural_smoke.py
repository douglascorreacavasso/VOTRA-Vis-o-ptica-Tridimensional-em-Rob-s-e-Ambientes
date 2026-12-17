"""Real DETR and relative-depth inference; only a public bundled photograph."""
import json
import numpy as np
import torch
from skimage import data
from votra.engine import Detector, Engine
from votra.visao3d import MonocularDepth

def main():
    torch.set_num_threads(2)
    rgb=data.astronaut()
    detector=Detector(download=True)
    mono=MonocularDepth(download=True)
    engine=Engine(detector,mono,threshold=.5)
    scene,depth=engine.process(rgb,1.)
    assert depth.shape==rgb.shape[:2] and np.isfinite(depth).all() and np.ptp(depth)>1e-6
    assert scene["mode"]=="relative_mono"
    assert scene["regions"] and any(r["label"]=="person" for r in scene["regions"])
    assert all(r["distance_m"] is None and r["center_xyz_m"] is None for r in scene["regions"])
    assert len(scene["tracks"])==len(scene["regions"])
    result=dict(fixture="skimage.data.astronaut",device=detector.device,detector="DETR ResNet50",
                depth_model="Depth Anything V2 Small",depth_range=[float(depth.min()),float(depth.max())],
                mode=scene["mode"],objects=[dict(label=r["label"],score=r["score"]) for r in scene["regions"]],
                metric_accuracy="not_evaluated")
    print(json.dumps(result,indent=2,allow_nan=False))
    with open("neural-smoke.json","w",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":main()
