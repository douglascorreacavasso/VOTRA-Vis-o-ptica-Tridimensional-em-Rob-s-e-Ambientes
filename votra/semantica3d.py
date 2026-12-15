"""OTA V7: semantic labels with explicit abstention and independent metric geometry."""
import cv2
import numpy as np
from .visao3d import rgb_check


class SemanticModel:
    def __init__(self, model='nvidia/segformer-b0-finetuned-ade-512-512', download=False, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=not download)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model, local_files_only=not download).to(self.device).eval()
        self.names = {int(k):str(v) for k,v in self.model.config.id2label.items()}

    def predict(self, rgb):
        rgb_check(rgb)
        with self.torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors='pt').to(self.device)
            logits = self.model(**inputs).logits
            logits = self.torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode='bilinear', align_corners=False)
            confidence, labels = logits.softmax(dim=1).max(dim=1)
        return labels[0].cpu().numpy(), confidence[0].cpu().numpy(), self.names


def describe(rgb, labels, scores, names, *, depth=None, camera=None, threshold=.65, min_area=32):
    """Scores are model probabilities, not calibrated certainty. Unknown class = -1."""
    rgb_check(rgb)
    labels, scores = np.asarray(labels), np.asarray(scores,dtype=float)
    shape = rgb.shape[:2]
    if labels.shape != shape or labels.dtype.kind not in 'iu' or scores.shape != shape:
        raise ValueError('Invalid semantic arrays')
    if not np.isfinite(threshold) or not 0<=threshold<=1 or not isinstance(min_area,int) or min_area<1:
        raise ValueError('Invalid thresholds')
    names = {int(k):str(v) for k,v in names.items() if int(k)>=0}
    if not names or max(names)>2147483647:
        raise ValueError('Invalid class map')
    valid = np.isfinite(scores)&(scores>=threshold)&(scores<=1)&np.isin(labels,list(names))
    accepted = np.full(shape,-1,np.int32)
    regions=[]
    if depth is not None:
        depth=np.asarray(depth,dtype=float)
        if depth.shape!=shape: raise ValueError('Depth shape mismatch')
    for k in sorted(int(v) for v in np.unique(labels[valid])):
        n, components, stats, _ = cv2.connectedComponentsWithStats((valid&(labels==k)).astype(np.uint8),connectivity=8)
        for i in range(1,n):
            x,y,w,h,area=map(int,stats[i]);
            if area<min_area: continue
            mask=components==i; accepted[mask]=k
            row=dict(class_id=k,label=names[k],bbox_px=[x,y,w,h],area_px=area,mean_score=float(scores[mask].mean()),distance_m=None,depth_coverage=None,width_approx_m=None,height_approx_m=None)
            if depth is not None:
                z=depth[mask]; z=z[np.isfinite(z)&(z>0)]
                row['depth_coverage']=float(len(z)/area)
                if len(z)/area>=.5:
                    d=float(np.median(z)); row['distance_m']=d
                    if camera is not None:
                        row['width_approx_m']=w*d/camera.fx; row['height_approx_m']=h*d/camera.fy
            regions.append(row)
    return dict(labels=accepted,regions=sorted(regions,key=lambda r:-r['area_px']),unknown_fraction=float((accepted<0).mean()))


def overlay(rgb, result):
    rgb_check(rgb)
    labels=result['labels']; out=rgb.copy()
    for k in np.unique(labels):
        if k<0: continue
        mask=labels==k; color=np.random.default_rng(int(k)).integers(70,256,3)
        out[mask]=(.55*rgb[mask]+.45*color).astype(np.uint8)
    for r in result['regions']:
        x,y,w,h=r['bbox_px']; cv2.rectangle(out,(x,y),(x+w-1,y+h-1),(255,255,0),1)
        cv2.putText(out,r['label'][:25],(x,max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,0),1)
    return out
