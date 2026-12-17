"""OTA: perception of physical scenes; RGB uint8 input, no camera activation."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def rgb_check(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 16:
        raise ValueError('Expected RGB uint8 HxWx3, minimum 16x16')


class MonocularDepth:
    """Load once; use local weights by default. Higher score means nearer."""
    def __init__(self, model='depth-anything/Depth-Anything-V2-Small-hf', download=False, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=not download)
        self.model = AutoModelForDepthEstimation.from_pretrained(model, local_files_only=not download).to(self.device).eval()
        if getattr(self.model.config,'depth_estimation_type',None)!='relative':
            raise ValueError('Use a relative inverse-depth checkpoint; no metric model in this interface')

    def predict(self, rgb):
        rgb_check(rgb)
        inputs = self.processor(images=rgb, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs).predicted_depth
            out = self.torch.nn.functional.interpolate(out[:, None], size=rgb.shape[:2], mode='bicubic', align_corners=False)
        return out[0, 0].cpu().numpy().astype(np.float32)


def stereo_depth(left, right, focal_px, baseline_m, doffs=0.0, disparities=96):
    """Rectified pair only; Z=f*B/(disparity+doffs). Invalids remain NaN."""
    rgb_check(left); rgb_check(right)
    if left.shape != right.shape or not np.isfinite([focal_px, baseline_m, doffs]).all() or min(focal_px, baseline_m) <= 0:
        raise ValueError('Invalid stereo calibration or image dimensions')
    if not isinstance(disparities, int) or disparities < 16 or disparities % 16 or disparities >= left.shape[1] - 5:
        raise ValueError('disparities must be a multiple of 16 smaller than image width')
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (left, right)]
    def match(x, y, minimum):
        return cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=disparities, blockSize=5, P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=8, speckleWindowSize=80, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY).compute(x, y).astype(np.float32)/16
    d = match(a, b, 0)
    dr = match(b, a, -disparities)
    yy, xx = np.indices(d.shape)
    xr = np.rint(xx-d).astype(int)
    rd = dr[yy, np.clip(xr, 0, d.shape[1]-1)]
    valid = (d > 0) & (xr >= 0) & (xr < d.shape[1]) & (rd >= -disparities) & (np.abs(d+rd) <= 1.5) & (d+doffs > 0)
    d[~valid] = np.nan
    z = np.full_like(d, np.nan)
    z[valid] = focal_px*baseline_m/(d[valid]+doffs)
    return d, z


def subject_mask(rgb, roi):
    """Optional user-selected rectangle (x,y,w,h); GrabCut, not semantic ID."""
    rgb_check(rgb)
    x,y,w,h = map(int, roi)
    H,W = rgb.shape[:2]
    if x < 0 or y < 0 or w < 2 or h < 2 or x+w > W or y+h > H or (x==0 and y==0 and w==W and h==H):
        raise ValueError('ROI must be inside image and leave background outside')
    mask = np.zeros((H,W), np.uint8)
    cv2.grabCut(rgb, mask, (x,y,w,h), np.zeros((1,65),np.float64), np.zeros((1,65),np.float64), 5, cv2.GC_INIT_WITH_RECT)
    return (mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)


def analyze(rgb, near_score=None, metric_depth=None, roi=None, focal_px=None):
    """Near/middle/far = relative layers; ROI can override foreground mask."""
    rgb_check(rgb)
    shape = rgb.shape[:2]
    if metric_depth is not None:
        metric_depth = np.asarray(metric_depth, dtype=np.float32)
        if metric_depth.shape != shape: raise ValueError('Depth shape mismatch')
        valid_z = np.isfinite(metric_depth)&(metric_depth>0)
        near_score = np.divide(1., metric_depth, out=np.full(shape,np.nan,np.float32), where=valid_z)
    layers = np.zeros(shape,np.uint8) # 0 unknown, 1 far, 2 middle, 3 near
    if near_score is not None:
        score = np.asarray(near_score,dtype=np.float32)
        if score.shape != shape: raise ValueError('Depth shape mismatch')
        valid = np.isfinite(score)
        if valid.any():
            lo, hi = np.percentile(score[valid], [33, 67])
            if hi-lo > max(1e-8,abs(hi)*1e-6):
                layers[valid] = 2
                layers[valid & (score < lo)] = 1
                layers[valid & (score > hi)] = 3
    fg = subject_mask(rgb,roi) if roi is not None else layers==3
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8),8)
    regions=[]; clean=np.zeros(shape,bool)
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i]); region=labels==i
        if area < max(16, int(shape[0]*shape[1]*.001)): continue
        clean |= region
        row={'bbox_px':[x,y,w,h],'area_px':area,'image_fraction':area/(shape[0]*shape[1]),'distance_m':None,'width_approx_m':None,'depth_coverage':None,'layer':None}
        known=layers[region]; known=known[known>0]
        if known.size: row['layer'] = int(np.bincount(known).argmax())
        if metric_depth is not None:
            z=metric_depth[region]; z=z[np.isfinite(z)&(z>0)]
            row['depth_coverage']=float(z.size/area)
            if z.size and z.size/area >= .5:
                row['distance_m']=float(np.median(z))
                if focal_px is not None and np.isfinite(focal_px) and focal_px>0:
                    row['width_approx_m']=w*row['distance_m']/focal_px
        regions.append(row)
    return {'layers':layers,'foreground':clean,'regions':sorted(regions,key=lambda r:-r['area_px']), 'mode':'metric_stereo' if metric_depth is not None else ('relative_mono' if near_score is not None else 'roi_only'), 'known_fraction':float(np.mean(layers>0))}


def save_result(rgb, result, folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    palette=np.array([[35,35,35],[54,92,190],[45,190,180],[245,120,40]],np.uint8)
    layer_image=palette[result['layers']]
    overlay=rgb.copy(); fg=result['foreground']
    overlay[fg]=(rgb[fg].astype(float)*.55+np.array([255,165,30])*.45).astype(np.uint8)
    for r in result['regions']:
        x,y,w,h=r['bbox_px']; cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(255,230,40),2)
    for name,im in [('antes',rgb),('camadas',layer_image),('depois',overlay)]:
        if not cv2.imwrite(str(folder/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR)): raise OSError('Cannot save image')
    cv2.imwrite(str(folder/'figura.png'),fg.astype(np.uint8)*255)
    (folder/'resultado.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ('layers','foreground')},indent=2),encoding='utf-8')


def main():
    from PIL import Image, ImageOps
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image'); p.add_argument('--out',default='resultado_3d'); p.add_argument('--right'); p.add_argument('--focal-px',type=float); p.add_argument('--baseline-m',type=float); p.add_argument('--doffs',type=float,default=0); p.add_argument('--disparities',type=int,default=96); p.add_argument('--roi',type=int,nargs=4); p.add_argument('--roi-only',action='store_true'); p.add_argument('--download-model',action='store_true'); p.add_argument('--model',default='depth-anything/Depth-Anything-V2-Small-hf')
    a=p.parse_args()
    def read(path):
        with Image.open(path) as im: return np.array(ImageOps.exif_transpose(im).convert('RGB'))
    rgb=read(a.image)
    if a.right:
        if a.focal_px is None or a.baseline_m is None: p.error('Stereo requires --focal-px and --baseline-m')
        _,z=stereo_depth(rgb,read(a.right),a.focal_px,a.baseline_m,a.doffs,a.disparities)
        result=analyze(rgb,metric_depth=z,roi=a.roi,focal_px=a.focal_px)
    elif a.roi_only:
        if a.roi is None: p.error('--roi-only requires --roi x y w h')
        result=analyze(rgb,roi=a.roi)
    else:
        try: score=MonocularDepth(a.model,a.download_model).predict(rgb)
        except (ImportError,OSError) as exc: p.exit(2,f'Model unavailable: {exc}\nUse --download-model or --roi-only with ROI; no fake depth.\n')
        result=analyze(rgb,near_score=score,roi=a.roi)
    save_result(rgb,result,a.out)


if __name__=='__main__': main()
