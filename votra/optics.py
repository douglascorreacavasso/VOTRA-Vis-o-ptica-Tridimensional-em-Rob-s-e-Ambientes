"""Bounded optical analysis; no learned confidence or physical calibration claims."""
import math
import cv2
import numpy as np

def tile_windows(h,w,grid=2):
    if type(grid)!=int or not 2<=grid<=4:raise ValueError("grid must be 2..4")
    if min(h,w)<128:return []
    def axis(n):
        size=n*2//3 if grid==2 else math.ceil(n/(1+(grid-1)*.75))
        return [(s,s+size) for s in [round(i*(n-size)/(grid-1)) for i in range(grid)]]
    return [(x,y,X,Y) for y,Y in axis(h) for x,X in axis(w)]

def optical_quality(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    scale=min(1.,640/max(h,w))
    if scale<1:gray=cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    dark=float(np.mean(gray<=15)); bright=float(np.mean(gray>=240))
    contrast=float(np.percentile(gray,95)-np.percentile(gray,5))
    sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    warnings=[]
    if dark>.5:warnings.append("predominantly_dark")
    if bright>.5:warnings.append("predominantly_bright")
    if contrast<30:warnings.append("low_contrast")
    if sharp<20:warnings.append("low_detail_or_blur")
    return dict(analysis_size_px=[gray.shape[1],gray.shape[0]],dark_fraction=dark,
                bright_fraction=bright,contrast_p05_p95=contrast,laplacian_variance=sharp,
                warnings=warnings,basis="heuristic_not_calibrated")

def stereo_sensitivity(z,fx,baseline,delta_px=.5):
    if not all(math.isfinite(x) and x>0 for x in (z,fx,baseline,delta_px)):
        raise ValueError("positive finite inputs required")
    return float(z*z*delta_px/(fx*baseline))


def localized_optical_quality(rgb):
    """Extra evidence for sparse line drawings; never overrides global warnings.

    Overlapping tiles are correlated. A positive signal can also be noise or
    texture; it does not certify sharpness, contours, topology or calibration.
    """
    if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<1:
        raise ValueError("Expected nonempty uint8 RGB image")
    global_quality=optical_quality(rgb)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    scale=min(1.,640/max(h,w))
    if scale<1:gray=cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    tiles=[]
    for x,y,X,Y in tile_windows(*gray.shape,grid=4):
        t=gray[y:Y,x:X]
        contrast=float(np.percentile(t,99)-np.percentile(t,1))
        detail=float(cv2.Laplacian(t,cv2.CV_64F).var())
        tiles.append(dict(bbox_analysis_px=[x,y,X,Y],contrast_p01_p99=contrast,laplacian_variance=detail,signal=bool(contrast>=30 and detail>=20)))
    hits=sum(t['signal'] for t in tiles)
    return dict(global_quality=global_quality,tiles=tiles,signal_tiles=hits,
                sparse_detail_signal=(hits>=2 if tiles else None),
                basis="experimental_correlated_tile_heuristic_not_calibrated")
