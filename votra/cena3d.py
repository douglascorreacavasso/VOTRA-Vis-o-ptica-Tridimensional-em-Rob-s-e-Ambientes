"""OTA physical-scene geometry v2. No camera access or implicit model download."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
from .visao3d import analyze, rgb_check, stereo_depth, MonocularDepth, save_result


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
            raise ValueError('Invalid camera intrinsics')


def project_depth(depth, camera):
    """Camera coordinates X right, Y down, Z forward, in meters. Invalid = NaN."""
    z = np.asarray(depth, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError('Expected HxW depth')
    z = np.where(np.isfinite(z) & (z > 0), z, np.nan)
    y, x = np.indices(z.shape, dtype=np.float32)
    return np.stack(((x-camera.cx)*z/camera.fx, (y-camera.cy)*z/camera.fy, z), axis=-1)


def analyze_frame(rgb, *, source, depth=None, near_score=None, model=None, roi=None, camera=None):
    """Physical images only. Model is injected/reused; depth is calibrated optical Z."""
    rgb_check(rgb)
    if source not in ('photo', 'camera'):
        raise ValueError('Use only authorized physical images, not desktop screenshots')
    if sum(x is not None for x in (depth, near_score, model)) > 1:
        raise ValueError('Choose exactly one depth source')
    if model is not None:
        near_score = model.predict(rgb)
    result = analyze(rgb, metric_depth=depth, near_score=near_score, roi=roi,
                     focal_px=camera.fx if camera else None)
    layers, fg = result['layers'], result['foreground']
    # Far candidates only. Mid layers and invalid depth are explicitly unclassified.
    background = (layers == 1) & ~fg
    unknown = ~(fg | background)
    masks = np.zeros(layers.shape, dtype=np.uint8)
    masks[background], masks[fg] = 1, 2
    result.update(source=source, segmentation='roi_assisted' if roi is not None else 'near_layer_candidates',
                  background_fraction=float(background.mean()), unknown_fraction=float(unknown.mean()),
                  scene_mask=masks, xyz=None)
    if depth is not None:
        result['mode'] = 'metric_calibrated'
    elif near_score is None and roi is None:
        result['mode'] = 'unknown'
    if depth is not None and camera is not None:
        result['xyz'] = project_depth(depth, camera)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    region_labels = {tuple(map(int, s[:4])): i for i, s in enumerate(stats) if i != 0}
    for region in result['regions']:
        x,y,w,h = region['bbox_px']
        region['height_px'] = h
        region['width_px'] = w
        region['height_approx_m'] = None
        region['depth_p10_m'] = region['depth_p90_m'] = None
        region['center_xyz_m'] = None
        region['extent_xy_p10_p90_m'] = None
        region['angular_size_deg'] = None
        if camera is not None:
            # Angular span between bounding box edges, not a physical measurement.
            a = np.arctan((x+w-.5-camera.cx)/camera.fx)-np.arctan((x-.5-camera.cx)/camera.fx)
            b = np.arctan((y+h-.5-camera.cy)/camera.fy)-np.arctan((y-.5-camera.cy)/camera.fy)
            region['angular_size_deg'] = [float(np.degrees(a)), float(np.degrees(b))]
        if depth is None or region['distance_m'] is None:
            continue
        mask = labels == region_labels[tuple(region['bbox_px'])]
        z = np.asarray(depth)[mask]
        z = z[np.isfinite(z) & (z > 0)]
        region['depth_p10_m'], region['depth_p90_m'] = map(float, np.percentile(z, [10,90]))
        if camera is not None:
            region['height_approx_m'] = h*region['distance_m']/camera.fy
            pts = result['xyz'][mask]
            pts = pts[np.isfinite(pts).all(axis=1)]
            region['center_xyz_m'] = np.median(pts, axis=0).tolist()
            limits = np.percentile(pts[:, :2], [10,90], axis=0)
            region['extent_xy_p10_p90_m'] = (limits[1]-limits[0]).tolist()
    return result


def export_scene(rgb, result, folder, stride=2):
    """Export v1 images plus explicit masks and a bounded, colored metric PLY."""
    if not isinstance(stride, int) or stride < 1:
        raise ValueError('stride must be a positive integer')
    folder = Path(folder)
    base = {k:v for k,v in result.items() if k not in ('scene_mask','xyz')}
    save_result(rgb, base, folder)
    mask = result['scene_mask']
    for name, values in [('fundo', mask==1), ('incerto', mask==0)]:
        if not cv2.imwrite(str(folder/(name+'.png')), values.astype(np.uint8)*255):
            raise OSError('Cannot save mask')
    xyz = result['xyz']
    ply = folder/'cena.ply'
    if xyz is None:
        # Refuse a stale metric result from a previous run in the same folder.
        ply.unlink(missing_ok=True)
        return 0
    pts = xyz[::stride,::stride].reshape(-1,3)
    colors = rgb[::stride,::stride].reshape(-1,3)
    valid = np.isfinite(pts).all(axis=1)
    pts, colors = pts[valid], colors[valid]
    with ply.open('w', encoding='ascii') as stream:
        stream.write(f'ply\nformat ascii 1.0\ncomment OTA camera axes: X right Y down Z forward; meters\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(stream, np.column_stack((pts,colors)), fmt='%.6f %.6f %.6f %d %d %d')
    return len(pts)


def main():
    from PIL import Image, ImageOps
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image'); p.add_argument('--out', default='resultado_cena3d')
    p.add_argument('--right'); p.add_argument('--depth-npy'); p.add_argument('--intrinsics', type=float, nargs=4, metavar=('FX','FY','CX','CY'))
    p.add_argument('--baseline-m',type=float); p.add_argument('--doffs',type=float,default=0); p.add_argument('--disparities',type=int,default=96)
    p.add_argument('--roi',type=int,nargs=4); p.add_argument('--roi-only',action='store_true'); p.add_argument('--download-model',action='store_true')
    p.add_argument('--stride',type=int,default=2)
    a = p.parse_args()
    if sum(bool(x) for x in (a.right,a.depth_npy,a.roi_only)) > 1: p.error('Choose a single input mode')
    def read(path):
        with Image.open(path) as im: return np.array(ImageOps.exif_transpose(im).convert('RGB'))
    rgb=read(a.image); camera=Camera(*a.intrinsics) if a.intrinsics else None
    kw=dict(source='photo',roi=a.roi,camera=camera)
    if a.right:
        if camera is None or a.baseline_m is None: p.error('Stereo needs intrinsics and baseline')
        _,kw['depth']=stereo_depth(rgb,read(a.right),camera.fx,a.baseline_m,a.doffs,a.disparities)
    elif a.depth_npy:
        kw['depth']=np.load(a.depth_npy,allow_pickle=False)
    elif a.roi_only:
        if a.roi is None: p.error('ROI required')
    else:
        try: kw['model']=MonocularDepth(download=a.download_model)
        except (ImportError,OSError) as exc: p.exit(2,f'Model unavailable: {exc}\n')
    n=export_scene(rgb,analyze_frame(rgb,**kw),a.out,a.stride)
    print(json.dumps({'metric_vertices':n,'output':a.out}))


if __name__ == '__main__': main()
