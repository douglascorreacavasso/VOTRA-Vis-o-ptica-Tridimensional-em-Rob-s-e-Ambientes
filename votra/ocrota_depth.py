"""OCROTA: depth and foreground layers, preserving unknown pixels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL = 'depth-anything/Depth-Anything-V2-Small-hf'


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def monocular(rgb, model=MODEL, offline=False):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(model, local_files_only=offline)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    network = AutoModelForDepthEstimation.from_pretrained(model, local_files_only=offline).to(device).eval()
    if network.config.depth_estimation_type != 'relative':
        raise ValueError('Use a relative inverse-depth checkpoint.')
    inputs = processor(images=Image.fromarray(rgb), return_tensors='pt').to(device)
    with torch.inference_mode():
        output = network(**inputs)
        depth = processor.post_process_depth_estimation(output, target_sizes=[rgb.shape[:2]])[0]['predicted_depth']
    return depth.float().cpu().numpy()


def stereo(left, right, num_disparities=96):
    if left.shape != right.shape or left.shape[1] <= num_disparities or num_disparities <= 0 or num_disparities % 16:
        raise ValueError('Rectified images must have equal size and width > disparities (positive multiple of 16).')
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disparities, blockSize=5,
        P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (left, right))
    disp = matcher.compute(a, b).astype(np.float32) / 16
    disp[disp <= 0] = np.nan
    return disp


def metric_depth(disparity, focal_px, baseline_m, offset_px=0):
    if not np.isfinite([focal_px, baseline_m, offset_px]).all() or focal_px <= 0 or baseline_m <= 0:
        raise ValueError('Invalid stereo calibration.')
    denominator = disparity + offset_px
    result = np.full(disparity.shape, np.nan, np.float32)
    np.divide(focal_px * baseline_m, denominator, out=result, where=np.isfinite(disparity) & (denominator > 0))
    return result


def layers(inverse, meters=None, near_m=None):
    if near_m is not None and (meters is None or not np.isfinite(near_m) or near_m <= 0):
        raise ValueError('A positive metric threshold requires calibrated stereo.')
    valid = np.isfinite(inverse)
    if meters is not None:
        if meters.shape != inverse.shape:
            raise ValueError('Depth shape mismatch.')
        valid &= np.isfinite(meters) & (meters > 0)
    score = np.full(inverse.shape, np.nan, np.float32)
    mask = np.full(inverse.shape, 127, np.uint8)  # unknown
    if not valid.any():
        return score, mask
    low, high = np.percentile(inverse[valid], [2, 98])
    if high > low + 1e-6:
        score[valid] = np.clip((inverse[valid] - low) / (high - low), 0, 1)
    if near_m is not None:
        mask[valid] = np.where(meters[valid] <= near_m, 255, 0)
    elif np.isfinite(score).any():
        values = (score[valid] * 255).astype(np.uint8)
        threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask[valid] = np.where(values > threshold, 255, 0)
    return score, mask


def save_report(rgb, inverse, out, meters=None, near_m=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    score, mask = layers(inverse, meters, near_m)
    Image.fromarray(rgb).save(out / 'antes.png')
    color = cv2.cvtColor(cv2.applyColorMap((np.nan_to_num(score, nan=0) * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    color[~np.isfinite(score)] = 0
    overlay = rgb.copy()
    for value, tint in [(0, [40, 110, 240]), (255, [35, 220, 100])]:
        region = mask == value
        overlay[region] = (0.60 * rgb[region] + 0.40 * np.array(tint)).astype(np.uint8)
    Image.fromarray(color).save(out / 'profundidade.png')
    Image.fromarray(mask).save(out / 'mascara.png')
    Image.fromarray(overlay).save(out / 'depois.png')
    Image.fromarray(np.concatenate([rgb, color, overlay], axis=1)).save(out / 'comparativo.png')
    rgba = np.dstack([rgb, np.where(mask == 255, 255, 0).astype(np.uint8)])
    Image.fromarray(rgba).save(out / 'figura.png')
    np.save(out / 'profundidade_relativa.npy', score)
    if meters is not None:
        np.save(out / 'distancia_m.npy', meters)
    fg = mask == 255
    ys, xs = np.where(fg)
    meta = {'distance_kind': 'calibrated_stereo_m' if meters is not None else 'relative_nearness_0_far_1_near',
            'foreground_pixels': int(fg.sum()), 'unknown_fraction': float((mask == 127).mean()),
            'foreground_bbox_xyxy_exclusive': [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)] if xs.size else None,
            'foreground_median_m': float(np.median(meters[fg])) if meters is not None and fg.any() else None}
    (out / 'resultado.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image'); p.add_argument('--out', default='resultado3d')
    p.add_argument('--right'); p.add_argument('--focal-px', type=float); p.add_argument('--baseline-m', type=float)
    p.add_argument('--offset-px', type=float, default=0); p.add_argument('--near-m', type=float)
    p.add_argument('--num-disparities', type=int, default=96); p.add_argument('--model', default=MODEL)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--lr-tolerance', type=float, help='Optional left/right consistency in pixels')
    p.add_argument('--roi', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'))
    a = p.parse_args(); rgb = load_rgb(a.image); meters = None
    if a.right:
        right = load_rgb(a.right)
        if a.lr_tolerance is None:
            inverse = stereo(rgb, right, a.num_disparities)
        else:
            from stereo_quality import consistent_disparity
            inverse = consistent_disparity(rgb, right, a.num_disparities, a.lr_tolerance)
        if (a.focal_px is None) != (a.baseline_m is None):
            p.error('Provide both focal length and baseline.')
        if a.focal_px is None and (a.near_m is not None or a.offset_px):
            p.error('Metric threshold and offset require calibration.')
        if a.focal_px is not None:
            meters = metric_depth(inverse, a.focal_px, a.baseline_m, a.offset_px)
    else:
        if a.lr_tolerance is not None:
            p.error('Left/right consistency requires --right.')
        if a.focal_px is not None or a.baseline_m is not None or a.near_m is not None or a.offset_px:
            p.error('Metric calibration requires --right.')
        inverse = monocular(rgb, a.model, a.offline)
    if a.roi:
        x0, y0, x1, y1 = a.roi
        if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
            p.error('ROI outside image or empty.')
    mask = save_report(rgb, inverse, a.out, meters, a.near_m)
    if a.roi:
        from stereo_quality import inspect_region
        report = inspect_region(mask, a.roi, meters)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
