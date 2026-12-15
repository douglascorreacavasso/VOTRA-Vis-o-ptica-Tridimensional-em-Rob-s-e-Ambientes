"""Optional stereo cross-check and local distance inspection (no inferred metric scale)."""
import numpy as np


def consistent_disparity(left, right, disparities=96, tolerance=1.0):
    from .ocrota_depth import stereo
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Consistency tolerance must be finite and nonnegative.')
    forward = stereo(left, right, disparities)
    reverse = stereo(np.ascontiguousarray(right[:, ::-1]),
                     np.ascontiguousarray(left[:, ::-1]), disparities)[:, ::-1]
    return cross_check(forward, reverse, tolerance)


def cross_check(forward, reverse, tolerance=1.0):
    if forward.ndim != 2 or forward.shape != reverse.shape:
        raise ValueError('Disparity maps must have equal 2D shape.')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid tolerance.')
    h, w = forward.shape
    y, x = np.indices((h, w))
    valid = np.isfinite(forward) & (forward > 0) & (forward <= x)
    xr = np.rint(x - np.where(valid, forward, 0)).astype(np.intp)
    back = reverse[y, xr]
    valid &= np.isfinite(back) & (back > 0) & (np.abs(forward - back) <= tolerance)
    return np.where(valid, forward, np.nan).astype(np.float32)


def inspect_region(mask, box, meters=None):
    if mask.ndim != 2 or len(box) != 4:
        raise ValueError('Expected a 2D mask and x0,y0,x1,y1 box.')
    h, w = mask.shape
    x0, y0, x1, y1 = box
    if not all(isinstance(v, (int, np.integer)) for v in box) or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Box outside image or empty.')
    region = mask[y0:y1, x0:x1]
    fg = region == 255
    report = {'box_xyxy_exclusive': list(map(int, box)), 'width_px': int(x1-x0), 'height_px': int(y1-y0),
              'foreground_fraction': float(fg.mean()), 'unknown_fraction': float((region == 127).mean()),
              'distance_m_p10_median_p90': None, 'metric_samples': 0}
    if meters is not None:
        if meters.shape != mask.shape:
            raise ValueError('Metric map shape mismatch.')
        values = meters[y0:y1, x0:x1]
        samples = values[fg & np.isfinite(values) & (values > 0)]
        report['metric_samples'] = int(samples.size)
        if samples.size:
            report['distance_m_p10_median_p90'] = np.percentile(samples, [10, 50, 90]).tolist()
    return report
