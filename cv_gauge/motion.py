"""GPU-only image motion estimation relative to a session's first frame."""
import cupy as cp
from cupyx.scipy.ndimage import map_coordinates, uniform_filter


def grayscale(image):
    image = cp.asarray(image)
    # Own the reference image; host frames can be reused after process_frame returns.
    return (image[:, :, 0].astype(cp.float32) * (0.114 / 255) +
            image[:, :, 1].astype(cp.float32) * (0.587 / 255) +
            image[:, :, 2].astype(cp.float32) * (0.299 / 255))


def estimate(reference, current, threshold):
    """Estimate global translation using pyramidal Lucas-Kanade optical flow."""
    if min(reference.shape) < 32:
        return {'status': 'unavailable', 'moved': None, 'shift_pixels': None, 'valid_fraction': 0.0}
    # Limit work while preserving the image's aspect ratio.
    step = max(1, (max(reference.shape) + 639) // 640)
    previous = reference[::step, ::step]
    image = current[::step, ::step]
    pyramid = [(previous, image)]
    while len(pyramid) < 4 and min(pyramid[-1][0].shape) >= 64:
        a, b = pyramid[-1]
        pyramid.append((uniform_filter(a, size=3)[::2, ::2],
                        uniform_filter(b, size=3)[::2, ::2]))
    u = v = None
    for a, b in reversed(pyramid):
        height, width = a.shape
        y, x = cp.meshgrid(cp.arange(height, dtype=cp.float32),
                           cp.arange(width, dtype=cp.float32), indexing='ij')
        if u is None:
            u = cp.zeros_like(a)
            v = cp.zeros_like(a)
        else:
            coords = cp.stack((y / 2, x / 2))
            u = 2 * map_coordinates(u, coords, order=1, mode='nearest')
            v = 2 * map_coordinates(v, coords, order=1, mode='nearest')
        for _ in range(3):
            warped = map_coordinates(b, cp.stack((y + v, x + u)), order=1, mode='nearest')
            gy, gx = cp.gradient((a + warped) * 0.5)
            delta = warped - a
            xx = uniform_filter(gx * gx, size=7)
            yy = uniform_filter(gy * gy, size=7)
            xy = uniform_filter(gx * gy, size=7)
            xt = uniform_filter(gx * delta, size=7)
            yt = uniform_filter(gy * delta, size=7)
            determinant = xx * yy - xy * xy
            valid = determinant > 1e-7
            safe = cp.maximum(determinant, 1e-7)
            u += cp.where(valid, cp.clip((xy * yt - yy * xt) / safe, -3, 3), 0)
            v += cp.where(valid, cp.clip((xy * xt - xx * yt) / safe, -3, 3), 0)
    valid &= (x + u >= 0) & (x + u < width) & (y + v >= 0) & (y + v < height)
    # NaNs exclude untextured areas from the robust global motion estimate.
    dx = cp.nanmedian(cp.where(valid, u, cp.nan)) * step
    dy = cp.nanmedian(cp.where(valid, v, cp.nan)) * step
    fraction = cp.mean(valid, dtype=cp.float32)
    agreement = cp.mean(valid & (cp.abs(u * step - dx) < 3 * step) &
                        (cp.abs(v * step - dy) < 3 * step), dtype=cp.float32)
    values = cp.asnumpy(cp.stack((dx, dy, fraction, agreement))).tolist()
    dx, dy, fraction, agreement = values
    if fraction < 0.02 or agreement < 0.01 or not (float('-inf') < dx < float('inf') and float('-inf') < dy < float('inf')):
        return {'status': 'unavailable', 'moved': None, 'shift_pixels': None, 'valid_fraction': fraction}
    return {'status': 'ok', 'moved': dx * dx + dy * dy >= threshold * threshold,
            'shift_pixels': [dx, dy], 'valid_fraction': fraction}
