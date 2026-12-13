"""Recover a missing camera ray only for a verified segmentation with a hollow centroid."""
from dataclasses import dataclass
from functools import wraps
import numpy as np
import cv2


@dataclass(frozen=True)
class Support:
    # Pixel coordinates are normalized to [0, 1000) in the original camera.
    rays: tuple
    pixels: tuple
    fraction: float


def _region(pixel, box, mask):
    if mask is None or box is None:
        return None
    m = np.asarray(mask)
    if m.ndim != 2 or m.dtype != np.bool_ or not m.size:
        return None
    h, w = m.shape
    xy = np.asarray(pixel, dtype=float)
    rect = np.asarray(box, dtype=float)
    if xy.shape != (2,) or rect.shape != (4,) or not np.isfinite(xy).all():
        return None
    if (xy < 0).any() or (xy >= 1000).any() or not np.isfinite(rect).all():
        return None
    yy, xx = np.nonzero(m)
    if len(xx) < 64:
        return None
    bounds = (xx.min(), yy.min(), xx.max()+1, yy.max()+1)
    if not np.array_equal(rect, bounds):
        return None
    uv = xy * [w/1000., h/1000.]
    # A manual point, a selected part or another observation must not be moved.
    if np.linalg.norm(uv - [xx.mean(), yy.mean()]) > .15:
        return None
    return m, uv, bounds


def sample_support(original, bundle, pixel, box, mask):
    """Sample separated interior points in one connected, depth-consistent surface.

    Neither category nor semantic annotations are arguments. A valid source
    binding (RGB, depth, mask) must already be established by the caller.
    """
    check = _region(pixel, box, mask)
    if check is None:
        return None
    m, uv, (x0, y0, x1, y1) = check
    h, w = m.shape
    depth = np.asarray(bundle.metric_depth(), dtype=float)
    if depth.shape != m.shape:
        return None
    region = m[y0:y1, x0:x1]
    z = depth[y0:y1, x0:x1]
    valid = region & np.isfinite(z) & (z > 0.)
    if valid.sum() < .80 * region.sum():
        return None
    # A hollow outline can span multiple objects. Demand a majority of
    # measured pixels inside its convex hull, regardless of its orientation.
    hull = np.zeros(region.shape, np.uint8)
    vertices = cv2.convexHull(cv2.findNonZero(region.astype(np.uint8)))
    cv2.fillConvexPoly(hull, vertices, 1)
    if 2*valid.sum() <= hull.sum():
        return None
    z = np.where(valid, z, 0.)
    # Remove the seams between depth layers, including objects on a surface.
    stable = valid.copy()
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        both = valid[a] & valid[b]
        jump = both & (np.abs(z[a]-z[b]) > np.maximum(.045, .035*np.minimum(z[a], z[b])))
        stable[a] &= ~jump
        stable[b] &= ~jump
    count, labels, stats, _ = cv2.connectedComponentsWithStats(stable.astype(np.uint8), connectivity=4)
    if count <= 1:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    area = stats[largest, cv2.CC_STAT_AREA]
    fraction = float(area / region.sum())
    if fraction < .70:
        return None
    core = labels == largest
    margin = cv2.distanceTransform(np.pad(core.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(margin >= 2.)
    if len(xs) < 9:
        return None
    points = np.stack([xs+x0+.5, ys+y0+.5], axis=-1)
    span = float(np.hypot(x1-x0, y1-y0))
    center_dist = np.linalg.norm(points - uv, axis=1)
    # Keep the selected bearing close to the supplied centroid. For support
    # spread the other samples across the interior, away from the silhouette.
    inner = margin[ys, xs].astype(float)
    quality = np.minimum(1., inner / max(3., np.percentile(inner, 85)))
    quality /= 1. + 3.*center_dist/span
    sep = max(3., .075*span)
    apart = np.full(len(xs), span)
    rays, pixels = [], []
    for _ in range(12):
        eligible = apart >= sep
        if not rays:
            eligible &= center_dist <= .22*span
        if not eligible.any():
            break
        j = int(np.argmax(np.where(eligible, quality*np.minimum(1., apart/(2*sep)), -1.)))
        pos = points[j]
        apart[j] = 0.
        xy = tuple((pos * [1000./w, 1000./h]).tolist())
        point = original(bundle, xy, box, m)
        if point is None or not np.isfinite(point).all() or point[2] <= 0:
            continue
        rays.append(point)
        pixels.append(xy)
        apart = np.minimum(apart, np.linalg.norm(points-pos, axis=1))
        if len(rays) == 5:
            break
    if len(rays) < 3:
        return None
    # Suppress bridging through a narrow strip to a second depth layer.
    zz = np.array([r[2] for r in rays])
    median = np.median(zz)
    consensus = np.abs(zz - median) <= max(.12, .13*median)
    if not consensus[0] or consensus.sum() < max(3, .75*len(rays)):
        return None
    return Support(tuple(p for p, ok in zip(rays, consensus) if ok),
                   tuple(p for p, ok in zip(pixels, consensus) if ok), fraction)


def with_surface_support(original):
    """Keep every valid old ray intact. Refuse to repair a bad depth on a valid mask pixel."""
    @wraps(original)
    def target_ray(bundle, pixel, box=None, mask=None):
        ray = original(bundle, pixel, box, mask)
        if ray is not None or mask is None or box is None:
            return ray
        check = _region(pixel, box, mask)
        if check is None:
            return None
        m, uv, _ = check
        x, y = np.floor(uv).astype(int)
        if m[y, x]:
            return None
        support = sample_support(original, bundle, pixel, box, m)
        return None if support is None else support.rays[0]
    return target_ray
