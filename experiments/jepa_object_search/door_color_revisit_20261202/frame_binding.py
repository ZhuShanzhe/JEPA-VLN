"""Bind the current RGB to native point colors on the actual VGGT sample grid."""
import math

import numpy as np
from PIL import Image

SIZE = 518


def vggt_rgb(rgb):
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("invalid camera raster")
    h, w = rgb.shape[:2]
    nh = max(14, round(h * SIZE / w / 14) * 14)
    image = Image.fromarray(np.ascontiguousarray(rgb[..., :3])).resize((SIZE, nh), Image.Resampling.BICUBIC)
    if nh > SIZE:
        y = (nh - SIZE) // 2
        image = image.crop((0, y, SIZE, y + SIZE))
    return np.asarray(image)


def same_live_rgb(source, live_grid):
    if source.shape != live_grid.shape:
        return False
    errors = np.abs(source[::6, ::6].astype(float) - live_grid[::6, ::6]).mean(-1)
    return bool(errors.mean() <= 4 and np.quantile(errors, .95) <= 13)


def exact_stride_alignment(snapshot, rgb, stride):
    colors = snapshot.get("colors")
    if colors is None:
        return False
    rows = np.asarray(snapshot["rows"])
    ys = np.arange(0, rgb.shape[0], stride)
    xs = np.arange(0, rgb.shape[1], stride)
    if not np.array_equal(rows, np.repeat(ys, len(xs))) or colors.shape != (len(rows), 3):
        return False
    observed = colors.astype(float)
    if observed.std(axis=0).max() < 10:
        return False
    sampled = rgb[np.ix_(ys, xs)].reshape(-1, 3)
    errors = np.abs(sampled - observed).mean(-1)
    return bool(errors.mean() < 12 and np.quantile(errors, .9) < 25)


def snapshot_at(client, fid, revision):
    frames = client.get_frame_points(stride=6)
    if client.last_frame_snapshot_revision != revision:
        return None
    # Native SAM resolves the first submap occurrence of an overlap keyframe.
    return next((frame for frame in frames if int(frame["frame_id"]) == fid), None)


def native_packet(bridge, snapshot, rgb, scale, rotation, revision, fid, step):
    if rotation is None or not scale or not math.isfinite(scale) or scale <= 0:
        return None
    try:
        image, depth, _, view, _, effective, pose = bridge.render(
            snapshot, rgb, scale, rotation, alignment_check=exact_stride_alignment)
    except bridge.MissingGeometry:
        return None
    x, y, height = rotation @ (pose[:3, 3] / scale)
    direction = rotation @ effective[:, 2]
    return dict(rgb=image, depth=depth, map_pose=(float(x), float(y), math.atan2(direction[1], direction[0])),
                frame_id=fid, step=step, scale=scale, map_revision=revision, source="vggt_current_frame",
                camera_height=float(height*scale-.19), full_view=view)
