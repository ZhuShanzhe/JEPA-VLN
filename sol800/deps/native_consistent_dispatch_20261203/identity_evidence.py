"""Compare source-bound SAM regions in the current native SLAM reconstruction."""
from hashlib import sha256

import cv2
import numpy as np


STRIDE = 6


def _mask(agent, observation):
    entry = agent._surface.get(observation.candidate_id, {})
    if entry.get('fid') != observation.frame_id or not entry.get('raw_hash'):
        return None
    mask = entry.get('mask')
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2 or not mask.any():
        return None
    return mask


def _interior(mask, radius, dilate=False):
    op = cv2.dilate if dilate else cv2.erode
    size = 2 * radius + 1
    return op(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))).astype(bool)


def _frame_geometry(agent, frame, source):
    from sensor_bridge import GRID_SIZE, rgb_aligned, skew_view
    obs = agent._last_observation
    token = (str(obs.episode_id), int(obs.step_count))
    cache = getattr(agent, '_surface_identity_snapshot', {})
    if cache.get('token') != token:
        snapshots = agent.client.get_frame_points(stride=STRIDE)
        cache = dict(token=token, frames={s['frame_id']: s for s in snapshots},
                     views={}, revision=agent.client.last_frame_snapshot_revision)
        agent._surface_identity_snapshot = cache
    snapshot = cache['frames'].get(frame)
    if snapshot is None or not isinstance(cache['revision'], dict):
        return None
    # Recalibrate from the same map snapshot on each new step (including loop closures).
    if frame not in cache['views']:
        info, data = agent.client.get_frame_image(frame)
        result = None
        if info.get('found') and info.get('frame_id', frame) == frame and data:
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None and bgr.shape[0] == bgr.shape[1]:
                rgb = cv2.cvtColor(cv2.resize(bgr, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB)
                if rgb_aligned(snapshot, rgb, STRIDE):
                    view = skew_view(snapshot, 1., STRIDE)
                    if view is not None and view['grid'].shape[:2] == ((GRID_SIZE+STRIDE-1)//STRIDE,)*2:
                        result = (sha256(data).hexdigest(), view)
        cache['views'][frame] = result
    result = cache['views'][frame]
    return result[1] if result and result[0] == source['raw_hash'] else None


def _transfer(source_mask, source, target_mask, target, alternatives):
    # Only use finite interior samples that the second camera sees at the predicted depth.
    sm = _interior(source_mask, 2)[::STRIDE, ::STRIDE]
    if sm.shape != source['grid'].shape[:2]:
        return None
    pts = source['grid'][sm]
    finite = np.isfinite(pts).all(1)
    if finite.sum() < 15 or finite.mean() < .40:
        return None
    pose = target['c2w']
    xyz = (pts[finite] - pose[:3, 3]) @ pose[:3, :3]
    positive = xyz[:, 2] > .05
    xyz = xyz[positive]
    uvw = xyz @ target['K'].T
    xy = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int)
    h, w = target_mask.shape
    inside = (xy >= 0).all(1) & (xy[:, 0] < w) & (xy[:, 1] < h)
    x, y = xy[inside].T
    grid = target['grid']
    j = np.rint(x / STRIDE).astype(int).clip(0, grid.shape[1]-1)
    i = np.rint(y / STRIDE).astype(int).clip(0, grid.shape[0]-1)
    observed = (grid[i, j] - pose[:3, 3]) @ pose[:3, 2]
    depth = xyz[inside, 2]
    ok = np.isfinite(observed) & (observed > .05) & (np.abs(depth-observed) <= .10 * depth)
    if ok.sum() < 15 or ok.sum() < .35 * finite.sum():
        return None
    x, y = x[ok], y[ok]
    if np.ptp(x) < STRIDE or np.ptp(y) < STRIDE:
        return None
    halo = _interior(target_mask, 2 * STRIDE, dilate=True)
    other = False
    for mask in alternatives:
        if mask.shape != target_mask.shape or not mask.any():
            continue
        # A separately visible region must cover the old surface while staying clear of the new region.
        if (mask & halo).sum() / min(mask.sum(), target_mask.sum()) < .03 and mask[y, x].mean() >= .70:
            other = True
            break
    return dict(in_mask=float(target_mask[y, x].mean()), in_halo=float(halo[y, x].mean()),
                another_region=other, visible=int(len(x)))


def _pair(agent, a, b):
    m, n = _mask(agent, a), _mask(agent, b)
    if m is None or n is None or m.shape != n.shape:
        return 'unknown'
    if a.frame_id == b.frame_id:
        if agent._surface[a.candidate_id]['raw_hash'] != agent._surface[b.candidate_id]['raw_hash']:
            return 'unknown'
        overlap = (m & n).sum()
        if overlap / (m | n).sum() >= .8:
            return 'same'
        if not (_interior(m, 2*STRIDE, dilate=True) & n).any():
            return 'distinct'
        return 'unknown'
    v = _frame_geometry(agent, a.frame_id, agent._surface[a.candidate_id])
    w = _frame_geometry(agent, b.frame_id, agent._surface[b.candidate_id])
    if v is None or w is None:
        return 'unknown'
    def other_masks(obs):
        return (s['mask'] for s in agent._surface.values() if s.get('fid') == obs.frame_id and
                s.get('raw_hash') == agent._surface[obs.candidate_id]['raw_hash'] and isinstance(s.get('mask'), np.ndarray))
    fw = _transfer(m, v, n, w, other_masks(b))
    bw = _transfer(n, w, m, v, other_masks(a))
    if not fw or not bw:
        return 'unknown'
    if min(fw['in_mask'], bw['in_mask']) >= .70:
        return 'same'
    if max(fw['in_halo'], bw['in_halo']) <= .05 and (fw['another_region'] or bw['another_region']):
        return 'distinct'
    return 'unknown'


def identity_evidence(agent, oid, iid):
    store = agent.instance_store
    new = store.get_observation(oid)
    node = store.get(iid)
    if new is None or node is None or not node.observation_ids:
        return dict(relation='unknown', reason='missing_observation')
    ratings = []
    for key in node.observation_ids:
        old = store.get_observation(key)
        try:
            ratings.append(_pair(agent, new, old) if old is not None else 'unknown')
        except (KeyError, AttributeError, ValueError, OSError, RuntimeError, EOFError, cv2.error, np.linalg.LinAlgError):
            ratings.append('unknown')
    same, distinct = ratings.count('same'), ratings.count('distinct')
    relation, reason = 'unknown', 'insufficient_aligned_surface_evidence'
    if same and distinct:
        reason = 'conflicting_instance_observations'
    elif ratings[0] == 'same':
        relation, reason = 'same', 'source_surfaces_match_original_instance_observation'
    elif ratings[0] == 'distinct':
        relation, reason = 'distinct', 'source_surfaces_separate_from_original_instance_observation'
    return dict(relation=relation, reason=reason, supporting_same=same, supporting_distinct=distinct,
                unresolved=ratings.count('unknown'))
