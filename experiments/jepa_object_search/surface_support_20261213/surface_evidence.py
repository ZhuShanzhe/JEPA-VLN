"""Additional surface evidence at the end of the local metric binding chain."""
import numpy as np
from surface_support import sample_support, _region


def install(agent):
    if isinstance(agent, SurfaceEvidence):
        return
    if not callable(getattr(agent, '_bind_instance_anchor', None)):
        raise TypeError('Install the navigation geometry layers first')
    agent.__class__ = type('SurfaceEvidenceAgent', (SurfaceEvidence, type(agent)), {})


class SurfaceEvidence:
    def _bind_instance_anchor(self, cid):
        # The original centroid and the explicit point prompt have priority.
        old = super()._bind_instance_anchor(cid)
        saved = self._metric_instance_inputs.get(cid)
        if not saved:
            return old
        fid, pixel, box = saved
        src = getattr(self, '_surface', {}).get(cid, {})
        digest = src.get('raw_hash')
        if not digest or src.get('fid') != fid:
            return old
        step = self._geometry_frame_steps.get(fid)
        if step is None:
            step = getattr(self, '_cue_frames', {}).get(fid, {}).get('step')
        if step is None or self._metric_instance_frame_verified.get(fid) != (step, digest):
            return old
        camera = self._metric_instance_camera
        frame = camera.frames.get(step)
        if frame is None:
            return old
        mask = src.get('mask')
        if not isinstance(mask, np.ndarray) or frame.bundle.rgb.shape[:2] != mask.shape:
            return old
        if getattr(self, '_ss_owner', None) is not camera:
            self._ss_owner, self._ss_cache = camera, {}
        key = (cid, fid, step, digest, src.get('mid'))
        if old is not None and self._ss_cache.get(key) is mask:
            return old
        check = _region(pixel, box, mask)
        if check is None:
            return old
        if len(self._ss_cache) >= 64:
            self._ss_cache.pop(next(iter(self._ss_cache)))
        self._ss_cache[key] = mask
        from metric_instance_geometry import target_ray
        votes = sample_support(target_ray, frame.bundle, pixel, box, mask)
        if votes is None:
            return old
        h, w = mask.shape
        x, y = np.floor(check[1]).astype(int)
        anchor = old
        if old is None and not mask[y, x]:
            # A clipped source must still have a full sampling window for
            # each supporting ray. Never bridge a crop using extrapolation.
            if any(not (11 <= u*w/1000 < w-11 and 11 <= v*h/1000 < h-11)
                   for u, v in votes.pixels):
                return old
            # Re-enter native binding so frame ownership, depth validity,
            # pose component and visual reference creation remain enforced.
            try:
                self._metric_instance_inputs[cid] = (fid, list(votes.pixels[0]), box)
                anchor = super()._bind_instance_anchor(cid)
            finally:
                self._metric_instance_inputs[cid] = saved
        if anchor is not None:
            self._route_log(self._last_observation, 'surface_anchor_support',
                            candidate=cid, frame=fid, source=step, recovered=old is None,
                            support_pixels=[list(p) for p in votes.pixels],
                            coherent_fraction=round(votes.fraction, 4))
        return anchor
