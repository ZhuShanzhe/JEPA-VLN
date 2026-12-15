"""Episode-local RGB-D survey coverage in the policy's own odometry frame."""
from dataclasses import dataclass, field
import math

import numpy as np


BEARINGS = np.arange(24) * 15.


def offsets(heading):
    return (BEARINGS - heading + 180.) % 360. - 180.


@dataclass
class ViewCoverage:
    # Each sector stores its camera origin, pitch and observed depth in metres.
    sectors: list = field(default_factory=lambda: [[] for _ in BEARINGS])

    def covered(self, position, pitch):
        return np.array([any(abs(old_pitch - pitch) < 12 and
                             np.linalg.norm(position - origin) <= np.clip(depth * .20, .18, .9)
                             for origin, old_pitch, depth in samples)
                         for samples in self.sectors])

    def record(self, position, yaw, pitch, hfov, depth):
        """Credit only rays with actual depth in the useful interior of the RGB field."""
        seen = self.covered(position, pitch)
        delta = offsets(yaw)
        rays = np.flatnonzero(abs(delta) <= hfov * .40)
        h, w = depth.shape
        changed = []
        for i in rays:
            u = .5 - .5 * math.tan(math.radians(delta[i])) / math.tan(math.radians(hfov/2))
            x = int(u*w)
            width = max(1, w//40)
            patch = depth[h//4:3*h//4:4, max(0,x-width):min(w,x+width+1):2]
            valid = patch[np.isfinite(patch) & (patch > .1)]
            if not valid.size or valid.size < patch.size/2:
                continue
            distance = float(np.quantile(valid, .25))
            samples = self.sectors[i]
            nearby = [(j,d) for j,(o,p,d) in enumerate(samples)
                      if abs(p-pitch)<12 and np.linalg.norm(position-o) <= np.clip(d*.2,.18,.9)]
            if not seen[i] or not any(abs(d-distance) <= max(.28,.20*distance) for _,d in nearby):
                changed.append(int(i))
            # A newly measured occluder supersedes evidence from this exact station.
            samples[:] = [(o,p,d) for o,p,d in samples
                          if abs(p-pitch)>=12 or np.linalg.norm(position-o)>.12]
            samples.append((position.copy(), pitch, distance))
        return changed

    def next_turn(self, position, yaw, pitch, hfov):
        seen = self.covered(position, pitch)
        options = []
        for turns in range(-5,7):
            if turns == 0:
                continue
            gain = int(np.count_nonzero(~seen & (abs(offsets(yaw+30*turns)) <= .40*hfov)))
            if gain:
                options.append((gain/abs(turns), gain, -abs(turns), turns))
        if not options:
            return None
        turns = max(options)[-1]
        return 2 if turns > 0 else 3
