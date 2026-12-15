"""Use measured ground height to recheck an exploration leg at a junction."""
import math

import numpy as np

from exit_memory import key, route
from metric_passage import STEP, TURN, unit


class SupportMap:
    """Depth endpoints are stored by height layer in the GPS/compass frame."""

    def __init__(self):
        self.layers = []
        self.layer = None

    def observe(self, depth, pose, height, pitch_deg, calibration):
        if depth is None or pose is None or not np.isfinite(height):
            return
        if self.layer is None or abs(self.layer['height'] - height) > .18:
            near = [layer for layer in self.layers if abs(layer['height'] - height) <= .16]
            self.layer = min(near, key=lambda layer: abs(layer['height'] - height)) if near else None
            if self.layer is None:
                self.layer = dict(height=height, flat=set(), lower=set(), visits=set(), ground={})
                self.layers.append(self.layer)
        layer = self.layer
        layer['visits'].add(key(pose))
        image = np.asarray(depth).squeeze()
        if image.ndim != 2 or min(image.shape) < 16 or abs(pitch_deg) > 90:
            return
        camera_height, hfov, far = calibration
        rows, cols = image.shape
        vv, uu = np.mgrid[2:rows:4, 2:cols:4]
        z = image[vv, uu]
        focal = .5 * cols / math.tan(math.radians(hfov * .5))
        lat = (uu + .5 - .5 * cols) * z / focal
        up = (.5 * rows - vv - .5) * z / focal
        cam_pitch = math.radians(pitch_deg)
        cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
        forward = cp * z - sp * up
        rel_height = sp * z + cp * up + camera_height + height - layer['height']
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x = pose[0] + c * lat - s * forward
        y = pose[1] + s * lat + c * forward
        points = np.stack([x, y, rel_height], axis=-1)
        tu = points[1:-1, 2:] - points[1:-1, :-2]
        tv = points[2:, 1:-1] - points[:-2, 1:-1]
        normal = np.cross(tu, tv)
        norm = np.linalg.norm(normal, axis=-1)
        # Reject depth discontinuities instead of classifying foreground edges as ground.
        valid = (np.abs(normal[..., 2]) > .82 * norm) & (norm > 1e-8)
        valid &= (np.linalg.norm(tu,axis=-1) < .36) & (np.linalg.norm(tv,axis=-1) < .36)
        valid &= (z[1:-1,1:-1] > .10) & (z[1:-1,1:-1] < min(6., far - .02))
        p = points[1:-1, 1:-1]
        for name, band in [('flat', np.abs(p[..., 2]) <= .09),
                           ('lower', (p[..., 2] < -.16) & (p[..., 2] > -2.))]:
            cells = np.floor(p[..., :2][valid & band] * 10 + .500001).astype(int)
            layer[name].update(map(tuple, cells.tolist()))
        # Keep the highest observed ground-like surface. Looking into a lower
        # floor through railings must not erase a measured, flush walkway.
        samples = p[valid & (p[...,2] > -2.) & (p[...,2] < .12)]
        keys = np.floor(samples[:,:2] * 10 + .500001).astype(int)
        ground = layer['ground']
        for k, y in zip(map(tuple, keys.tolist()),samples[:,2]):
            if y > ground.get(k, -2.):
                ground[k] = float(y)

    def ground_height(self, p):
        x,y=key(p)
        measured=self.layer['ground']
        values=[measured[q] for q in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1)) if q in measured]
        return float(np.percentile(values,75)) if len(values)>=2 else None

    def support(self, p):
        k, l = key(p)
        nearby = [(k+i, l+j) for i,j in ((0,0),(1,0),(-1,0),(0,1),(0,-1))]
        flat = self.layer['flat']
        if (k,l) in flat or sum(q in flat for q in nearby) >= 2:
            return 'flat'
        lower = self.layer['lower']
        if (k,l) in lower or sum(q in lower for q in nearby) >= 2:
            return 'lower'
        return 'unmeasured'

    def descent_ahead(self, pose, path):
        if self.layer is None or not self.layer['lower']:
            return False
        xy = np.array(pose[:2],float)
        yaw = pose[2]
        forwards = 0
        levels=[]
        for a in path:
            yaw += TURN * (int(a == 2) - int(a == 3))
            if a != 1:
                continue
            heading = unit(yaw)
            levels.extend(self.ground_height(xy+dist*heading) for dist in (.125,.25))
            xy += STEP * heading
            forwards += 1
            if forwards >= 8:
                break
        # Compare with observed ground near the robot, not the navigation mesh's
        # absolute floor height. Rendered floors can have a uniform height offset.
        close=[v for v in [self.ground_height(pose[:2]),*levels[:3]] if v is not None]
        if len(close)<2:
            return False
        reference=float(np.median(close))
        for a,b in zip(levels,levels[1:]):
            if (a is not None and b is not None and a <= reference-.12 and
                    b <= reference-.20 and b <= a+.04):
                return True
        return False

    def supported_cells(self, cells):
        if not self.layer or not cells:
            return {}
        flat = self.layer['flat'] | self.layer['visits']
        # Fill at most one raster cell between measured ground samples.
        flat = flat | {(x+dx,y+dy) for x,y in flat for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))}
        lower = self.layer['lower'] - self.layer['flat']
        return {k: (4 if v >= 4 or (k in lower and k not in flat) else 3)
                for k,v in cells.items()
                if v >= 4 or (k in lower and k not in flat) or (v == 3 and k in flat)}

    def alternative(self, memory, cells, pose, radius, step, remaining, old_goal):
        supported = self.supported_cells(cells)
        if not supported:
            return None
        # Temporarily union return visits from this floor for ranking only.
        from exit_memory import ExitMemory
        ranked = ExitMemory()
        ranked.visited = memory.visited | self.layer['visits']
        ranked.failures = memory.failures
        ranked.rays = memory.rays
        for item in ranked.options(supported, pose, radius, step)[:10]:
            if np.linalg.norm(item['goal'] - old_goal) < .7 or self.support(item['goal']) != 'flat':
                continue
            path = route(supported, pose, item['goal'], radius, limit=min(38,remaining))
            if not path or self.descent_ahead(pose,path):
                continue
            return dict(**item, started=step, path=path, used=0, denied=set(), stale=0,
                        last=None, origin=np.asarray(pose[:2],float), wait=0, level_branch=True)
        return None


class LevelBranches:
    def _observe_low_obstacles(self, obs):
        super()._observe_low_obstacles(obs)
        tag = (obs.episode_id, id(self.instance_store))
        if getattr(self, '_level_tag', None) != tag:
            self._level_tag = tag
            self._level_map = SupportMap()
            self._level_pending = {}
            self._level_observed = -1
            self._level_checked = -1
            self._level_probe_after = -1
        n = int(obs.step_count)
        if self._level_observed == n or self._low_pose is None:
            return
        self._level_observed = n
        self._level_map.observe(self._obstacle_depth, self._low_pose, self._obstacle_previous[1],
                                -self._obstacle_down, self._low_calibration)

    def _door_action(self, obs):
        n = int(obs.step_count)
        if (not self._level_enabled or self._level_checked == n or not self._door_idle()
                or self._last_motion_failed or self._door_track or getattr(self,'_va_job',None)
                or self._level_map.layer is None):
            return super()._door_action(obs)
        self._level_checked = n
        mem = self._xm
        job = mem.leg
        floor = id(self._level_map.layer)
        rem = obs.max_steps - n
        if (job and not job.get('level_branch') and n >= self._level_probe_after
                and self._level_map.descent_ahead(self._low_pose, job['path'])):
            self._level_probe_after = n + 3
            alternate = self._level_map.alternative(mem, self._low_map.cells, self._low_pose,
                                  self._obstacle_body_radius, n, rem, job['goal'])
            self._route_log(obs, 'level_branch_checked', same_floor_route=bool(alternate),
                            metres_to_old=round(float(np.linalg.norm(self._low_pose[:2]-job['goal'])),2))
            if alternate:
                # Store a geometry goal only. Actions and semantic tasks cannot survive a detour.
                self._level_pending[floor] = {k:job[k] for k in ('goal','source','mass','novel','utility','support')}
                mem.leg = alternate
                self._route_log(obs,'level_branch_selected',planned_steps=len(alternate['path']),
                                novel_m=alternate['novel'],saved_previous=True)
        if mem.leg and mem.leg.get('level_branch'):
            current = mem.leg
            if self._level_map.descent_ahead(self._low_pose,current['path']):
                adjusted = route(self._level_map.supported_cells(self._low_map.cells), self._low_pose,
                                 current['goal'], self._obstacle_body_radius, limit=min(rem,38))
                if not adjusted or self._level_map.descent_ahead(self._low_pose,adjusted):
                    mem.leg = None
                    mem.next_pick = n + 1
                    self._route_log(obs,'level_branch_closed',reason='floor_support_changed')
                else:
                    current.update(path=adjusted,last=None)
        result = super()._door_action(obs)
        pending = self._level_pending.get(floor)
        if (result is None and not mem.leg and not self._door_track and pending
                and not getattr(self,'_va_job',None) and self._door_idle() and n >= mem.next_pick
                and not mem.blocked(self._low_map.cells,pending['goal'],n) and rem > 2):
            # Existing exploration gets first choice. Restore a parked branch only through live free cells.
            path = route(self._low_map.cells,self._low_pose,pending['goal'],
                         self._obstacle_body_radius,limit=min(rem,38))
            if path:
                mem.leg = dict(**pending,started=n,path=path,used=0,stale=0,last=None,denied=set(),
                               origin=np.array(self._low_pose[:2]),wait=0)
                del self._level_pending[floor]
                self._route_log(obs,'level_branch_return_available',planned_steps=len(path))
        return result


def install(agent, *, active=True):
    if not isinstance(agent, LevelBranches):
        agent.__class__ = type('LevelBranchAgent', (LevelBranches,type(agent)), {})
    agent._level_enabled = active
