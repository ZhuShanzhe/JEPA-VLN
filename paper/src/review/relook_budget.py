"""Coordinate motion for related observations without merging official instances."""

from dataclasses import dataclass, field
from hashlib import sha256
import math

import numpy as np


@dataclass
class Clue:
    views: list = field(default_factory=list)
    used: int = 0
    ceiling: int = 6
    refreshed: bool = False
    turns: list = field(default_factory=list)


class RelookBudget:
    def _budget_state(self, obs):
        if getattr(self, '_budget_episode', None) != obs.episode_id:
            self._budget_episode = obs.episode_id
            self._cue_views, self._cue_aliases, self._cue_groups = {}, {}, []
            self._relook_action_steps = []
            self._motion_charge = None
            self._selected_branch = self._paused_branch = None
            self._resume_step = -1
            self._last_budget_step = -1
            self._budget_yaw = self._budget_pitch = 0.

    def _track_cue_view(self, obs):
        self._budget_state(obs)
        step = int(obs.step_count)
        if step == self._last_budget_step:
            return
        self._last_budget_step = step
        action = getattr(obs, 'previous_action', None)
        self._budget_yaw += math.pi / 6 * ((action == 2) - (action == 3))
        self._budget_pitch += math.pi / 6 * ((action == 4) - (action == 5))
        gps = getattr(obs, 'gps', None)
        if gps is not None:
            position = np.asarray(gps, dtype=float).reshape(-1)
            if position.size in (2, 3) and np.isfinite(position).all():
                self._cue_views[step] = (position.copy(), self._budget_yaw, self._budget_pitch)

    def _cue_description(self, job):
        frame = job.get('frame', job.get('fid'))
        cid = job.get('cid')
        surface = getattr(self, '_surface', {}).get(cid, {})
        region = job.get('mask_id', job.get('mid', surface.get('mid', cid)))
        raw_hash = job.get('raw_hash') or job.get('digest') or surface.get('raw_hash')
        if not raw_hash and job.get('orig'):
            raw_hash = sha256(job['orig']).hexdigest()
        box = job.get('box')
        if region is None and box is not None:
            region = tuple(round(float(value),3) for value in box)
        xy = job.get('xy')
        mask = job.get('mask')
        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = box
            area = max(0., (x1-x0)*(y1-y0))
            x, y = (x0+x1)/2, (y0+y1)/2
        elif isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.any():
            yy, xx = np.nonzero(mask)
            x, y = (float(np.mean(xx))/mask.shape[1], float(np.mean(yy))/mask.shape[0])
            area = float(mask.mean())
        elif xy is not None:
            x, y = float(xy[0])/1000, float(xy[1])/1000
            area = 0.
        else:
            x = y = area = None
        capture = getattr(self, '_cue_frames', {}).get(frame, {})
        view = self._cue_views.get(capture.get('step', job.get('step')))
        if view is None or x is None:
            return (frame, region, raw_hash), None, area
        position, yaw, pitch = view
        tangent = math.tan(math.radians(getattr(self, '_room_camera_hfov', 120.))/2)
        return (frame, region, raw_hash), (position, yaw-math.atan((2*x-1)*tangent),
                                           pitch-math.atan((2*y-1)*tangent)), area

    def _clue_id(self, obs, job):
        key, view, area = self._cue_description(job)
        known = self._cue_aliases.get(key)
        if known is not None:
            node = self._linked_instance(job)
            if node is not None:
                self._cue_aliases['instance', node.iid, None] = known
            return known
        frame = key[0]
        capture = getattr(self, '_cue_frames', {}).get(frame, {})
        hint = capture.get('retained_return') or {}
        source = job.get('source_ref')
        index = next((n for (_,region,digest),n in self._cue_aliases.items()
                      if digest and digest == key[2] and region == key[1]),None)
        # A frame may contain multiple task instances. Follow only an explicitly
        # matched region, never the first clue in a historical source frame.
        retained = capture.get('retained_pre_turn') or {}
        if index is None and retained.get('source_match') is not None and retained['source_match'] == key[1]:
            index = self._cue_aliases.get(hint.get('source_region'))
        if index is None and source is not None:
            index = self._cue_aliases.get(self._cue_description(source)[0])
        node = self._linked_instance(job)
        if index is None and node is not None:
            index = self._cue_aliases.get(('instance', node.iid, None))
        if index is None:
            index = len(self._cue_groups)
            self._cue_groups.append(Clue())
        else:
            self._route_log(obs, 'relook_cue_merged', clue=index, source_frame=frame)
        group = self._cue_groups[index]
        with_area = [size for _, _, size in group.views if size is not None]
        if (not group.refreshed and group.used and area is not None and with_area
                and area >= max(.008, 1.6 * max(with_area))):
            group.ceiling += 3
            group.refreshed = True
            group.turns.clear()
            self._route_log(obs, 'relook_cue_improved', clue=index, source_frame=frame)
        group.views.append((frame, view, area))
        self._cue_aliases[key] = index
        if node is not None:
            self._cue_aliases['instance', node.iid, None] = index
        return index

    def _motion_protected(self, obs):
        return bool(self._last_motion_failed or self._nav_recovery_queue or self._explore_recovery_queue
                    or self._explore_recovery_stage or self._leg_ready() or self._probe_ready())

    def _linked_instance(self, job):
        store = self.instance_store
        frame = job.get('frame', job.get('fid'))
        region = job.get('mask_id', job.get('mid'))
        cid = job.get('cid') or getattr(self, '_cue_known', {}).get((frame,region))
        oid = store._candidate_to_observation.get(cid)
        if oid is None:
            oid = job.get('identity')
        node = store.instance_for_observation(oid) if type(oid) is int else None
        if node is not None:
            return node
        # Use a completed, source-bound identity review when registration is pending.
        if type(oid) is int:
            for row in getattr(self, '_dup_ledger', {}).get(oid,{}).get('neighbors',[]):
                iid = row['instance_id']
                review = self._sol_pair_review(oid,iid) or {}
                if (review.get('relation')=='same' and review.get('new_part_bound')
                        and review.get('old_evidence') == review.get('new_evidence') == 'object'):
                    return store.get(iid)
        # A synthetic relook handle can refer to the same bound SAM mask as an
        # already committed native candidate. Bind frame, mask and RGB digest.
        digest = job.get('raw_hash') or job.get('digest')
        if digest and region is not None and frame is not None:
            for cid, surface in getattr(self,'_surface',{}).items():
                if (surface.get('fid'),surface.get('mid'),surface.get('raw_hash')) == (frame,region,digest):
                    oid = store._candidate_to_observation.get(cid)
                    if oid is not None:
                        return store.instance_for_observation(oid)
        return None

    def _can_relook(self, obs, job, *, continuing=False):
        self._budget_state(obs)
        node = self._linked_instance(job)
        if node is not None and node.reported and node.report_claim_id is not None:
            if job.get('skipped_report_claim') != node.report_claim_id:
                job['skipped_report_claim'] = node.report_claim_id
                self._route_log(obs, 'relook_skipped_reported_instance', instance=node.iid,
                                claim=node.report_claim_id, frame=job.get('frame',job.get('fid')))
            return False
        if not continuing and self._motion_protected(obs):
            return False
        index = self._clue_id(obs, job)
        group = self._cue_groups[index]
        recent = len(self._relook_action_steps) - np.searchsorted(self._relook_action_steps, int(obs.step_count)-23)
        if group.used >= group.ceiling or recent >= 10:
            return False
        if (not continuing and job.get('reason') in ('occluded', 'unclear') and
                job.get('identity') is None and
                not (job.get('cue') and (job.get('mask') is not None or job.get('box') is not None))):
            return False
        self._motion_charge = index
        return True

    def _relook_motion(self, obs, job, action):
        if action not in (1,2,3,4,5) or not self._can_relook(obs, job, continuing=True):
            return False
        group = self._cue_groups[self._motion_charge]
        opposite={2:3,3:2,4:5,5:4}.get(action)
        if opposite is not None and group.turns[-3:]==[opposite, action, opposite]:
            group.used = group.ceiling
            self._motion_charge = None
            self._route_log(obs, 'relook_yielded_oscillation', clue=self._clue_id(obs, job))
            return False
        self._motion_next = int(action)
        owner = (getattr(self,'_returning',None) or getattr(self,'_acquire_lease',None)
                 or getattr(self,'_early_return',None) or {})
        key = owner.get('saved',{}).get('_active_frontier_key',self._active_frontier_key)
        self._pause_branch(obs,key)
        return True

    def _feed_frame(self, obs):
        self._track_cue_view(obs)
        return super()._feed_frame(obs)

    def act(self, obs):
        self._budget_state(obs)
        self._motion_charge = self._motion_next = None
        return super().act(obs)

    def _record_and_update(self, obs, action):
        if self._motion_charge is not None and action == self._motion_next:
            group = self._cue_groups[self._motion_charge]
            group.used += 1
            self._relook_action_steps.append(int(obs.step_count))
            group.turns = (group.turns + [int(action)])[-3:] if action != 1 else []
            self._route_log(obs, 'relook_budget_action', clue=self._motion_charge, action=int(action),
                            used=group.used, budget=group.ceiling)
        return super()._record_and_update(obs, action)

    def _activate_frontier(self, obs, cluster, source):
        if hasattr(self,'_prioritize_exploration_frontier'):
            cluster,source = self._prioritize_exploration_frontier(obs,cluster,source)
        accepted = super()._activate_frontier(obs, cluster, source)
        if accepted:
            self._selected_branch = (cluster.get('key'),cluster.get('branch_id'))
            self._selected_endpoint = np.asarray(cluster['world']).copy()
            self._selected_scale = cluster['scale']
            self._selected_revision = (self._frontier_server_revision or {}).get('num_loop_closures')
            if self._paused_branch and self._paused_branch != self._selected_branch:
                self._route_log(obs,'paused_branch_superseded',source=source)
                self._paused_branch = None
        return accepted

    def _pause_branch(self, obs, key):
        if key is not None and self._selected_branch and self._selected_branch[0]==key and not self._paused_branch:
            self._paused_branch = self._selected_branch
            self._route_log(obs,'exploration_paused_for_review',frontier=str(key))

    def _review_active(self,obs):
        owners = ('_returning','_early_return','_acquire_lease')
        return (any(getattr(self,k,None) for k in owners) or
                any(j.get('status')=='waiting' and j.get('turns')
                    and int(obs.step_count)-j['step']<4 for j in getattr(self,'_early_views',{}).values()))

    def _explore_action(self,obs):
        if (self._paused_branch and self.mode=='explore' and self.target_point is None
                and not self._review_active(obs) and not self._motion_protected(obs)):
            action = self._explore_follow(obs)
            if action is not None:
                return action
        return super()._explore_action(obs)

    def _explore_follow(self, obs):
        paused = self._paused_branch
        busy = self._review_active(obs)
        if paused and not busy and self.mode=='explore' and self.target_point is None:
            if self._motion_protected(obs) or self._resume_step == int(obs.step_count):
                return None
            self._resume_step = int(obs.step_count)
            self._explore_follower = None
            self._active_branch_key = self._active_frontier_key = None
            self._ensure_decision_map_snapshot(obs,force=True)
            if (self._frontier_grid is None or self._frontier_pose is None or not self._frontier_scale
                    or self._last_frontier_step != int(obs.step_count)):
                self._route_log(obs,'paused_branch_waiting_for_map',frontier=str(paused[0]))
                return None
            row = next((r for r in self._last_frontier_clusters if
                        (r.get('key'),r.get('branch_id')) == paused),None)
            # Selecting a frontier puts it on the native cooldown list. It may
            # still be reachable. Replan to its endpoint only in the same map frame.
            revision = (self._frontier_server_revision or {}).get('num_loop_closures')
            if (row is None and self._selected_revision is not None and self._selected_revision==revision
                    and np.isclose(self._selected_scale,self._frontier_scale,rtol=.01)):
                grid, end = self._frontier_grid, self._selected_endpoint
                cell = tuple(grid.world_to_cell(end))
                here = np.asarray(self._frontier_pose[:2])
                if (np.linalg.norm(here-end)*self._frontier_scale>self.reach_m and grid.in_bounds(cell)
                        and grid.traversable(cell) and (grid.free[cell[1],cell[0]] or grid.traversed[cell[1],cell[0]])):
                    path = grid.astar(here,end,snap_radius=0)
                    if path is not None and len(path)>1:
                        row = dict(key=paused[0],branch_id=paused[1],world=end,scale=self._frontier_scale,
                                   path=grid.shortcut(path),reason='resume_known_endpoint')
            self._paused_branch = None
            if row is None or not self._activate_frontier(obs,row,'resume after target review'):
                self._route_log(obs,'paused_branch_no_current_path',frontier=str(paused[0]))
                self._last_explore_plan = -10**9
                return None
            if self._selected_branch == paused:
                self._route_log(obs,'exploration_branch_resumed',frontier=str(paused[0]))
            else:
                self._route_log(obs,'exploration_branch_deferred_for_room',frontier=str(paused[0]))
        return super()._explore_follow(obs)

    def _schedule_revisit(self, frame, *args, **kwargs):
        obs = self._last_observation
        if obs is not None and self._motion_protected(obs):
            return dict(navigating=False, error='exploration_leg_in_progress')
        key = self._active_frontier_key
        result = super()._schedule_revisit(frame, *args, **kwargs)
        if obs is not None and result.get('navigating'):
            self._pause_branch(obs,key)
        return result


def install_relook_budget(agent):
    agent.__class__ = type('BudgetedRelookAgent', (RelookBudget, type(agent)), {})
