"""Survey newly reached areas and keep mapped, untried exits in the frontier queue."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys

import numpy as np
from confirmation_priority import frontier_priority, frontier_stage
from view_coverage import ViewCoverage, offsets


TURN_LEFT = 2
TURN = math.pi / 6
SCAN_TURNS = 12
SAMPLE_TURNS = (0, 3, 6, 9)
NEW_AREA_M = 3.5
EXIT_REASON = 'surveyed_passage'
APPROACH_REASON = 'surveyed_opening_approach'
SINGLE_OBSERVATION_YAW = {'TURN_LEFT': 30., 'TURN_RIGHT': -30.}


def requested_view_already_covered(action, reason, station, coverage):
    if station is None or not str(reason or '').lstrip().casefold().startswith('coverage_only:'):
        return False
    pos, yaw, pitch, hfov = station
    if action == 'SCAN':
        return coverage.next_turn(*station) is None
    if action in SINGLE_OBSERVATION_YAW:
        sectors = abs(offsets(yaw + SINGLE_OBSERVATION_YAW[action])) <= hfov * .40
        return bool(sectors.any() and coverage.covered(pos, pitch)[sectors].all())
    # A pitch change, movement, or navigation request needs its normal executor.
    return False


@dataclass
class Exit:
    key: int
    center: np.ndarray
    outward: np.ndarray
    width: float
    observed: int
    crossed: bool = False
    failures: int = 0
    retry_at: int = 0


@dataclass
class Survey:
    origin: np.ndarray
    yaw: float
    turns: int = 0
    last_turn: int | None = None


def _free(grid, xy):
    cell = tuple(grid.world_to_cell(xy))
    return grid.in_bounds(cell) and grid.traversable(cell) and (
        grid.free[cell[1], cell[0]] or grid.traversed[cell[1], cell[0]])


def _shoulder(grid, center, side, scale):
    for distance in np.arange(.26, 1.06, .10):
        x, y = grid.world_to_cell(center + side * (distance / scale))
        if grid.in_bounds((x, y)) and grid.raw_obstacle[y, x]:
            return distance
    return None


def find_passage(grid, origin, yaw, scale):
    """Resolve an RGB bearing to a mapped wall opening with free ground on both sides."""
    for offset in (0., -.12, .12):
        angle = yaw + offset
        outward = np.array([math.cos(angle), math.sin(angle)])
        side = np.array([-outward[1], outward[0]])
        samples = np.arange(.4, 4.6, max(.12, grid.res * scale))
        for distance in samples:
            center = origin + outward * (distance / scale)
            if not _free(grid, center):
                break
            if distance < .72:
                continue
            left = _shoulder(grid, center, side, scale)
            right = _shoulder(grid, center, -side, scale)
            if left is None or right is None or not .55 <= left + right <= 2.0:
                continue
            if all(_free(grid, center + outward * (d / scale)) for d in (.25, .48, .72)):
                return center, outward, left + right
    return None


def crossing(exit, before, now, scale):
    a, b = (before - exit.center) * scale, (now - exit.center) * scale
    u, v = float(a @ exit.outward), float(b @ exit.outward)
    if not u <= 0 < v or np.linalg.norm(a - b) > .5:
        return False
    intersection = a + (b - a) * (-u / (v - u))
    return np.linalg.norm(intersection) <= exit.width / 2


def plan_exit(grid, here, exit, scale, reach, remaining):
    endpoint = exit.center + exit.outward * ((reach + .52) / scale)
    # Plan through the observed opening, rather than toward the near side of a wall.
    crossing_samples = np.arange(0., reach + .52, min(.15, grid.res * scale))
    if not _free(grid, endpoint) or not all(
        _free(grid, exit.center + exit.outward * (distance / scale)) for distance in crossing_samples
    ):
        return None
    before = grid.astar(here, exit.center, snap_radius=1)
    after = grid.astar(exit.center, endpoint, snap_radius=0)
    if before is None or after is None or len(before) < 1 or len(after) < 2:
        return None
    if np.linalg.norm(np.asarray(before[-1]) - np.asarray(after[0])) * scale > grid.res * scale:
        return None
    path = [*grid.shortcut(list(before)), *grid.shortcut(list(after))[1:]]
    if len(path) < 2 or np.linalg.norm(np.asarray(path[-1]) - endpoint) * scale > grid.res * scale:
        return None
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() * scale)
    if math.ceil(length / .25) + 3 > remaining:
        return None
    return path, endpoint, length


def plan_opening_approach(grid, here, origin, yaw, scale, reach, remaining):
    """Reach a known observation point toward the opening without entering unknown space."""
    outward = np.array([math.cos(yaw), math.sin(yaw)])
    candidate = None
    for distance in np.arange(.3, 4.2, min(.16, grid.res * scale)):
        xy = origin + outward * (distance / scale)
        if not _free(grid, xy):
            break
        candidate = xy
    if candidate is None or np.linalg.norm(here-candidate)*scale < max(.7, reach+.1):
        return None
    path = grid.astar(here,candidate,snap_radius=1)
    if path is None or len(path)<2:
        return None
    path = grid.shortcut(path)
    length = float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()*scale)
    if math.ceil(length / .25) + 3 > remaining:
        return None
    return path, candidate, length


@dataclass
class RoomMemory:
    coverage: ViewCoverage = field(default_factory=ViewCoverage)
    view_step: int = -1
    station: tuple | None = None
    gain: list = field(default_factory=list)
    opening_views: list = field(default_factory=list)
    pending_openings: list = field(default_factory=list)
    scan_yaws: list = field(default_factory=list)
    visited: list = field(default_factory=list)
    rays: list = field(default_factory=list)
    exits: list = field(default_factory=list)
    active: Survey | None = None
    previous: np.ndarray | None = None
    previous_step: int = -1
    entry_pending: bool = False
    last_scan: int = -1000
    detector_failed: bool = False
    approach_tried: list = field(default_factory=list)

    def observe(self, point, step, moved, scale):
        if moved and self.previous_step == step - 1 and self.previous is not None:
            for exit in self.exits:
                if not exit.crossed and crossing(exit, self.previous, point, scale):
                    exit.crossed = True
                    self.entry_pending = True
        self.previous, self.previous_step = point, step

    def should_survey(self, point, step, scale):
        separation = min((np.linalg.norm(point - p) * scale for p in self.visited), default=math.inf)
        if self.entry_pending:
            return separation >= 1.45
        return step - self.last_scan >= 14 and separation >= NEW_AREA_M

    def resolve_rays(self, grid, scale):
        pending = []
        for origin, yaw, step in self.rays:
            passage = find_passage(grid, origin, yaw, scale)
            if passage is None:
                pending.append((origin, yaw, step))
                continue
            center, outward, width = passage
            if any(np.linalg.norm(e.center - center) * scale < .75 for e in self.exits):
                continue
            self.exits.append(Exit(len(self.exits), center, outward, width, step))
        self.rays = pending


class RoomExitSurvey:
    def _room_state(self, obs):
        if getattr(self, '_room_episode', None) != obs.episode_id:
            self._room_episode = obs.episode_id
            self._room = RoomMemory()
        return self._room

    def _door_bearings(self, rgb, yaw, hfov):
        if not hasattr(self, '_room_detector'):
            project = Path(__file__).resolve().parent.parent
            sys.path.insert(0, str(project / 'jepa_reid_v21/detector'))
            from proposal_worker import ProposalWorker
            self._room_detector = ProposalWorker(project / 'b_verification/env/bin/python', project,
                                                os.getenv('OPENING_DEVICE', 'cuda'), mode='base')
        h, w = rgb.shape[:2]
        boxes = self._room_detector.detect(np.ascontiguousarray(rgb[..., :3]), 'doorway. open door. corridor opening.')
        for box in sorted(boxes, key=lambda item: item['score'], reverse=True)[:4]:
            left, top, right, bottom = np.asarray(box['xyxy'], dtype=float) / [w, h, w, h]
            if .04 <= right - left <= .70 and .13 <= bottom - top and bottom >= .42:
                yield yaw - math.atan((left + right - 1) * math.tan(math.radians(hfov) / 2))

    def _feed_frame(self, obs):
        result = super()._feed_frame(obs)
        room = self._room_state(obs)
        step = int(obs.step_count)
        if room.view_step == step:
            return result
        room.view_step = step
        room.station = None
        room.gain = []
        position = getattr(self, '_obstacle_previous', None)
        depth = getattr(self, '_obstacle_depth', None)
        rgb = getattr(obs, 'rgb', None)
        if position is None or rgb is None or depth is None:
            return result
        depth = np.asarray(depth).squeeze()
        if depth.ndim != 2 or depth.shape != np.shape(rgb)[:2] or not depth.size:
            return result
        if not np.isfinite(depth[::8,::8]).any() or not (depth[::8,::8] > .1).any():
            return result
        yaw = 30. * self._obstacle_heading
        pitch = -self._obstacle_down
        hfov = self._room_camera_hfov
        room.station = (position, yaw, pitch, hfov)
        room.gain = room.coverage.record(*room.station, depth)
        if abs(pitch) <= 25 and not room.detector_failed:
            self._observe_openings(obs, room)
        return result

    def _observe_openings(self, obs, room):
        position, yaw, _, hfov = room.station
        # Classify sparse, complementary frames even before the SLAM scale is ready.
        redundant = any(np.linalg.norm(position-p) < .50 and abs((yaw-y+180)%360-180) < hfov*.48
                        for p,y in room.opening_views)
        if not redundant or len(room.gain) >= 3:
            try:
                bearings = list(self._door_bearings(np.asarray(obs.rgb), 0., hfov))
            except (OSError, RuntimeError, ValueError, TimeoutError, EOFError) as exc:
                room.detector_failed = True
                self._route_log(obs, 'room_survey_detector_unavailable', reason=type(exc).__name__)
                return
            room.opening_views.append((position.copy(), yaw))
            if bearings:
                room.pending_openings.append((position.copy(), yaw, bearings, int(obs.step_count)))
        if not room.pending_openings and not room.exits:
            return
        pose, scale = self._estimated_current_pose(), self._metric_scale_value()
        if pose is None or not scale:
            return
        point = np.asarray(pose[:2])
        room.observe(point, int(obs.step_count), getattr(obs,'previous_action',None)==1, scale)
        keep = []
        for origin, source_yaw, offsets, step in room.pending_openings:
            if np.linalg.norm(origin-position) > .12:
                keep.append((origin, source_yaw, offsets, step))
                continue
            base = pose[2] + math.radians(source_yaw-yaw)
            for offset in offsets:
                bearing = base + offset
                if not any(np.linalg.norm(point-p)*scale<.25 and
                           abs(math.remainder(bearing-y,math.tau)) < math.radians(12)
                           for p,y,_ in room.rays):
                    room.rays.append((point.copy(), bearing, step))
        room.pending_openings = keep

    def _survey_action(self, obs):
        room = self._room_state(obs)
        if room.station is None or self._scanning or self._adjusting or self.target_instance_id is not None:
            return None
        if any(j.get('status') == 'waiting' and self._can_relook(obs,j)
               for j in getattr(self,'_early_views',{}).values()):
            return None  # Let the source-bound appearance handler take this decision.
        if getattr(self,'_paused_branch',None):
            return None
        if self._last_motion_failed or self._explore_recovery_queue or self._explore_recovery_stage:
            room.active = None
            return None
        pos, yaw, pitch, hfov = room.station
        if abs(pitch)>25 or obs.max_steps-obs.step_count<=3:
            return None
        step = int(obs.step_count)
        if room.active is None:
            nearby_gap = (room.visited and step-room.last_scan >= 14
                          and min(np.linalg.norm(pos-p) for p in room.visited)>.30
                          and np.count_nonzero(~room.coverage.covered(pos,pitch)) >= 3)
            if not nearby_gap and not room.should_survey(pos, step, 1.):
                return None
            room.active = Survey(pos.copy(), yaw)
            room.entry_pending = False
        elif np.linalg.norm(pos-room.active.origin)>.30:
            room.active = None
            return None
        action = room.coverage.next_turn(*room.station)
        if action is None or room.active.turns >= SCAN_TURNS:
            self._route_log(obs,'coverage_survey_finished', turns=room.active.turns,
                            covered_sectors=int(room.coverage.covered(pos,pitch).sum()))
            room.visited.append(pos.copy())
            room.last_scan = step
            room.active = None
            self._last_frontier_step = -10**9
            return None
        room.active.turns += 1
        if self._explore_follower is not None and self._explore_follower.anchor_frame >= 0:
            self._explore_follower.dead_reckon(action)
        return action

    def _execute_decider_result(self, obs, result, event, images=None):
        room = self._room_state(obs)
        reason = getattr(result, 'reason', '')
        coverage_only = str(reason or '').lstrip().casefold().startswith('coverage_only:')
        if requested_view_already_covered(result.action, reason, room.station, room.coverage):
            self._route_log(obs, 'observation_reused_coverage', requested=result.action, purpose=reason)
            if result.action != 'SCAN' or getattr(room, 'reused_step', None) == obs.step_count:
                return self._autonomous_explore_action(obs)
            room.reused_step = obs.step_count
            self._scan_images = [self.vlm.encode_rgb(obs.rgb)]
            self._scanning = False
            return self._scan_complete_decision(obs)
        if result.action == 'SCAN':
            room.native_purpose_scan = not coverage_only
        return super()._execute_decider_result(obs,result,event,images)

    def _explore_action(self, obs):
        key = self._active_frontier_key
        if self._last_motion_failed and key and key[0] == EXIT_REASON:
            exit = self._room_state(obs).exits[key[1]]
            exit.failures += 1
            exit.retry_at = int(obs.step_count) + 12
            self._route_log(obs, 'room_exit_blocked', exit=exit.key, failures=exit.failures)
        action = self._survey_action(obs)
        return action if action is not None else super()._explore_action(obs)

    def _plan_exploration(self,obs,*args,**kwargs):
        result = super()._plan_exploration(obs,*args,**kwargs)
        self._sort_exploration_stages(obs)
        return result

    def _sort_exploration_stages(self,obs):
        rows = self._last_frontier_clusters
        room = self._room_state(obs)
        for row in rows:
            row['exploration_stage'] = frontier_stage(row,room.exits,row.get('scale'))
        rows.sort(key=frontier_priority)

    def _ensure_decision_map_snapshot(self, obs, force=False):
        super()._ensure_decision_map_snapshot(obs, force)
        rows = [row for row in self._last_frontier_clusters if row.get('reason') not in (EXIT_REASON, APPROACH_REASON)]
        self._last_frontier_clusters = rows
        memory = self._room_state(obs)
        grid, pose, scale = self._frontier_grid, self._frontier_pose, self._frontier_scale
        if grid is None or pose is None or not scale or not np.isclose(scale * grid.unit_per_m, 1., rtol=.01):
            return
        memory.resolve_rays(grid, scale)
        here = np.asarray(pose[:2])
        step = int(obs.step_count)
        for exit in memory.exits:
            if exit.crossed or step < exit.retry_at or exit.failures >= 2:
                continue
            if (here - exit.center) @ exit.outward > .18 / scale:
                continue
            plan = plan_exit(grid, here, exit, scale, self.reach_m, int(obs.max_steps) - step)
            if plan is None:
                continue
            path, world, length = plan
            rows.append(dict(world=world, path=path, scale=scale, path_cost_m=length,
                             reason=EXIT_REASON, novelty='unvisited_confirmed_exit',
                             branch_id=f'room_exit_{exit.key}', key=(EXIT_REASON, exit.key),
                             failure_count=exit.failures, survey_exit=exit.key, observed=exit.observed))
        for origin, yaw, observed in memory.rays:
            plan = plan_opening_approach(grid,here,origin,yaw,scale,self.reach_m,int(obs.max_steps)-step)
            if plan is None:
                continue
            path, world, length = plan
            if any(np.linalg.norm(world-p)*scale < .55 for p in memory.approach_tried):
                continue
            if any(r.get('reason') in (EXIT_REASON, APPROACH_REASON) and
                   np.linalg.norm(world-r['world'])*scale < .65 for r in rows):
                continue
            key = tuple(np.rint(world*scale/.45).astype(int).tolist())
            rows.append(dict(world=world,path=path,scale=scale,path_cost_m=length,
                             reason=APPROACH_REASON,novelty='unvisited_opening_view',
                             branch_id=f'opening_view_{key}',key=(APPROACH_REASON,key),observed=observed))
        self._sort_exploration_stages(obs)

    def _build_decider_input(self, obs, local_map=False):
        state, image = super()._build_decider_input(obs, local_map)
        room = self._room_state(obs)
        coverage = {}
        if room.station is not None:
            position,yaw,pitch,hfov = room.station
            seen = room.coverage.covered(position,pitch)
            coverage = dict(sectors_seen=int(seen.sum()), sectors_total=len(seen),
                            pitch_deg=round(pitch), current_new_sectors=len(room.gain),
                            unchecked_relative_bearings_deg=[
                                round((i*15-yaw+180)%360-180) for i in np.flatnonzero(~seen)])
        frame_ids = [r.get('frame_id') for r in state.get('relevant_frames', [])]
        candidates = [{'id':f'f{i}', 'reason':r.get('reason'),'stage':r.get('exploration_stage'),
                       'semantic_gain':int(r.get('semantic_gain') or 0),
                       'new_area_gain':int(r.get('geometry_gain') or 0)}
                      for i,r in enumerate(self._last_frontier_clusters)
                      if r.get('exploration_stage') in ('room','exit','exit_probe')]
        state['navigation']['exploration_memory'] = dict(
            current_view_coverage=coverage, source_frames_to_check=frame_ids,
            reachable_options=candidates[:12], pending_opening_bearings=len(room.pending_openings)+len(room.rays),
            reported_ids=[n.iid for n in self.instance_store.nodes if n.reported],
            guidance=('Use current views and mapped openings first. Inspect source-linked target clues, '
                      'using the task prior (plausible room or support) to prioritize visible evidence. '
                      'With no actionable clue, inspect useful reachable viewpoints inside the current room first. '
                      'When these are exhausted, cross a reachable queued exit or verify an uncertain opening. '
                      'For QUERY-ONLY camera actions, start the reason with coverage_only: if the sole goal is collecting '
                      'generic visual coverage. For missing map geometry, obstacle inspection, or checking a specific '
                      'candidate, state that purpose and the missing evidence instead. A prior or a reported nearby '
                      'object is not identity evidence.'))
        exits = [{'id': f'f{i}', 'observed_at_step': row['observed'],
                  'stage':'cross' if row['reason']==EXIT_REASON else 'approach_and_observe'}
                 for i,row in enumerate(self._last_frontier_clusters) if row.get('reason') in (EXIT_REASON,APPROACH_REASON)]
        if exits:
            state['surveyed_exit_queue'] = dict(options=exits, instruction=(
                'These GOTO_FRONTIER options either cross a mapped opening or approach it over known free space. '
                'After finishing local target checks, prefer an unvisited exit to revisiting a searched area.'))
        return state, image

    def _prioritize_exploration_frontier(self,obs,cluster,source):
        room = self._room_state(obs)
        stage = frontier_stage(cluster,room.exits,cluster.get('scale'))
        if stage in ('exit','exit_probe','recovery'):
            local = next((row for row in self._last_frontier_clusters
                          if frontier_stage(row,room.exits,row.get('scale')) == 'room'),None)
            if local is not None:
                self._route_log(obs,'exploration_exit_deferred_for_room',requested_stage=stage,
                                local_frontier=local.get('key'))
                return local,'current room before exit'
        return cluster,source

    def _activate_frontier(self, obs, cluster, source):
        accepted = super()._activate_frontier(obs, cluster, source)
        if accepted and cluster.get('reason') == EXIT_REASON:
            exit = self._room_state(obs).exits[cluster['survey_exit']]
            exit.retry_at = int(obs.step_count) + 8
            self._route_log(obs, 'room_exit_selected', exit=exit.key)
        if accepted and cluster.get('reason') == APPROACH_REASON:
            self._room_state(obs).approach_goal = (cluster['key'],np.asarray(cluster['world']).copy())
            self._route_log(obs, 'room_exit_approach_selected', observed=cluster['observed'])
        return accepted

    def _continue_exploration_branch(self, obs):
        if self._last_motion_failed or self._explore_recovery_queue or self._explore_recovery_stage:
            return None
        if getattr(self,'_paused_branch',None):
            action = self._explore_follow(obs)
            if action is not None or self._paused_branch is not None:
                return action
        self._ensure_decision_map_snapshot(obs, force=True)
        self._sort_exploration_stages(obs)
        choices = [r for r in self._last_frontier_clusters
                   if r['exploration_stage'] in ('room','exit','exit_probe')]
        for row in choices:
            if self._activate_frontier(obs,row,'resume exploration by room and exit priority'):
                return self._explore_follow(obs)
        return None

    def _explore_follow(self, obs):
        room = self._room_state(obs)
        goal = getattr(room, 'approach_goal', None)
        if goal is not None and self._active_frontier_key == goal[0]:
            pose, scale = self._estimated_current_pose(), self._metric_scale_value()
            if pose is not None and scale and np.linalg.norm(np.asarray(pose[:2])-goal[1])*scale <= self.reach_m:
                room.approach_tried.append(goal[1])
                room.approach_goal = None
                self._route_log(obs, 'room_exit_approach_reached')
        return super()._explore_follow(obs)


def coverage_scan(native):
    # Wrap only the native scanning primitive. Candidate/obstacle handlers keep priority.
    def handle(agent,obs):
        room = agent._room_state(obs)
        if getattr(room, 'native_purpose_scan', False):
            return native(agent,obs)
        if room.station is None:
            return native(agent,obs)
        pos,yaw,pitch,hfov = room.station
        if agent._scan_steps == 0:
            room.scan_yaws.clear()
        if len(agent._scan_images)<4 and all(abs((yaw-y+180)%360-180)>=min(65.,hfov*.55)
                                              for y in room.scan_yaws):
            agent._scan_images.append(agent.vlm.encode_rgb(obs.rgb))
            room.scan_yaws.append(yaw)
        action = room.coverage.next_turn(*room.station)
        agent._scan_steps += 1
        if action is not None and agent._scan_steps < SCAN_TURNS:
            return action
        agent._scanning = False
        # A full survey performed under the native SCAN also satisfies room-entry coverage.
        if abs(pitch)<=25 and action is None:
            room.visited.append(pos.copy())
            room.last_scan = int(obs.step_count)
            room.active = None
        agent._route_log(obs,'native_coverage_scan_finished',views=len(agent._scan_images),
                         covered_sectors=int(room.coverage.covered(pos,pitch).sum()))
        return agent._scan_complete_decision(obs)
    return handle


def install_room_survey(agent):
    agent.__class__ = type('RoomSurveyAgent', (RoomExitSurvey, type(agent)), {})
