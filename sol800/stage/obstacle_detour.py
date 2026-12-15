"""Check the observed footprint before forward translation and rank detours with JEPA."""

from __future__ import annotations

from collections import deque
import io
import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
STEP = .25
TURN = math.pi/6
CELL = .125
RADIUS = 64
PROBE_BUDGET = 7


def clearance_patch(depth, camera_height, down_pitch, hfov, body_radius, body_height):
    """Use aligned planar RGB-D depth, returning 0=unknown, 1=free, 2=blocked."""
    cells = np.zeros((2*RADIUS+1,)*2,np.uint8)
    depth = np.asarray(depth).squeeze()
    if depth.ndim != 2:
        return cells
    h,w = depth.shape
    step = max(1,min(h,w)//210)
    v,u = np.mgrid[0:h:step,0:w:step]
    z = depth[v,u].astype(float)
    focal = w/(2*math.tan(math.radians(hfov)/2))
    camera_y = (v+.5-h/2)*z/focal
    right = (u+.5-w/2)*z/focal
    ground_z = z*math.cos(down_pitch)-camera_y*math.sin(down_pitch)
    height = camera_height-z*math.sin(down_pitch)-camera_y*math.cos(down_pitch)
    good = np.isfinite(z) & (z>.045) & (z<9.95) & (ground_z>.025)
    ray = np.arctan2(right[good],ground_z[good])
    distance = np.hypot(right[good],ground_z[good])
    height = height[good]
    bins = np.clip(np.rint(np.degrees(ray))+90,0,180).astype(int)
    low = (height > .055) & (height < body_height+.035)
    visible = (height > -.16) & (height < body_height+.15)
    wall = np.full(181,np.inf)
    horizon = np.zeros(181)
    np.minimum.at(wall,bins[low],distance[low])
    np.maximum.at(horizon,bins[visible],distance[visible])
    coords = np.arange(-RADIUS,RADIUS+1)*CELL
    x,y = np.meshgrid(coords,coords)
    angles = np.clip(np.rint(np.degrees(np.arctan2(x,y)))+90,0,180).astype(int)
    distance = np.hypot(x,y)
    cells[(y>0) & (distance+.04 < np.minimum(wall,horizon)[angles])] = 1
    # Rasterize the measured body-height points. A few valid pixels from a narrow
    # obstacle are enough to block a step, even if its distant background is clear.
    ox = np.rint(right[good][low]/CELL).astype(int)+RADIUS
    oy = np.rint(ground_z[good][low]/CELL).astype(int)+RADIUS
    inside = (ox>=0)&(oy>=0)&(ox<cells.shape[1])&(oy<cells.shape[0])
    occupied = np.zeros_like(cells,dtype=bool)
    occupied[oy[inside],ox[inside]]=True
    import cv2
    extent = math.ceil((body_radius+.035)/CELL)
    radius = (body_radius+.035)/CELL
    idx = np.arange(-extent,extent+1)
    kernel = (idx[None,:]**2+idx[:,None]**2 <= radius**2).astype(np.uint8)
    cells[cv2.dilate(occupied.astype(np.uint8),kernel).astype(bool)]=2
    return cells


def swept_state(cells, turns=0):
    distances=np.array([.125,.25,.375])
    yaw=turns*TURN
    x=np.rint(-np.sin(yaw)*distances/CELL).astype(int)+RADIUS
    z=np.rint(np.cos(yaw)*distances/CELL).astype(int)+RADIUS
    region=cells[z,x]
    if (region==2).any():return 'blocked'
    if (region[:2]==1).all():return 'clear'
    return 'unknown'


class DetourWorker:
    def __init__(self):
        self.proc=subprocess.Popen([str(ROOT/'mapping_runtime/env/bin/python'),'-B',str(Path(__file__)),'worker'],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
        import atexit
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)

    def rank(self,rgb,cells,ids):
        packed=io.BytesIO()
        np.savez(packed,rgb=np.ascontiguousarray(rgb[...,:3]),cells=cells,ids=np.asarray(ids,dtype=int))
        packet=packed.getvalue()
        self.proc.stdin.write(struct.pack('>I',len(packet))+packet)
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout],[],[],65)[0]:
            self.close()
            raise TimeoutError('JEPA detour worker did not answer')
        line=self.proc.stdout.readline()
        if not line:
            raise EOFError('JEPA detour worker exited')
        return json.loads(line)


def run_worker():
    stream=sys.stdout
    sys.stdout=sys.stderr
    sys.path[:0]=[str(ROOT/name) for name in ('detour_transfer_20261130','pose_horizon_20261128')]
    from inputs import proposal_inputs
    from routes import choices
    from detour_ranker import DetourRanker
    from long_data import FrozenImageEncoder
    from prior_cues_score import visual_input
    import torch
    torch.set_num_threads(2)
    ranker=DetourRanker()
    encoder=FrozenImageEncoder()
    source=sys.stdin.buffer
    while True:
        size=source.read(4)
        if not size:return
        length,=struct.unpack('>I',size)
        packet=source.read(length)
        with np.load(io.BytesIO(packet),allow_pickle=False) as data:
            vec=encoder.encode([visual_input(data['rgb'])])[0]
            current,features,_=proposal_inputs(vec,data['cells'])
            result=[(int(i),float(s)) for i,s in zip(data['ids'],ranker.score(current,features[data['ids']],mode='explore'))]
        print(json.dumps(result,allow_nan=False),file=stream,flush=True)


class ObstacleDetour:
    def _reset_detour_site(self,pos):
        self._veto_origin=None if pos is None else pos.copy()
        self._veto_yaws={}
        self._veto_chain=[]
        self._veto_owner=None
        self._veto_frontier=None
        self._veto_last=-100
        self._veto_escape=False

    def _vetoed_offset(self,k):
        # The newly observed forward ray is authoritative. A side ray from
        # the same footprint must not override a failed head-on check.
        h=(self._obstacle_heading+k)%12
        if not k or h not in self._veto_yaws:return False
        if self._veto_yaws[h]=='blocked' and self._low_pose is not None:
            x,z,yaw=self._low_pose
            if self._low_map.sweep(x,z,yaw+k*TURN)['state']=='clear':
                del self._veto_yaws[h]
                return False
        return True

    def _veto_observe(self,obs,state):
        h=self._obstacle_heading
        owner=(self.mode,self.target_instance_id)
        step=int(obs.step_count)
        if state=='blocked':
            floor=self._low_map.sweep(*self._low_pose)['state'] if self._low_pose is not None else None
            self._veto_yaws[h]=floor
        if owner!=self._veto_owner or step-self._veto_last>7:
            self._veto_chain=[]
            self._veto_frontier=self._active_frontier_key
            self._veto_escape=False
        self._veto_owner=owner
        if step!=self._veto_last:self._veto_chain=(self._veto_chain+[h])[-4:]
        self._veto_last=step
        recent=self._veto_chain
        alternating=len(recent)>=3 and recent[-1]==recent[-3]!=recent[-2]
        repeated=len(recent)>=2 and len(self._veto_yaws)>=2 and state=='blocked'
        # A single uncertain depth sample still gets the original probe.
        return alternating or repeated or len(recent)>=4

    def _veto_release(self,obs,cells,remaining):
        self._detour_prefix.clear()
        self._probe_recheck_pending=False
        self._blocked_owner_handoff=(self.mode,self.target_instance_id)
        self._blocked_owner_handoff_pending=True
        free=(self.mode=='explore' and self.target_instance_id is None and self.target_point is None
              and not (self._scanning or self._adjusting or getattr(self,'_active_review',None)
                       or getattr(self,'_returning',False) or getattr(self,'_approach',None)))
        last=getattr(obs,'previous_action',None)
        coast=last if last in (2,3) else 2
        first=not self._veto_escape
        self._veto_escape=True
        self._route_log(obs,'obstacle_handoff',probe_actions=self._probe_steps,
                        reason='stalled_detour',denied=sorted(self._veto_yaws),attempts=list(self._veto_chain))
        # Leave report, review and instance owners intact. Their own planner
        # gets the failure signal, never a replacement exploration goal.
        if not free:return coast
        if first:
            key=self._veto_frontier
            if key is not None:
                self._frontier_failures[key]=self._frontier_failures.get(key,0)+1
                leg=getattr(self,'_p_leg',None)
                if leg and not leg.get('invalid') and leg.get('key')==key:
                    self._p_drop(obs,'stalled_detour')
            self._explore_follower=self._active_frontier_key=self._active_branch_key=None
            self._last_explore_plan=-10**9
        mem=getattr(self,'_xm',None)
        if self._low_pose is None or mem is None or remaining<2:return coast
        now=int(obs.step_count)
        # Ask the existing frontier planner for a path over observed floor.
        # Take at most its first translation. Recheck when facing the new ray.
        deny={0}
        rays=[]
        x,z,yaw=self._low_pose
        for k in range(1,12):
            off=k if k<=6 else k-12
            if self._vetoed_offset(off) or self._can_move_heading(obs,cells,off)=='blocked':
                deny.add(k)
                continue
            if abs(off)>=remaining:continue
            if self._low_map.sweep(x,z,yaw+off*TURN)['state']!='clear':continue
            act=2 if off>0 else 3
            rays.append((abs(off)+int(act!=coast),act!=coast,abs(off),act))
        if mem.leg:
            mem.leg['path']=()
            mem.leg['last']=None
            mem.leg['denied'].update((int(round(yaw/TURN))+k)%12 for k in deny)
        mem.next_pick=now
        if first and not getattr(self,'_inbox',None) and not getattr(self,'_door_track',None):
            from exit_memory import route
            job=mem.choose(self._low_map.cells,self._low_pose,self._obstacle_body_radius,now,
                           remaining,edges=getattr(self,'_er_edges',()))
            if job:
                plan=route(self._low_map.cells,self._low_pose,job['goal'],self._obstacle_body_radius,
                           limit=min(38,remaining),deny=deny)
                if 1 in plan:
                    leg=tuple(plan[:plan.index(1)+1])
                    self._route_log(obs,'obstacle_map_redirect',source='frontier',actions=list(leg))
                    return self._set_detour(leg,probe=False)
        # With no usable exit, probe a different mapped ray, never command
        # a blind forward or spend a second unbounded detour budget.
        if rays and self._probe_steps<PROBE_BUDGET:
            _,_,count,act=min(rays)
            if count<=PROBE_BUDGET-self._probe_steps:
                return self._probe(obs,(act,)*count,'mapped_alternative')
        return coast

    def _motion_state(self,obs):
        if getattr(self,'_obstacle_episode',None)!=obs.episode_id:
            self._obstacle_episode=obs.episode_id
            self._obstacle_previous=None
            self._reset_detour_site(None)
            self._obstacle_heading=0
            self._obstacle_pitch=0
            self._blocked_headings={}
            self._probe_headings=set()
            self._probe_steps=0
            self._probe_recheck_pending=False
            self._blocked_owner_handoff=None
            self._blocked_owner_handoff_pending=False
            self._detour_prefix=deque()
            self._detour_owner=None
            self._detour_rank_disabled=False
            self._low_floor=None
            self._low_map=self._low_map_factory()
        action=getattr(obs,'previous_action',None)
        self._obstacle_heading=(self._obstacle_heading+int(action==2)-int(action==3))%12
        self._obstacle_pitch+=int(action==5)-int(action==4)
        gps=getattr(obs,'gps',None)
        pos=np.asarray(gps,dtype=float).reshape(-1) if gps is not None else None
        if pos is not None and not np.isfinite(pos).all():pos=None
        site=getattr(self,'_veto_origin',None)
        if (not hasattr(self,'_veto_yaws') or (pos is not None and
                (site is None or site.shape!=pos.shape or np.linalg.norm(pos-site)>.14))):
            self._reset_detour_site(pos)
        old=self._obstacle_previous
        self._obstacle_previous=pos
        if action==1 and old is not None and pos is not None and old.shape==pos.shape:
            displacement=float(np.linalg.norm(pos-old))
            if displacement<STEP-.02:
                self._blocked_headings[self._obstacle_heading]=old
                self._detour_prefix.clear()
                self._route_log(obs,'movement_short_step',meters=round(displacement,3),heading=self._obstacle_heading)
            else:
                self._probe_headings.clear()
                self._probe_steps=0
                self._blocked_owner_handoff=None
                self._blocked_owner_handoff_pending=False

    def _observe_low_obstacles(self,obs):
        depth=getattr(obs,'depth',None)
        self._obstacle_depth=None if depth is None else np.asarray(depth,dtype=np.float32)*self._obstacle_depth_factor
        self._obstacle_down=self._obstacle_mount_down+30*self._obstacle_pitch
        self._low_pose=None
        position=self._obstacle_previous
        compass=getattr(obs,'compass',None)
        if self._obstacle_depth is None or position is None or len(position)<3 or compass is None:
            return
        compass=np.asarray(compass,dtype=float).reshape(-1)
        if len(compass)!=1 or not np.isfinite(compass[0]) or abs(self._obstacle_down)>90:
            return
        if self._low_floor is None or abs(float(position[1])-self._low_floor)>.20:
            self._low_floor=float(position[1])
            self._low_map=self._low_map_factory()
        self._low_pose=(float(position[0]),-float(position[2]),float(compass[0]))
        self._low_map.observe(self._obstacle_depth,self._low_pose,pitch_deg=-self._obstacle_down,
                              step=int(obs.step_count),calibration=self._low_calibration)

    def _can_move_heading(self,obs,cells,turns):
        heading=(self._obstacle_heading+turns)%12
        previous=self._blocked_headings.get(heading)
        here=self._obstacle_previous
        if previous is not None and here is not None and np.linalg.norm(previous-here)<.28:
            return 'blocked'
        if self._low_pose is not None:
            x,z,yaw=self._low_pose
            if self._low_map.sweep(x,z,yaw+turns*TURN)['state']=='blocked':
                return 'blocked'
        return swept_state(cells,turns)

    def _set_detour(self,plan,*,probe):
        self._detour_prefix=deque(plan)
        self._detour_owner=(self.mode,self.target_instance_id)
        self._probe_recheck_pending=probe
        return self._detour_prefix.popleft()

    def _probe(self,obs,plan,reason):
        self._probe_steps+=len(plan)
        self._route_log(obs,'obstacle_probe',reason=reason,actions=list(plan),used=self._probe_steps)
        return self._set_detour(plan,probe=True)

    def _downward_probe_available(self):
        if self._low_pose is None or self._obstacle_down>=30:
            return False
        key=self._low_map.sweep(*self._low_pose)['key']
        if self._low_map.attempted(key):
            return False
        self._low_map.mark_attempt(key)
        return True

    def _direction_probe_key(self,turns):
        if self._low_pose is None:
            return None
        x,z,yaw=self._low_pose
        return ('direction',*self._low_map.sweep(x,z,yaw+turns*TURN)['key'])

    def _unseen_heading(self,turns):
        heading=(self._obstacle_heading+turns)%12
        key=self._direction_probe_key(turns)
        return heading not in self._probe_headings and (key is None or not self._low_map.attempted(key))

    def _rank_detour(self,obs,cells,forward_state):
        remaining=int(obs.max_steps)-int(obs.step_count)
        probe_left=min(PROBE_BUDGET-self._probe_steps,remaining-1)
        self._probe_headings.add(self._obstacle_heading)
        current_key=self._direction_probe_key(0)
        if current_key is not None:
            self._low_map.mark_attempt(current_key)
        if self._veto_observe(obs,forward_state):
            return self._veto_release(obs,cells,remaining)
        route_library=str(ROOT/'detour_transfer_20261130')
        if route_library not in sys.path:
            sys.path.insert(0,route_library)
        from routes import choices
        options=choices()
        candidates=[]
        for i,(_name,plan) in enumerate(options):
            turns=next((j for j,a in enumerate(plan) if a==1),len(plan))
            heading=turns*(1 if plan[0]==2 else -1) if turns else 0
            if self._vetoed_offset(heading):continue
            state=self._can_move_heading(obs,cells,heading)
            unseen=self._unseen_heading(heading)
            if turns+1<=remaining and (state=='clear' or (state=='unknown' and unseen and 0<turns<=probe_left)):
                candidates.append((i,turns,state))
        clear=[x for x in candidates if x[2]=='clear']
        turns=[x for x in candidates if x[1]>0]
        pool=clear or turns
        if not clear and forward_state=='unknown' and probe_left>0 and self._downward_probe_available():
            return self._probe(obs,(5,),'floor_not_visible')
        if pool and not self._detour_rank_disabled:
            try:
                if not hasattr(self,'_detour_worker'):
                    self._detour_worker=DetourWorker()
                scores=self._detour_worker.rank(np.asarray(obs.rgb),cells,[x[0] for x in pool])
                valid={i for i,_,_ in pool}
                if not scores or any(i not in valid or not math.isfinite(s) for i,s in scores):
                    raise ValueError('Invalid JEPA rankings')
                pose=self._estimated_current_pose() if self._metric_scale_value() is not None else None
                goal=None
                if pose is not None and self.target_point is not None:
                    goal=self._aligned_point(self.target_point)[:2]
                elif pose is not None and self._active_frontier_key is not None:
                    goal=next((x['world'] for x in self._last_frontier_clusters
                               if x.get('key')==self._active_frontier_key),None)
                if goal is None:
                    selected=max(scores,key=lambda x:x[1])[0]
                else:
                    direction=math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]
                    def priority(row):
                        index,score=row
                        plan=options[index][1]
                        steering=plan[:plan.index(1)]
                        hue=(steering.count(2)-steering.count(3))*TURN
                        return score+.06*math.cos(hue-direction)
                    selected=max(scores,key=priority)[0]
                _,count,state=next(row for row in pool if row[0]==selected)
                label,plan=options[selected]
                # Only the first leg commits. Recheck live depth before every forward.
                stop=next((j for j,act in enumerate(plan[count:],count) if act!=1),len(plan))
                prefix=plan[:min(remaining,stop,count+3)] if state=='clear' else plan[:count]
                self._route_log(obs,'obstacle_jepa_route',family=label,admitted=len(pool),prefix=list(prefix),initial_clearance=state)
                if state=='unknown':
                    return self._probe(obs,prefix,'jepa_candidate_not_visible')
                return self._set_detour(prefix,probe=False)
            except (OSError,ValueError,RuntimeError,TimeoutError,EOFError):
                self._detour_rank_disabled=True
                self._route_log(obs,'obstacle_jepa_unavailable')
        if probe_left>0:
            if self._downward_probe_available():
                return self._probe(obs,(5,),'no_certified_direction')
            for offset in range(1,min(probe_left,6)+1):
                for turn,sign in ((2,1),(3,-1)):
                    if not self._vetoed_offset(sign*offset) and self._unseen_heading(sign*offset) and self._can_move_heading(obs,cells,sign*offset)!='blocked':
                        return self._probe(obs,(turn,)*offset,'unseen_direction')
        self._probe_recheck_pending=False
        owner=(self.mode,self.target_instance_id)
        if self._blocked_owner_handoff!=owner:
            self._blocked_owner_handoff=owner
            self._blocked_owner_handoff_pending=True
            if self._active_frontier_key is not None:
                failures=self._frontier_failures
                failures[self._active_frontier_key]=failures.get(self._active_frontier_key,0)+1
            self._route_log(obs,'obstacle_handoff',probe_actions=self._probe_steps)
        return 2

    def act(self,obs):
        self._motion_state(obs)
        self._observe_low_obstacles(obs)
        self._guarded_action=None
        return_action=super().act(obs)
        if self._guarded_action is None:return return_action
        # The path follower saw the old command in act(). On substitution, keep
        # any registered target and rebuild its path from the next live pose.
        if self.follower is not None and self.follower.anchor_frame>=0:
            self.follower.undo_dead_reckon(int(return_action))
            self.follower.dead_reckon(int(self._guarded_action))
        if self.target_point is not None:
            # Preserve the finite checked leg before recalculating the route to the
            # original instance. Replanning after the first turn can undo it.
            self._metric_replan_required=not (self._detour_prefix or self._probe_ready())
        self._explore_follower=None
        self._active_frontier_key=None
        self._active_branch_key=None
        self._last_explore_plan=-10**9
        if self._paper_steps and self._paper_steps[-1].get('step')==obs.step_count:
            self._paper_steps[-1]['action']=int(self._guarded_action)
        return self._guarded_action

    def _explore_action(self,obs):
        if self._leg_ready() and self.mode=='explore':
            return self._detour_prefix[0]
        if self.mode=='explore' and self._probe_ready():
            return 1  # Forward proposal is passed through the live check before execution.
        if self.mode=='explore' and self._blocked_owner_handoff_pending:
            self._blocked_owner_handoff_pending=False
            self._last_explore_plan=-10**9
        return super()._explore_action(obs)

    def _nav_action(self,obs):
        if self._leg_ready() and self.mode=='nav':
            return self._detour_prefix[0],False,False
        if self.mode=='nav' and self._probe_ready():
            return 1,False,False
        if self._blocked_owner_handoff_pending and self._blocked_owner_handoff==(self.mode,self.target_instance_id):
            self._blocked_owner_handoff_pending=False
            return None,False,True
        return super()._nav_action(obs)

    def _leg_ready(self):
        return (bool(self._detour_prefix) and not self._last_motion_failed and not self._adjusting
                and not self._scanning and self._detour_owner==(self.mode,self.target_instance_id)
                and self._review_motion_available())

    def _probe_ready(self):
        return (self._probe_recheck_pending and not self._last_motion_failed and not self._adjusting
                and not self._scanning and self._detour_owner==(self.mode,self.target_instance_id)
                and self._review_motion_available())

    def _record_and_update(self,obs,action):
        queue_ok=self._leg_ready() and action in (1,2,3,4,5)
        probe_recheck=self._probe_ready() and not self._detour_prefix and action in (1,2,3,4,5)
        if action not in (1,2,3,4,5) or self._detour_owner!=(self.mode,self.target_instance_id):
            self._probe_recheck_pending=False
        if not queue_ok:
            self._detour_prefix.clear()
        if action!=1 and not (queue_ok and self._detour_prefix) and not probe_recheck:
            return super()._record_and_update(obs,action)
        cells=clearance_patch(self._obstacle_depth,self._obstacle_camera_height,math.radians(self._obstacle_down),
                              self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
        desired=self._detour_prefix.popleft() if queue_ok and self._detour_prefix else (1 if probe_recheck else int(action))
        if desired==1:
            state=self._can_move_heading(obs,cells,0)
            if state!='clear':
                self._detour_prefix.clear()
                desired=self._rank_detour(obs,cells,state)
                self._route_log(obs,'obstacle_forward_prevented',state=state,replacement=desired)
            else:
                self._probe_recheck_pending=False
                self._veto_yaws.pop(self._obstacle_heading,None)
        if desired!=action:
            self._guarded_action=int(desired)
        if ((queue_ok or probe_recheck) and not self._detour_prefix and not self._probe_ready()
                and self.target_point is not None):
            self._metric_replan_required=True
        return super()._record_and_update(obs,int(desired))


def install_obstacle_detour(agent, sensor, physics):
    here=Path(__file__).resolve().parent
    memory_root=here if (here/'low_memory.py').is_file() else ROOT/'low_memory_20261129'
    if str(memory_root) not in sys.path:
        sys.path.insert(0,str(memory_root))
    from low_memory import LowMap
    agent._obstacle_camera_height=float(sensor.position[1])
    agent._obstacle_mount_down=-math.degrees(float(sensor.orientation[0]))
    agent._obstacle_depth_factor=float(sensor.max_depth) if sensor.normalize_depth else 1.
    agent._obstacle_body_height=float(physics.height)
    agent._obstacle_body_radius=float(physics.radius)
    agent._low_map_factory=LowMap
    agent._low_calibration=(agent._obstacle_camera_height,float(sensor.hfov),float(sensor.max_depth))
    agent.__class__=type('ObstacleDetourAgent',(ObstacleDetour,type(agent)),{})


def guard_native_target(native_action):
    """Check the original path follower after the relook layers have declined the step."""
    def guarded(agent, observation):
        point=agent.target_point
        if point is not None and np.shape(point)==(3,) and np.isfinite(point).all():
            return native_action(agent,observation)
        agent._route_log(observation,'navigation_target_missing')
        agent._clear_current_target()
        agent._metric_replan_required=False
        return None,False,False
    return guarded


if __name__=='__main__':
    run_worker()
