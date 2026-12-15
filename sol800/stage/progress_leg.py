"""Continuous frontier execution for the exploration layer only."""
import math
import numpy as np
from confirmation_priority import frontier_stage

EXIT=('exit','exit_probe')
THRESHOLD=.72
QUIET=10
MAX_ALIGN=6

def coverage(grid,pose,scale,room):
    """Fraction of a local radial footprint seen up to the first mapped obstruction."""
    if grid is None or pose is None or not scale or not np.isfinite(scale) or scale<=0:return None
    center=np.asarray(pose[:2],float)
    if not np.isfinite(center).all():return None
    angles=np.arange(48)*math.pi/24
    rays=np.column_stack([np.cos(angles),np.sin(angles)])
    radius=np.arange(.2,3.01,.10)
    xy=center+rays[:,None,:]*(radius[None,:,None]/scale)
    cells=np.floor((xy-grid.origin[:2])/grid.res).astype(int)
    x,y=cells[...,0],cells[...,1]
    h,w=grid.free.shape
    inside=(x>=0)&(y>=0)&(x<w)&(y<h)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    wall=inside&grid.obstacle[y,x]&~grid.traversed[y,x]
    usable=np.cumsum(wall,axis=1)-wall==0
    known=inside&(grid.geometry_observed[y,x]|grid.traversed[y,x]|wall)
    visual=inside&grid.semantic_inspected[y,x] if grid.semantic_coverage_enabled else known
    geom=float(((usable&known).sum(1)/usable.sum(1)).mean())
    look=float(((usable&visual&known).sum(1)/usable.sum(1)).mean())
    if room.station is not None:
        pos,_,pitch,_=room.station
        panor=float(np.mean(room.coverage.covered(pos,pitch)))
    else:panor=0.
    return dict(geometry=round(geom,3),inspected=round(look,3),angular=round(panor,3),
                score=round(.60*geom+.25*look+.15*panor,3))

def select_exit(rows,blocked):
    choices=[a for a in rows if a.get('exploration_stage') in EXIT and not blocked(a)]
    return min(choices,key=lambda a:(a['exploration_stage']!='exit',float(a.get('path_cost_m') or 0)),default=None)

def same_path(leg,row,revision):
    if leg is None or leg['key']!=row.get('key') or leg['revision']!=revision:return False
    scale=row.get('scale')
    if not scale or not np.isclose(scale,leg['scale'],rtol=.025):return False
    return np.linalg.norm(leg['goal']-np.asarray(row['world'])[:2])*scale<=.30

class ProgressLeg:
    def _reset_progress(self,obs):
        tag=(str(obs.episode_id),str(obs.goal_text),id(self.instance_store))
        if tag==getattr(self,'_leg_tag',None):return
        self._leg_tag=tag
        self._p_leg=None
        self._p_wait=[]
        self._p_notice=None
        self._p_signal=int(obs.step_count)
        self._p_crossed=0
        self._p_at=-1
        self._p_frame=None
        self._p_flag=False
        self._p_guard=-1
        self._p_call=-1
        self._p_answer=None
        self._p_event=-1

    def _update_evidence(self,obs):
        self._reset_progress(obs)
        sig=tuple((n.iid,bool(n.reported),tuple(n.observation_ids) if not n.reported else ()) for n in self.instance_store.nodes)
        crossed=sum(bool(e.crossed) for e in self._room_state(obs).exits)
        if sig!=self._p_notice or crossed!=self._p_crossed:
            from goal_contract import duplicate_only
            if duplicate_only(self,sig,crossed,int(obs.step_count)):
                self._p_notice=sig
                self._route_log(obs,'repeat_evidence_kept_for_local_review',
                                quiet=int(obs.step_count)-self._p_signal)
                return
            self._p_signal=int(obs.step_count)
            self._p_flag=False
            self._p_notice=sig
            if crossed!=self._p_crossed:
                self._p_wait=[]
                self._p_guard=-1
            self._p_crossed=crossed

    def _feed_frame(self,obs):
        self._reset_progress(obs)
        out=super()._feed_frame(obs)
        self._update_evidence(obs)
        now=int(obs.step_count)
        if self._p_at==now:return out
        self._p_at=now
        a=getattr(obs,'previous_action',None)
        point=self._obstacle_previous
        last=self._p_frame
        self._p_frame=None if point is None else point.copy()
        leg=self._p_leg
        if leg and leg['cmd_step']==now-1:
            moved=(float(np.linalg.norm(point-last)) if point is not None and last is not None else None)
            if a==1 and moved is not None and moved>=.12:
                leg['turns']=0
                leg['moves']+=1
                self._p_guard=-1
                self._route_log(obs,'route_displacement',frontier=str(leg['key']),meters=round(moved,3),moves=leg['moves'])
            elif a in (2,3):
                leg['turns']+=1
            elif a==1 and moved is not None and moved<.1:
                self._p_guard=-1
                leg['invalid']=True
        return out

    def _p_revision(self):
        return (self._frontier_server_revision or {}).get('num_loop_closures')

    def _p_blocked(self,row,step):
        key=row.get('key')
        for old,at,until in self._p_wait:
            if step<until and (key==old or (row.get('scale') and row.get('world') is not None
                    and np.linalg.norm(at-np.asarray(row['world'])[:2])*row['scale']<.45)):return True
        return False

    def _p_pref(self,obs):
        self._update_evidence(obs)
        step=int(obs.step_count)
        if self._p_event!=step:
            self._p_event=step
            stats=coverage(self._frontier_grid,self._frontier_pose,self._frontier_scale,self._room_state(obs))
            gap=step-self._p_signal
            self._p_flag=bool(stats and gap>=QUIET and stats['score']>=THRESHOLD)
            self._route_log(obs,'local_exploration_coverage',quiet=gap,prefer_exit=self._p_flag,estimate=stats)
        return self._p_flag and not self._registered_leg() and self._active_review is None

    def _sort_exploration_stages(self,obs):
        super()._sort_exploration_stages(obs)
        step=int(obs.step_count)
        rows=self._last_frontier_clusters
        prefer=self._p_pref(obs)
        rows.sort(key=lambda r:(self._p_blocked(r,step),0 if prefer and r.get('exploration_stage')=='exit' else
                  1 if prefer and r.get('exploration_stage')=='exit_probe' else 2))

    def _prioritize_exploration_frontier(self,obs,cluster,source):
        step=int(obs.step_count)
        if self._p_pref(obs):
            kind=frontier_stage(cluster,self._room_state(obs).exits,cluster.get('scale'))
            if kind in EXIT and not self._p_blocked(cluster,step):return cluster,source
            pick=select_exit(self._last_frontier_clusters,lambda r:self._p_blocked(r,step))
            if pick is not None:
                self._route_log(obs,'covered_room_exit_priority',prior=kind,chosen=str(pick['key']))
                return pick,'high local coverage and no new instance'
        return super()._prioritize_exploration_frontier(obs,cluster,source)

    def _p_live(self,obs):
        leg=self._p_leg
        return bool(leg and not leg['invalid'] and self._active_frontier_key==leg['key']
                and self._explore_follower is leg['fl'] and leg['fl'].path and self.mode=='explore'
                and self.target_instance_id is None and not self._approach and self.target_point is None
                and not self._last_motion_failed and not self._explore_recovery_queue and not self._explore_recovery_stage
                and not self._scanning and not self._adjusting and not getattr(self,'_returning',None)
                and not getattr(self,'_acquire_lease',None) and not getattr(self,'_early_return',None)
                and self._active_review is None and not self._paused_branch
                and not self._leg_ready() and not self._probe_ready() and self._p_revision()==leg['revision']
                and (not self._frontier_scale or np.isclose(self._frontier_scale,leg['scale'],rtol=.025)))

    def _activate_frontier(self,obs,cluster,source):
        self._reset_progress(obs)
        step=int(obs.step_count)
        if self._p_live(obs) and same_path(self._p_leg,cluster,self._p_revision()) and self._p_leg['turns']<MAX_ALIGN:
            self._route_log(obs,'route_follower_reused',frontier=str(self._active_frontier_key))
            return True
        if self._p_blocked(cluster,step):return False
        ok=super()._activate_frontier(obs,cluster,source)
        if ok and self._explore_follower is not None and self._explore_follower.path:
            fl=self._explore_follower
            self._p_leg=dict(key=self._active_frontier_key,fl=fl,goal=np.asarray(fl.path[-1][:2],float).copy(),
                scale=fl.scale,revision=self._p_revision(),turns=0,moves=0,cmd_step=-1,invalid=False)
            self._p_guard=step+MAX_ALIGN
            self._route_log(obs,'route_commit',frontier=str(self._active_frontier_key),cause=source,
                            guard_through=self._p_guard,waypoints=len(fl.path))
        return ok

    def _select_relook(self,obs,jobs):
        if self._p_live(obs) and self._p_guard>=obs.step_count:
            return None
        return super()._select_relook(obs,jobs)

    def _p_drop(self,obs,reason):
        leg=self._p_leg
        self._p_wait.append((leg['key'],leg['goal'],int(obs.step_count)+12))
        self._p_guard=-1
        leg['invalid']=True
        self._route_log(obs,'route_retry_other_frontier',frontier=str(leg['key']),reason=reason,turns=leg['turns'])
        self._active_frontier_key=None
        self._active_branch_key=None
        self._explore_follower=None
        self._last_explore_plan=-10**9

    def _complete_acquire(self,obs,lease,reason):
        # A zero-action review did not change pose or consume the route.
        # Restore only the exact owner and only in the same map frame.
        saved=lease['saved']
        leg=self._p_leg
        keep=(leg is not None and not leg['invalid'] and lease['moves']==0
              and lease['started']==int(obs.step_count) and saved.get('mode')=='explore'
              and saved.get('target_instance_id') is None and saved.get('target_point') is None
              and saved.get('_explore_follower') is leg['fl'] and leg['fl'].path
              and saved.get('_active_frontier_key')==leg['key']
              and leg['revision']==self._p_revision() and not self._last_motion_failed
              and not self._explore_recovery_queue and not self._explore_recovery_stage
              and (not self._frontier_scale or np.isclose(self._frontier_scale,leg['scale'],rtol=.025)))
        out=super()._complete_acquire(obs,lease,reason)
        if keep and not self._paused_branch and self._explore_follower is None and self._active_frontier_key==leg['key']:
            self._explore_follower=leg['fl']
            self._route_log(obs,'route_restored_no_motion',frontier=str(leg['key']),reason=reason)
        return out

    def _p_protected(self,obs):
        return (self._p_guard>=int(obs.step_count) and self._p_live(obs)
                and not self._inbox and not self._adjust_owner and not self._cue_ready_instances)

    def _route_action(self,obs,slot):
        if slot=='explore' and self._p_protected(obs):
            # Keep new visual evidence in the ordinary queue rather than letting
            # an auxiliary motion plan displace the first leg of a chosen path.
            return None
        return super()._route_action(obs,slot)

    def _explore_action(self,obs):
        if self._p_protected(obs) and not self._review_yield:
            action=self._explore_follow(obs)
            if action is not None:return action
        return super()._explore_action(obs)

    def _continue_exploration_branch(self,obs):
        if self._p_live(obs):
            action=self._explore_follow(obs)
            if action is not None:
                self._route_log(obs,'route_follow_continues',action=int(action))
                return action
        return super()._continue_exploration_branch(obs)

    def _explore_follow(self,obs):
        step=int(obs.step_count)
        if self._p_call==step and self._p_answer is not None and self._p_live(obs):return self._p_answer
        # Retain the native follower's SLAM correction, waypoint advancement
        # and dead reckoning. Every translation still uses live obstacle checks.
        action=super()._explore_follow(obs)
        if action in (1,2,3) and self._p_live(obs):
            leg=self._p_leg
            if action in (2,3) and leg['turns']>=MAX_ALIGN:
                self._p_drop(obs,'six_turns_without_progress')
                return None
            leg['cmd_step']=step
            self._p_call=step
            self._p_answer=int(action)
            fl=leg['fl']
            self._route_log(obs,'route_follow_tick',frontier=str(leg['key']),action=int(action),
                    remaining=round(float(fl.distance_to_goal()*fl.scale),3),turns=leg['turns'],
                    anchor=int(fl.anchor_frame),heading=round(math.degrees(fl.yaw)%360,1))
        return action

def install_progress(agent):
    if not isinstance(agent,ProgressLeg):
        agent.__class__=type('ProgressAgent',(ProgressLeg,type(agent)),{})
        if getattr(agent,'_last_observation',None) is not None:
            agent._reset_progress(agent._last_observation)
