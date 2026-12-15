"""One owner for each movement. Only native, confirmed instance IDs may own an approach."""
import math
import numpy as np
from metric_instance_geometry import camera_coordinates
from observed_report import current_evidence
from oblique_approach import advance_before_review
from edge_handoff import LOCAL_RANGE_M, can_enter_local_range

def bearing(frame, anchor):
    if frame is None or anchor is None or frame.component != anchor.component:
        return None
    x,y,z = camera_coordinates(frame.pose,anchor.point)
    p = math.radians(frame.pitch_deg)
    ahead = z*math.cos(p)+y*math.sin(p)
    up = z*math.sin(p)-y*math.cos(p)
    flat = math.hypot(x,ahead)
    if not np.isfinite([x,y,z,flat]).all():
        return None
    return (math.degrees(math.atan2(-x,ahead)), math.degrees(math.atan2(up,flat))-frame.pitch_deg,
            flat, float(z), float(np.linalg.norm([x,y,z])))

def steering(view,clear,prev=None):
    yaw,tilt,flat,z,d = view
    # Near the centre prefer a useful translation to an extra turn.
    if abs(yaw)>16 and flat>.18:
        turn=2 if yaw>0 else 3
        if abs(yaw)<31 and prev==5-turn and clear:
            return 1 if flat>.55 else None
        return turn
    if abs(tilt)>25:
        return 4 if tilt>0 else 5
    if flat>.55 and clear:
        return 1
    return None

def changed(old, now):
    if old is None or now is None:
        return True
    pos,heading,tilt,revision,metric = old
    here,yaw,pitch,rev,scale = now
    return (revision!=rev or metric!=scale or abs(math.remainder(heading-yaw,360))>=20
            or abs(pitch-tilt)>=20 or (pos is not None and here is not None
            and np.linalg.norm(np.asarray(pos)-here)>=.18))

def has_support(agent,iid,cid):
    ref=agent._metric_instance_anchors.get(cid)
    node=agent.instance_store.get(iid)
    if ref is None or node is None or node.reported:return False
    for row in agent._metric_node_observations(node):
        prior=agent._metric_instance_anchors.get(row.candidate_id)
        if prior is None or prior.component!=ref.component or prior.source_step>=ref.source_step:
            continue
        if np.linalg.norm(prior.point-ref.point)<=.32:return True
    return False

class InstancePriority:
    def _priority_reset(self,obs):
        key=(str(obs.episode_id),str(obs.goal_text),id(self.instance_store))
        if getattr(self,'_priority_key',None)==key:return
        self._priority_key=key
        self._inbox={}
        self._approach=None
        self._done_tick=-1
        self._weak_views={}
        self._adjust_owner=None
        self._requested_ids=[]
        self._pending_resume=False

    def _feed_frame(self,obs):
        self._priority_reset(obs)
        return super()._feed_frame(obs)

    def _process_queued_picks(self):
        # Keep every asynchronous cue processing and identity decision running.
        out=super()._process_queued_picks()
        obs=self._last_observation
        self._priority_reset(obs)
        self._sync_pending(obs)
        return out

    def _sync_pending(self,obs):
        step=int(obs.step_count)
        nodes={n.iid:n for n in self.instance_store.nodes if not n.reported and not (hasattr(self,'_area_tag') and self._past_instance(n))}
        for iid in list(self._inbox):
            if iid not in nodes:self._inbox.pop(iid)
        for iid,n in nodes.items():
            rev=tuple(n.observation_ids)
            old=self._inbox.get(iid)
            if old and old['rev']==rev:continue
            self._inbox[iid]=dict(rev=rev,at=step,wait=-1,attempts=0,
                                  fresh=any(getattr(self.instance_store.get_observation(oid),'step',-1)==step
                                            for oid in rev) if hasattr(self.instance_store,'get_observation') else True)
            self._route_log(obs,'intent_queued',instance=iid,observations=len(rev),
                current_frame=self._inbox[iid]['fresh'],active_review=bool(getattr(self,'_active_review',None)),
                active_approach=bool(self._approach),already_checked=step==self._done_tick,
                mode=getattr(self,'mode',None),has_target=getattr(self,'target_instance_id',None) is not None)
        if self._approach and self._approach['iid'] not in nodes:
            self._release(obs,'settled')

    def _situation(self):
        revision=getattr(self.client,'last_frame_snapshot_revision',None) or {}
        pos=self._obstacle_previous
        return (None if pos is None else pos.copy(), self._obstacle_heading*30,self._obstacle_down,
                tuple(revision.get(k) for k in ('num_submaps','num_loop_closures')),
                bool(self._metric_scale_value()))

    def _select_relook(self,obs,jobs):
        if self._approach or self._adjust_owner is not None:return None
        usable=[]
        for j in jobs:
            g=self._job_group(obs,j)
            if g in self._weak_views and not changed(self._weak_views[g],self._situation()):
                self._route_log(obs,'relook_no_delta',group=g)
                continue
            usable.append(j)
        return super()._select_relook(obs,usable)

    def _finish_queued_relook(self,obs,reason,*,improved=False):
        active=getattr(self,'_active_review',None)
        if active:
            g=active['group']
            if improved:self._weak_views.pop(g,None)
            elif reason in ('map_evidence_pending','shared_cue_budget','no_review_progress','upper_evidence_unavailable'):
                self._weak_views[g]=self._situation()
        return super()._finish_queued_relook(obs,reason,improved=improved)

    def _motion_protected(self,obs):
        return bool(self._approach or self._adjust_owner is not None or super()._motion_protected(obs))

    def _explore_follow(self,obs):
        ids=[i for i in getattr(self,'_cue_ready_instances',()) if i in self._inbox]
        old=self._requested_ids
        self._requested_ids=ids
        try:return super()._explore_follow(obs)
        finally:self._requested_ids=old

    def _start_adjustment(self,observation,source_event,context_images=None):
        # An explicit target wins. Multiple candidates are never bound by guesswork.
        iid=self.target_instance_id
        if iid is None and len(self._requested_ids)==1 and source_event=='world_state_updated':
            iid=self._requested_ids[0]
        self._adjust_owner=iid
        if iid is not None:
            self._route_log(observation,'adjust_owner',instance=iid,source=source_event)
        return super()._start_adjustment(observation,source_event,context_images)

    def _end_adjustment_and_resume(self,observation,reason):
        self._adjust_owner=None
        return super()._end_adjustment_and_resume(observation,reason)

    def _local_view(self,obs,iid):
        node=self.instance_store.get(iid)
        if node is None or node.reported:return None
        frame=self._metric_instance_camera.frames.get(int(obs.step_count))
        views=[]
        for row in self._metric_node_observations(node):
            cid=row.candidate_id
            anchor=self._bind_instance_anchor(cid)
            view=bearing(frame,anchor)
            if view is None:continue
            proof,why=current_evidence(self,obs,cid,node)
            views.append((proof is not None,anchor.source_step,cid,view,why,anchor))
        if not views:return None
        # Conflicting coordinates need the original identity review, not a local shortcut.
        if any(np.linalg.norm(row[-1].point-views[0][-1].point)>.32 for row in views):return None
        return max(views,key=lambda row:row[:2])[:-1]

    def _release(self,obs,why):
        job=self._approach
        if not job:return
        iid=job['iid']
        self._route_log(obs,'intent_released',instance=iid,reason=why,actions=job['used'])
        slot=self._inbox.get(iid)
        if slot is not None:
            slot.update(wait=int(obs.step_count)+6,attempts=slot['attempts']+1)
        self._approach=None
        if why!='reported' and job['owned'] and self.target_instance_id==iid:
            self._clear_current_target()
            self.mode='explore'
            self._metric_replan_required=False
        self._adjust_owner=None
        self._pending_resume=True

    def _pause_review(self,obs):
        # Restore the suspended branch metadata without executing its old waypoints.
        for attr in ('_acquire_lease','_returning','_early_return'):
            task=getattr(self,attr,None)
            if not task:continue
            if attr=='_returning':task['status']='waiting'
            self.__dict__.update(task.get('saved',{}))
            setattr(self,attr,None)
            self._route_log(obs,'review_parked_for_instance',owner=attr)
        if self._active_review is not None:
            g=self._active_review['group']
            self._review_group_deferred[g]=int(obs.step_count)+1
            self._active_review=None
            if hasattr(self,'_ae_current'):self._ae_current=None
        self._motion_charge=self._motion_next=None
        self._review_yield=False

    def _choose_intent(self,obs):
        step=int(obs.step_count)
        if self.target_instance_id is not None or self.mode=='reported':return
        if self._last_motion_failed or self._nav_recovery_queue or self._explore_recovery_queue:return
        if self._probe_ready():return
        for attr in ('_acquire_lease','_returning','_early_return'):
            if (getattr(self,attr,None) or {}).get('saved',{}).get('target_instance_id') is not None:return
        options=[]
        for iid,slot in self._inbox.items():
            if self._adjust_owner is not None and self._adjust_owner!=iid:continue
            if slot['wait']>step or iid in self._unreachable_instance_ids:continue
            info=self._local_view(obs,iid)
            if not info:
                if slot['at']==step:
                    self._route_log(obs,'local_approach_deferred',instance=iid,reason='no_consistent_anchor')
                continue
            ready,source,cid,view,why=info
            if not ready and (slot['attempts']>=2 or step-source>20):continue
            cross_boundary=not ready and view[2]>LOCAL_RANGE_M
            if cross_boundary and not can_enter_local_range(self,obs,info):
                if slot['at']==step:
                    self._route_log(obs,'local_approach_deferred',instance=iid,reason='outside_safe_entry',
                        horizontal=float(view[2]),yaw=float(view[0]),tilt=float(view[1]),source=source)
                continue
            # Older observations stay available to the global planner. Restart a local leg
            # when the source has fresh evidence or the current adjustment owns the ID.
            if (not slot['fresh'] and not ready and iid!=self._adjust_owner
                    and (self._active_review or iid in self._instance_plan_failures)):
                # The capture timestamp and the native identity commit are different clocks.
                # An in-flight verification can be superseded only by a new, corroborated
                # local leg with live clearance, never by old network replies alone.
                if not (cross_boundary and slot['at']==step and not slot['attempts']
                        and len(slot.get('rev',()))>=2 and has_support(self,iid,cid)):
                    continue
            options.append((2 if cross_boundary else int(not ready),slot['at'],view[2],iid,info))
        if not options:return
        _,_,_,iid,info=min(options)
        if self._leg_ready():
            # Do not cancel a necessary collision bypass. Release its optional
            # straight tail only after translation and a safe way back to the target.
            yaw=info[3][0]
            if not info[0] and not (obs.previous_action==1 and abs(yaw)>80 and
                        self._clearance(obs,1 if yaw>0 else -1)=='clear'):return
        if not info[0] and info[3][2]>LOCAL_RANGE_M:
            self._route_log(obs,'local_range_handoff',instance=iid,candidate=info[2],horizontal=info[3][2])
        self._pause_review(obs)
        self._pending_resume=False
        self._pause_branch(obs,self._active_frontier_key)
        self._detour_prefix.clear()
        self._route_progress=None
        self._scanning=False
        self._adjusting=False
        self._adjust_repeat_remaining=0
        self._adjust_owner=None
        self._explore_follower=None
        self._metric_replan_required=False
        self._metric_instance_plan=None
        self.target_instance_id=iid
        self.target_candidate_id=info[2]
        self.target_point=None
        self._selected_evidence=None
        self.mode='explore'
        self._cue_ready_instances.discard(iid)
        self._approach=dict(iid=iid,used=0,stale=0,best=None,owned=True)
        self._route_log(obs,'intent_active',instance=iid,candidate=info[2],source=info[1])

    def _priority_action(self,obs):
        step=int(obs.step_count)
        if self._done_tick==step:return None
        self._done_tick=step
        if not self._adjusting:self._adjust_owner=None
        if not self._approach:self._choose_intent(obs)
        task=self._approach
        if not task:
            # Native tasks retain ownership. Do not wait for the follower to
            # announce arrival before checking a real observation.
            iid=self.target_instance_id
            if iid is not None and self.mode!='reported' and not self._returning:
                return self._review_without_global_plan(obs,iid)
            return None
        iid=task['iid']
        if self.target_instance_id!=iid:
            self._release(obs,'native_handoff')
            return None
        info=self._local_view(obs,iid)
        if not info:
            self._release(obs,'local_alignment_lost')
            return None
        ready,source,cid,view,why=info
        yaw,tilt,flat,z,d=view
        self._route_log(obs,'intent_check',instance=iid,candidate=cid,gate=why,yaw=round(yaw,1),
                        pitch=round(tilt,1),horizontal=round(flat,3),depth=round(z,3),distance=round(d,3))
        if ready:
            if advance_before_review(self, obs, task, cid, view):
                return 1
            action=self._review_observed_instance(obs,dict(iid=iid,cid=cid))
            if action is not None:
                if action==6:
                    self._adjusting=False
                    self._release(obs,'reported')
                    self.mode='reported'
                return action
        if not ready:
            from origin_bypass import bypass
            diversion=bypass(self,obs,task,view)
            if diversion is not None:return diversion
        else:
            task.pop('side_heading',None)
        # Evaluate the achieved view before checking the travel budget.
        score=flat+.0035*abs(yaw)+.002*abs(tilt)
        if task['best'] is None or score<task['best']-.055:
            task.update(best=score,stale=0)
        else:task['stale']+=1
        if task['used']>=14 or task['stale']>=5 or self._last_motion_failed:
            self._release(obs,'replan_after_no_progress')
            return None
        if self._leg_ready() or self._probe_ready():
            task['used']+=1
            return None
        clear=self._clearance(obs,0)=='clear'
        cmd=steering(view,clear,obs.previous_action)
        if cmd in (4,5) and abs(self._obstacle_down+30*(1 if cmd==5 else -1))>60:cmd=None
        if cmd is None and not clear and flat>.55:
            # Delegate to the existing JEPA obstacle guard, including a low
            # obstacle probe. This is only a proposal, never a blind move.
            cmd=1
        if cmd is None:
            self._release(obs,'no_safe_improving_view')
            return None
        if cmd==1 and clear:
            self._precision_clear=(obs.episode_id,step,self._obstacle_heading)
        task['used']+=1
        self._route_log(obs,'intent_action',instance=iid,action=cmd,forward_clear=clear)
        return cmd

    def _explore_action(self,obs):
        cmd=self._priority_action(obs)
        if cmd is not None:return cmd
        if self._pending_resume and not self._approach and self.target_instance_id is None:
            self._pending_resume=False
            self._review_yield=True
            self._route_log(obs,'intent_resume_requested',branch=str(self._paused_branch))
        return super()._explore_action(obs)

    def _adjustment_action(self,obs):
        cmd=self._priority_action(obs)
        return cmd if cmd is not None else super()._adjustment_action(obs)

    def _handle_scan(self,obs):
        cmd=self._priority_action(obs)
        return cmd if cmd is not None else super()._handle_scan(obs)

    def _nav_action(self,obs):
        cmd=self._priority_action(obs)
        if cmd is not None:return cmd,False,False
        return super()._nav_action(obs)

    def _choose_high_level_target(self,obs,*args,**kwargs):
        # The native post-report state goes straight to this entry point.
        # Keep any other registered work ahead of the pending visual queue.
        if self._pending_resume and self.mode=='explore' and self.target_instance_id is None:
            cmd=self._priority_action(obs)
            if cmd is not None:return cmd
            self._pending_resume=False
            self._route_log(obs,'intent_handoff',pending=sorted(self._inbox),
                            paused_branch=str(self._paused_branch))
            # Give an unresolved visual cue its normal service opportunity.
            cmd=self._service_reacquire(obs)
            if cmd is not None:return cmd
            if self._paused_branch and not self._motion_protected(obs):
                cmd=self._continue_exploration_branch(obs)
                if cmd is not None:return cmd
        return super()._choose_high_level_target(obs,*args,**kwargs)

    def _route_action(self,obs,slot):
        if self._approach or self._adjust_owner is not None or self.target_instance_id is not None:return None
        return super()._route_action(obs,slot)

def install_priority(agent):
    from cross_view_cleanup import CrossViewCleanup
    agent.__class__=type('PriorityAgent',(CrossViewCleanup,InstancePriority,type(agent)),{})
    obs=getattr(agent,'_last_observation',None)
    if obs is not None and hasattr(agent,'_metric_instance_camera'):
        agent._priority_reset(obs)
        agent._sync_pending(obs)
