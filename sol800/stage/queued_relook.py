"""Schedule exactly one active reobservation without interrupting a registered goal."""
from hashlib import sha256
import math
import re

import numpy as np

from confirmation_priority import evidence_needed, needs_map_evidence
from unselected_relook import observation_key as source_key


MAX_REVIEW_STEPS = 8
NO_PROGRESS_VIEWS = 3
RESUME_GUARD_STEPS = 1


def upper_budget(response, limit):
    value = response.get('steps') if isinstance(response, dict) else None
    return value if type(value) is int and 0 <= value <= limit else None


class QueuedRelook:
    def _budget_state(self, obs):
        changed = getattr(self, '_budget_episode', None) != obs.episode_id
        super()._budget_state(obs)
        if changed:
            self._active_review = None
            self._review_closed = set()
            self._review_deferred = {}
            self._review_group_deferred = {}
            self._review_evidence_attempts = {}
            self._review_yield = False
            self._review_yield_step = -1
            self._review_resume_position = None
            self._review_spatial = []

    def _registered_leg(self):
        return (self.target_instance_id is not None
                and self.instance_store.get(self.target_instance_id) is not None)

    def _source_distance(self, job, pose, scale):
        source = self.client.get_frame_pose(job['frame']) if pose is not None and scale else None
        if source is None or self.align_R is None:
            return None
        point = (self.align_R @ np.asarray(source)[:3,3])[:2]
        value = float(np.linalg.norm(np.asarray(pose[:2])-point)*scale)
        return value if math.isfinite(value) else None

    def _job_group(self, obs, job):
        if 'queue_group' in job:
            return job['queue_group']
        index = self._clue_id(obs, job)
        _, view, _ = self._cue_description(job)
        cue = set(re.findall(r'[a-z0-9]+', str(job.get('cue','')).lower()))
        if view is not None and cue:
            point,yaw,pitch = view
            for old_job,old_view,old_cue,old_index in self._review_spatial:
                origin,heading,tilt = old_view
                # Share an action budget only for similar unresolved evidence.
                # Keep the native instance and report decisions independent.
                if (source_key(old_job)[0]!=source_key(job)[0] and point.shape==origin.shape
                        and np.linalg.norm(point-origin)<=.45
                        and abs(math.remainder(yaw-heading,math.tau))<=math.radians(12)
                        and abs(pitch-tilt)<=math.radians(12)
                        and len(cue&old_cue)>=2 and len(cue&old_cue)/len(cue|old_cue)>=.45):
                    index = old_index
                    break
            self._review_spatial.append((job,view,cue,index))
        job['queue_group'] = index
        return index

    def _select_relook(self, obs, jobs):
        if self._registered_leg() or self._motion_protected(obs) or self._review_yield:
            return None
        if self._active_review is not None:
            return None
        step = int(obs.step_count)
        if self._review_yield_step >= step:
            return None
        if len(self._relook_action_steps)-np.searchsorted(self._relook_action_steps,step-23)>=10:
            return None
        remaining = min(MAX_REVIEW_STEPS, int(obs.max_steps)-step)
        if not jobs or remaining < 1:
            return None
        pose, scale = self._estimated_current_pose(), self._metric_scale_value()
        rows = []
        for job in jobs:
            if self._review_deferred.get(source_key(job),-1)>step or not job.get('orig'):
                continue
            node = self._linked_instance(job)
            if node is not None and (node.reported or job.get('identity') is None):
                continue
            group = self._job_group(obs, job)
            if group in self._review_closed or self._review_group_deferred.get(group, -1) > step:
                continue
            distance = self._source_distance(job,pose,scale)
            rows.append((math.inf if distance is None else distance,job['step'],job,distance))
        if not rows:
            return None
        _,_,job,distance = min(rows,key=lambda r:(not r[2].get('translate_after_review',False),*r[:2]))
        gap = job.get('reason') or 'uncertain'
        prompt = (
            "Your active task is to confirm this suspected target before continuing room exploration. "
            f"Evidence to obtain: {evidence_needed(gap)}. "
            "A missing map, depth or pose is a request for evidence, not visual exclusion. "
            f"Task: {obs.goal_text}. Allocate an action budget for one queued reobservation. "
            f"Clue: {job.get('cue','unresolved candidate')}; type: {job.get('reason','uncertain')}; "
            f"estimated distance to its camera position (metres): {None if distance is None else round(distance,2)}. "
            "The attached original shows the suspected region near pixel "
            f"{job['xy']} on a 0-1000 scale. Give close, credible clues enough actions to resolve doubt. "
            "Use a small budget for weaker clues and zero for unsupported or unhelpful revisits. "
            "Account for walking and camera turns, and leave time to explore elsewhere. "
            f"Return JSON {{\"steps\": integer from 0 to {remaining}, \"assessment\": \"uncertain or definitely_not_target\"}}."
        )
        if hasattr(self,"_start_local") and job.get("translate_after_review") and not scale:
            prompt += (" The metric map is not ready. For a credible visible clue, a sideways view may "
                       "require up to three turns, one low obstacle check, one forward step and two or three "
                       "camera restoration actions. Budget for these if worthwhile. Decline unsupported clues.")
        reply = self._chat(obs,dict(fid=job['frame'],step=job['step'],goal=obs.goal_text),
                           'queued_relook_budget',prompt,[('unresolved_original',job['orig'])])
        budget = upper_budget(reply,remaining)
        index = job['queue_group']
        if budget is None:
            self._review_deferred[source_key(job)] = step+6
            self._route_log(obs,'queued_relook_budget_unavailable',frame=job['frame'])
            return None
        if (budget == 0 and needs_map_evidence(gap) and
                reply.get("assessment") != "definitely_not_target"):
            budget = min(2, remaining)
        if job.get("translate_after_review") and budget is not None and budget>0:
            budget = max(budget,min(4,remaining))
        if budget == 0:
            self._review_closed.add(index)
            self._route_log(obs,'queued_relook_declined',frame=job['frame'],clue=index)
            self._review_yield = True
            return None
        group = self._cue_groups[index]
        group.ceiling = budget
        self._active_review = dict(group=index,budget=budget,idle=0,best_area=0.,
                                   position=self._obstacle_previous)
        self._route_log(obs,'queued_relook_started',frame=job['frame'],clue=index,budget=budget,
                        distance_m=distance,reason=job.get('reason'))
        return job

    def _can_relook(self, obs, job, *, continuing=False):
        self._budget_state(obs)
        active = self._active_review
        if active is None or self._registered_leg() or job.get('queue_group')!=active['group']:
            return False
        group = self._cue_groups[active['group']]
        group.ceiling = min(group.ceiling,active['budget'])
        return super()._can_relook(obs,job,continuing=continuing)

    def _clue_id(self, obs, job):
        return job['queue_group'] if 'queue_group' in job else super()._clue_id(obs,job)

    def _relook_motion(self, obs, job, action):
        if self._active_review is None or not self._review_motion_available():
            return False
        return super()._relook_motion(obs,job,action)

    def _review_motion_available(self):
        active = self._active_review
        return (active is None or self._cue_groups[active['group']].used < active['budget']
                and active['idle'] < NO_PROGRESS_VIEWS)

    def _observe_review_framing(self, job, area):
        active = self._active_review
        if (active is not None and job.get('queue_group')==active['group']
                and area>max(.001,1.25*active['best_area'])):
            active['best_area'] = area
            active['idle'] = 0

    def _record_and_update(self, obs, action):
        active = self._active_review
        if (active is not None and action in (1,2,3,4,5) and
                (self._motion_next is not None or self._returning is not None)):
            # Charge the actual action even if obstacle handling substituted it.
            self._motion_charge = active['group']
            self._motion_next = int(action)
            active['idle'] += 1
        return super()._record_and_update(obs,action)

    def _feed_frame(self, obs):
        resume = self._review_resume_position
        position = self._obstacle_previous
        if (resume is not None and position is not None
                and getattr(obs,'previous_action',None)==1 and np.linalg.norm(position-resume)>=.12):
            self._review_yield_step = -1
            self._review_resume_position = None
        active = self._active_review
        if active is not None:
            old=active['position']
            if (getattr(obs,'previous_action',None)==1 and position is not None and old is not None
                    and np.linalg.norm(position-old)>=.12):
                active['idle']=0
            active['position']=position
        return super()._feed_frame(obs)

    def _finish_queued_relook(self, obs, reason, *, improved=False):
        active = self._active_review
        if active is None:
            return
        if not improved and active['idle']>=NO_PROGRESS_VIEWS:
            reason='no_review_progress'
        group = self._cue_groups[active['group']]
        attempts = self._review_evidence_attempts.get(active['group'], 0)
        if (reason in {'map_evidence_pending', 'upper_evidence_unavailable'} and
                not improved and attempts == 0):
            # Keep source evidence. Back off before trying a newer snapshot or a stronger view.
            self._review_group_deferred[active['group']] = int(obs.step_count) + 6
            self._review_evidence_attempts[active['group']] = attempts + 1
        else:
            self._review_closed.add(active['group'])
        used = group.used
        self._active_review = None
        # A completed image handoff can lead to normal registration. On a
        # failed review, give the exploration controller the next decision.
        self._review_yield = not improved
        self._review_yield_step = int(obs.step_count)+int(bool(improved))
        if improved:
            self._last_explore_plan = -10**9
        self._route_log(obs,'queued_relook_finished',clue=active['group'],used=used,
                        reason=reason,new_evidence=bool(improved))

    def _nav_action(self, obs):
        # When a relook route's obstacle guard owns a move it delegates here on
        # the next action. A registered goal always uses the native nav chain.
        res = super()._nav_action(obs)
        if self._active_review is not None and self._returning is None and self._acquire_lease is None:
            self._finish_queued_relook(obs,'review_navigation_ended')
        return res

    def _schedule_revisit(self, frame, *args, **kwargs):
        obs = getattr(self,'_last_observation',None)
        if obs is not None:
            self._queue_failed_geometry(obs,frame)
        return dict(navigating=False,error='reobservation_queued')

    def _begin_return(self, obs):
        # Admission belongs to the queue; legacy schedulers cannot start a
        # second route during arrival, exploration or a queued review.
        return False

    def _queue_failed_geometry(self, obs, frame):
        if frame is None:
            return
        for cid,row in self._proposal_queue.items():
            if row.get('frame_id')!=frame or row.get('status')!='geometry_rejected':
                continue
            source=self._surface.get(cid,{})
            mask,mid=source.get('mask'),source.get('mid')
            key=(frame,mid)
            if (type(mid) is not int or key in self._hint_pool() or source.get('fid')!=frame
                    or not isinstance(mask,np.ndarray) or mask.shape!=(518,518) or not mask.any()):
                continue
            header,raw=self.client.get_frame_image(frame)
            if not header.get('found') or not raw or source.get('raw_hash')!=sha256(raw).hexdigest():
                continue
            y,x=np.nonzero(mask)
            pixel=row.get('pixel_norm')
            if pixel is None:
                pixel=[float(np.median(x))*1000/518,float(np.median(y))*1000/518]
            self._hint_pool()[key]=dict(frame=frame,mask_id=mid,cid=cid,orig=raw,mask=mask,
                raw_hash=source['raw_hash'],xy=list(pixel),box=[v/518 for v in (x.min(),y.min(),x.max()+1,y.max()+1)],
                step=int(obs.step_count),status='waiting',cue='selected object with insufficient depth',
                intake='missing_geometry',reason='missing_geometry',unselected=True,identity=None)
            self._route_log(obs,'queued_relook_geometry_rejected',frame=frame,cid=cid)

    def _build_decider_input(self, obs, local_map=False):
        state,image = super()._build_decider_input(obs,local_map)
        state['navigation']['queued_reobservation'] = dict(
            registered_target_in_progress=self.target_instance_id if self._registered_leg() else None,
            instruction=('Complete the current registered target at its normal arrival decision. '
                         'Then confirm unresolved clues, then explore the current room, then cross a candidate exit. '
                         'When a clue lacks map evidence, obtain the missing aligned inputs for that clue.'))
        return state,image

    def _service_reacquire(self, obs):
        action = super()._service_reacquire(obs)
        if action is None:
            return self._yield_to_exploration(obs)
        return action

    def _explore_action(self, obs):
        action = self._yield_to_exploration(obs)
        return action if action is not None else super()._explore_action(obs)

    def _choose_high_level_target(self, obs, *args, **kwargs):
        action = self._yield_to_exploration(obs)
        return action if action is not None else super()._choose_high_level_target(obs,*args,**kwargs)

    def _yield_to_exploration(self, obs):
        if not self._review_yield or self._registered_leg() or self._motion_protected(obs):
            return None
        self._review_yield = False
        self._review_yield_step = int(obs.step_count)
        # Clear the relook controller's state before consulting the current map.
        self.mode = 'explore'
        action = self._continue_exploration_branch(obs)
        if action is None:
            self._last_explore_plan = -10**9
        else:
            self._review_yield_step += RESUME_GUARD_STEPS-1
            self._review_resume_position = self._obstacle_previous
        self._route_log(obs,'queued_relook_yield_to_exploration',issued=action is not None)
        return action

    def _resume_after_snapshot(self, obs, job, captured, reason):
        result = super()._resume_after_snapshot(obs,job,captured,reason)
        self._finish_queued_relook(obs,reason,improved=bool(captured))
        return result

    def _complete_acquire(self, obs, lease, reason):
        super()._complete_acquire(obs,lease,reason)
        self._finish_queued_relook(obs,reason)


def install_queued_relook(agent):
    agent.__class__=type('QueuedRelookAgent',(QueuedRelook,type(agent)),{})
