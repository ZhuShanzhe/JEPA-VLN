"""Episode-local exploration and non-destructive admission of speculative observations."""
import math
from collections import Counter, deque
import numpy as np
import progress_leg
from unselected_relook import observation_key

OLD_COVERAGE = progress_leg.coverage
BAD = frozenset(('upper_no_safe_new_evidence','map_evidence_pending','upper_evidence_unavailable',
                 'no_review_progress','shared_cue_budget','no_reachable_view_cells'))

def coverage(grid,pose,scale,room):
    """Keep geometry and camera terms. Count semantics only where they can be written."""
    old=OLD_COVERAGE(grid,pose,scale,room)
    if old is None:return None
    info=dict(old,prior_score=old['score'],prior_inspected=old['inspected'])
    if not grid.semantic_coverage_enabled:return info
    yaw=np.arange(48)*math.pi/24.
    rays=np.column_stack([np.cos(yaw),np.sin(yaw)])
    xy=np.asarray(pose[:2],float)+rays[:,None,:]*(np.arange(.2,3.01,.1)[None,:,None]/scale)
    xy=np.floor((xy-grid.origin[:2])/grid.res).astype(int)
    x,y=xy[...,0],xy[...,1]
    h,w=grid.free.shape
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    wall=inside & grid.obstacle[y,x] & ~grid.traversed[y,x]
    visible=(np.cumsum(wall,axis=1)==0)
    eligible=inside & visible & grid.geometry_observed[y,x] & grid.free[y,x]
    ids=np.unique(y[eligible]*w+x[eligible])
    hits=int(grid.semantic_inspected.ravel()[ids].sum())
    # A tiny island is insufficient evidence that the whole view has been checked.
    check=hits/max(len(ids),16)
    info.update(eligible_cells=len(ids),inspected_cells=hits,inspected=round(check,3),
                score=round(.60*old['geometry']+.25*check+.15*old['angular'],3))
    return info

def overlap(a,b):
    if a is None or b is None:return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def duplicate_view(a,b):
    # For scheduling only. Never associates or suppresses a registered instance.
    if a['frame']==b['frame'] or (a['digest'] and a['digest']==b['digest']):
        if a['id'] is not None and b['id'] is not None and a['frame']==b['frame']:
            return a['id']==b['id']
        return overlap(a['box'],b['box'])>=.48
    if a['view'] is None or b['view'] is None:return False
    if a['area']>max(b['area']*1.45,b['area']+.006):return False
    ca,ya,pa=a['view']; cb,yb,pb=b['view']
    if ca.shape!=cb.shape or np.linalg.norm(ca-cb)>.38:return False
    if abs(math.remainder(ya-yb,2*math.pi))>math.radians(9) or abs(pa-pb)>math.radians(9):return False
    if a['point'] is not None and b['point'] is not None:
        return np.linalg.norm(a['point']-b['point'])<.27
    return np.linalg.norm(ca-cb)<.15 and overlap(a['box'],b['box'])>.52

def limited(now,misses,starts):
    # Include zero-action consultations. The old action-only budget could not see them.
    if len([n for n in starts if now-n<9])>=2:return 'speculative_window'
    if len(misses)>=2 and now-misses[-1]<5:return 'no_delta_backoff'
    return ''

def alternate_exit(quiet,age,miss_count,frontiers,span,has_path):
    if not has_path or quiet<progress_leg.QUIET or age<9:return False
    return (miss_count>=2 or (frontiers==0 and quiet>=14) or
            (span is not None and span<.85 and quiet>=14))

class AdaptiveExploration:
    def _ae_reset(self,obs):
        tag=(obs.episode_id,id(self.instance_store))
        if getattr(self,'_ae_tag',None)==tag:return
        self._ae_tag=tag
        self._ae_jobs=deque(maxlen=48)
        self._ae_starts=deque(maxlen=48)
        self._ae_pos=deque(maxlen=36)
        self._ae_current=None
        self._ae_floor=None
        self._ae_area=-1
        self._ae_changed=-1
        self._ae_last_probe=-100
        self._ae_choice=None
        self._ae_log=-1
        self._ae_command=(-1,None)
        self._ae_checked=-1
        self._ae_observed=-1

    def _ae_sync(self,obs):
        self._ae_reset(obs)
        now=int(obs.step_count)
        floor=getattr(self,'_low_map',None)
        cut=getattr(self,'_area_cut',-1)
        if self._ae_floor is not floor or self._ae_area!=cut:
            self._ae_floor=floor
            self._ae_area=cut
            self._ae_changed=now
            self._ae_choice=None
            self._ae_last_probe=-100
            self._ae_pos.clear()
            self._ae_starts.clear()
            self._ae_jobs.clear()
            self._ae_checked=-1
        if self._ae_observed==now:return
        self._ae_observed=now
        p=getattr(self,'_low_pose',None)
        if p is not None:self._ae_pos.append((now,np.array(p[:2],float)))
    def _ae_misses(self,now):
        return [n for n,_,reason in self._ae_jobs if now-n<=16 and reason in BAD]

    def _ae_fingerprint(self,job):
        key,view,area=self._cue_description(job)
        bb=job.get('box')
        box=tuple(float(x) for x in bb) if bb is not None and len(bb)==4 else None
        step=getattr(self,'_geometry_frame_steps',{}).get(job['frame'],job.get('step'))
        bundle=getattr(self,'_capture_geometry',{}).get(step)
        point=None
        if box and bundle is not None and bundle.measured_pose is not None:
            u,v=(box[0]+box[2])/2,(box[1]+box[3])/2
            if job.get('xy') is not None:
                u,v=map(float,np.asarray(job['xy'])[:2]/1000)
            h,w=bundle.depth_mm.shape
            x,y=int(u*w),int(v*h)
            sample=bundle.depth_mm[max(0,y-3):y+4,max(0,x-3):x+4]
            sample=sample[sample>0]
            if len(sample)>=12 and np.ptp(np.percentile(sample,[20,80]))<220:
                z=np.median(sample)*.001
                f=.5/math.tan(math.radians(bundle.hfov)/2)
                point=(bundle.measured_pose@np.array([(u-.5)*z/f,(v-.5)*z/f,z,1]))[:3]
        return dict(frame=key[0],id=job.get('mask_id'),digest=key[2],box=box,
                    view=view,area=float(area or 0.),point=point)

    def _ae_strong(self,job):
        return bool(job.get('identity') is not None or job.get('translate_after_review') or
                    job.get('active_reacquire') or job.get('geometry_retry') or
                    self._linked_instance(job) is not None or
                    (job.get('source_ref') is not None and
                     job.get('intake') not in ('sam_not_selected','sol_without_sam')))

    def _select_relook(self,obs,jobs):
        self._ae_sync(obs)
        now=int(obs.step_count)
        if self._active_review is not None or self._registered_leg():return None
        misses=self._ae_misses(now)
        hold=limited(now,misses,self._ae_starts)
        memory=getattr(self,'_xm',None)
        if memory and memory.leg and memory.leg.get('used',0)<7:hold='committed_path'
        if getattr(self,'_door_track',None):hold='crossing'
        reasons=Counter();strong=[];weak=[]
        for j in jobs:
            if self._past_job(j):continue
            if self._ae_strong(j):
                strong.append(j);continue
            sig=self._ae_fingerprint(j)
            if any(0<=now-n<=14 and duplicate_view(sig,old) for n,old,_ in self._ae_jobs):
                reasons['recent_region']+=1;continue
            if hold:
                reasons[hold]+=1;continue
            weak.append(j)
        if reasons and self._ae_log!=now:
            self._ae_log=now
            self._route_log(obs,'review_admission',deferred=dict(reasons),strong=len(strong),weak=len(weak))
        selected=super()._select_relook(obs,strong) if strong else None
        if selected is None and weak and not self._review_yield:
            selected=super()._select_relook(obs,weak)
        if selected is not None:
            weak_job=not self._ae_strong(selected)
            if weak_job:self._ae_starts.append(now)
            self._ae_current=(self._ae_fingerprint(selected),weak_job)
            self._route_log(obs,'review_admitted',source_frame=selected['frame'],speculative=weak_job)
        return selected

    def _finish_queued_relook(self,obs,reason,*,improved=False):
        self._ae_sync(obs)
        current=self._ae_current
        if self._active_review is not None and current is not None:
            sig,weak=current
            self._ae_current=None
            if weak and not improved:self._ae_jobs.append((int(obs.step_count),sig,reason))
        return super()._finish_queued_relook(obs,reason,improved=improved)

    def _ae_plan(self,obs):
        self._ae_sync(obs)
        n=int(obs.step_count)
        if self._ae_checked==n:return self._ae_choice
        self._ae_checked=n
        self._ae_choice=None
        if self._low_pose is None or self._low_map is None or not getattr(self,'_xm',None):return
        if self._xm.leg or n<self._xm.next_pick or self._door_track or getattr(self,'_va_job',None):return
        if self._last_motion_failed or self._registered_leg() or self._active_review or self._approach or self._inbox:return
        now=n-self._p_signal
        here=n-self._ae_changed
        if here<9 or now<progress_leg.QUIET:return
        usable=sum(not self._p_blocked(q,n) for q in self._last_frontier_clusters)
        if self._area_landed and n-self._area_entry<20 and (usable or self._room_state(obs).entry_pending):
            return
        sampled=np.array([q for ts,q in self._ae_pos if 0<=n-ts<12])
        span=float(np.linalg.norm(np.ptp(sampled,axis=0))) if len(sampled)>=9 else None
        stale=len(self._ae_misses(n))
        if not alternate_exit(now,here,stale,usable,span,True):return
        if n-self._ae_last_probe<3:return
        self._ae_last_probe=n
        # A reachable landing behind an opening OR an unvisited connected floor
        # supplies a concrete alternative. No ground truth, unknown cells or shortcuts.
        mem=self._xm
        choice=mem.choose(self._low_map.cells,self._low_pose,self._obstacle_body_radius,n,
                          obs.max_steps-n,edges=self._er_edges)
        self._route_log(obs,'exploration_alternative_checked',quiet=now,area_age=here,
             failed_reviews=stale,span=None if span is None else round(span,3),frontiers=int(usable),
             landing=bool(choice),path_steps=len(choice['path']) if choice else 0,
             novelty_m=float(choice['novel']) if choice else None)
        self._ae_choice=choice
        return choice

    def _p_pref(self,obs):
        ordinary=super()._p_pref(obs)
        if ordinary:return True
        # Never change the recorded semantic map or stamp unknown space inspected.
        return bool(self._door_idle() and self._ae_plan(obs))

    def _ae_drive(self,obs):
        self._ae_sync(obs)
        n=int(obs.step_count)
        if not self._door_idle() or self._last_motion_failed or self._motion_protected(obs):
            return None
        if self._ae_command[0]==n:return self._ae_command[1]
        mem=self._xm
        if not (mem.leg or self._door_track or getattr(self,'_va_job',None) or self._p_pref(obs)):
            return None
        # Use the original controller, including its live obstacle veto, marker,
        # narrow passage handoff, and replan after any displaced action.
        result=self._door_action(obs)
        self._ae_command=(n,result)
        if result is not None:
            self._route_log(obs,'protected_exploration_step',action=int(result),
                            continuation=bool(mem.leg or self._door_track or getattr(self,'_va_job',None)))
        return result

    def _priority_action(self,obs):
        result=super()._priority_action(obs)
        if result is not None:return result
        return self._ae_drive(obs)

    def _choose_high_level_target(self,obs,*args,**kw):
        if not getattr(self,'_pending_resume',False):
            result=self._ae_drive(obs)
            if result is not None:return result
        return super()._choose_high_level_target(obs,*args,**kw)

    def _route_action(self,obs,slot):
        if slot=='explore' and self._door_idle() and self._p_pref(obs):
            return None
        return super()._route_action(obs,slot)

def install(agent):
    if isinstance(agent,AdaptiveExploration):return
    progress_leg.coverage=coverage
    agent.__class__=type('AdaptiveExplorationAgent',(AdaptiveExploration,type(agent)),{})
