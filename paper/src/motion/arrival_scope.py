"""Scope all advisory sources to the current site. Only keep previous views as references."""
import math, threading, signal, faulthandler, sys
from hashlib import sha256
from pathlib import Path
import numpy as np

class PlanTimeout(Exception):pass

def timed_geometry(fn,diagnostic,limit=36.):
    # Arm only during local map/waypoint computation. Never interrupt an API call.
    if threading.current_thread() is not threading.main_thread() or signal.getitimer(signal.ITIMER_REAL)[0]:
        return fn()
    def elapsed(sig,frame):
        raise PlanTimeout((frame.f_code.co_filename.rsplit('/',1)[-1],frame.f_code.co_name,frame.f_lineno))
    prior=signal.signal(signal.SIGALRM,elapsed)
    try:
        with diagnostic.open('ab') as h:
            faulthandler.dump_traceback_later(max(1,limit/2),file=h,exit=False)
            signal.setitimer(signal.ITIMER_REAL,limit)
            try:return fn()
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                faulthandler.cancel_dump_traceback_later()
    finally:signal.signal(signal.SIGALRM,prior)

class ArrivalScope:
    def _obsolete_frame(self,fid,entry=None):
        fence=getattr(self,'_area_cut',-1)
        if fence<0:return False
        ts=getattr(self,'_geometry_frame_steps',{}).get(fid)
        if ts is None:ts=getattr(self,'_cue_frames',{}).get(fid,{}).get('step')
        if ts is None:ts=(entry or {}).get('source_step')
        return ts is None or ts<fence

    def _held_valid(self,obs,cid,entry):
        return (not self._obsolete_frame(entry.get('fid'),entry)
                and super()._held_valid(obs,cid,entry))

    def _route_source(self,obs):
        row=super()._route_source(obs)
        if row and self.target_instance_id is None and row.get('iid') is None and self._obsolete_frame(row.get('fid'),row):
            return None
        return row

    def _scope_advice(self,obs):
        if getattr(self,'_area_cut',-1)<0:return
        prev=getattr(self,'_scope_advised',set())
        stale={cid for cid,v in getattr(self,'_held',{}).items()
              if self._obsolete_frame(v.get('fid'),v)}
        self._scope_advised=stale
        q=getattr(self,'_revisit_queue',None)
        retired=[]
        if isinstance(q,dict):
            for fid in list(q):
                if self._obsolete_frame(fid):
                    retired.append(fid);q.pop(fid)
        if stale-prev or retired:
            self._route_log(obs,'advisory_tasks_closed',before=self._area_cut,held=len(stale-prev),revisit=len(retired))

    def _area_begin(self,obs,why,arrived=False):
        super()._area_begin(obs,why,arrived)
        self._scope_advice(obs)
        if not arrived:self._landing_reference_until=-1

    def _build_decider_input(self,observation,local_map=False):
        self._scope_advice(observation)
        state,raster=super()._build_decider_input(observation,local_map=local_map)
        if self._area_cut>=0:
            state=dict(state)
            for key in ('queued_pick_results','revisit_targets'):
                if key in state:state[key]=[r for r in state[key] if not self._obsolete_frame(r.get('frame_id'),r)]
        return state,raster

    def _va_close(self,obs,why):
        j=getattr(self,'_va_job',None)
        landed=bool(j and why in ('aligned','observation_site') and self._low_pose is not None
                    and np.linalg.norm(np.subtract(self._low_pose[:2],j['start']))>=2.25
                    and not self._registered_leg() and not self._active_review and not self._approach)
        super()._va_close(obs,why)
        if landed:
            # A long guided approach does not necessarily use the portal tracker.
            self._area_begin(obs,'guided_observation_site',True)
            self._landing_reference_until=int(obs.step_count)+8

    def _same_snapshot_plan(self,obs,job,snapshot):
        call=super()._same_snapshot_plan
        grid=self.grid;follower=self.follower;target=self.target_point
        try:
            return timed_geometry(lambda:call(obs,job,snapshot),Path(__file__).resolve().parent/'verification'/'slow_local_plan.log')
        except PlanTimeout as exc:
            self.grid=grid;self.follower=follower;self.target_point=target
            self._route_log(obs,'bounded_local_geometry_expired',location=list(exc.args[0]),source_frame=job.get('frame'))
            return 'no_reachable_view_cells'

    def _arrival_reference(self,obs,job):
        # A live arrival frame is a valid reobservation even without a dedicated
        # camera-turn action. No approximate location is used to register an object.
        n=int(obs.step_count)
        leg=getattr(self,'_va_job',None)
        if not (leg and leg.get('hint') is not None and len(leg['path'])<=2) and n>getattr(self,'_landing_reference_until',-1):return
        if job.get('retained_pre_turn') or job.get('phase')!='select' or job.get('step',-1)<self._area_cut:return
        if getattr(obs,'goal_type',None)=='image' or self._goal_images_payload():return
        bundle=self._capture_geometry.get(job['step'])
        if not bundle or bundle.measured_pose is None:return
        from metric_instance_geometry import camera_coordinates,camera_matrix
        from visual_approach import bearing_hint
        picks=[]
        for candidate in self._hint_pool().values():
            if candidate.get('intake')!='sol_without_sam' or not candidate.get('orig') or not candidate.get('xy'):continue
            if candidate.get('status') not in ('unmapped','remembered','waiting'):continue
            i=self._area_time(candidate)
            if i is None or i<self._area_cut or not 2<=job['step']-i<=15:continue
            older=self._capture_geometry.get(i)
            if not older or older.measured_pose is None:continue
            if sha256(candidate['orig']).hexdigest()!=candidate.get('raw_hash'):continue
            if np.linalg.norm(bundle.measured_pose[:3,3]-older.measured_pose[:3,3])<.23:continue
            v=bearing_hint(older,candidate['xy'],candidate.get('box'))
            if v is None:continue
            pt=np.array([v['point'][0],v['altitude'],-v['point'][1]])
            at=camera_coordinates(bundle.measured_pose,pt)
            if not np.isfinite(at).all() or at[2]<.2:continue
            uv=(camera_matrix(bundle.hfov)@at)[:2]/(518.*at[2])
            if np.any(uv<.04) or np.any(uv>.96):continue
            x,y=(uv*518).astype(int)
            depth=bundle.metric_depth()[y-7:y+8,x-7:x+8]
            if np.count_nonzero(np.abs(depth-at[2])<.12+.08*at[2])<5:continue
            picks.append((v['quality']-.4*np.linalg.norm(uv-.5),candidate))
        if not picks:return
        past=getattr(self,'_arrival_references',[])
        if len([k for k in past if n-k<12])>=2:return
        anchor=max(picks,key=lambda q:q[0])[1]
        fid=job['fid']
        meta,raw=self.client.get_frame_image(fid)
        if not meta.get('found') or meta.get('frame_id',fid)!=fid or not raw or raw==anchor['orig']:return
        self._arrival_references=past+[n]
        job['retained_pre_turn']=dict(digest=sha256(raw).hexdigest(),reference=anchor['orig'],xy=anchor['xy'],
                                      cue=anchor.get('cue') or 'unresolved object')
        self._route_log(obs,'arrival_recheck_reference',source_frame=anchor['frame'],frame=fid,source_step=self._area_time(anchor))
    def _review_source(self,obs,job):
        self._arrival_reference(obs,job)
        return super()._review_source(obs,job)

def install_scope(agent,obs=None):
    if isinstance(agent,ArrivalScope):return
    agent.__class__=type('ScopedArrivalAgent',(ArrivalScope,type(agent)),{})
    if obs is not None:agent._scope_advice(obs)
